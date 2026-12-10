#include "tile_compile/registration/sampling_geometry.hpp"

#include "tile_compile/core/types.hpp"

#include <nlohmann/json.hpp>

#include "tile_compile/core/atomic_output.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/reconstruction/drizzle_geometry_cache.hpp"
#include "tile_compile/reconstruction/drizzle_geometry_stats.hpp"
#include "tile_compile/reconstruction/forward_drizzle.hpp"
#include "tile_compile/reconstruction/forward_drizzle_cuda.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <atomic>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>

namespace tile_compile::registration {

namespace {

using json = nlohmann::json;

double percentile_double(std::vector<double> values, double pct) {
  if (values.empty())
    return 0.0;
  std::sort(values.begin(), values.end());
  const double idx = (pct / 100.0) * static_cast<double>(values.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  if (lo == hi)
    return values[lo];
  const double frac = idx - static_cast<double>(lo);
  return values[lo] * (1.0 - frac) + values[hi] * frac;
}

// Exact float order statistics with bounded RAM. Positive finite float bit
// patterns preserve numeric order. Four sequential radix passes select a rank;
// no full-canvas n_eff vector or sort copy is resident.
class DiskQuantile {
  core::AtomicOutput spool{std::filesystem::temp_directory_path() /
                           "drizzle-quantile"};
  struct CloseFile {
    void operator()(FILE *f) const { std::fclose(f); }
  };
  std::unique_ptr<FILE, CloseFile> file{
      std::fopen(spool.path().string().c_str(), "w+b")};
  size_t count = 0;
  float select(size_t rank) {
    uint32_t prefix = 0, mask = 0;
    std::array<uint32_t, 4096> buffer{};
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (std::fflush(file.get()) || std::fseek(file.get(), 0, SEEK_SET))
        throw std::runtime_error("COVERAGE_TEMP_IO");
      std::array<size_t, 256> bins{};
      size_t n;
      while ((n = std::fread(buffer.data(), sizeof(uint32_t), buffer.size(),
                             file.get())))
        for (size_t i = 0; i < n; ++i)
          if ((buffer[i] & mask) == prefix)
            ++bins[(buffer[i] >> shift) & 255];
      if (std::ferror(file.get()))
        throw std::runtime_error("COVERAGE_TEMP_IO");
      int bin = 0;
      while (bin < 255 && rank >= bins[bin]) {
        rank -= bins[bin];
        ++bin;
      }
      prefix |= static_cast<uint32_t>(bin) << shift;
      mask |= 255u << shift;
    }
    return std::bit_cast<float>(prefix);
  }

public:
  DiskQuantile() {
    if (!file)
      throw std::runtime_error("COVERAGE_TEMP_IO: cannot create spool");
  }
  void add(float v) {
    if (!std::isfinite(v) || v < 0 ||
        std::fwrite(&v, sizeof(v), 1, file.get()) != 1)
      throw std::runtime_error(
          "COVERAGE_TEMP_IO: invalid value or write failure");
    ++count;
  }
  // Fold every value previously add()-ed to `src` into this quantile. The
  // radix-select rank (select()) is a function of the multiset only, so the
  // merge order across stripes does not change p10() bit-for-bit --- this is
  // what lets O1 give each stripe worker its own spool.
  void absorb(DiskQuantile &src) {
    if (std::fflush(src.file.get()) ||
        std::fseek(src.file.get(), 0, SEEK_SET))
      throw std::runtime_error("COVERAGE_TEMP_IO");
    std::array<float, 4096> buffer{};
    size_t n;
    while ((n = std::fread(buffer.data(), sizeof(float), buffer.size(),
                           src.file.get())))
      for (size_t i = 0; i < n; ++i)
        add(buffer[i]);
    if (std::ferror(src.file.get()))
      throw std::runtime_error("COVERAGE_TEMP_IO");
  }
  double p10() {
    if (!count)
      return 0;
    const double rank = 0.1 * static_cast<double>(count - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank)),
                 hi = static_cast<size_t>(std::ceil(rank));
    const double a = select(lo), b = lo == hi ? a : select(hi);
    return a + (b - a) * (rank - lo);
  }
};

// Connected components on two scanlines. Components touching outside the
// independent reference footprint are boundary loss, not interior holes.
class StripeHoles {
  struct Node {
    int parent;
    long long area;
    bool exterior;
  };
  int width;
  std::vector<int> previous;
  std::vector<uint8_t> previous_ref;
  std::vector<Node> components;
  long long largest = 0;

public:
  explicit StripeHoles(int w) : width(w), previous(w, -1), previous_ref(w, 0) {}
  void row(const uint8_t *reference, const uint8_t *support) {
    std::vector<Node> nodes = components;
    const int old = static_cast<int>(nodes.size());
    nodes.reserve(old + width);
    std::vector<int> current(width, -1);
    auto root = [&](int n) {
      while (nodes[n].parent != n) {
        nodes[n].parent = nodes[nodes[n].parent].parent;
        n = nodes[n].parent;
      }
      return n;
    };
    auto join = [&](int a, int b) {
      a = root(a);
      b = root(b);
      if (a != b) {
        nodes[b].parent = a;
        nodes[a].area += nodes[b].area;
        nodes[a].exterior = nodes[a].exterior || nodes[b].exterior;
      }
    };
    for (int x = 0; x < width; ++x) {
      if (previous[x] >= 0 && !reference[x])
        nodes[root(previous[x])].exterior = true;
      if (!reference[x] || support[x])
        continue;
      int id = static_cast<int>(nodes.size());
      nodes.push_back({id, 1,
                       x == 0 || x == width - 1 || !previous_ref[x] ||
                           (x > 0 && !reference[x - 1]) ||
                           (x + 1 < width && !reference[x + 1])});
      current[x] = id;
      if (x > 0 && current[x - 1] >= 0)
        join(id, current[x - 1]);
      if (previous[x] >= 0)
        join(id, previous[x]);
    }
    std::vector<int> remap(nodes.size(), -1);
    std::vector<Node> next;
    next.reserve(width);
    for (int x = 0; x < width; ++x)
      if (current[x] >= 0) {
        int r = root(current[x]);
        if (remap[r] < 0) {
          int id = static_cast<int>(next.size());
          remap[r] = id;
          next.push_back({id, nodes[r].area, nodes[r].exterior});
        }
        current[x] = remap[r];
      }
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i)
      if (root(i) == i && remap[i] < 0 && !nodes[i].exterior)
        largest = std::max(largest, nodes[i].area);
    previous = std::move(current);
    components = std::move(next);
    std::copy(reference, reference + width, previous_ref.begin());
  }
  long long result() const {
    return largest;
  } // active last-row components touch the exterior
};

// T6b: affine GPU gather for the coverage CFA pass. Returns true when the
// per-cell B plane of the column window [x_begin, x_begin + cols) of the band
// (channel-major, `channels * cols * rows` doubles) was produced on the
// device; false if the caller should fall back to the CPU
// `rasterize_drizzle_stripe`. out_b[c * cols * rows + r * cols + (x -
// x_begin)] holds the same value the CPU path accumulates into B[c][r * W +
// x] --- the gather kernel scans each cell's source neighbourhood in
// canonical (sy, sx) order, and the scatter kernel adds one droplet per
// parity launch in a fixed launch order, so a cell's sum does not depend on
// the window and is bit-identical. It moves only the window's B plane
// (~cols*rows*channels*8B; analysis 2026-12-08 B5: the full band width was
// computed and downloaded for every frame) and uploads nothing (coverage is
// geometry-only).
//
// Thread safety: a static mutex serializes the device call across OpenMP
// workers; the caller's fold over out_b runs outside the lock (per-band
// buffers). TC_COVERAGE_DISABLE_CUDA forces the CPU path (parity tests).
bool gather_coverage_stripe_cuda_affine(
    const RegistrationSamplingPlan &plan, const FrameSamplingTransform &f,
    int internal_scale, float pixfrac, int y_begin, int rows, int x_begin,
    int cols, double *out_b, int channels) {
  if (f.has_smooth_local_model) return false;  // local-warp: CPU only
  if (cols <= 0) return false;
  if (std::getenv("TC_COVERAGE_DISABLE_CUDA") != nullptr) return false;
  // Device presence is asked once per process, not once per (band, frame).
  static const bool have_device =
      reconstruction::forward_drizzle_cuda_device_memory().free_bytes != 0;
  if (!have_device) return false;  // no CUDA device

  const auto &s2c = f.source_to_canvas;
  WarpMatrix inv;
  if (!invert_affine_2x3(s2c, 1e-12f, 1e12f, inv)) return false;

  const double affine6[6] = {
      static_cast<double>(s2c(0, 0)), static_cast<double>(s2c(0, 1)),
      static_cast<double>(s2c(0, 2)), static_cast<double>(s2c(1, 0)),
      static_cast<double>(s2c(1, 1)), static_cast<double>(s2c(1, 2))};
  const double inv6[6] = {
      static_cast<double>(inv(0, 0)), static_cast<double>(inv(0, 1)),
      static_cast<double>(inv(0, 2)), static_cast<double>(inv(1, 0)),
      static_cast<double>(inv(1, 1)), static_cast<double>(inv(1, 2))};
  const bool mono = plan.color_mode == ColorMode::MONO;

  static std::mutex cuda_mutex;
  std::lock_guard<std::mutex> lk(cuda_mutex);
  return reconstruction::forward_drizzle_cuda_affine_coverage_gather(
      affine6, inv6, internal_scale, static_cast<double>(pixfrac) / 2.0,
      x_begin, y_begin, cols, rows, plan.source_width,
      plan.source_height, static_cast<int>(plan.bayer_pattern),
      plan.cfa_origin_x, plan.cfa_origin_y, mono, out_b);
}

// Conservative internal-canvas bounding box of a frame's mapped source
// rectangle (the union P of all unshrunk pixel squares; every pixfrac droplet
// stays inside P). Padded 2 cells so every contributing cell index is inside.
// Local-warp and non-affine frames get the full canvas: never skipped.
struct FrameCanvasBox {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // half-open
};
FrameCanvasBox frame_canvas_box(const RegistrationSamplingPlan &plan,
                                const FrameSamplingTransform &f,
                                int internal_scale) {
  const int W = plan.canvas_width_native * internal_scale;
  const int H = plan.canvas_height_native * internal_scale;
  const FrameCanvasBox full{0, 0, W, H};
  if (f.has_smooth_local_model || !f.source_to_canvas_affine_valid)
    return full;
  const auto &a = f.source_to_canvas;
  double xlo = std::numeric_limits<double>::infinity(), xhi = -xlo,
         ylo = xlo, yhi = -xlo;
  for (double sx : {0.0, static_cast<double>(plan.source_width)})
    for (double sy : {0.0, static_cast<double>(plan.source_height)}) {
      const double qx =
          static_cast<double>(a(0, 0)) * sx + static_cast<double>(a(0, 1)) * sy +
          static_cast<double>(a(0, 2));
      const double qy =
          static_cast<double>(a(1, 0)) * sx + static_cast<double>(a(1, 1)) * sy +
          static_cast<double>(a(1, 2));
      if (!std::isfinite(qx) || !std::isfinite(qy))
        return full;
      xlo = std::min(xlo, qx * internal_scale);
      xhi = std::max(xhi, qx * internal_scale);
      ylo = std::min(ylo, qy * internal_scale);
      yhi = std::max(yhi, qy * internal_scale);
    }
  return {std::clamp(static_cast<int>(std::floor(xlo)) - 2, 0, W),
          std::clamp(static_cast<int>(std::floor(ylo)) - 2, 0, H),
          std::clamp(static_cast<int>(std::ceil(xhi)) + 2, 0, W),
          std::clamp(static_cast<int>(std::ceil(yhi)) + 2, 0, H)};
}

} // namespace

// Interior-hole detection on `support_mask` (W x H, 4-connectivity):
//   1. flood-fill from every unsupported border pixel -> "exterior"
//   2. any unsupported pixel not reached is an interior-hole pixel
//   3. connected-component-label interior-hole pixels, return the largest
//      component's area (0 if there are none)
int largest_interior_hole_area(const std::vector<uint8_t> &support_mask, int W,
                               int H) {
  if (W <= 0 || H <= 0)
    return 0;
  if (support_mask.size() != static_cast<size_t>(W) * H)
    throw std::invalid_argument("COVERAGE_MASK_SHAPE_MISMATCH");
  StripeHoles holes(W);
  std::vector<uint8_t> reference(W, 1);
  for (int y = 0; y < H; ++y)
    holes.row(reference.data(),
              support_mask.data() + static_cast<size_t>(y) * W);
  return static_cast<int>(
      std::min<long long>(holes.result(), std::numeric_limits<int>::max()));
}

// Plan section 9.3/8.x circular dither-spread diagnostic. Site coordinates
// are native-canvas (canvas_to_source is defined directly on native-canvas
// coordinates, plan section 7 --- no internal_scale involved, so this needs
// no inversion and no internal-canvas rescale). Diagnostic only, never gates.
DitherSpreadCircularDiagnostic compute_dither_spread_circular_diagnostic(
    const RegistrationSamplingPlan &plan) {
  DitherSpreadCircularDiagnostic result;
  const double W = static_cast<double>(plan.canvas_width_native);
  const double H = static_cast<double>(plan.canvas_height_native);
  if (W <= 0.0 || H <= 0.0)
    return result;

  // center + 4 corners
  const double site_x[5] = {W / 2.0, 0.0, W - 1.0, 0.0, W - 1.0};
  const double site_y[5] = {H / 2.0, 0.0, 0.0, H - 1.0, H - 1.0};

  std::vector<double> sigma_x_per_site, sigma_y_per_site;
  sigma_x_per_site.reserve(5);
  sigma_y_per_site.reserve(5);

  for (int s = 0; s < 5; ++s) {
    double sum_cos_x = 0.0, sum_sin_x = 0.0, sum_cos_y = 0.0, sum_sin_y = 0.0;
    int n = 0;
    for (const FrameSamplingTransform &f : plan.frames) {
      if (!f.valid)
        continue;
      const WarpMatrix &c2s = f.canvas_to_source;
      const double sx =
          c2s(0, 0) * site_x[s] + c2s(0, 1) * site_y[s] + c2s(0, 2);
      const double sy =
          c2s(1, 0) * site_x[s] + c2s(1, 1) * site_y[s] + c2s(1, 2);
      if (!std::isfinite(sx) || !std::isfinite(sy))
        continue;
      double mx = std::fmod(sx, 2.0);
      if (mx < 0.0)
        mx += 2.0;
      double my = std::fmod(sy, 2.0);
      if (my < 0.0)
        my += 2.0;
      const double theta_x = M_PI * mx;
      const double theta_y = M_PI * my;
      sum_cos_x += std::cos(theta_x);
      sum_sin_x += std::sin(theta_x);
      sum_cos_y += std::cos(theta_y);
      sum_sin_y += std::sin(theta_y);
      ++n;
    }
    if (n == 0) {
      sigma_x_per_site.push_back(0.0);
      sigma_y_per_site.push_back(0.0);
      continue;
    }
    double Rx = std::sqrt(sum_cos_x * sum_cos_x + sum_sin_x * sum_sin_x) / n;
    double Ry = std::sqrt(sum_cos_y * sum_cos_y + sum_sin_y * sum_sin_y) / n;
    // R in [0,1] up to floating-point slop; clamp so ln() stays finite.
    Rx = std::min(std::max(Rx, 1e-12), 1.0 - 1e-12);
    Ry = std::min(std::max(Ry, 1e-12), 1.0 - 1e-12);
    sigma_x_per_site.push_back(std::sqrt(-2.0 * std::log(Rx)) / M_PI);
    sigma_y_per_site.push_back(std::sqrt(-2.0 * std::log(Ry)) / M_PI);
  }

  result.x_p10 = percentile_double(sigma_x_per_site, 10.0);
  result.y_p10 = percentile_double(sigma_y_per_site, 10.0);
  return result;
}

GeometricCoverageResult compute_geometric_coverage(
    const RegistrationSamplingPlan &plan, int internal_scale, float pixfrac,
    const config::ReconstructionCoverageGateConfig &gate_cfg, float fraction,
    int num_workers, const config::ReconstructionDrizzleConfig &resources,
    bool retain_channel_counts, const CoverageProgressFn &on_progress) {
  using namespace reconstruction;
  // O1 (plan §30.72): stripes are independent --- disjoint canvas i-ranges,
  // per-stripe accumulators, per-i frame-ordered w/w2 sums --- so a stripe-
  // parallel run is bit-identical to the serial one. num_workers <= 1 keeps the
  // exact serial path. Worker count NEVER changes memory.rows (see below): the
  // chunk height, and therefore resolved_chunk_rows + every geometry hash, stay
  // a function of the W=1 budget only.
  const int req_workers = std::max(1, num_workers);
  // §30.75: the dense-footprint pass classifies internal cells against the
  // frame's mapped source rectangle instead of rasterizing every source pixel,
  // and is byte-identical to the per-pixel rasterize by construction. The env
  // override forces the exact reference path for the parity test.
  const bool footprint_exact =
      std::getenv("TC_COVERAGE_FOOTPRINT_EXACT") != nullptr;
  if (!std::isfinite(fraction) || fraction <= 0 || fraction > 1)
    throw std::invalid_argument("COVERAGE_INVALID_COMMON_FRACTION");
  config::ReconstructionDrizzleConfig cfg = resources;
  cfg.internal_scale = internal_scale;
  cfg.pixfrac = pixfrac;
  const int channels = plan.color_mode == ColorMode::MONO ? 1 : 3;
  const auto initial = plan_drizzle_memory_autogrow(
      plan, cfg, 1, 0, false, [](const std::string &msg) {
        std::cout << "[SAMPLING_GEOMETRY][warn] " << msg << std::endl;
      });
  const size_t pixels = static_cast<size_t>(initial.width) * initial.height;
  if (pixels > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("COVERAGE_GEOMETRY_TOO_LARGE");
  // Full masks are published by COMMON_OVERLAP; only these two byte planes
  // remain resident in the production caller. Optional counts are for tests.
  const size_t retained =
      pixels * (2 + (retain_channel_counts ? channels * sizeof(uint32_t) : 0));
  const size_t row_scratch =
      static_cast<size_t>(initial.width) * channels * 256;
  const auto memory = plan_drizzle_memory_autogrow(
      plan, cfg, channels * (3 * sizeof(double) + sizeof(uint32_t) + 1) + 5,
      retained + row_scratch, false,
      [](const std::string &msg) {
        std::cout << "[SAMPLING_GEOMETRY][warn] " << msg << std::endl;
      });
  const auto space =
      std::filesystem::space(std::filesystem::temp_directory_path());
  const size_t disk_needed =
      pixels * channels * sizeof(float) + 64 * 1024 * 1024;
  if (space.available < disk_needed)
    throw std::runtime_error(
        "COVERAGE_TEMP_SPACE: insufficient quantile spool space");
  auto prepared = prepare_drizzle_frames(plan, cfg);
  GeometricCoverageResult result;
  result.local_samples_total = prepared.diagnostics.local_model_samples_total;
  result.local_samples_discarded =
      prepared.diagnostics.local_model_samples_discarded;
  result.excluded_frames =
      prepared.diagnostics.frames_excluded_subdivision_error_rate;
  result.internal_width = memory.width;
  result.internal_height = memory.height;
  result.analysis_common_mask.assign(pixels, 0);
  result.reconstruction_support_mask.assign(pixels, 0);
  std::array<std::vector<uint32_t> *, 3> counts =
      channels == 1
          ? std::array<std::vector<uint32_t> *, 3>{&result.support_count_l,
                                                   nullptr, nullptr}
          : std::array<std::vector<uint32_t> *, 3>{&result.support_count_r,
                                                   &result.support_count_g,
                                                   &result.support_count_b};
  if (retain_channel_counts)
    for (int c = 0; c < channels; ++c)
      counts[c]->assign(pixels, 0);
  const int N = prepared.frames.size();
  const int required = std::max(
      1, static_cast<int>(std::ceil(static_cast<double>(fraction) * N)));
  {
    int local_n = 0;
    for (const auto *pf : prepared.frames)
      if (pf->has_smooth_local_model)
        ++local_n;
    reconstruction::geomstats::stamp_context(
        plan.source_width, plan.source_height, plan.canvas_width_native,
        plan.canvas_height_native, internal_scale, memory.rows, memory.height,
        N, local_n);
  }
  std::array<std::unique_ptr<DiskQuantile>, 3> quantiles;
  std::array<std::unique_ptr<StripeHoles>, 3> holes;
  std::array<size_t, 3> supported{};
  for (int c = 0; c < channels; ++c) {
    quantiles[c] = std::make_unique<DiskQuantile>();
    holes[c] = std::make_unique<StripeHoles>(memory.width);
  }
  auto &gate = result.gate;
  gate.valid_frame_count = N;
  gate.estimated_peak_bytes = memory.estimated_peak_bytes;
  gate.resolved_chunk_rows = memory.rows;

  // The hole detector (StripeHoles) is a sequential connected-components
  // accumulator over the full canvas height, so it cannot run inside the
  // parallel loop. Persist the per-channel support planes canvas-wide (disjoint
  // band writes) and run one serial hole pass afterwards --- bit-identical row
  // order, bit-identical inputs.
  std::array<std::vector<uint8_t>, 3> support_full;
  for (int c = 0; c < channels; ++c)
    support_full[c].assign(pixels, 0);

  // Parallel work partition. `rasterize_drizzle_stripe` and the per-cell
  // reduction are correct for ANY row window, and the compute-invariance tests
  // prove the output does not depend on the row-band height --- so for
  // workers > 1 we cut the canvas into ~4x more bands than workers so
  // schedule(dynamic,1) can balance the (heavily non-uniform) per-band load.
  // band_rows never exceeds memory.rows, so a band's accumulators are never
  // larger than the W=1 stripe the budget was resolved against.
  int workers = std::max(1, req_workers);
  int band_rows = memory.rows;
  if (workers > 1) {
    const long long target_bands =
        static_cast<long long>(workers) * 4;
    band_rows = static_cast<int>(std::clamp<long long>(
        (memory.height + target_bands - 1) / target_bands, 1, memory.rows));
  }
  int band_count =
      band_rows > 0 ? (memory.height + band_rows - 1) / band_rows : 0;
  workers = std::min(workers, std::max(1, band_count));

  // RAM bound: each extra worker needs one more set of band accumulators
  // (B/w/w2/count/support + footprint_count/touched). memory.rows /
  // resolved_chunk_rows stay exactly as the W=1 budget resolved them.
  const size_t per_band_bytes =
      static_cast<size_t>(memory.width) * band_rows *
      (static_cast<size_t>(channels) *
           (3 * sizeof(double) + sizeof(uint32_t) + 1) +
       sizeof(uint32_t) + 1);
  {
    const size_t support_full_bytes = static_cast<size_t>(channels) * pixels;
    const size_t committed = retained + row_scratch + support_full_bytes +
                             per_band_bytes + 64ull * 1024 * 1024;
    while (workers > 1 &&
           committed + static_cast<size_t>(workers - 1) * per_band_bytes >
               memory.budget_bytes)
      --workers;
  }
  gate.workers_used = workers;

  // geomstats::Registry is process-global and non-atomic; disable it for the
  // parallel region (RAII restore). At workers == 1 (the default and the
  // reference path) the ScopedVariant/ScopedGeometryTimer scopes below are
  // byte-identical to before.
  const bool geom_was_enabled = reconstruction::geomstats::registry().enabled;
  const bool suppress_geom = workers > 1 && geom_was_enabled;
  struct GeomRestore {
    bool value;
    ~GeomRestore() {
      reconstruction::geomstats::registry().enabled = value;
    }
  } geom_restore{geom_was_enabled};
  if (suppress_geom)
    reconstruction::geomstats::registry().enabled = false;

  std::vector<std::array<std::unique_ptr<DiskQuantile>, 3>> band_q(
      static_cast<size_t>(band_count));
  for (auto &bq : band_q)
    for (int c = 0; c < channels; ++c)
      bq[c] = std::make_unique<DiskQuantile>();
  std::vector<std::array<size_t, 3>> band_supported(
      static_cast<size_t>(band_count), std::array<size_t, 3>{});
  std::vector<long long> band_analysis_px(static_cast<size_t>(band_count), 0);
  std::exception_ptr worker_error;

  // Per-frame conservative internal-canvas footprint box: a frame whose box
  // misses a band contributes nothing there (all B / touched entries would
  // stay 0), so its reset/rasterize/fold/footprint work is skipped outright.
  std::vector<FrameCanvasBox> frame_boxes(prepared.frames.size());
  for (size_t fi = 0; fi < prepared.frames.size(); ++fi)
    frame_boxes[fi] =
        frame_canvas_box(plan, *prepared.frames[fi], internal_scale);

  auto run_band = [&](int s) {
    const int y = s * band_rows;
    const int rows = std::min(band_rows, memory.height - y);
    const int W = memory.width;
    const size_t n = static_cast<size_t>(W) * rows,
                 offset = static_cast<size_t>(y) * W;
    std::array<std::vector<double>, 3> B, w, w2;
    std::array<std::vector<uint32_t>, 3> count;
    std::array<std::vector<uint8_t>, 3> support;
    for (int c = 0; c < channels; ++c) {
      B[c].assign(n, 0);
      w[c].assign(n, 0);
      w2[c].assign(n, 0);
      count[c].assign(n, 0);
      support[c].assign(n, 0);
    }
    std::vector<uint32_t> footprint_count(n, 0);
    std::vector<uint8_t> touched(n, 0);
    // Channel-major B plane of a frame's column window, filled by the CUDA
    // coverage gather; per-frame, at most the full band. Page-locked for the
    // band so the gather downloads into it directly, without the host copy
    // under its lock (B5); unregistered before the vector goes away.
    std::vector<double> gathered(static_cast<size_t>(channels) * n);
    struct HostRegistration {
      void *p = nullptr;
      ~HostRegistration() { reconstruction::forward_drizzle_cuda_host_unregister(p); }
    } gathered_registration;
    if (std::getenv("TC_COVERAGE_DISABLE_CUDA") == nullptr &&
        reconstruction::forward_drizzle_cuda_runtime_available() &&
        reconstruction::forward_drizzle_cuda_host_register(
            gathered.data(), gathered.size() * sizeof(double)))
      gathered_registration.p = gathered.data();
    for (size_t fi = 0; fi < prepared.frames.size(); ++fi) {
      const auto *f = prepared.frames[fi];
      const FrameCanvasBox &fb = frame_boxes[fi];
      if (fb.y1 <= y || fb.y0 >= y + rows || fb.x1 <= fb.x0)
        continue;  // frame footprint misses this band entirely
      const int fx0 = std::max(fb.x0, 0);
      const int fx1 = std::min(fb.x1, W);
      const int win_w = fx1 - fx0;

      bool cuda_used = false;
      {
        reconstruction::geomstats::ScopedVariant _v(
            reconstruction::geomstats::Variant::kCoverageCfa, pixfrac);
        reconstruction::geomstats::ScopedGeometryTimer _t;
        // T6b: dense per-cell B gather on the device for affine frames when
        // available; serialized inside the helper. Bit-identical: the kernel
        // scans each cell's source neighbourhood in canonical order.
        cuda_used = gather_coverage_stripe_cuda_affine(
            plan, *f, internal_scale, pixfrac, y, rows, fx0, win_w,
            gathered.data(), channels);
        if (!cuda_used) {
          // T6: accumulator reset --- per-frame B[c] clear, windowed to the
          // frame's canvas box (outside it every entry stays 0).
          {
            reconstruction::geomstats::ScopedVariant _v2(
                reconstruction::geomstats::Variant::kCoverageAccumulatorReset,
                pixfrac);
            reconstruction::geomstats::ScopedGeometryTimer _t2;
            for (int c = 0; c < channels; ++c)
              for (int r = 0; r < rows; ++r)
                std::fill_n(B[c].begin() + static_cast<size_t>(r) * W + fx0,
                            static_cast<size_t>(win_w), 0.0);
          }
          // The column window restricts the source scan; the sink index is
          // window-local, translated back to the full-width band index.
          rasterize_drizzle_stripe(
              plan, *f, internal_scale, pixfrac, y, rows,
              [&](int, int, int c, int, size_t i, double k) {
                const size_t r = i / static_cast<size_t>(win_w);
                const size_t col = i % static_cast<size_t>(win_w);
                B[c][r * static_cast<size_t>(W) + fx0 + col] += k;
              },
              {}, fx0, win_w);
        }
      }
      // T6: accumulator reduction subtimer --- per-frame w/w2/count fold.
      {
        reconstruction::geomstats::ScopedVariant _v(
            reconstruction::geomstats::Variant::kCoverageAccumulatorReduction,
            pixfrac);
        reconstruction::geomstats::ScopedGeometryTimer _t;
        long long emitted = 0;
        const size_t win_cells =
            static_cast<size_t>(rows) * static_cast<size_t>(win_w);
        for (int c = 0; c < channels; ++c) {
          for (int r = 0; r < rows; ++r) {
            const size_t i0 = static_cast<size_t>(r) * W + fx0;
            // The device plane is window-local; the CPU plane is full width.
            const double *row_src =
                cuda_used ? gathered.data() + static_cast<size_t>(c) * win_cells +
                                static_cast<size_t>(r) * win_w
                          : B[c].data() + i0;
            for (size_t k = 0; k < static_cast<size_t>(win_w); ++k) {
              const double v = row_src[k];
              if (v > 0) {
                const size_t i = i0 + k;
                ++count[c][i];
                w[c][i] += v;
                w2[c][i] += v * v;
                emitted += cuda_used ? 1 : 0;
              }
            }
          }
        }
        // Same accounting the CPU path gets inside the leaf enumerator: one
        // emitted (channel, cell) pair per positive contribution. Same-channel
        // droplets are disjoint for pixfrac <= 1, so a cell receives at most
        // one record per channel --- the positive fold count equals the record
        // count the old pipeline accumulated.
        if (reconstruction::geomstats::registry().enabled)
          reconstruction::geomstats::registry().cur().leaf_cells_emitted +=
              static_cast<std::uint64_t>(emitted);
      }
      // Dense source pixel squares define full-frame footprints, independently
      // of CFA colour and the shrunken reconstruction droplet. §30.75: cell
      // classification against the mapped source rectangle, exact per-pixel
      // fallback only for boundary cells; byte-identical to the rasterize.
      {
        reconstruction::geomstats::ScopedVariant _v(
            reconstruction::geomstats::Variant::kCoverageFootprint, 1.0);
        reconstruction::geomstats::ScopedGeometryTimer _t;
        reconstruction::dense_footprint_touched_stripe(
            plan, *f, internal_scale, y, rows, touched, footprint_exact);
      }
      for (int r = 0; r < rows; ++r) {
        const size_t i0 = static_cast<size_t>(r) * W + fx0;
        for (size_t i = i0; i < i0 + static_cast<size_t>(win_w); ++i)
          footprint_count[i] += touched[i];
      }
    }
    for (size_t i = 0; i < n; ++i) {
      const bool reference =
          footprint_count[i] >= static_cast<uint32_t>(required);
      result.analysis_common_mask[offset + i] = reference;
      if (reference)
        ++band_analysis_px[static_cast<size_t>(s)];
      bool all = true;
      for (int c = 0; c < channels; ++c) {
        support[c][i] = count[c][i] > 0;
        all = all && support[c][i];
        support_full[c][offset + i] = support[c][i];
        if (retain_channel_counts)
          (*counts[c])[offset + i] = count[c][i];
        if (reference) {
          band_supported[static_cast<size_t>(s)][c] += support[c][i];
          band_q[static_cast<size_t>(s)][c]->add(
              w2[c][i] > 0 ? static_cast<float>(w[c][i] * w[c][i] / w2[c][i])
                           : 0.0f);
        }
      }
      result.reconstruction_support_mask[offset + i] = all;
    }
  };

  std::atomic<std::size_t> bands_done{0};
  std::mutex coverage_progress_mutex;
  auto report_band_done = [&](int s) {
    if (!on_progress) return;
    const std::size_t done =
        bands_done.fetch_add(1, std::memory_order_relaxed) + 1;
    std::lock_guard<std::mutex> lk(coverage_progress_mutex);
    on_progress(done, static_cast<std::size_t>(band_count),
               "coverage band " + std::to_string(done) + "/" +
                   std::to_string(band_count) + " (s=" + std::to_string(s) +
                   ") workers=" + std::to_string(workers));
  };
  if (on_progress)
    on_progress(0, static_cast<std::size_t>(band_count),
               "coverage starting, " + std::to_string(band_count) +
                   " bands, " + std::to_string(workers) + " workers");

#ifdef _OPENMP
  if (workers > 1) {
    // The active geometry cache is thread_local: install the caller's reader
    // on every worker, or local-warp frames re-run sample_leaves over the
    // whole source in each band a non-primary thread takes (same result,
    // wasted time; analysis 2026-12-08 A2).
    const auto *geom_cache = reconstruction::active_geometry_cache();
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int s = 0; s < band_count; ++s) {
      try {
        const reconstruction::ScopedActiveGeometryCache geom_scope(geom_cache);
        run_band(s);
        report_band_done(s);
      } catch (...) {
#pragma omp critical
        if (!worker_error)
          worker_error = std::current_exception();
      }
    }
  } else
#endif
    for (int s = 0; s < band_count; ++s) {
      run_band(s);
      report_band_done(s);
    }
  if (worker_error)
    std::rethrow_exception(worker_error);

  reconstruction::geomstats::registry().enabled = geom_was_enabled;

  // Deterministic reduction in band order (the DiskQuantile merge is
  // order-independent regardless, integer sums trivially so).
  for (int s = 0; s < band_count; ++s) {
    gate.analysis_pixels +=
        static_cast<int>(band_analysis_px[static_cast<size_t>(s)]);
    for (int c = 0; c < channels; ++c) {
      supported[c] += band_supported[static_cast<size_t>(s)][c];
      quantiles[c]->absorb(*band_q[static_cast<size_t>(s)][c]);
    }
  }

  // T6: hole detection + quantile merge subtimer.
  {
    reconstruction::geomstats::ScopedVariant _v(
        reconstruction::geomstats::Variant::kCoverageHoleQuantile, 1.0);
    reconstruction::geomstats::ScopedGeometryTimer _t;
    for (int y = 0; y < memory.height; ++y)
      for (int c = 0; c < channels; ++c)
        holes[c]->row(result.analysis_common_mask.data() +
                          static_cast<size_t>(y) * memory.width,
                    support_full[c].data() +
                        static_cast<size_t>(y) * memory.width);
  }
  gate.min_supported_fraction = 1;
  gate.min_channel_n_eff_p10 = std::numeric_limits<double>::infinity();
  const double required_neff =
      std::max(static_cast<double>(gate_cfg.min_channel_n_eff_floor),
               static_cast<double>(gate_cfg.min_channel_n_eff_fraction) * N);
  for (int c = 0; c < channels; ++c) {
    const std::string name = channels == 1 ? "L"
                             : c == 0      ? "R"
                             : c == 1      ? "G"
                                           : "B";
    const double coverage =
        gate.analysis_pixels
            ? static_cast<double>(supported[c]) / gate.analysis_pixels
            : 0;
    const double neff = quantiles[c]->p10();
    const long long hole = holes[c]->result();
    gate.supported_fraction[c] = coverage;
    gate.channel_neff_p10[c] = neff;
    gate.channel_hole_area[c] = hole;
    gate.min_supported_fraction =
        std::min(gate.min_supported_fraction, coverage);
    gate.min_channel_n_eff_p10 = std::min(gate.min_channel_n_eff_p10, neff);
    gate.largest_internal_hole_area_px =
        std::max(gate.largest_internal_hole_area_px, static_cast<int>(hole));
    if (coverage < gate_cfg.min_supported_fraction)
      gate.violations.push_back("coverage_gate.min_supported_fraction " + name +
                                ": " + std::to_string(coverage));
    if (neff < required_neff)
      gate.violations.push_back("coverage_gate.min_channel_n_eff " + name +
                                ": " + std::to_string(neff));
    if (hole > gate_cfg.max_internal_hole_area_px)
      gate.violations.push_back("coverage_gate.max_internal_hole_area_px " +
                                name + ": " + std::to_string(hole));
  }
  if (N < gate_cfg.min_frames)
    gate.violations.push_back("coverage_gate.min_frames: " + std::to_string(N));
  if (gate.analysis_pixels < gate_cfg.min_analysis_pixels)
    gate.violations.push_back(
        "coverage_gate.min_analysis_pixels: insufficient_analysis_support");
  gate.passed = gate.violations.empty();
  result.dither_spread_circular =
      compute_dither_spread_circular_diagnostic(plan);
  return result;
}

std::string
compute_coverage_geometry_hash(const RegistrationSamplingPlan &plan,
                               const config::ReconstructionDrizzleConfig &cfg,
                               float common_fraction) {
  const std::string prefix = "coverage:v2:edge-centers:exact-polygons:dense-"
                             "footprint:whole-sample-veto:" +
                             compute_plan_hash(plan) + ":" + cfg.kernel;
  std::vector<uint8_t> bytes(prefix.begin(), prefix.end());
  auto u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i)
      bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
  };
  auto f32 = [&](float v) { u32(std::bit_cast<uint32_t>(v)); };
  u32(cfg.internal_scale);
  f32(cfg.pixfrac);
  f32(common_fraction);
  reconstruction::ForwardDrizzleSubdivisionParams sub;
  f32(sub.position_epsilon_internal_px);
  f32(sub.area_relative_epsilon);
  u32(sub.max_subdivision_depth);
  f32(sub.per_frame_inversion_error_rate_max);
  return core::sha256_bytes(bytes);
}

std::string
serialize_sampling_geometry_json(const RegistrationSamplingPlan &plan,
                                 const std::string &coverage_geometry_hash,
                                 const std::string &kernel, float pixfrac,
                                 int internal_scale,
                                 const GeometricCoverageResult &coverage) {
  json j;
  j["schema_version"] = 2;
  j["analysis_region"] = "dense_frame_footprint_overlap";
  j["n_eff_semantics"] = "squared_weight_sum_over_sum_squared_weights";
  j["estimated_peak_bytes"] = coverage.gate.estimated_peak_bytes;
  j["resolved_chunk_rows"] = coverage.gate.resolved_chunk_rows;
  j["workers_used"] = coverage.gate.workers_used;
  j["coverage_source"] = "forward_drizzle_geometry";
  j["kernel"] = kernel;
  j["pixfrac"] = pixfrac;
  j["internal_scale"] = internal_scale;
  j["sampling_plan_hash"] = plan.plan_hash;
  j["coverage_geometry_hash"] = coverage_geometry_hash;
  j["coverage_gate"] = {
      {"passed", coverage.gate.passed},
      {"valid_frames", coverage.gate.valid_frame_count},
      {"analysis_pixels", coverage.gate.analysis_pixels},
      {"min_supported_fraction", coverage.gate.min_supported_fraction},
      {"min_channel_n_eff_p10", coverage.gate.min_channel_n_eff_p10},
      {"hole_check_implemented", coverage.gate.hole_check_implemented},
      {"largest_internal_hole_area_px",
       coverage.gate.largest_internal_hole_area_px},
      {"violations", coverage.gate.violations},
  };
  j["local_model_samples_total"] = coverage.local_samples_total;
  j["local_model_samples_discarded"] = coverage.local_samples_discarded;
  j["frames_excluded_subdivision_error_rate"] = json::array();
  for (const auto &[id, rate] : coverage.excluded_frames)
    j["frames_excluded_subdivision_error_rate"].push_back(
        {{"frame_id", id}, {"rate", rate}});
  const int channels = plan.color_mode == ColorMode::MONO ? 1 : 3;
  for (int c = 0; c < channels; ++c) {
    const std::string name = channels == 1 ? "L"
                             : c == 0      ? "R"
                             : c == 1      ? "G"
                                           : "B";
    j["coverage_gate"]["supported_fraction"][name] =
        coverage.gate.supported_fraction[c];
    j["coverage_gate"]["geometric_uniform_neff_p10"][name] =
        coverage.gate.channel_neff_p10[c];
    j["coverage_gate"]["largest_internal_hole_area_by_channel"][name] =
        coverage.gate.channel_hole_area[c];
  }
  // Plan 9.3/8.x: diagnostic only, never gates the run.
  j["dither_spread_circular_px_diagnostic"] = {
      {"x_p10", coverage.dither_spread_circular.x_p10},
      {"y_p10", coverage.dither_spread_circular.y_p10},
  };
  return j.dump(2);
}

} // namespace tile_compile::registration
