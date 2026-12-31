// [metal-parity]: the Metal coverage gather against the CPU rasterizer. Metal
// computes in float32, so these are tolerance checks. Skipped without Metal.
#if __has_include(<catch2/catch_test_macros.hpp>)
#include "tile_compile/reconstruction/forward_drizzle.hpp"
#include "tile_compile/reconstruction/forward_drizzle_metal.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2_store.hpp"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using tile_compile::BayerPattern;
using tile_compile::ColorMode;
using tile_compile::registration::FrameSamplingTransform;
using tile_compile::registration::RegistrationSamplingPlan;

struct Case {
  const char *name;
  double angle_deg, scale, tx, ty;
  int source_w, source_h, internal_scale;
  float pixfrac;
  bool mono;
  int x0, y0, cols, rows;  // target window in internal pixels
};

void check(const Case &c) {
  INFO(c.name);
  RegistrationSamplingPlan plan;
  plan.source_width = c.source_w;
  plan.source_height = c.source_h;
  plan.canvas_width_native = c.source_w + 64;
  plan.canvas_height_native = c.source_h + 64;
  plan.color_mode = c.mono ? ColorMode::MONO : ColorMode::OSC;
  plan.bayer_pattern = c.mono ? BayerPattern::UNKNOWN : BayerPattern::GRBG;
  plan.cfa_origin_x = c.mono ? 0 : 1;

  FrameSamplingTransform frame;
  frame.valid = true;
  frame.source_to_canvas_affine_valid = true;
  const double a = c.angle_deg * 3.14159265358979323846 / 180.0;
  frame.source_to_canvas << static_cast<float>(c.scale * std::cos(a)),
      static_cast<float>(-c.scale * std::sin(a)), static_cast<float>(c.tx),
      static_cast<float>(c.scale * std::sin(a)),
      static_cast<float>(c.scale * std::cos(a)), static_cast<float>(c.ty);
  REQUIRE(tile_compile::registration::invert_affine_2x3(
      frame.source_to_canvas, 1e-12f, 1e12f, frame.canvas_to_source));

  const int channels = c.mono ? 1 : 3;
  const size_t cells = static_cast<size_t>(c.cols) * c.rows;
  std::vector<double> cpu(cells * channels, 0.0), gpu(cells * channels, -1.0);
  tile_compile::reconstruction::rasterize_drizzle_stripe(
      plan, frame, c.internal_scale, c.pixfrac, c.y0, c.rows,
      [&](int, int, int channel, int, size_t index, double area) {
        cpu[static_cast<size_t>(channel) * cells + index] += area;
      },
      {}, c.x0, c.cols);

  double affine[6], inverse[6];
  for (int r = 0; r < 2; ++r)
    for (int k = 0; k < 3; ++k) {
      affine[r * 3 + k] = frame.source_to_canvas(r, k);
      inverse[r * 3 + k] = frame.canvas_to_source(r, k);
    }
  REQUIRE(tile_compile::reconstruction::
              forward_drizzle_metal_affine_coverage_gather(
                  affine, inverse, c.internal_scale, c.pixfrac / 2.0, c.x0,
                  c.y0, c.cols, c.rows, c.source_w, c.source_h,
                  static_cast<int>(plan.bayer_pattern), plan.cfa_origin_x,
                  plan.cfa_origin_y, c.mono, gpu.data()));

  double max_diff = 0.0, max_only_one = 0.0;
  size_t positive = 0, only_one = 0;
  for (size_t i = 0; i < cpu.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(cpu[i] - gpu[i]));
    if (cpu[i] > 0.0) ++positive;
    if ((cpu[i] > 0.0) != (gpu[i] > 0.0)) {
      ++only_one;
      max_only_one = std::max(max_only_one, std::max(cpu[i], gpu[i]));
    }
  }
  std::printf("[metal-parity] %-18s positive=%zu max_diff=%.3g "
              "positivity_mismatch=%zu (largest %.3g)\n",
              c.name, positive, max_diff, only_one, max_only_one);
  REQUIRE(positive > 0);
  CHECK(max_diff < 5e-5);
  // A cell may flip between empty and covered only for a sliver.
  CHECK(max_only_one < 5e-5);
}

}  // namespace

TEST_CASE("metal affine coverage gather matches the CPU rasterizer",
          "[metal-parity]") {
  if (!tile_compile::reconstruction::forward_drizzle_metal_runtime_available())
    SKIP("no Metal backend in this build or no Metal device");
  const Case cases[] = {
      {"integer shift", 0.0, 1.0, 5.0, 7.0, 96, 80, 1, 1.0f, false,
       0, 0, 128, 112},
      {"subpixel cfa", 0.7, 1.0003, 11.37, 9.81, 160, 128, 2, 0.8f, false,
       0, 0, 384, 320},
      {"window mono", -13.0, 0.97, 20.25, 30.5, 200, 150, 2, 0.6f, true,
       37, 41, 211, 133},
      {"rotated 90", 90.0, 1.0, 140.5, 3.25, 128, 96, 2, 0.8f, false,
       0, 0, 320, 300},
      {"large coordinates", 0.35, 1.0001, 3.3, -2.7, 9600, 6400, 2, 0.8f,
       false, 17000, 11000, 256, 192},
  };
  for (const Case &c : cases) check(c);
}

namespace {

using namespace tile_compile::reconstruction;

struct KernelCase {
  const char *name;
  bool full_frame = false, mono = false, leaves = false, shared = true,
       bimodal = true;
  double half = 0.5;
};

struct KernelOutput {
  std::vector<ForwardDrizzleV2PixelResult> pixels;
  std::vector<ForwardDrizzleV2ProfileResult> profiles;
  std::uint64_t dense = 0;
  ForwardDrizzleV2PrototypeStats stats;
};

constexpr int kSw = 96, kSh = 80, kCols = 112, kRows = 64, kBandY = 16;
constexpr int kFrames = 48;

ForwardDrizzleV2KernelConfig kernel_config(const KernelCase &c) {
  ForwardDrizzleV2KernelConfig cfg;
  cfg.internal_scale = 2;
  cfg.reservoir_size = c.full_frame ? 16 : 64;
  cfg.stream_length = kFrames;
  cfg.sigma_low = cfg.sigma_high = 3.0;
  cfg.half = c.half;
  cfg.bayer_pattern = 4;
  cfg.mono = c.mono;
  cfg.canvas_width_native = kCols;
  cfg.canvas_height_native = 96;
  cfg.band_origin_y_native = kBandY;
  cfg.cached_leaf_capacity = c.leaves ? kSw * kSh : 0;
  cfg.emit_profiles = true;
  cfg.shared_frame_rejection = c.shared;
  cfg.bimodal_veto = c.bimodal;
  cfg.full_frame_estimator = c.full_frame;
  return cfg;
}

// Feeds both backends the same deterministic frame stream.
KernelOutput run_kernel(ForwardDrizzleV2Kernel &kernel, const KernelCase &c) {
  const auto cfg = kernel_config(c);
  REQUIRE(kernel.reserve(kCols, kRows, kSw, kSh, cfg));
  REQUIRE(kernel.begin_band(kRows, cfg));
  const auto pilot = forward_drizzle_v2_selected_frame_orders(
      kFrames, cfg.reservoir_size, cfg.reservoir_seed);
  std::vector<std::uint64_t> sequence(pilot.begin(), pilot.end());
  if (!c.full_frame) sequence.clear();
  for (std::uint64_t o = 0; o < kFrames; ++o)
    if (!c.full_frame ||
        std::find(pilot.begin(), pilot.end(), o) == pilot.end())
      sequence.push_back(o);
  const std::size_t pilot_count = c.full_frame ? pilot.size() : 0;

  for (std::size_t pos = 0; pos < sequence.size(); ++pos) {
    const std::uint64_t order = sequence[pos];
    std::mt19937 rng(1000u + static_cast<unsigned>(order));
    auto uniform = [&](double lo, double hi) {
      return lo + (hi - lo) * (rng() / 4294967296.0);
    };
    const double a = uniform(-0.04, 0.04);
    const double affine[6] = {std::cos(a), -std::sin(a), uniform(4.0, 12.0),
                              std::sin(a), std::cos(a),  uniform(4.0, 12.0)};
    // Every 11th frame sits 40 counts high: a coherent second population.
    const float bias = order % 11 == 3 ? 40.0f : 0.0f;
    std::vector<float> source(kSw * kSh);
    std::vector<ForwardDrizzleV2SourceSample> samples(kSw * kSh);
    std::vector<std::uint16_t> codes[4];
    std::vector<std::uint8_t> veto(kSw * kSh, 0);
    for (auto &v : codes) v.resize(kSw * kSh);
    for (int y = 0; y < kSh; ++y)
      for (int x = 0; x < kSw; ++x) {
        const std::size_t i = static_cast<std::size_t>(y) * kSw + x;
        float value = static_cast<float>(
            200.0 + 30.0 * std::sin(x * 0.11) * std::cos(y * 0.07) +
            uniform(-4.0, 4.0)) + bias;
        if (rng() % 200 == 0) value += 500.0f;  // hit
        source[i] = value;
        samples[i] = {static_cast<std::uint32_t>(x),
                      static_cast<std::uint32_t>(y), value, 4.0f};
        for (auto &v : codes)
          v[i] = static_cast<std::uint16_t>(20000 + rng() % 45000);
        veto[i] = rng() % 50 == 0;
      }
    ForwardDrizzleV2FrameMeta meta{static_cast<float>(uniform(0.5, 1.0)),
                                   static_cast<float>(uniform(0.6, 1.0)),
                                   static_cast<std::uint8_t>(order % 5 != 0), 0};
    if (order == 7) {
      REQUIRE(kernel.skip_frame(order, &meta));
    } else if (c.leaves) {
      std::vector<ForwardDrizzleV2CachedLeaf> leaves;
      for (int y = 0; y < kSh; ++y)
        for (int x = 0; x < kSw; ++x) {
          ForwardDrizzleV2CachedLeaf l;
          l.source_x = x;
          l.source_y = y;
          l.channel = static_cast<std::uint16_t>(
              c.mono ? 0
                     : static_cast<int>(tile_compile::cfa_channel_for_source_pixel(
                           x, y, static_cast<BayerPattern>(cfg.bayer_pattern),
                           0, 0)));
          const double px[4] = {x + 0.0, x + 1.0, x + 1.0, x + 0.0};
          const double py[4] = {y + 0.0, y + 0.0, y + 1.0, y + 1.0};
          for (int k = 0; k < 4; ++k) {
            l.x[k] = 2.0 * (affine[0] * px[k] + affine[1] * py[k] + affine[2]);
            l.y[k] = 2.0 * (affine[3] * px[k] + affine[4] * py[k] + affine[5]);
          }
          leaves.push_back(l);
        }
      ForwardDrizzleV2Sigma2FrameModel model;
      model.enabled = true;
      model.sigma_noise = 2.0;
      model.sigma_reg_px = 0.2;
      model.droplet_half = c.half;
      ForwardDrizzleV2FrameQuality quality;
      ForwardDrizzleV2PackedQualityPlane *planes[4] = {
          &quality.qc_packed, &quality.q0_packed, &quality.q1_packed,
          &quality.qa_packed};
      for (int k = 0; k < 4; ++k)
        *planes[k] = {codes[k].data(), veto.data(), 0, 0, kSw, kSh, 1};
      REQUIRE(kernel.accumulate_frame_cached_leaves(
          affine, {0, 0, kSw, kSh, 0, 0, 0, 0}, source.data(), nullptr, &model,
          leaves.data(), leaves.size(), leaves.size(), order, &quality, &meta));
    } else {
      ForwardDrizzleV2AlignedQuality quality;
      quality.qc = codes[0].data();
      quality.q0 = codes[1].data();
      quality.q1 = codes[2].data();
      quality.qa = codes[3].data();
      quality.vc = quality.v0 = quality.v1 = quality.va = veto.data();
      quality.presence_mask = 0xFu;
      REQUIRE(kernel.accumulate_frame_affine_samples(
          affine, samples.data(), samples.size(), true, &quality, order,
          &meta));
    }
    if (c.full_frame && pos + 1 == pilot_count) REQUIRE(kernel.end_pilot());
  }
  KernelOutput out;
  const std::size_t n =
      static_cast<std::size_t>(kCols) * kRows * (c.mono ? 1 : 3);
  out.pixels.resize(n);
  out.profiles.resize(n);
  REQUIRE(kernel.finalize(out.pixels.data(), out.profiles.data(), &out.dense));
  out.stats = kernel.stats();
  return out;
}

struct Diff {
  std::vector<double> v;
  void add(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return;
    v.push_back(std::abs(a - b) / std::max(1.0, std::abs(a)));
  }
  double quantile(double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * (v.size() - 1))];
  }
};

void compare_kernels(const KernelCase &c) {
  INFO(c.name);
  ForwardDrizzleV2CpuKernel cpu;
  ForwardDrizzleV2MetalKernel metal;
  const KernelOutput a = run_kernel(cpu, c);
  const KernelOutput b = run_kernel(metal, c);
  REQUIRE(a.pixels.size() == b.pixels.size());

  Diff value, weight, neff, conf, prof, alpha;
  std::size_t states = 0, contributors = 0, coverage = 0;
  for (std::size_t i = 0; i < a.pixels.size(); ++i) {
    const auto &x = a.pixels[i];
    const auto &y = b.pixels[i];
    if (x.robust_state != y.robust_state) ++states;
    if (x.contributors != y.contributors) ++contributors;
    if (x.geometry_fraction != y.geometry_fraction ||
        x.source_fraction != y.source_fraction)
      ++coverage;
    if (x.robust_state != y.robust_state || x.contributors != y.contributors)
      continue;
    value.add(x.value, y.value);
    weight.add(x.b, y.b);
    neff.add(x.n_eff, y.n_eff);
    conf.add(x.confidence, y.confidence);
    const auto &p = a.profiles[i];
    const auto &q = b.profiles[i];
    prof.add(p.uniform.value, q.uniform.value);
    prof.add(p.raw.value, q.raw.value);
    prof.add(p.fine.value, q.fine.value);
    prof.add(p.medium.value, q.medium.value);
    alpha.add(p.a_separation, q.a_separation);
    alpha.add(p.a_artifact, q.a_artifact);
    alpha.add(p.a_registration, q.a_registration);
  }
  const double n = static_cast<double>(a.pixels.size());
  std::printf(
      "[metal-parity] kernel %-12s n=%zu states_diff=%zu contrib_diff=%zu "
      "coverage_diff=%zu | value p999=%.2g max=%.2g | b max=%.2g n_eff "
      "p999=%.2g conf p999=%.2g | profiles p999=%.2g alpha p999=%.2g | "
      "bimodal %llu/%llu full_rej %llu/%llu dense %llu/%llu gpu_s=%.3f\n",
      c.name, a.pixels.size(), states, contributors, coverage,
      value.quantile(0.999), value.quantile(1.0), weight.quantile(1.0),
      neff.quantile(0.999), conf.quantile(0.999), prof.quantile(0.999),
      alpha.quantile(0.999),
      static_cast<unsigned long long>(a.stats.bimodal_veto_pixels),
      static_cast<unsigned long long>(b.stats.bimodal_veto_pixels),
      static_cast<unsigned long long>(a.stats.full_frame_rejected),
      static_cast<unsigned long long>(b.stats.full_frame_rejected),
      static_cast<unsigned long long>(a.dense),
      static_cast<unsigned long long>(b.dense), b.stats.kernel_seconds);
  CHECK(states <= n * 0.002);
  CHECK(contributors <= n * 0.002);
  CHECK(coverage <= n * 0.002);
  // Mono at pixfrac 1: every frame's weight is 1 up to the last bit, so half
  // the total weight is an exact tie that rounding decides, in the CPU's fp64
  // as much as in float32. The weighted median, and with it the clip bounds,
  // then differs for some pixels: bound their share and their size instead of
  // demanding agreement. mono-pf0.8 (unequal weights) is held to the full
  // tolerance.
  const bool tied_median = c.mono && c.half == 0.5;
  std::size_t off = 0;
  for (double d : value.v)
    if (d > 1e-4) ++off;
  std::printf("[metal-parity] kernel %-12s value_off_share=%.4f\n", c.name,
              value.v.empty() ? 0.0 : double(off) / double(value.v.size()));
  CHECK(weight.quantile(0.999) < 1e-4);
  CHECK(neff.quantile(0.999) < 1e-3);
  CHECK(value.quantile(1.0) < 0.02);
  if (tied_median) {
    CHECK(off <= value.v.size() * 0.05);
  } else {
    CHECK(value.quantile(0.999) < 1e-4);
    CHECK(prof.quantile(0.999) < 1e-4);
    CHECK(alpha.quantile(0.999) < 1e-3);
  }
}

}  // namespace

TEST_CASE("metal v2 kernel matches the CPU kernel", "[metal-parity]") {
  if (!forward_drizzle_metal_runtime_available())
    SKIP("no Metal backend in this build or no Metal device");
  const KernelCase cases[] = {
      {"affine"},
      {"full-frame", true},
      {"leaves", false, false, true},
      {"leaves-full", true, false, true},
      {"mono", false, true},
      {"mono-pf0.8", false, true, false, true, true, 0.4},
      {"plain", false, false, false, false, false},
  };
  for (const KernelCase &c : cases) compare_kernels(c);
}

TEST_CASE("metal v2 affine path is bit-identical between two runs",
          "[metal-parity]") {
  if (!forward_drizzle_metal_runtime_available())
    SKIP("no Metal backend in this build or no Metal device");
  const KernelCase c{"repeat", true};
  ForwardDrizzleV2MetalKernel first, second;
  const KernelOutput a = run_kernel(first, c);
  const KernelOutput b = run_kernel(second, c);
  REQUIRE(a.pixels.size() == b.pixels.size());
  CHECK(std::memcmp(a.pixels.data(), b.pixels.data(),
                    a.pixels.size() * sizeof(a.pixels[0])) == 0);
  CHECK(std::memcmp(a.profiles.data(), b.profiles.data(),
                    a.profiles.size() * sizeof(a.profiles[0])) == 0);
}

TEST_CASE("a v2 store never mixes float32 and fp64 bands",
          "[forward-drizzle-v2][metal-parity]") {
  namespace fs = std::filesystem;
  using tile_compile::reconstruction::
      discard_forward_drizzle_v2_store_of_other_numerics;
  const fs::path root =
      fs::temp_directory_path() / "tc-v2-numerics-test-store";
  auto make = [&](bool float32) {
    fs::remove_all(root);
    fs::create_directories(root / "forward_drizzle_v2_generation-1");
    std::FILE *f = std::fopen((root / "current.json").string().c_str(), "w");
    std::fclose(f);
    if (float32) {
      f = std::fopen((root / "forward_drizzle_v2_generation-1/numerics_float32").string().c_str(), "w");
      std::fclose(f);
    }
  };
  for (bool stored : {false, true})
    for (bool requested : {false, true}) {
      CAPTURE(stored, requested);
      make(stored);
      const bool removed =
          discard_forward_drizzle_v2_store_of_other_numerics(root, requested);
      CHECK(removed == (stored != requested));
      CHECK(fs::exists(root / "forward_drizzle_v2_generation-1") == (stored == requested));
      CHECK(fs::exists(root / "current.json") == (stored == requested));
    }
  fs::remove_all(root);
  CHECK_FALSE(discard_forward_drizzle_v2_store_of_other_numerics(root, true));
}

#else
int tile_compile_tests_forward_drizzle_metal_stub() { return 0; }
#endif
