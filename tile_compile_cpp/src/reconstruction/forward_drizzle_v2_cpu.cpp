// Gate-10 host CPU port of the forward-drizzle v2 band kernel.
//
// The routines below are 1:1 host ports of k_scatter_v2 /
// k_scatter_v2_local / k_fold_accumulate_v2 / k_finalize_v2 from
// forward_drizzle_cuda_device.cu: same accumulation order, same keep
// predicate, same clip and the same shared profile reduction. The local-warp
// scatter calls the production inversion oracle invert_local_source_to_canvas
// directly (the device d_invert_local is its bit-faithful port); subdivision
// mirrors subdivide_local's accept/subdivide/fail contract.

#include "tile_compile/reconstruction/forward_drizzle_v2_cpu.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tile_compile/core/types.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/registration/registration_sampling_plan.hpp"

namespace tile_compile::reconstruction {

namespace {

constexpr int kV2MaxResSlots = 128;

// Upper bound handed to core::omp_effective_threads: the runner-resolved
// cpu_workers (runtime_limits.parallel_workers) or, when unset, the
// hardware concurrency.
int cpu_worker_cap(const ForwardDrizzleV2KernelConfig &cfg) {
  return cfg.cpu_workers > 0
             ? cfg.cpu_workers
             : static_cast<int>(std::thread::hardware_concurrency());
}

struct CpuReservoirRecord {
  double x = 0.0;
  double b = 0.0;
  std::uint64_t order = 0;
  double sigma2 = 0.0;
};

// Per-kept-candidate quality means (slot-parallel to the reservoir record):
// qc/q0/q1 are folded means or 1.0 when the stream is absent; qa carries -1
// for "no finite artifact sample" exactly like the device float4 side array.
struct CpuReservoirQuality {
  float qc = 1.0f;
  float q0 = 1.0f;
  float q1 = 1.0f;
  float qa = -1.0f;
};

std::uint64_t cpu_splitmix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

bool cpu_checked_mul(std::size_t a, std::size_t b, std::size_t &out) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
  out = a * b;
  return true;
}

// Decode one quality sample of a stream: float plane indexed by the
// active-local tid (compatibility path) or the compact storage-grid
// descriptor decoded by the absolute source coordinate. Absent streams and
// vetoed/zero cells yield NaN (the same veto the float path reports).
float cpu_quality_sample(const float *plane,
                         const ForwardDrizzleV2PackedQualityPlane &packed,
                         std::size_t tid, int sx, int sy) {
  if (packed.cells != nullptr) {
    const std::size_t i =
        static_cast<std::size_t>(sy / packed.storage_divisor -
                                 packed.storage_y_begin) *
            static_cast<std::size_t>(packed.storage_width) +
        static_cast<std::size_t>(sx / packed.storage_divisor -
                                 packed.storage_x_begin);
    if (packed.veto != nullptr && packed.veto[i])
      return std::numeric_limits<float>::quiet_NaN();
    const std::uint16_t c = packed.cells[i];
    return c == 0u ? std::numeric_limits<float>::quiet_NaN()
                   : static_cast<float>(c) / 65535.0f;
  }
  return plane != nullptr ? plane[tid]
                          : std::numeric_limits<float>::quiet_NaN();
}

// A packed quality descriptor is well-formed iff its storage window covers
// every storage cell the active rect maps to (absolute coords, divisor).
bool cpu_packed_q_covers(const ForwardDrizzleV2PackedQualityPlane &p,
                         int abs_x0, int abs_y0, int aw, int ah) {
  if (p.cells == nullptr) return true;  // absent stream
  if (p.storage_width <= 0 || p.storage_height <= 0 || p.storage_divisor <= 0)
    return false;
  const int d = p.storage_divisor;
  return p.storage_x_begin <= abs_x0 / d &&
         p.storage_x_begin + p.storage_width > (abs_x0 + aw - 1) / d &&
         p.storage_y_begin <= abs_y0 / d &&
         p.storage_y_begin + p.storage_height > (abs_y0 + ah - 1) / d;
}

// Quality accumulation of one droplet/cell pair, gated on finite source
// value by the caller (device d_scatter_quality port). `qv` holds the
// already-decoded per-stream sample values (NaN = veto/absent).
void cpu_scatter_quality(const float qv[4], unsigned int qmask,
                         std::size_t out, double area,
                         std::vector<double> &vqc, std::vector<double> &vq0,
                         std::vector<double> &vq1, std::vector<double> &vqa,
                         std::vector<double> &vqaf) {
  auto acc = [](float v, std::vector<double> &dst, std::size_t o, double k) {
    if (dst.empty()) return;
    const double d = static_cast<double>(v);
    dst[o] += k * (std::isfinite(d) && d > 0.0 ? d : 0.0);
  };
  if (qmask & 1u) acc(qv[0], vqc, out, area);
  if (qmask & 2u) acc(qv[1], vq0, out, area);
  if (qmask & 4u) acc(qv[2], vq1, out, area);
  if (qmask & 8u) acc(qv[3], vqa, out, area);
  if ((qmask & 8u) && std::isfinite(static_cast<double>(qv[3])))
    vqaf[out] += area;
}

// Rasterize one accepted leaf quad (internal coordinates) into the frame
// planes, clipped to the internal x column range [tile_x0, tile_x1)
// (tile_x1 <= cols). Returns the number of positive-overlap cells.
// tile_y0/tile_y1 clamps the write range the same way tile_x0/tile_x1
// already does for columns. Disjoint tile_y ranges across threads make
// concurrent calls race-free without atomics: each output cell is still
// touched by exactly one call, in the same order the untiled call would
// have produced, so the result is bit-identical to the single-threaded
// reference for whatever tile_y range is passed.
std::uint64_t cpu_scatter_leaf_y_tiled(
    const double *qx, const double *qy, int cols, int rows, int tile_x0,
    int tile_x1, int tile_y0, int tile_y1, int channel, double value,
    bool finite_value, double s2, const float *qv, unsigned int qmask,
    int iplane, std::vector<double> &fa, std::vector<double> &fbs,
    std::vector<double> &fbg, std::vector<double> &fs2,
    std::vector<double> &fqc, std::vector<double> &fq0,
    std::vector<double> &fq1, std::vector<double> &fqa,
    std::vector<double> &fqaf) {
  double minx = std::numeric_limits<double>::max();
  double maxx = -std::numeric_limits<double>::max();
  double miny = std::numeric_limits<double>::max();
  double maxy = -std::numeric_limits<double>::max();
  for (int k = 0; k < 4; ++k) {
    minx = std::min(minx, qx[k]);
    maxx = std::max(maxx, qx[k]);
    miny = std::min(miny, qy[k]);
    maxy = std::max(maxy, qy[k]);
  }
  const int x0 =
      std::max(tile_x0, std::max(0, static_cast<int>(std::floor(minx))));
  const int x1 =
      std::min(tile_x1, std::min(cols, static_cast<int>(std::ceil(maxx))));
  const int y0 =
      std::max(tile_y0, std::max(0, static_cast<int>(std::floor(miny))));
  const int y1 =
      std::min(tile_y1, std::min(rows, static_cast<int>(std::ceil(maxy))));
  std::uint64_t overlaps = 0;
  const std::size_t base = static_cast<std::size_t>(channel) * iplane;
  // Column-outer: the two x planes of the clip do not depend on the row, so
  // each column clips the quad once and every cell of the column only runs the
  // y planes (bit-identical to the per-cell full clip). Each cell still gets
  // at most one add per droplet, so the per-cell accumulation order across
  // droplets is unchanged.
  for (int tx = x0; tx < x1; ++tx) {
    double colx[8], coly[8];
    const int coln = polygon_clip_columns(qx, qy, tx, tx + 1.0, colx, coly);
    if (coln == 0) continue;
    for (int ty = y0; ty < y1; ++ty) {
      const double area =
          polygon_clipped_rows_area(colx, coly, coln, ty, ty + 1.0);
      if (!(area > 0.0)) continue;
      const std::size_t out =
          base + static_cast<std::size_t>(ty) * cols + tx;
      fbg[out] += area;
      if (finite_value) {
        fa[out] += area * value;
        fbs[out] += area;
        if (!fs2.empty()) fs2[out] += area * s2;
        if (qmask != 0u && qv != nullptr)
          cpu_scatter_quality(qv, qmask, out, area, fqc, fq0, fq1, fqa, fqaf);
      }
      ++overlaps;
    }
  }
  return overlaps;
}

std::uint64_t cpu_scatter_leaf(const double *qx, const double *qy, int cols,
                               int rows, int channel, double value,
                               bool finite_value, double s2,
                               const float *qv, unsigned int qmask,
                               int iplane, int tile_x0, int tile_x1,
                               std::vector<double> &fa,
                               std::vector<double> &fbs,
                               std::vector<double> &fbg,
                               std::vector<double> &fs2,
                               std::vector<double> &fqc,
                               std::vector<double> &fq0,
                               std::vector<double> &fq1,
                               std::vector<double> &fqa,
                               std::vector<double> &fqaf) {
  return cpu_scatter_leaf_y_tiled(qx, qy, cols, rows, tile_x0, tile_x1, 0,
                                  rows, channel, value, finite_value, s2, qv,
                                  qmask, iplane, fa, fbs, fbg, fs2, fqc, fq0,
                                  fq1, fqa, fqaf);
}

// Closed-form bound (exact for the affine + independent-corner-offset model
// used throughout this file: qy = scale*(a10*px + a11*py + ty - band_oy)
// with px = sx+0.5+-half, py = sy+0.5+-half varying independently over the
// 4 corners): for a target INTERNAL row range [ty0, ty1) and an active
// source rect [abs_x0, abs_x0+act_w) x [abs_y0, abs_y0+act_h), returns the
// local source-row range [ly_lo, ly_hi] (inclusive, 0-based within the
// active rect) that can possibly produce a droplet corner landing in
// [ty0, ty1). A small integer pad absorbs floating-point rounding at the
// boundary; the bound itself is exact, not a heuristic.
//
// Returns false --- caller must fall back to the full [0, act_h-1] range,
// never narrow it --- when:
//   - a11 is too close to zero for the y-target to actually constrain sy
//     (the mapping is then singular in this row-only bound, independent of
//     the full 2x2 determinant), or
//   - any intermediate value is non-finite, or
//   - the computed range is inverted/empty, which is a sign the bound
//     derivation doesn't apply rather than "no rows needed".
// Only valid where the source-to-canvas mapping is this single affine
// transform: the dense piece path (accumulate_affine_piece) and the
// canonical affine-samples path (accumulate_frame_affine_samples). Never for
// the local-warp or cached-leaf paths.
bool cpu_affine_source_row_bound(const double affine6[6], double half,
                                 double scale, double band_oy, int abs_x0,
                                 int act_w, int abs_y0, int act_h, int ty0,
                                 int ty1, int &ly_lo, int &ly_hi) {
  const double A = affine6[3], B = affine6[4], C = affine6[5];
  // 1e-6, not 1e-9: sy_lo_real/sy_hi_real below divide by scale*B, and a
  // near-but-not-quite-singular B still blows the quotient up to a
  // magnitude that overflows int (UB) once cast, well before it gets
  // anywhere near a real determinant-singularity threshold. 1e-6 keeps that
  // quotient bounded for any realistic image/canvas size.
  constexpr double kEps = 1e-6;
  if (!std::isfinite(A) || !std::isfinite(B) || !std::isfinite(C) ||
      std::abs(B) < kEps)
    return false;
  const int sx_lo = abs_x0, sx_hi = abs_x0 + act_w - 1;
  const double a_lo_arg = static_cast<double>(sx_lo) - half + 0.5;
  const double a_hi_arg = static_cast<double>(sx_hi) + half + 0.5;
  const double term_a_min =
      A >= 0.0 ? scale * A * a_lo_arg : scale * A * a_hi_arg;
  const double term_a_max =
      A >= 0.0 ? scale * A * a_hi_arg : scale * A * a_lo_arg;
  const double term_b_db_min =
      B >= 0.0 ? scale * B * (0.5 - half) : scale * B * (0.5 + half);
  const double term_b_db_max =
      B >= 0.0 ? scale * B * (0.5 + half) : scale * B * (0.5 - half);
  const double k_min = term_a_min + term_b_db_min + scale * C - scale * band_oy;
  const double k_max = term_a_max + term_b_db_max + scale * C - scale * band_oy;
  const double sB = scale * B;
  double sy_lo_real, sy_hi_real;
  if (B > 0.0) {
    sy_lo_real = (static_cast<double>(ty0) - k_max) / sB;
    sy_hi_real = (static_cast<double>(ty1) - k_min) / sB;
  } else {
    sy_lo_real = (static_cast<double>(ty1) - k_min) / sB;
    sy_hi_real = (static_cast<double>(ty0) - k_max) / sB;
  }
  // Guard the double-to-long-long conversions below: a quotient this large
  // is already many orders of magnitude past any real image extent, so
  // there is nothing left to narrow correctly --- fall back instead of
  // risking a conversion that overflows long long (UB).
  constexpr double kMaxAbsSy = 1e12;
  if (!std::isfinite(sy_lo_real) || !std::isfinite(sy_hi_real) ||
      std::abs(sy_lo_real) > kMaxAbsSy || std::abs(sy_hi_real) > kMaxAbsSy)
    return false;
  constexpr int kPad = 2;  // native source rows; absorbs FP boundary rounding
  const long long ly_lo_ll =
      static_cast<long long>(std::floor(sy_lo_real - abs_y0)) - kPad;
  const long long ly_hi_ll =
      static_cast<long long>(std::ceil(sy_hi_real - abs_y0)) + kPad;
  // Clamp BOTH bounds against BOTH limits before narrowing to int: clamping
  // ly_lo only against 0 (or ly_hi only against act_h-1) still lets an
  // out-of-range long long reach the int cast on the other side, which is
  // undefined behaviour, not a large-but-harmless value.
  const auto clamp_to_range = [act_h](long long v) -> int {
    v = std::max<long long>(0, std::min<long long>(act_h - 1, v));
    return static_cast<int>(v);
  };
  ly_lo = clamp_to_range(ly_lo_ll);
  ly_hi = clamp_to_range(ly_hi_ll);
  if (ly_lo > ly_hi) return false;
  return true;
}

// subdivide_local port: evaluates a node via a 3x3 inversion grid, accepts
// when the bilinear error and child-area tests pass, rejects to the four
// children, fails at maximum depth. Returns 0=accepted (leaf corners in
// out_x/out_y, RAW native canvas coordinates --- the emit path applies the
// band-origin shift and internal scaling exactly like the device kernel),
// 1=needs subdivision, 2=sample failure.
int cpu_eval_local_node(const registration::FrameSamplingTransform &f,
                        const registration::LocalInversionParams &inv,
                        double x0, double y0, double x1, double y1, int depth,
                        int canvas_w_native, int canvas_h_native, double sc,
                        const ForwardDrizzleV2LocalWarp &w, double *out_x,
                        double *out_y) {
  double gx[3][3], gy[3][3];
  float fx[3][3], fy[3][3];
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) {
      float qx = 0.0f, qy = 0.0f;
      if (!registration::invert_local_source_to_canvas(
              f, static_cast<float>(x0 + (x1 - x0) * i / 2),
              static_cast<float>(y0 + (y1 - y0) * j / 2), canvas_w_native,
              canvas_h_native, inv, qx, qy))
        return 2;
      fx[j][i] = qx;
      fy[j][i] = qy;
      gx[j][i] = static_cast<double>(qx) * sc;
      gy[j][i] = static_cast<double>(qy) * sc;
    }
  const double px[4] = {gx[0][0], gx[0][2], gx[2][2], gx[2][0]};
  const double py[4] = {gy[0][0], gy[0][2], gy[2][2], gy[2][0]};
  double error = 0.0, child_area = 0.0;
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) {
      const double u = i / 2.0, v = j / 2.0;
      const double bx = (1 - u) * (1 - v) * px[0] + u * (1 - v) * px[1] +
                        u * v * px[2] + (1 - u) * v * px[3];
      const double by = (1 - u) * (1 - v) * py[0] + u * (1 - v) * py[1] +
                        u * v * py[2] + (1 - u) * v * py[3];
      error = std::max(error, std::hypot(gx[j][i] - bx, gy[j][i] - by));
    }
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
      const double cx[4] = {gx[j][i], gx[j][i + 1], gx[j + 1][i + 1],
                            gx[j + 1][i]};
      const double cy[4] = {gy[j][i], gy[j][i + 1], gy[j + 1][i + 1],
                            gy[j + 1][i]};
      child_area += shoelace_area(cx, cy, 4);
    }
  const double area = shoelace_area(px, py, 4);
  if (area > 0.0 && error <= w.position_epsilon_internal_px &&
      std::fabs(child_area - area) / area <= w.area_relative_epsilon) {
    const int ci[4] = {0, 2, 2, 0};
    const int cj[4] = {0, 0, 2, 2};
    for (int k = 0; k < 4; ++k) {
      out_x[k] = static_cast<double>(fx[cj[k]][ci[k]]);
      out_y[k] = static_cast<double>(fy[cj[k]][ci[k]]);
    }
    return 0;
  }
  if (depth >= w.max_subdivision_depth) return 2;
  return 1;
}

// All-or-nothing leaf collection mirroring subdivide_local: a node failure
// anywhere discards the whole sample. Returns false on failure.
bool cpu_collect_local_leaves(
    const registration::FrameSamplingTransform &f,
    const registration::LocalInversionParams &inv,
    const ForwardDrizzleV2LocalWarp &w, double x0, double y0, double x1,
    double y1, int depth, int canvas_w_native, int canvas_h_native, double sc,
    std::vector<Leaf> &leaves) {
  Leaf leaf;
  const int status =
      cpu_eval_local_node(f, inv, x0, y0, x1, y1, depth, canvas_w_native,
                          canvas_h_native, sc, w, leaf.x, leaf.y);
  if (status == 2) return false;
  if (status == 0) {
    leaves.push_back(leaf);
    return true;
  }
  const double mx = x0 + (x1 - x0) * 0.5, my = y0 + (y1 - y0) * 0.5;
  return cpu_collect_local_leaves(f, inv, w, x0, y0, mx, my, depth + 1,
                                  canvas_w_native, canvas_h_native, sc,
                                  leaves) &&
         cpu_collect_local_leaves(f, inv, w, mx, y0, x1, my, depth + 1,
                                  canvas_w_native, canvas_h_native, sc,
                                  leaves) &&
         cpu_collect_local_leaves(f, inv, w, x0, my, mx, y1, depth + 1,
                                  canvas_w_native, canvas_h_native, sc,
                                  leaves) &&
         cpu_collect_local_leaves(f, inv, w, mx, my, x1, y1, depth + 1,
                                  canvas_w_native, canvas_h_native, sc,
                                  leaves);
}

// Full-frame estimator (pilot + all-frame accumulation) per (pixel, channel).
// state: 0 = no bounds (the pixel keeps the pre-existing reservoir/fallback
// value), 1 = active (frozen pilot clip bounds), 2 = degenerate pilot scale
// (MAD == 0): the pilot-accepted set alone defines the value.
struct CpuFullAcc {
  double wx[4] = {0.0, 0.0, 0.0, 0.0};
  double w[4] = {0.0, 0.0, 0.0, 0.0};
  double w2[4] = {0.0, 0.0, 0.0, 0.0};
  double ca = 0.0, cb = 0.0, cb2 = 0.0, cs = 0.0, cc = 0.0;
  double lo = 0.0, hi = 0.0;
  std::uint32_t n_acc = 0, n_rej = 0;
  std::uint8_t state = 0;
};

static_assert(sizeof(CpuFullAcc) == 168,
              "kV2CpuFullAccBytes in forward_drizzle_v2_production.cpp must "
              "mirror CpuFullAcc");

// Adds one accepted candidate to the four profile sums and the value sums.
// Weights follow forward_drizzle_v2_profile_reduce: uniform b, raw b*g*q,
// fine b*g*q0^fe, medium b*g*q1^me.
void cpu_full_add(CpuFullAcc &f, double b, double x, double sigma2, double g,
                  double qc, double q0, double q1, float fine_exp,
                  float medium_exp) {
  const double wgt[4] = {b, b * g * qc,
                         b * g * std::pow(q0, static_cast<double>(fine_exp)),
                         b * g * std::pow(q1, static_cast<double>(medium_exp))};
  for (int k = 0; k < 4; ++k) {
    f.wx[k] += wgt[k] * x;
    f.w[k] += wgt[k];
    f.w2[k] += wgt[k] * wgt[k];
  }
  f.ca += b * x;
  f.cb += b;
  f.cb2 += b * b;
  if (std::isfinite(sigma2) && sigma2 > 0.0) {
    f.cs += b * std::sqrt(sigma2);
    f.cc += b * b * sigma2;
  }
  ++f.n_acc;
}

// cfg.bimodal_veto (see forward_drizzle_cuda.hpp): on the CURRENTLY accepted
// subset of `cands` (already sorted ascending by x), find the largest gap
// between consecutive accepted values. If it exceeds `gap_sigma * mad` and
// splits off a minority side of >= 2 candidates holding < half the accepted
// weight, reject that minority. `mad` <= 0 (degenerate scale) disables the
// check -- there is no reliable notion of "large" to compare the gap to.
// Returns the number of candidates rejected (0 if none).
unsigned int cpu_bimodal_veto(
    const std::vector<ForwardDrizzleV2RobustCandidate> &cands,
    std::vector<std::uint8_t> &accepted, double mad, double gap_sigma,
    std::vector<unsigned int> &on) {
  if (!(mad > 0.0) || !(gap_sigma > 0.0)) return 0;
  const unsigned int n = static_cast<unsigned int>(cands.size());
  on.clear();
  on.reserve(n);
  for (unsigned int i = 0; i < n; ++i)
    if (accepted[i]) on.push_back(i);
  if (on.size() < 4) return 0;
  // cands is globally sorted by (x, order); the accepted subset inherits
  // that order, so consecutive `on` entries are consecutive in x too.
  std::size_t split = 0;
  double best_gap = -1.0;
  for (std::size_t k = 1; k < on.size(); ++k) {
    const double gap = cands[on[k]].x - cands[on[k - 1]].x;
    if (gap > best_gap) {
      best_gap = gap;
      split = k;
    }
  }
  if (!(best_gap > gap_sigma * mad)) return 0;
  double w_lo = 0.0, w_hi = 0.0;
  for (std::size_t k = 0; k < split; ++k) w_lo += cands[on[k]].b;
  for (std::size_t k = split; k < on.size(); ++k) w_hi += cands[on[k]].b;
  const std::size_t n_lo = split, n_hi = on.size() - split;
  const bool lo_is_minority = w_lo < w_hi;
  const std::size_t minority_n = lo_is_minority ? n_lo : n_hi;
  const double minority_w = lo_is_minority ? w_lo : w_hi;
  const double total_w = w_lo + w_hi;
  if (minority_n < 2 || !(total_w > 0.0) || !(minority_w < 0.5 * total_w))
    return 0;
  unsigned int rejected = 0;
  if (lo_is_minority) {
    for (std::size_t k = 0; k < split; ++k) {
      accepted[on[k]] = 0;
      ++rejected;
    }
  } else {
    for (std::size_t k = split; k < on.size(); ++k) {
      accepted[on[k]] = 0;
      ++rejected;
    }
  }
  return rejected;
}

// The band store writes ForwardDrizzleV2PixelResult / ProfileResult records
// as raw bytes and binds their sha256 into the checkpoint, so struct padding
// must be deterministic: a record assembled in a stack temporary (and, with a
// parallel finalize, on a different worker stack per run) would otherwise
// carry arbitrary padding bytes into the content hash. Zero every padding
// byte; no member value is touched.
void zero_padding(ForwardDrizzleV2PixelResult &r) {
  constexpr std::size_t b0 =
      offsetof(ForwardDrizzleV2PixelResult, confidence_state) + 1;
  constexpr std::size_t b1 =
      offsetof(ForwardDrizzleV2PixelResult, conf_degraded);
  static_assert(b0 <= b1);
  static_assert(offsetof(ForwardDrizzleV2PixelResult, conf_degraded) +
                    sizeof(std::uint64_t) ==
                sizeof(ForwardDrizzleV2PixelResult));
  std::memset(reinterpret_cast<unsigned char *>(&r) + b0, 0, b1 - b0);
}

void zero_padding(ForwardDrizzleV2ProfileOutput &o) {
  constexpr std::size_t b0 = offsetof(ForwardDrizzleV2ProfileOutput, support) + 1;
  std::memset(reinterpret_cast<unsigned char *>(&o) + b0, 0,
              sizeof(ForwardDrizzleV2ProfileOutput) - b0);
}

void zero_padding(ForwardDrizzleV2ProfileResult &p) {
  static_assert(offsetof(ForwardDrizzleV2ProfileResult, raw) ==
                    sizeof(ForwardDrizzleV2ProfileOutput) &&
                offsetof(ForwardDrizzleV2ProfileResult, a_separation) ==
                    4 * sizeof(ForwardDrizzleV2ProfileOutput));
  for (auto *o : {&p.uniform, &p.raw, &p.fine, &p.medium}) zero_padding(*o);
  constexpr std::size_t b0 =
      offsetof(ForwardDrizzleV2ProfileResult, artifact_applicable) + 1;
  std::memset(reinterpret_cast<unsigned char *>(&p) + b0, 0,
              sizeof(ForwardDrizzleV2ProfileResult) - b0);
}

// Iterative weighted-median/MAD asymmetric clip shared by the reservoir
// finalizer and the full-frame pilot barrier. `cands` must be sorted by
// (x, frame_order). Returns the bounds of the last evaluated pass and the
// MAD used there (0 when no pass ran).
struct CpuClipBounds {
  double lower = 0.0, upper = 0.0, mad = 0.0;
  bool evaluated = false;
  unsigned int bimodal_rejected = 0;
};

// Grow-only index scratch for cpu_sigma_clip_passes; one per worker thread
// in the hot finalize loop so no per-pixel allocation happens.
struct CpuClipScratch {
  std::vector<unsigned int> ord, on;
};

CpuClipBounds cpu_sigma_clip_passes(
    const std::vector<ForwardDrizzleV2RobustCandidate> &cands,
    std::vector<std::uint8_t> &accepted, int robust_passes, double sigma_low,
    double sigma_high, bool bimodal_veto = false,
    double bimodal_veto_gap_sigma = 0.0, CpuClipScratch *scratch = nullptr) {
  CpuClipBounds out;
  const unsigned int n_kept = static_cast<unsigned int>(cands.size());
  CpuClipScratch local;
  CpuClipScratch &sc = scratch != nullptr ? *scratch : local;
  std::vector<unsigned int> &ord = sc.ord;
  for (int pass = 0; pass < robust_passes; ++pass) {
    double total_w = 0.0;
    unsigned int n_active = 0;
    for (unsigned int i = 0; i < n_kept; ++i)
      if (accepted[i]) {
        total_w += cands[i].b;
        ++n_active;
      }
    if (n_active == 0) break;
    double median = 0.0;
    {
      double cum = 0.0;
      unsigned int last_on = 0;
      bool picked = false;
      for (unsigned int i = 0; i < n_kept; ++i) {
        if (!accepted[i]) continue;
        last_on = i;
        cum += cands[i].b;
        if (total_w > 0.0 && cum >= total_w / 2.0) {
          median = cands[i].x;
          picked = true;
          break;
        }
      }
      if (!picked) median = cands[last_on].x;
    }
    ord.clear();
    ord.reserve(n_kept);
    for (unsigned int i = 0; i < n_kept; ++i)
      if (accepted[i]) ord.push_back(i);
    std::sort(ord.begin(), ord.end(), [&](unsigned int i, unsigned int j) {
      const double di = std::fabs(cands[i].x - median);
      const double dj = std::fabs(cands[j].x - median);
      if (di != dj) return di < dj;
      return cands[i].frame_order < cands[j].frame_order;
    });
    double mad = std::fabs(cands[ord.back()].x - median);
    if (total_w > 0.0) {
      double cum = 0.0;
      for (unsigned int idx : ord) {
        cum += cands[idx].b;
        if (cum >= total_w / 2.0) {
          mad = std::fabs(cands[idx].x - median);
          break;
        }
      }
    }
    const double lower = median - sigma_low * mad;
    const double upper = median + sigma_high * mad;
    out.lower = lower;
    out.upper = upper;
    out.mad = mad;
    out.evaluated = true;
    bool changed = false;
    for (unsigned int idx : ord) {
      const double xv = cands[idx].x;
      if (!(xv >= lower && xv <= upper)) {
        accepted[idx] = 0;
        changed = true;
      }
    }
    if (!changed) break;
  }
  if (bimodal_veto && out.evaluated)
    out.bimodal_rejected = cpu_bimodal_veto(cands, accepted, out.mad,
                                            bimodal_veto_gap_sigma, sc.on);
  return out;
}

}  // namespace

struct ForwardDrizzleV2CpuKernel::Impl {
  ForwardDrizzleV2KernelConfig cfg;
  // max_nrows is the reserved capacity; nrows/irows/nplane/iplane/pc_elems
  // are the ACTIVE band dimensions (<= reserved).
  int max_nrows = 0;
  int ncols = 0, nrows = 0, icols = 0, irows = 0;
  int source_w = 0, source_h = 0, channels = 0, res_slots = 0;
  std::size_t nplane = 0, iplane = 0, pc_elems = 0;
  std::uint64_t frames = 0;
  bool finalized = false;

  // Per-frame internal planes (channel-major).
  std::vector<double> fa, fbs, fbg, fs2;
  std::vector<double> fqc, fq0, fq1, fqa, fqaf;
  // Band accumulators, per (pixel, channel).
  std::vector<double> accA, accB, accB2, covB, covB2, confS, confC;
  std::vector<unsigned int> contrib, kept, footprint;
  std::vector<unsigned short> supp;
  std::vector<std::uint64_t> degraded;
  std::vector<CpuReservoirRecord> res;
  std::vector<CpuReservoirQuality> resq;
  std::vector<ForwardDrizzleV2FrameMeta> meta;
  // Full-frame estimator state (empty unless cfg.full_frame_estimator).
  std::vector<CpuFullAcc> full;
  bool pilot_done = false;

  ~Impl() = default;
};

ForwardDrizzleV2CpuKernel::ForwardDrizzleV2CpuKernel() = default;
ForwardDrizzleV2CpuKernel::~ForwardDrizzleV2CpuKernel() { delete impl_; }

bool ForwardDrizzleV2CpuKernel::reserve(int native_cols, int native_rows,
                                        int source_w, int source_h,
                                        const ForwardDrizzleV2KernelConfig &cfg) {
  if (impl_ != nullptr) return false;
  if (native_cols <= 0 || native_rows <= 0 || source_w <= 0 || source_h <= 0 ||
      cfg.internal_scale < 1 || cfg.internal_scale > 2 ||
      cfg.reservoir_size < 1 || cfg.reservoir_size > 64 ||
      (cfg.full_frame_estimator && !cfg.emit_profiles) ||
      (cfg.bimodal_veto &&
       (!std::isfinite(cfg.bimodal_veto_gap_sigma) ||
        cfg.bimodal_veto_gap_sigma <= 0.0)) ||
      cfg.stream_length == 0 || cfg.stream_length > 65536 ||
      cfg.min_clip_contributors < 1 || cfg.min_candidates < 1 ||
      cfg.robust_passes < 1 || !std::isfinite(cfg.sigma_low) ||
      !std::isfinite(cfg.sigma_high) || cfg.sigma_low <= 0.0 ||
      cfg.sigma_high <= 0.0 || !std::isfinite(cfg.half) ||
      !(cfg.half > 0.0) || cfg.bayer_pattern < 0 || cfg.bayer_pattern > 4 ||
      cfg.band_origin_x_native < 0 || cfg.band_origin_y_native < 0 ||
      (cfg.canvas_width_native > 0 &&
       cfg.band_origin_x_native + native_cols > cfg.canvas_width_native) ||
      (cfg.canvas_height_native > 0 &&
       cfg.band_origin_y_native + native_rows > cfg.canvas_height_native) ||
      (cfg.canvas_width_native == 0 && cfg.band_origin_x_native != 0) ||
      (cfg.canvas_height_native == 0 && cfg.band_origin_y_native != 0) ||
      (cfg.emit_profiles &&
       (!std::isfinite(cfg.fine_quality_exponent) ||
        !std::isfinite(cfg.medium_quality_exponent) ||
        cfg.fine_quality_exponent < 0.0f ||
        cfg.medium_quality_exponent < 0.0f)))
    return false;

  const int scale = cfg.internal_scale;
  const long long icols = static_cast<long long>(native_cols) * scale;
  const long long irows = static_cast<long long>(native_rows) * scale;
  if (icols > 0x7fffffffLL || irows > 0x7fffffffLL) return false;
  const int channels = cfg.mono ? 1 : 3;
  // Exact global keep set bounds the retained candidates per pixel; the
  // historical 2*R cap is preserved so rare keep sets larger than 2R still
  // drive the kept > res_slots overflow fallback at finalize.
  const auto selected = forward_drizzle_v2_selected_frame_orders(
      cfg.stream_length, cfg.reservoir_size, cfg.reservoir_seed);
  const std::size_t historical_cap =
      2 * static_cast<std::size_t>(cfg.reservoir_size);
  const int res_slots = static_cast<int>(
      std::max<std::size_t>(1, std::min(selected.size(), historical_cap)));
  std::size_t nplane = 0, iplane = 0, pc_elems = 0, frame_plane_elems = 0;
  if (!cpu_checked_mul(static_cast<std::size_t>(native_cols),
                       static_cast<std::size_t>(native_rows), nplane) ||
      !cpu_checked_mul(static_cast<std::size_t>(icols),
                       static_cast<std::size_t>(irows), iplane) ||
      !cpu_checked_mul(nplane, static_cast<std::size_t>(channels),
                       pc_elems) ||
      !cpu_checked_mul(iplane, static_cast<std::size_t>(channels),
                       frame_plane_elems) ||
      pc_elems > std::numeric_limits<std::size_t>::max() /
                     static_cast<std::size_t>(res_slots))
    return false;

  auto im = std::make_unique<Impl>();
  im->cfg = cfg;
  im->max_nrows = native_rows;
  im->ncols = native_cols;
  im->nrows = native_rows;
  im->icols = static_cast<int>(icols);
  im->irows = static_cast<int>(irows);
  im->source_w = source_w;
  im->source_h = source_h;
  im->channels = channels;
  im->res_slots = res_slots;
  im->nplane = nplane;
  im->iplane = iplane;
  im->pc_elems = pc_elems;

  const std::size_t res_elems =
      pc_elems * static_cast<std::size_t>(res_slots);
  std::size_t total_bytes = 0;
  auto account = [&](std::size_t elems, std::size_t sz) {
    std::size_t tmp = 0;
    if (!cpu_checked_mul(elems, sz, tmp) ||
        tmp > std::numeric_limits<std::size_t>::max() - total_bytes)
      return false;
    total_bytes += tmp;
    return true;
  };
  const std::size_t frame_planes =
      (cfg.sigma2_plane ? 4 : 3) + (cfg.emit_profiles ? 5 : 0);
  if (!account(frame_plane_elems, sizeof(double) * frame_planes) ||
      !account(pc_elems, sizeof(double) * 7) ||
      !account(pc_elems, sizeof(unsigned int) * 2) ||
      !account(nplane, sizeof(unsigned int)) ||
      !account(pc_elems, sizeof(unsigned short)) ||
      !account(pc_elems, sizeof(std::uint64_t)) ||
      !account(res_elems, sizeof(CpuReservoirRecord)) ||
      (cfg.emit_profiles &&
       (!account(res_elems, sizeof(CpuReservoirQuality)) ||
        !account(static_cast<std::size_t>(cfg.stream_length),
                 sizeof(ForwardDrizzleV2FrameMeta)) ||
        !account(pc_elems, sizeof(ForwardDrizzleV2ProfileResult)))) ||
      !account(pc_elems, sizeof(ForwardDrizzleV2PixelResult)) ||
      (cfg.full_frame_estimator && !account(pc_elems, sizeof(CpuFullAcc))))
    return false;

  try {
    im->fa.assign(frame_plane_elems, 0.0);
    im->fbs.assign(frame_plane_elems, 0.0);
    im->fbg.assign(frame_plane_elems, 0.0);
    if (cfg.sigma2_plane) im->fs2.assign(frame_plane_elems, 0.0);
    if (cfg.emit_profiles) {
      im->fqc.assign(frame_plane_elems, 0.0);
      im->fq0.assign(frame_plane_elems, 0.0);
      im->fq1.assign(frame_plane_elems, 0.0);
      im->fqa.assign(frame_plane_elems, 0.0);
      im->fqaf.assign(frame_plane_elems, 0.0);
    }
    im->accA.assign(pc_elems, 0.0);
    im->accB.assign(pc_elems, 0.0);
    im->accB2.assign(pc_elems, 0.0);
    im->covB.assign(pc_elems, 0.0);
    im->covB2.assign(pc_elems, 0.0);
    im->confS.assign(pc_elems, 0.0);
    im->confC.assign(pc_elems, 0.0);
    im->contrib.assign(pc_elems, 0u);
    im->kept.assign(pc_elems, 0u);
    im->footprint.assign(nplane, 0u);
    im->supp.assign(pc_elems, 0u);
    im->degraded.assign(pc_elems, 0ull);
    im->res.assign(res_elems, CpuReservoirRecord{});
    if (cfg.full_frame_estimator) im->full.assign(pc_elems, CpuFullAcc{});
    if (cfg.emit_profiles) {
      im->resq.assign(res_elems, CpuReservoirQuality{});
      im->meta.assign(static_cast<std::size_t>(cfg.stream_length),
                      ForwardDrizzleV2FrameMeta{});
    }
  } catch (const std::bad_alloc &) {
    return false;
  }

  stats_ = ForwardDrizzleV2PrototypeStats{};
  stats_.allocations = 1;
  stats_.workspace_reservations = 1;
  stats_.reserved_device_bytes = total_bytes;
  bytes_per_native_pixel_ =
      nplane > 0 ? total_bytes / nplane : total_bytes;
  capacity_bytes_ = total_bytes;
  pending_reservation_ = true;
  impl_ = im.release();
  return true;
}

// Fields begin_band may change: native_rows and band_origin_y_native. Every
// other config field is part of the reserved workspace's fixed contract.
static bool v2_fixed_cfg_equal(const ForwardDrizzleV2KernelConfig &a,
                               const ForwardDrizzleV2KernelConfig &b) {
  return a.internal_scale == b.internal_scale &&
         a.reservoir_size == b.reservoir_size &&
         a.reservoir_seed == b.reservoir_seed &&
         a.stream_length == b.stream_length &&
         a.min_clip_contributors == b.min_clip_contributors &&
         a.min_candidates == b.min_candidates &&
         a.robust_passes == b.robust_passes && a.sigma_low == b.sigma_low &&
         a.sigma_high == b.sigma_high && a.half == b.half &&
         a.bayer_pattern == b.bayer_pattern &&
         a.cfa_origin_x == b.cfa_origin_x && a.cfa_origin_y == b.cfa_origin_y &&
         a.mono == b.mono && a.sigma2_plane == b.sigma2_plane &&
         a.emit_profiles == b.emit_profiles &&
         a.fine_quality_exponent == b.fine_quality_exponent &&
         a.medium_quality_exponent == b.medium_quality_exponent &&
         a.canvas_width_native == b.canvas_width_native &&
         a.canvas_height_native == b.canvas_height_native &&
         a.band_origin_x_native == b.band_origin_x_native &&
         a.cached_leaf_capacity == b.cached_leaf_capacity &&
         a.full_frame_estimator == b.full_frame_estimator &&
         a.bimodal_veto == b.bimodal_veto &&
         a.bimodal_veto_gap_sigma == b.bimodal_veto_gap_sigma &&
         a.shared_frame_rejection == b.shared_frame_rejection &&
         a.shared_frame_rejection_consensus == b.shared_frame_rejection_consensus;
}

bool ForwardDrizzleV2CpuKernel::begin_band(
    int native_rows, const ForwardDrizzleV2KernelConfig &cfg) {
  if (impl_ == nullptr) return false;
  Impl &im = *impl_;
  // Legal only right after reserve() (frames==0, not yet finalized) or
  // after a successful finalize(). A partial/failed frame stream cannot be
  // rebound --- nor can a band end mid piece frame.
  if (frame_open_ || (!im.finalized && im.frames != 0)) return false;
  if (native_rows < 1 || native_rows > im.max_nrows ||
      !v2_fixed_cfg_equal(im.cfg, cfg) || cfg.band_origin_y_native < 0 ||
      (cfg.canvas_height_native > 0 &&
       cfg.band_origin_y_native + native_rows > cfg.canvas_height_native) ||
      (cfg.canvas_height_native == 0 && cfg.band_origin_y_native != 0))
    return false;
  const int scale = im.cfg.internal_scale;
  im.cfg = cfg;
  im.nrows = native_rows;
  im.irows = native_rows * scale;
  im.nplane = static_cast<std::size_t>(im.ncols) * im.nrows;
  im.iplane = static_cast<std::size_t>(im.icols) * im.irows;
  im.pc_elems = im.nplane * static_cast<std::size_t>(im.channels);
  // Clear the active prefix of every per-band role; no vector is resized.
  std::fill_n(im.accA.begin(), im.pc_elems, 0.0);
  std::fill_n(im.accB.begin(), im.pc_elems, 0.0);
  std::fill_n(im.accB2.begin(), im.pc_elems, 0.0);
  std::fill_n(im.covB.begin(), im.pc_elems, 0.0);
  std::fill_n(im.covB2.begin(), im.pc_elems, 0.0);
  std::fill_n(im.confS.begin(), im.pc_elems, 0.0);
  std::fill_n(im.confC.begin(), im.pc_elems, 0.0);
  std::fill_n(im.contrib.begin(), im.pc_elems, 0u);
  std::fill_n(im.kept.begin(), im.pc_elems, 0u);
  std::fill_n(im.footprint.begin(), im.nplane, 0u);
  std::fill_n(im.supp.begin(), im.pc_elems, 0u);
  std::fill_n(im.degraded.begin(), im.pc_elems, 0ull);
  if (cfg.full_frame_estimator)
    std::fill_n(im.full.begin(), im.pc_elems, CpuFullAcc{});
  im.pilot_done = false;
  if (cfg.emit_profiles)
    std::fill(im.meta.begin(), im.meta.end(), ForwardDrizzleV2FrameMeta{});
  im.frames = 0;
  im.finalized = false;
  // stats() is a current-band delta: the single workspace reservation is
  // reported exactly once, by the first begin_band.
  stats_ = ForwardDrizzleV2PrototypeStats{};
  stats_.band_resets = 1;
  if (pending_reservation_) {
    stats_.workspace_reservations = 1;
    stats_.allocations = 1;
    pending_reservation_ = false;
  }
  stats_.reserved_device_bytes = capacity_bytes_;
  return true;
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame_impl(
    const double affine6[6], const ForwardDrizzleV2LocalWarp *warp,
    const ForwardDrizzleV2SourceWindow &window,
    const float *source, const float *sigma2_or_null,
    const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
    const ForwardDrizzleV2CachedLeaf *leaves, std::size_t leaf_count,
    std::uint64_t unique_source_samples, std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  Impl &im = *impl_;
  const std::uint64_t n = im.cfg.stream_length;
  // The one-shot paths must not interleave with an open affine piece frame.
  if (frame_open_ || frame_order >= n) return false;
  // The window is a packed row-major buffer (optional halo) inside the
  // reserved full source extent; only the ACTIVE rect is iterated and
  // geometry keeps absolute source coordinates.
  if (window.x_begin < 0 || window.y_begin < 0 || window.width <= 0 ||
      window.height <= 0 ||
      window.x_begin + window.width > im.source_w ||
      window.y_begin + window.height > im.source_h)
    return false;
  int act_x = window.active_x, act_y = window.active_y;
  int act_w = window.active_width, act_h = window.active_height;
  if (act_w == 0 && act_h == 0 && act_x == 0 && act_y == 0) {
    act_w = window.width;
    act_h = window.height;
  }
  if (act_x < 0 || act_y < 0 || act_w <= 0 || act_h <= 0 ||
      act_x + act_w > window.width || act_y + act_h > window.height)
    return false;
  const int abs_x0 = window.x_begin + act_x;
  const int abs_y0 = window.y_begin + act_y;
  // Cached-geometry path: the leaves carry the committed geometry; a local
  // warp must not be combined with it, the count is bound by the reserved
  // capacity, and every leaf's source sample must lie inside the ACTIVE
  // rect (packed float sigma/Q planes index by active-local position).
  if (leaves != nullptr) {
    if (warp != nullptr || leaf_count == 0 ||
        leaf_count > im.cfg.cached_leaf_capacity)
      return false;
    for (std::size_t li = 0; li < leaf_count; ++li) {
      const ForwardDrizzleV2CachedLeaf &L = leaves[li];
      if (L.source_x >= static_cast<std::uint32_t>(im.source_w) ||
          L.source_y >= static_cast<std::uint32_t>(im.source_h) ||
          L.channel >= static_cast<std::uint16_t>(im.channels))
        return false;
      const int sx = static_cast<int>(L.source_x);
      const int sy = static_cast<int>(L.source_y);
      if (sx < abs_x0 || sx >= abs_x0 + act_w || sy < abs_y0 ||
          sy >= abs_y0 + act_h)
        return false;
      for (int k = 0; k < 4; ++k)
        if (!std::isfinite(L.x[k]) || !std::isfinite(L.y[k])) return false;
    }
  }
  // An explicit sigma2 plane and an enabled inline model are mutually
  // exclusive (the compact model path reads the halo source buffer).
  const ForwardDrizzleV2Sigma2FrameModel *s2m =
      (sigma2_model_or_null != nullptr && sigma2_model_or_null->enabled)
          ? sigma2_model_or_null
          : nullptr;
  if (sigma2_or_null != nullptr && s2m != nullptr) return false;
  if (im.cfg.emit_profiles) {
    if (meta_or_null == nullptr ||
        !std::isfinite(meta_or_null->g_eff) || meta_or_null->g_eff < 0.0f ||
        !std::isfinite(meta_or_null->residual_factor))
      return false;
  }
  const bool keep_all =
      n <= static_cast<std::uint64_t>(im.cfg.reservoir_size);
  const std::uint64_t threshold =
      keep_all ? 0
               : static_cast<std::uint64_t>(
                     (static_cast<unsigned __int128>(im.cfg.reservoir_size)
                      << 64) /
                     n);
  const bool qp = im.cfg.emit_profiles;
  // Quality work is relevant only for frames the reservoir keep set can
  // retain; non-selected orders carry qmask = 0 and skip all Q planes.
  const bool keep_frame =
      keep_all ||
      cpu_splitmix64(frame_order ^ im.cfg.reservoir_seed) < threshold;
  // Full-frame mode: pilot frames strictly before end_pilot(), all other
  // frames strictly after; every frame carries quality.
  if (im.cfg.full_frame_estimator && keep_frame == im.pilot_done) return false;
  const bool q_frame = qp && (keep_frame || im.cfg.full_frame_estimator);
  // Each stream supplies a float plane XOR a packed storage-grid window;
  // both set or a malformed descriptor fails the call.
  ForwardDrizzleV2FrameQuality q_in{};
  if (q_frame && quality_or_null != nullptr) q_in = *quality_or_null;
  const bool qc_ok = !(q_in.q_composite != nullptr &&
                       q_in.qc_packed.cells != nullptr);
  const bool q0_ok =
      !(q_in.q_scale0 != nullptr && q_in.q0_packed.cells != nullptr);
  const bool q1_ok =
      !(q_in.q_scale1 != nullptr && q_in.q1_packed.cells != nullptr);
  const bool qa_ok =
      !(q_in.q_artifact != nullptr && q_in.qa_packed.cells != nullptr);
  if (!qc_ok || !q0_ok || !q1_ok || !qa_ok ||
      !cpu_packed_q_covers(q_in.qc_packed, abs_x0, abs_y0, act_w, act_h) ||
      !cpu_packed_q_covers(q_in.q0_packed, abs_x0, abs_y0, act_w, act_h) ||
      !cpu_packed_q_covers(q_in.q1_packed, abs_x0, abs_y0, act_w, act_h) ||
      !cpu_packed_q_covers(q_in.qa_packed, abs_x0, abs_y0, act_w, act_h))
    return false;
  const unsigned int qmask =
      ((q_in.q_composite != nullptr || q_in.qc_packed.cells != nullptr)
           ? 1u
           : 0u) |
      ((q_in.q_scale0 != nullptr || q_in.q0_packed.cells != nullptr) ? 2u
                                                                   : 0u) |
      ((q_in.q_scale1 != nullptr || q_in.q1_packed.cells != nullptr) ? 4u
                                                                   : 0u) |
      ((q_in.q_artifact != nullptr || q_in.qa_packed.cells != nullptr) ? 8u
                                                                     : 0u);

  if (qp && meta_or_null != nullptr) im.meta[frame_order] = *meta_or_null;

  // --- scatter: clear the frame planes, then droplet-rasterize the frame ---
  std::fill(im.fa.begin(), im.fa.end(), 0.0);
  std::fill(im.fbs.begin(), im.fbs.end(), 0.0);
  std::fill(im.fbg.begin(), im.fbg.end(), 0.0);
  if (!im.fs2.empty()) std::fill(im.fs2.begin(), im.fs2.end(), 0.0);
  if (q_frame) {
    std::fill(im.fqc.begin(), im.fqc.end(), 0.0);
    std::fill(im.fq0.begin(), im.fq0.end(), 0.0);
    std::fill(im.fq1.begin(), im.fq1.end(), 0.0);
    std::fill(im.fqa.begin(), im.fqa.end(), 0.0);
    std::fill(im.fqaf.begin(), im.fqaf.end(), 0.0);
  }
  const double sc = static_cast<double>(im.cfg.internal_scale);
  const double half = im.cfg.half;
  const double band_ox =
      static_cast<double>(im.cfg.band_origin_x_native);
  const double band_oy =
      static_cast<double>(im.cfg.band_origin_y_native);
  const int cols = im.icols, rows = im.irows;
  const std::size_t plane_n = im.iplane;
  const BayerPattern bayer =
      static_cast<BayerPattern>(im.cfg.bayer_pattern);
  const bool mono = im.cfg.mono;
  const int canvas_w = im.cfg.canvas_width_native > 0
                           ? im.cfg.canvas_width_native
                           : im.ncols;
  const int canvas_h = im.cfg.canvas_height_native > 0
                           ? im.cfg.canvas_height_native
                           : im.nrows;

  // Synthesized frame transform for the production local inversion oracle.
  registration::FrameSamplingTransform ftrans;
  registration::LocalInversionParams inv;
  if (warp != nullptr) {
    ftrans.valid = true;
    ftrans.has_smooth_local_model = true;
    auto &s2c = ftrans.source_to_canvas;
    s2c(0, 0) = static_cast<float>(affine6[0]);
    s2c(0, 1) = static_cast<float>(affine6[1]);
    s2c(0, 2) = static_cast<float>(affine6[2]);
    s2c(1, 0) = static_cast<float>(affine6[3]);
    s2c(1, 1) = static_cast<float>(affine6[4]);
    s2c(1, 2) = static_cast<float>(affine6[5]);
    ftrans.source_to_canvas_affine_valid = true;
    auto &m = ftrans.smooth_local_model;
    for (int i = 0; i < 16; ++i) {
      m.coeff_x[i] = warp->coeff_x[i];
      m.coeff_y[i] = warp->coeff_y[i];
    }
    m.image_rows = warp->image_rows;
    m.image_cols = warp->image_cols;
    m.valid = warp->model_valid != 0;
    ftrans.model_coordinate_scale = warp->model_coordinate_scale;
    ftrans.model_offset_x = warp->model_offset_x;
    ftrans.model_offset_y = warp->model_offset_y;
    inv.max_iter = warp->max_iter;
    inv.tol_px = warp->tol_px;
    inv.safety_margin_px = warp->safety_margin_px;
  }

  std::vector<Leaf> local_leaves;
  std::uint64_t positive = 0, discarded = 0;
  const std::size_t source_n =
      static_cast<std::size_t>(act_w) * static_cast<std::size_t>(act_h);
  // Inline sigma2 model: absolute-neighbour access against the uploaded
  // (halo-extended) buffer; outside the true source extent counts as a
  // missing neighbour, exactly like the whole-plane oracle.
  auto sigma2_at = [&](int sx, int sy) -> double {
    auto at = [&](int ax, int ay) -> float {
      if (ax < 0 || ay < 0 || ax >= im.source_w || ay >= im.source_h)
        return std::numeric_limits<float>::quiet_NaN();
      const int bx = ax - window.x_begin, by = ay - window.y_begin;
      if (bx < 0 || by < 0 || bx >= window.width || by >= window.height)
        return std::numeric_limits<float>::quiet_NaN();
      return source[static_cast<std::size_t>(by) * window.width + bx];
    };
    auto diff = [&](bool x_axis) -> float {
      const float vm = at(sx - (x_axis ? 1 : 0), sy - (x_axis ? 0 : 1));
      const float vp = at(sx + (x_axis ? 1 : 0), sy + (x_axis ? 0 : 1));
      const bool fm = std::isfinite(vm), fp = std::isfinite(vp);
      if (fm && fp) return (vp - vm) * 0.5f;
      const float vc = at(sx, sy);
      if (fp && std::isfinite(vc)) return vp - vc;
      if (fm && std::isfinite(vc)) return vc - vm;
      return 0.0f;
    };
    // The explicit-plane path quantises to float; mirror that so both
    // sigma2 contracts are bit-identical.
    return static_cast<double>(static_cast<float>(
        forward_drizzle_v2_sigma2_model(s2m->sigma_noise, diff(true),
                                        diff(false), s2m->sigma_reg_px,
                                        s2m->droplet_half)));
  };
  if (leaves != nullptr) {
    // Geometry-cache path: one iteration per committed leaf. Corners are
    // absolute internal-canvas coordinates; subtracting the internal band
    // origin (band_origin * sc) makes them band-local --- bit-identical to
    // the local emit path's (native - band_origin) * sc because sc is a
    // power of two. All validation ran in the preamble, so the
    // buffer/sample indices below are provably in bounds.
    for (std::size_t li = 0; li < leaf_count; ++li) {
      const ForwardDrizzleV2CachedLeaf &L = leaves[li];
      const int sx = static_cast<int>(L.source_x);
      const int sy = static_cast<int>(L.source_y);
      const std::size_t tid =
          static_cast<std::size_t>(sy - abs_y0) *
              static_cast<std::size_t>(act_w) +
          static_cast<std::size_t>(sx - abs_x0);
      const std::size_t bidx =
          static_cast<std::size_t>(sy - window.y_begin) *
              static_cast<std::size_t>(window.width) +
          static_cast<std::size_t>(sx - window.x_begin);
      const double value = static_cast<double>(source[bidx]);
      const bool finite_value = std::isfinite(value);
      const double s2 =
          im.fs2.empty()
              ? 0.0
              : (sigma2_or_null != nullptr
                     ? static_cast<double>(sigma2_or_null[tid])
                     : (s2m != nullptr ? sigma2_at(sx, sy) : 0.0));
      float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (qmask != 0u) {
        qv[0] = cpu_quality_sample(q_in.q_composite, q_in.qc_packed, tid, sx,
                                   sy);
        qv[1] = cpu_quality_sample(q_in.q_scale0, q_in.q0_packed, tid, sx,
                                   sy);
        qv[2] = cpu_quality_sample(q_in.q_scale1, q_in.q1_packed, tid, sx,
                                   sy);
        qv[3] = cpu_quality_sample(q_in.q_artifact, q_in.qa_packed, tid, sx,
                                   sy);
      }
      double ex[4], ey[4];
      for (int k = 0; k < 4; ++k) {
        ex[k] = L.x[k] - band_ox * sc;
        ey[k] = L.y[k] - band_oy * sc;
      }
      positive += cpu_scatter_leaf(
          ex, ey, cols, rows, static_cast<int>(L.channel), value,
          finite_value, s2, qv, qmask, static_cast<int>(plane_n), 0, cols,
          im.fa, im.fbs, im.fbg, im.fs2, im.fqc, im.fq0, im.fq1, im.fqa,
          im.fqaf);
    }
    stats_.cached_leaf_records_launched += leaf_count;
    // Parity with the CUDA kernel (forward_drizzle_cuda_device.cu): the
    // committed leaf array is this frame's upload payload for the cached
    // path, same as source_bytes_uploaded is for the dense path.
    stats_.cached_leaf_bytes_uploaded +=
        static_cast<std::uint64_t>(leaf_count) *
        sizeof(ForwardDrizzleV2CachedLeaf);
  } else
  for (std::size_t tid = 0; tid < source_n; ++tid) {
    const int lx = static_cast<int>(tid % static_cast<std::size_t>(act_w));
    const int ly = static_cast<int>(tid / static_cast<std::size_t>(act_w));
    const int sy = abs_y0 + ly;
    const int sx = abs_x0 + lx;
    const std::size_t bidx =
        static_cast<std::size_t>(act_y + ly) *
            static_cast<std::size_t>(window.width) +
        static_cast<std::size_t>(act_x + lx);
    const double value = static_cast<double>(source[bidx]);
    const bool finite_value = std::isfinite(value);
    const double s2 =
        im.fs2.empty()
            ? 0.0
            : (sigma2_or_null != nullptr
                   ? static_cast<double>(sigma2_or_null[tid])
                   : (s2m != nullptr ? sigma2_at(sx, sy) : 0.0));
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qmask != 0u) {
      qv[0] = cpu_quality_sample(q_in.q_composite, q_in.qc_packed, tid, sx,
                                 sy);
      qv[1] = cpu_quality_sample(q_in.q_scale0, q_in.q0_packed, tid, sx, sy);
      qv[2] = cpu_quality_sample(q_in.q_scale1, q_in.q1_packed, tid, sx, sy);
      qv[3] = cpu_quality_sample(q_in.q_artifact, q_in.qa_packed, tid, sx,
                                 sy);
    }
    const int channel =
        mono ? 0
             : static_cast<int>(cfa_channel_for_source_pixel(
                   sx, sy, bayer, im.cfg.cfa_origin_x, im.cfg.cfa_origin_y));
    const double x = sx + 0.5, y = sy + 0.5;
    if (warp == nullptr) {
      double qx[4], qy[4];
      const double px[4] = {x - half, x + half, x + half, x - half};
      const double py[4] = {y - half, y - half, y + half, y + half};
      for (int k = 0; k < 4; ++k) {
        qx[k] = (affine6[0] * px[k] + affine6[1] * py[k] + affine6[2] -
                 band_ox) *
                sc;
        qy[k] = (affine6[3] * px[k] + affine6[4] * py[k] + affine6[5] -
                 band_oy) *
                sc;
      }
      positive += cpu_scatter_leaf(
          qx, qy, cols, rows, channel, value, finite_value, s2, qv, qmask,
          static_cast<int>(plane_n), 0, cols, im.fa, im.fbs, im.fbg,
          im.fs2, im.fqc, im.fq0, im.fq1, im.fqa, im.fqaf);
    } else {
      // All-or-nothing subdivision, then scatter each accepted leaf. The
      // leaf corners are deterministic re-evaluations of the node corners
      // (same inversion call sites as the evaluator).
      local_leaves.clear();
      if (!cpu_collect_local_leaves(ftrans, inv, *warp, x - half, y - half,
                                    x + half, y + half, 0, canvas_w,
                                    canvas_h, sc, local_leaves)) {
        ++discarded;
        continue;
      }
      if (local_leaves.empty()) {
        ++discarded;
        continue;
      }
      std::uint64_t ov = 0;
      for (const auto &leaf : local_leaves) {
        // Leaf corners are raw canvas coordinates; the device emit path
        // applies (q - band_origin) * sc, mirrored here bit-exactly.
        double ex[4], ey[4];
        for (int k = 0; k < 4; ++k) {
          ex[k] = (leaf.x[k] - band_ox) * sc;
          ey[k] = (leaf.y[k] - band_oy) * sc;
        }
        ov += cpu_scatter_leaf(
            ex, ey, cols, rows, channel, value, finite_value, s2, qv,
            qmask, static_cast<int>(plane_n), 0, cols, im.fa, im.fbs,
            im.fbg, im.fs2, im.fqc, im.fq0, im.fq1, im.fqa, im.fqaf);
      }
      positive += ov;
    }
  }
  stats_.positive_overlaps += positive;
  stats_.local_samples_discarded += discarded;
  // Local-warp/cached-leaf/sample scatter above is still serial (unlike
  // accumulate_affine_piece's row-parallel scatter); record 1 worker so
  // max_scatter_threads_used stays a truthful "at least this many" signal
  // for every CPU-backend path, not just the parallel one.
  stats_.max_scatter_threads_used =
      std::max(stats_.max_scatter_threads_used, std::uint64_t{1});

  // --- fold: k-fold the frame planes into accumulators + reservoir --------
  fold_native_range(0, im.ncols, q_frame, qmask, frame_order, keep_all,
                    threshold);
  ++im.frames;
  ++stats_.frames_processed;
  ++stats_.slot_transitions;
  // Uploaded source bytes cover the whole buffer incl. halo; the explicit
  // sigma2 compatibility plane is packed over the active rect only.
  stats_.source_bytes_uploaded +=
      static_cast<std::uint64_t>(window.width) * window.height *
          sizeof(float) +
      (sigma2_or_null != nullptr ? source_n * sizeof(float) : 0);
  // Cached-geometry frames launch the cache-counted covered samples, not
  // the dense active rect (the build-side discards are already final).
  stats_.source_samples_launched +=
      leaves != nullptr ? unique_source_samples : source_n;
  if (q_frame) {
    ++stats_.quality_frames_processed;
    // Host-side equivalent of the device Q uploads: compact windows count
    // cells+veto (3 bytes/storage cell), float planes the active rect.
    const std::uint64_t qfb = source_n * sizeof(float);
    auto qb = [&](const float *f,
                  const ForwardDrizzleV2PackedQualityPlane &p)
        -> std::uint64_t {
      if (p.cells != nullptr)
        return static_cast<std::uint64_t>(p.storage_width) *
               p.storage_height * 3u;
      return f != nullptr ? qfb : 0u;
    };
    stats_.quality_bytes_uploaded +=
        qb(q_in.q_composite, q_in.qc_packed) +
        qb(q_in.q_scale0, q_in.q0_packed) +
        qb(q_in.q_scale1, q_in.q1_packed) +
        qb(q_in.q_artifact, q_in.qa_packed);
  }
  return true;
}

// k-fold the frame planes into accumulators + reservoir for native target
// columns [nx0, nx1) of the active band (every row, every channel).
void ForwardDrizzleV2CpuKernel::fold_native_range(
    int nx0, int nx1, bool q_frame, unsigned int qmask,
    std::uint64_t frame_order, bool keep_all, std::uint64_t threshold) {
  Impl &im = *impl_;
  const int scale = im.cfg.internal_scale;
  const double inv_s2 = 1.0 / (static_cast<double>(scale) * scale);
  const int ncols = im.ncols, nrows = im.nrows;
  const std::size_t np = im.nplane;
  const unsigned int slots = static_cast<unsigned int>(im.res_slots);
  // The reservoir keep decision is per FRAME (hashes frame_order), not per
  // pixel: every pixel in this call sees the same outcome, so hash it once
  // instead of twice per pixel (full_nonpilot below + the keep test inside
  // the channel loop used to both recompute it independently).
  const bool frame_kept =
      keep_all || cpu_splitmix64(frame_order ^ im.cfg.reservoir_seed) <
                      threshold;
  // Per-pixel accumulators below (im.accA/accB/.../im.kept/im.res, indexed by
  // pc = c*np+px) are written by exactly one (ny, nx) iteration each, so
  // rows can run on independent threads without races. The four stats_
  // counters are the only cross-iteration state; fold them via reduction
  // instead of touching stats_ directly from worker threads.
  std::uint64_t candidates_streamed_local = 0;
  std::uint64_t reservoir_kept_local = 0;
  std::uint64_t full_frame_rejected_local = 0;
  std::uint64_t full_frame_accepted_local = 0;
  const int omp_threads = core::omp_effective_threads(
      cpu_worker_cap(im.cfg), nrows);
#pragma omp parallel for schedule(static) num_threads(omp_threads) \
    reduction(+ : candidates_streamed_local, reservoir_kept_local, \
              full_frame_rejected_local, full_frame_accepted_local)
  for (int ny = 0; ny < nrows; ++ny)
   for (int nx = nx0; nx < nx1; ++nx) {
    const std::size_t px =
        static_cast<std::size_t>(ny) * ncols + static_cast<std::size_t>(nx);
    bool any_geo = false;
    // Full-frame mode: non-pilot candidates of this pixel, one per channel.
    struct FullCand {
      bool has = false;
      double x = 0.0, b = 0.0, s2 = 0.0, qc = 1.0, q0 = 1.0, q1 = 1.0;
    } fcand[3];
    const bool full_nonpilot = im.cfg.full_frame_estimator && !frame_kept;
    for (int c = 0; c < im.channels; ++c) {
      const std::size_t pc = static_cast<std::size_t>(c) * np + px;
      double a = 0.0, b_src = 0.0, b_geo = 0.0, s2w = 0.0;
      double qc_s = 0.0, q0_s = 0.0, q1_s = 0.0, qa_s = 0.0, qaf_s = 0.0;
      unsigned int geo_bits = 0, src_bits = 0;
      for (int iy = 0; iy < scale; ++iy) {
        for (int ix = 0; ix < scale; ++ix) {
          const int j = iy * scale + ix;
          const std::size_t ii =
              static_cast<std::size_t>(ny * scale + iy) * im.icols +
              nx * scale + ix;
          const std::size_t idx = static_cast<std::size_t>(c) * im.iplane + ii;
          const double aj = im.fa[idx];
          const double bsj = im.fbs[idx];
          const double bgj = im.fbg[idx];
          a += inv_s2 * aj;
          b_src += inv_s2 * bsj;
          b_geo += inv_s2 * bgj;
          if (!im.fs2.empty()) s2w += inv_s2 * im.fs2[idx];
          if (q_frame) {
            qc_s += inv_s2 * im.fqc[idx];
            q0_s += inv_s2 * im.fq0[idx];
            q1_s += inv_s2 * im.fq1[idx];
            qa_s += inv_s2 * im.fqa[idx];
            qaf_s += inv_s2 * im.fqaf[idx];
          }
          if (bgj > 0.0) geo_bits |= 1u << j;
          if (bsj > 0.0) src_bits |= 1u << j;
        }
      }
      im.supp[pc] |=
          static_cast<unsigned short>(geo_bits | (src_bits << 4));
      if (b_geo > 0.0) {
        im.covB[pc] += b_geo;
        im.covB2[pc] += b_geo * b_geo;
        any_geo = true;
      }
      if (!(b_src > 0.0)) continue;
      const double xv = a / b_src;
      const double s2c = im.fs2.empty() ? 0.0 : s2w / b_src;
      im.accA[pc] += a;
      im.accB[pc] += b_src;
      im.accB2[pc] += b_src * b_src;
      ++im.contrib[pc];
      ++candidates_streamed_local;
      if (!im.fs2.empty() && (!std::isfinite(s2c) || s2c < 0.0)) {
        ++im.degraded[pc];
      } else if (s2c > 0.0) {
        im.confS[pc] += b_src * std::sqrt(s2c);
        im.confC[pc] += b_src * b_src * s2c;
      }
      if (full_nonpilot) {
        FullCand &fc = fcand[c];
        fc.has = true;
        fc.x = xv;
        fc.b = b_src;
        fc.s2 = s2c;
        fc.qc = (qmask & 1u) ? qc_s / b_src : 1.0;
        fc.q0 = (qmask & 2u) ? q0_s / b_src : 1.0;
        fc.q1 = (qmask & 4u) ? q1_s / b_src : 1.0;
      }
      if (frame_kept) {
        const unsigned int k = im.kept[pc]++;
        ++reservoir_kept_local;
        if (k < slots) {
          CpuReservoirRecord &r = im.res[pc * slots + k];
          r.x = xv;
          r.b = b_src;
          r.order = frame_order;
          r.sigma2 = s2c;
          if (q_frame) {
            CpuReservoirQuality &qv = im.resq[pc * slots + k];
            qv.qc = (qmask & 1u) ? static_cast<float>(qc_s / b_src) : 1.0f;
            qv.q0 = (qmask & 2u) ? static_cast<float>(q0_s / b_src) : 1.0f;
            qv.q1 = (qmask & 4u) ? static_cast<float>(q1_s / b_src) : 1.0f;
            const bool qa_data = (qmask & 8u) != 0u && qaf_s > 0.0;
            qv.qa =
                qa_data ? static_cast<float>(qa_s / b_src) : -1.0f;
          }
        }
      }
    }
    if (full_nonpilot) {
      // Test each channel's candidate against its frozen pilot bounds, then
      // apply the same cross-channel consensus as the pilot finalizer.
      bool rej[3] = {false, false, false};
      int voters = 0, rejected = 0;
      for (int c = 0; c < im.channels; ++c) {
        if (!fcand[c].has) continue;
        const CpuFullAcc &f = im.full[static_cast<std::size_t>(c) * np + px];
        if (f.state != 1) continue;
        ++voters;
        if (!(std::isfinite(fcand[c].x) && fcand[c].x >= f.lo &&
              fcand[c].x <= f.hi)) {
          rej[c] = true;
          ++rejected;
        }
      }
      if (im.cfg.shared_frame_rejection && voters > 1 &&
          static_cast<double>(rejected) / static_cast<double>(voters) >
              static_cast<double>(im.cfg.shared_frame_rejection_consensus)) {
        for (int c = 0; c < im.channels; ++c) {
          if (!fcand[c].has || im.full[static_cast<std::size_t>(c) * np + px]
                                       .state != 1)
            continue;
          rej[c] = true;
        }
      }
      const double g =
          im.meta[static_cast<std::size_t>(frame_order)].g_eff;
      for (int c = 0; c < im.channels; ++c) {
        if (!fcand[c].has) continue;
        CpuFullAcc &f = im.full[static_cast<std::size_t>(c) * np + px];
        if (f.state != 1) continue;
        if (rej[c]) {
          ++f.n_rej;
          ++full_frame_rejected_local;
        } else {
          cpu_full_add(f, fcand[c].b, fcand[c].x, fcand[c].s2, g,
                       fcand[c].qc, fcand[c].q0, fcand[c].q1,
                       im.cfg.fine_quality_exponent,
                       im.cfg.medium_quality_exponent);
          ++full_frame_accepted_local;
        }
      }
    }
    if (any_geo) ++im.footprint[px];
  }
  stats_.candidates_streamed += candidates_streamed_local;
  stats_.reservoir_kept_total += reservoir_kept_local;
  stats_.full_frame_rejected += full_frame_rejected_local;
  stats_.full_frame_accepted += full_frame_accepted_local;
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame(
    const double affine6[6], const float *source, const float *sigma2_or_null,
    std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr) return false;
  const ForwardDrizzleV2SourceWindow full{0, 0, impl_->source_w,
                                        impl_->source_h};
  return accumulate_frame_window(affine6, full, source, sigma2_or_null,
                                 nullptr, frame_order, quality_or_null,
                                 meta_or_null);
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame_window(
    const double affine6[6], const ForwardDrizzleV2SourceWindow &window,
    const float *source, const float *sigma2_or_null,
    const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
    std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  // Affine one-shot: begin + one full-width piece + finish.
  if (impl_ == nullptr) return false;
  if (!begin_affine_frame(frame_order, meta_or_null)) return false;
  if (!accumulate_affine_piece(affine6, 0, impl_->ncols, window, source,
                               sigma2_or_null, sigma2_model_or_null,
                               quality_or_null))
    return false;
  return finish_affine_frame(frame_order);
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame_local(
    const double affine6[6], const ForwardDrizzleV2LocalWarp &warp,
    const float *source, const float *sigma2_or_null,
    std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr) return false;
  const ForwardDrizzleV2SourceWindow full{0, 0, impl_->source_w,
                                        impl_->source_h};
  return accumulate_frame_local_window(affine6, warp, full, source,
                                       sigma2_or_null, nullptr, frame_order,
                                       quality_or_null, meta_or_null);
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame_local_window(
    const double affine6[6], const ForwardDrizzleV2LocalWarp &warp,
    const ForwardDrizzleV2SourceWindow &window, const float *source,
    const float *sigma2_or_null,
    const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
    std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr || affine6 == nullptr || source == nullptr ||
      impl_->finalized || impl_->frames >= impl_->cfg.stream_length)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(affine6[i])) return false;
  if (warp.max_subdivision_depth > 2) return false;
  return accumulate_frame_impl(affine6, &warp, window, source, sigma2_or_null,
                               sigma2_model_or_null, nullptr, 0, 0,
                               frame_order, quality_or_null, meta_or_null);
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame_cached_leaves(
    const double affine6[6], const ForwardDrizzleV2SourceWindow &window,
    const float *source, const float *sigma2_or_null,
    const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
    const ForwardDrizzleV2CachedLeaf *leaves, std::size_t leaf_count,
    std::uint64_t unique_source_samples, std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr || affine6 == nullptr || source == nullptr ||
      leaves == nullptr || impl_->finalized ||
      impl_->frames >= impl_->cfg.stream_length)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(affine6[i])) return false;
  return accumulate_frame_impl(affine6, nullptr, window, source,
                               sigma2_or_null, sigma2_model_or_null, leaves,
                               leaf_count, unique_source_samples, frame_order,
                               quality_or_null, meta_or_null);
}

bool ForwardDrizzleV2CpuKernel::accumulate_frame_affine_samples(
    const double affine6[6], const ForwardDrizzleV2SourceSample *samples,
    std::size_t sample_count, bool sigma2_present,
    const ForwardDrizzleV2AlignedQuality *quality_or_null,
    std::uint64_t frame_order,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr || frame_open_ || impl_->finalized ||
      impl_->frames >= impl_->cfg.stream_length ||
      frame_order >= impl_->cfg.stream_length || affine6 == nullptr ||
      sample_count == 0 || samples == nullptr)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(affine6[i])) return false;
  Impl &im = *impl_;
  const int sw = im.source_w, sh = im.source_h;
  const int cols = im.icols, rows = im.irows;
  if (sample_count > static_cast<std::size_t>(sw) * sh) return false;
  // Canonical order (strictly increasing (y, x)) + in-extent coordinates;
  // the same scan counts the distinct span rows.
  std::uint64_t span_rows = 0;
  std::uint32_t prev_y = 0, prev_x = 0;
  for (std::size_t i = 0; i < sample_count; ++i) {
    const ForwardDrizzleV2SourceSample &s = samples[i];
    if (s.source_x >= static_cast<std::uint32_t>(sw) ||
        s.source_y >= static_cast<std::uint32_t>(sh) ||
        (i > 0 && (s.source_y < prev_y ||
                   (s.source_y == prev_y && s.source_x <= prev_x))))
      return false;
    if (i == 0 || s.source_y != prev_y) ++span_rows;
    prev_y = s.source_y;
    prev_x = s.source_x;
  }
  const std::uint64_t n = im.cfg.stream_length;
  if (im.cfg.emit_profiles) {
    if (meta_or_null == nullptr ||
        !std::isfinite(meta_or_null->g_eff) || meta_or_null->g_eff < 0.0f ||
        !std::isfinite(meta_or_null->residual_factor))
      return false;
    im.meta[frame_order] = *meta_or_null;
  }
  const bool keep_all =
      n <= static_cast<std::uint64_t>(im.cfg.reservoir_size);
  const std::uint64_t threshold =
      keep_all ? 0
               : static_cast<std::uint64_t>(
                     (static_cast<unsigned __int128>(im.cfg.reservoir_size)
                      << 64) /
                     n);
  const bool qp = im.cfg.emit_profiles;
  const bool keep_frame =
      keep_all ||
      cpu_splitmix64(frame_order ^ im.cfg.reservoir_seed) < threshold;
  // Full-frame mode: pilot frames strictly before end_pilot(), all other
  // frames strictly after; every frame carries quality.
  if (im.cfg.full_frame_estimator && keep_frame == im.pilot_done) return false;
  const bool q_frame = qp && (keep_frame || im.cfg.full_frame_estimator);
  const ForwardDrizzleV2AlignedQuality aq =
      (q_frame && quality_or_null != nullptr)
          ? *quality_or_null
          : ForwardDrizzleV2AlignedQuality{};
  const unsigned int qmask = q_frame ? aq.presence_mask : 0u;
  // A set presence bit requires the code array; veto may stay null.
  const std::uint16_t *aqc[4] = {aq.qc, aq.q0, aq.q1, aq.qa};
  const std::uint8_t *aqv[4] = {aq.vc, aq.v0, aq.v1, aq.va};
  for (int k = 0; k < 4; ++k)
    if ((qmask & (1u << k)) != 0 && aqc[k] == nullptr) return false;
  const double sc = static_cast<double>(im.cfg.internal_scale);
  const double half = im.cfg.half;
  const double band_ox =
      static_cast<double>(im.cfg.band_origin_x_native);
  const double band_oy =
      static_cast<double>(im.cfg.band_origin_y_native);
  const BayerPattern bayer =
      static_cast<BayerPattern>(im.cfg.bayer_pattern);
  const bool mono = im.cfg.mono;
  const std::size_t plane_n = im.iplane;
  // One-shot full-target frame: clear all frame planes, then droplet-
  // rasterize every canonical sample over the whole band.
  //
  // Parallel over disjoint internal-row bands [ty0, ty1). Each thread clears
  // and then scatters into its own rows only (cpu_scatter_leaf_y_tiled), so
  // every cell is cleared and written by exactly one thread, in the same
  // sample order as the serial loop: bit-identical, no atomics, and no
  // barrier between clear and scatter. The samples are in canonical (y, x)
  // order, so each thread binary-searches the sample sub-range whose source
  // rows can reach its band (cpu_affine_source_row_bound); if that bound is
  // not trustworthy it walks every sample, still writing only its own rows.
  const bool clear_fs2 = !im.fs2.empty();
  const int channels = im.channels;
  std::uint64_t positive = 0;
  const int omp_threads = core::omp_effective_threads(
      cpu_worker_cap(im.cfg), rows);
  stats_.max_scatter_threads_used = std::max(
      stats_.max_scatter_threads_used,
      static_cast<std::uint64_t>(omp_threads));
  const auto scatter_t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(omp_threads) reduction(+ : positive)
  {
#if defined(_OPENMP)
    const int nt = omp_get_num_threads();
    const int tnum = omp_get_thread_num();
#else
    const int nt = 1;
    const int tnum = 0;
#endif
    const int ty0 = static_cast<int>(static_cast<long long>(rows) * tnum / nt);
    const int ty1 =
        static_cast<int>(static_cast<long long>(rows) * (tnum + 1) / nt);
    if (ty1 > ty0) {
      const std::size_t row_off = static_cast<std::size_t>(ty0) * cols;
      const std::size_t row_len = static_cast<std::size_t>(ty1 - ty0) * cols;
      for (int c = 0; c < channels; ++c) {
        const std::size_t o = static_cast<std::size_t>(c) * plane_n + row_off;
        std::fill_n(im.fa.data() + o, row_len, 0.0);
        std::fill_n(im.fbs.data() + o, row_len, 0.0);
        std::fill_n(im.fbg.data() + o, row_len, 0.0);
        if (clear_fs2) std::fill_n(im.fs2.data() + o, row_len, 0.0);
        if (q_frame) {
          std::fill_n(im.fqc.data() + o, row_len, 0.0);
          std::fill_n(im.fq0.data() + o, row_len, 0.0);
          std::fill_n(im.fq1.data() + o, row_len, 0.0);
          std::fill_n(im.fqa.data() + o, row_len, 0.0);
          std::fill_n(im.fqaf.data() + o, row_len, 0.0);
        }
      }
      std::size_t i_begin = 0, i_end = sample_count;
      int sy_lo = 0, sy_hi = sh - 1;
      if (cpu_affine_source_row_bound(affine6, half, sc, band_oy, 0, sw, 0,
                                      sh, ty0, ty1, sy_lo, sy_hi)) {
        const ForwardDrizzleV2SourceSample *const first = samples;
        const ForwardDrizzleV2SourceSample *const last = samples + sample_count;
        const std::uint32_t ylo = static_cast<std::uint32_t>(sy_lo);
        const std::uint32_t yhi = static_cast<std::uint32_t>(sy_hi);
        i_begin = static_cast<std::size_t>(
            std::partition_point(first, last,
                                 [ylo](const ForwardDrizzleV2SourceSample &s) {
                                   return s.source_y < ylo;
                                 }) -
            first);
        i_end = static_cast<std::size_t>(
            std::partition_point(first, last,
                                 [yhi](const ForwardDrizzleV2SourceSample &s) {
                                   return s.source_y <= yhi;
                                 }) -
            first);
      }
      for (std::size_t i = i_begin; i < i_end; ++i) {
        const ForwardDrizzleV2SourceSample &s = samples[i];
        const int sx = static_cast<int>(s.source_x);
        const int sy = static_cast<int>(s.source_y);
        const double value = static_cast<double>(s.value);
        const bool finite_value = std::isfinite(value);
        const double s2 =
            sigma2_present ? static_cast<double>(s.sigma2) : 0.0;
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 4; ++k) {
          if ((qmask & (1u << k)) == 0) continue;
          qv[k] = ((aqv[k] != nullptr && aqv[k][i] != 0) || aqc[k][i] == 0)
                      ? std::numeric_limits<float>::quiet_NaN()
                      : static_cast<float>(aqc[k][i]) / 65535.0f;
        }
        const int channel =
            mono ? 0
                 : static_cast<int>(cfa_channel_for_source_pixel(
                       sx, sy, bayer, im.cfg.cfa_origin_x,
                       im.cfg.cfa_origin_y));
        const double x = sx + 0.5, y = sy + 0.5;
        double qx[4], qy[4];
        const double px[4] = {x - half, x + half, x + half, x - half};
        const double py[4] = {y - half, y - half, y + half, y + half};
        for (int k = 0; k < 4; ++k) {
          qx[k] = (affine6[0] * px[k] + affine6[1] * py[k] + affine6[2] -
                   band_ox) *
                  sc;
          qy[k] = (affine6[3] * px[k] + affine6[4] * py[k] + affine6[5] -
                   band_oy) *
                  sc;
        }
        positive += cpu_scatter_leaf_y_tiled(
            qx, qy, cols, rows, 0, cols, ty0, ty1, channel, value,
            finite_value, s2, qv, qmask, static_cast<int>(plane_n), im.fa,
            im.fbs, im.fbg, im.fs2, im.fqc, im.fq0, im.fq1, im.fqa,
            im.fqaf);
      }
    }
  }
  stats_.positive_overlaps += positive;
  const auto fold_t0 = std::chrono::steady_clock::now();
  stats_.cpu_scatter_seconds +=
      std::chrono::duration<double>(fold_t0 - scatter_t0).count();
  fold_native_range(0, im.ncols, q_frame, qmask, frame_order, keep_all,
                    threshold);
  stats_.cpu_fold_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - fold_t0).count();
  ++im.frames;
  ++stats_.frames_processed;
  ++stats_.slot_transitions;
  stats_.source_samples_launched += sample_count;
  stats_.affine_samples_processed += sample_count;
  stats_.affine_span_rows += span_rows;
  stats_.source_bytes_uploaded +=
      static_cast<std::uint64_t>(sample_count) *
      sizeof(ForwardDrizzleV2SourceSample);
  if (q_frame) {
    ++stats_.quality_frames_processed;
    const std::uint64_t per_stream =
        static_cast<std::uint64_t>(sample_count) * 3u;
    for (int k = 0; k < 4; ++k)
      if ((qmask & (1u << k)) != 0)
        stats_.quality_bytes_uploaded += per_stream;
  }
  return true;
}

bool ForwardDrizzleV2CpuKernel::begin_affine_frame(
    std::uint64_t frame_order, const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr || frame_open_ || impl_->finalized ||
      impl_->frames >= impl_->cfg.stream_length ||
      frame_order >= impl_->cfg.stream_length)
    return false;
  Impl &im = *impl_;
  if (im.cfg.emit_profiles) {
    if (meta_or_null == nullptr ||
        !std::isfinite(meta_or_null->g_eff) || meta_or_null->g_eff < 0.0f ||
        !std::isfinite(meta_or_null->residual_factor))
      return false;
    im.meta[frame_order] = *meta_or_null;
  }
  const std::uint64_t n = im.cfg.stream_length;
  const bool keep_all =
      n <= static_cast<std::uint64_t>(im.cfg.reservoir_size);
  const std::uint64_t threshold =
      keep_all ? 0
               : static_cast<std::uint64_t>(
                     (static_cast<unsigned __int128>(im.cfg.reservoir_size)
                      << 64) /
                     n);
  const bool pilot_frame =
      keep_all ||
      cpu_splitmix64(frame_order ^ im.cfg.reservoir_seed) < threshold;
  if (im.cfg.full_frame_estimator && pilot_frame == im.pilot_done)
    return false;
  frame_open_ = true;
  open_order_ = frame_order;
  open_pieces_ = 0;
  open_tx_end_ = 0;
  open_qmask_ = 0;
  open_qframe_ = im.cfg.emit_profiles &&
                 (pilot_frame || im.cfg.full_frame_estimator);
  return true;
}

bool ForwardDrizzleV2CpuKernel::accumulate_affine_piece(
    const double affine6[6], int target_x_begin_native,
    int target_cols_native, const ForwardDrizzleV2SourceWindow &window,
    const float *source, const float *sigma2_or_null,
    const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
    const ForwardDrizzleV2FrameQuality *quality_or_null) {
  if (impl_ == nullptr || !frame_open_ || affine6 == nullptr ||
      source == nullptr)
    return false;
  Impl &im = *impl_;
  // Ordered, non-overlapping, in-bounds native target range.
  if (target_x_begin_native < 0 || target_cols_native <= 0 ||
      target_x_begin_native < open_tx_end_ ||
      target_x_begin_native + target_cols_native > im.ncols)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(affine6[i])) return false;
  // Same window contract as accumulate_frame_impl.
  if (window.x_begin < 0 || window.y_begin < 0 || window.width <= 0 ||
      window.height <= 0 ||
      window.x_begin + window.width > im.source_w ||
      window.y_begin + window.height > im.source_h)
    return false;
  int act_x = window.active_x, act_y = window.active_y;
  int act_w = window.active_width, act_h = window.active_height;
  if (act_w == 0 && act_h == 0 && act_x == 0 && act_y == 0) {
    act_w = window.width;
    act_h = window.height;
  }
  if (act_x < 0 || act_y < 0 || act_w <= 0 || act_h <= 0 ||
      act_x + act_w > window.width || act_y + act_h > window.height)
    return false;
  const int abs_x0 = window.x_begin + act_x;
  const int abs_y0 = window.y_begin + act_y;
  const std::size_t source_n =
      static_cast<std::size_t>(act_w) * static_cast<std::size_t>(act_h);
  const ForwardDrizzleV2Sigma2FrameModel *s2m =
      (sigma2_model_or_null != nullptr && sigma2_model_or_null->enabled)
          ? sigma2_model_or_null
          : nullptr;
  if (sigma2_or_null != nullptr && s2m != nullptr) return false;
  const std::uint64_t n = im.cfg.stream_length;
  const bool keep_all =
      n <= static_cast<std::uint64_t>(im.cfg.reservoir_size);
  const std::uint64_t threshold =
      keep_all ? 0
               : static_cast<std::uint64_t>(
                     (static_cast<unsigned __int128>(im.cfg.reservoir_size)
                      << 64) /
                     n);
  const bool q_frame = open_qframe_;
  ForwardDrizzleV2FrameQuality q_in{};
  if (q_frame && quality_or_null != nullptr) q_in = *quality_or_null;
  const bool qc_ok = !(q_in.q_composite != nullptr &&
                       q_in.qc_packed.cells != nullptr);
  const bool q0_ok =
      !(q_in.q_scale0 != nullptr && q_in.q0_packed.cells != nullptr);
  const bool q1_ok =
      !(q_in.q_scale1 != nullptr && q_in.q1_packed.cells != nullptr);
  const bool qa_ok =
      !(q_in.q_artifact != nullptr && q_in.qa_packed.cells != nullptr);
  if (!qc_ok || !q0_ok || !q1_ok || !qa_ok ||
      !cpu_packed_q_covers(q_in.qc_packed, abs_x0, abs_y0, act_w, act_h) ||
      !cpu_packed_q_covers(q_in.q0_packed, abs_x0, abs_y0, act_w, act_h) ||
      !cpu_packed_q_covers(q_in.q1_packed, abs_x0, abs_y0, act_w, act_h) ||
      !cpu_packed_q_covers(q_in.qa_packed, abs_x0, abs_y0, act_w, act_h))
    return false;
  const unsigned int qmask =
      ((q_in.q_composite != nullptr || q_in.qc_packed.cells != nullptr)
           ? 1u
           : 0u) |
      ((q_in.q_scale0 != nullptr || q_in.q0_packed.cells != nullptr) ? 2u
                                                                   : 0u) |
      ((q_in.q_scale1 != nullptr || q_in.q1_packed.cells != nullptr) ? 4u
                                                                   : 0u) |
      ((q_in.q_artifact != nullptr || q_in.qa_packed.cells != nullptr) ? 8u
                                                                     : 0u);
  // The stream presence is a per-frame contract: every piece must carry the
  // same qmask.
  if (open_pieces_ == 0) {
    open_qmask_ = qmask;
  } else if (qmask != open_qmask_) {
    return false;
  }

  const int scale = im.cfg.internal_scale;
  const double sc = static_cast<double>(scale);
  const double half = im.cfg.half;
  const double band_ox =
      static_cast<double>(im.cfg.band_origin_x_native);
  const double band_oy =
      static_cast<double>(im.cfg.band_origin_y_native);
  const int cols = im.icols, rows = im.irows;
  const std::size_t plane_n = im.iplane;
  const BayerPattern bayer =
      static_cast<BayerPattern>(im.cfg.bayer_pattern);
  const bool mono = im.cfg.mono;
  // Internal x columns owned by this piece.
  const int ix0 = target_x_begin_native * scale;
  const int ix1 = (target_x_begin_native + target_cols_native) * scale;

  // Clear ONLY this tile's internal columns of the frame planes.
  for (int c = 0; c < im.channels; ++c) {
    const std::size_t base = static_cast<std::size_t>(c) * plane_n;
    for (int ty = 0; ty < rows; ++ty) {
      const std::size_t off =
          base + static_cast<std::size_t>(ty) * cols + ix0;
      const int nw = ix1 - ix0;
      std::fill_n(im.fa.begin() + static_cast<std::ptrdiff_t>(off), nw, 0.0);
      std::fill_n(im.fbs.begin() + static_cast<std::ptrdiff_t>(off), nw, 0.0);
      std::fill_n(im.fbg.begin() + static_cast<std::ptrdiff_t>(off), nw, 0.0);
      if (!im.fs2.empty())
        std::fill_n(im.fs2.begin() + static_cast<std::ptrdiff_t>(off), nw,
                    0.0);
      if (q_frame) {
        std::fill_n(im.fqc.begin() + static_cast<std::ptrdiff_t>(off), nw,
                    0.0);
        std::fill_n(im.fq0.begin() + static_cast<std::ptrdiff_t>(off), nw,
                    0.0);
        std::fill_n(im.fq1.begin() + static_cast<std::ptrdiff_t>(off), nw,
                    0.0);
        std::fill_n(im.fqa.begin() + static_cast<std::ptrdiff_t>(off), nw,
                    0.0);
        std::fill_n(im.fqaf.begin() + static_cast<std::ptrdiff_t>(off), nw,
                    0.0);
      }
    }
  }

  // Inline sigma2 model: absolute-neighbour access against the uploaded
  // (halo-extended) buffer; identical semantics to the one-shot path.
  auto sigma2_at = [&](int sx, int sy) -> double {
    auto at = [&](int ax, int ay) -> float {
      if (ax < 0 || ay < 0 || ax >= im.source_w || ay >= im.source_h)
        return std::numeric_limits<float>::quiet_NaN();
      const int bx = ax - window.x_begin, by = ay - window.y_begin;
      if (bx < 0 || by < 0 || bx >= window.width || by >= window.height)
        return std::numeric_limits<float>::quiet_NaN();
      return source[static_cast<std::size_t>(by) * window.width + bx];
    };
    auto diff = [&](bool x_axis) -> float {
      const float vm = at(sx - (x_axis ? 1 : 0), sy - (x_axis ? 0 : 1));
      const float vp = at(sx + (x_axis ? 1 : 0), sy + (x_axis ? 0 : 1));
      const bool fm = std::isfinite(vm), fp = std::isfinite(vp);
      if (fm && fp) return (vp - vm) * 0.5f;
      const float vc = at(sx, sy);
      if (fp && std::isfinite(vc)) return vp - vc;
      if (fm && std::isfinite(vc)) return vc - vm;
      return 0.0f;
    };
    // The explicit-plane path quantises to float; mirror that so both
    // sigma2 contracts are bit-identical.
    return static_cast<double>(static_cast<float>(
        forward_drizzle_v2_sigma2_model(s2m->sigma_noise, diff(true),
                                        diff(false), s2m->sigma_reg_px,
                                        s2m->droplet_half)));
  };

  // Scatter this piece's active source rect, clipped to the tile's internal
  // x columns. Parallel over disjoint internal-row bands: each thread only
  // writes cells inside its own [ty0, ty1) via cpu_scatter_leaf_y_tiled, so
  // every output cell is still touched by exactly one call --- the result
  // is bit-identical to the serial reference, no atomics involved. Each
  // thread additionally narrows which source rows it bothers scanning via
  // cpu_affine_source_row_bound (an exact closed-form bound for this plain
  // affine mapping); when that bound isn't trustworthy it falls back to the
  // full [0, act_h-1] range, which is always correct, just not narrowed.
  std::uint64_t positive = 0;
  const int omp_threads =
      core::omp_effective_threads(
          cpu_worker_cap(im.cfg), act_h);
  stats_.max_scatter_threads_used = std::max(
      stats_.max_scatter_threads_used,
      static_cast<std::uint64_t>(omp_threads));
#pragma omp parallel num_threads(omp_threads) reduction(+ : positive)
  {
#if defined(_OPENMP)
    const int nt = omp_get_num_threads();
    const int tnum = omp_get_thread_num();
#else
    const int nt = 1;
    const int tnum = 0;
#endif
    const int ty0 = static_cast<int>(static_cast<long long>(rows) * tnum / nt);
    const int ty1 =
        static_cast<int>(static_cast<long long>(rows) * (tnum + 1) / nt);
    int ly_lo = 0, ly_hi = act_h - 1;
    cpu_affine_source_row_bound(affine6, half, sc, band_oy, abs_x0, act_w,
                                abs_y0, act_h, ty0, ty1, ly_lo, ly_hi);
    for (int ly = ly_lo; ly <= ly_hi; ++ly) {
      for (int lx = 0; lx < act_w; ++lx) {
        const std::size_t tid =
            static_cast<std::size_t>(ly) * act_w + lx;
        const int sy = abs_y0 + ly;
        const int sx = abs_x0 + lx;
        const std::size_t bidx =
            static_cast<std::size_t>(act_y + ly) *
                static_cast<std::size_t>(window.width) +
            static_cast<std::size_t>(act_x + lx);
        const double value = static_cast<double>(source[bidx]);
        const bool finite_value = std::isfinite(value);
        const double s2 =
            im.fs2.empty()
                ? 0.0
                : (sigma2_or_null != nullptr
                       ? static_cast<double>(sigma2_or_null[tid])
                       : (s2m != nullptr ? sigma2_at(sx, sy) : 0.0));
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (qmask != 0u) {
          qv[0] = cpu_quality_sample(q_in.q_composite, q_in.qc_packed, tid,
                                     sx, sy);
          qv[1] = cpu_quality_sample(q_in.q_scale0, q_in.q0_packed, tid, sx,
                                     sy);
          qv[2] = cpu_quality_sample(q_in.q_scale1, q_in.q1_packed, tid, sx,
                                     sy);
          qv[3] = cpu_quality_sample(q_in.q_artifact, q_in.qa_packed, tid,
                                     sx, sy);
        }
        const int channel =
            mono ? 0
                 : static_cast<int>(cfa_channel_for_source_pixel(
                       sx, sy, bayer, im.cfg.cfa_origin_x,
                       im.cfg.cfa_origin_y));
        const double x = sx + 0.5, y = sy + 0.5;
        double qx[4], qy[4];
        const double px[4] = {x - half, x + half, x + half, x - half};
        const double py[4] = {y - half, y - half, y + half, y + half};
        for (int k = 0; k < 4; ++k) {
          qx[k] = (affine6[0] * px[k] + affine6[1] * py[k] + affine6[2] -
                   band_ox) *
                  sc;
          qy[k] = (affine6[3] * px[k] + affine6[4] * py[k] + affine6[5] -
                   band_oy) *
                  sc;
        }
        positive += cpu_scatter_leaf_y_tiled(
            qx, qy, cols, rows, ix0, ix1, ty0, ty1, channel, value,
            finite_value, s2, qv, qmask, static_cast<int>(plane_n), im.fa,
            im.fbs, im.fbg, im.fs2, im.fqc, im.fq0, im.fq1, im.fqa,
            im.fqaf);
      }
    }
  }
  stats_.positive_overlaps += positive;

  // Fold only this tile's native columns; each output pixel is folded
  // exactly once for the frame across its pieces.
  fold_native_range(target_x_begin_native,
                    target_x_begin_native + target_cols_native, q_frame,
                    qmask, open_order_, keep_all, threshold);
  ++open_pieces_;
  open_tx_end_ = target_x_begin_native + target_cols_native;
  ++stats_.affine_pieces_processed;
  stats_.source_bytes_uploaded +=
      static_cast<std::uint64_t>(window.width) * window.height *
          sizeof(float) +
      (sigma2_or_null != nullptr ? source_n * sizeof(float) : 0);
  stats_.source_samples_launched += source_n;
  if (q_frame) {
    const std::uint64_t qfb = source_n * sizeof(float);
    auto qb = [&](const float *f,
                  const ForwardDrizzleV2PackedQualityPlane &p)
        -> std::uint64_t {
      if (p.cells != nullptr)
        return static_cast<std::uint64_t>(p.storage_width) *
               p.storage_height * 3u;
      return f != nullptr ? qfb : 0u;
    };
    stats_.quality_bytes_uploaded +=
        qb(q_in.q_composite, q_in.qc_packed) +
        qb(q_in.q_scale0, q_in.q0_packed) +
        qb(q_in.q_scale1, q_in.q1_packed) +
        qb(q_in.q_artifact, q_in.qa_packed);
  }
  return true;
}

bool ForwardDrizzleV2CpuKernel::finish_affine_frame(
    std::uint64_t frame_order) {
  if (impl_ == nullptr || !frame_open_ || frame_order != open_order_ ||
      open_pieces_ == 0)
    return false;
  frame_open_ = false;
  ++impl_->frames;
  ++stats_.frames_processed;
  ++stats_.slot_transitions;
  if (open_qframe_) ++stats_.quality_frames_processed;
  return true;
}

bool ForwardDrizzleV2CpuKernel::skip_frame(
    std::uint64_t frame_order, const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (impl_ == nullptr || frame_open_ || impl_->finalized ||
      impl_->frames >= impl_->cfg.stream_length ||
      frame_order >= impl_->cfg.stream_length)
    return false;
  if (impl_->cfg.emit_profiles) {
    if (meta_or_null == nullptr ||
        !std::isfinite(meta_or_null->g_eff) || meta_or_null->g_eff < 0.0f ||
        !std::isfinite(meta_or_null->residual_factor))
      return false;
    impl_->meta[frame_order] = *meta_or_null;
  }
  ++impl_->frames;
  ++stats_.slot_transitions;
  ++stats_.frames_skipped_empty_window;
  return true;
}

bool ForwardDrizzleV2CpuKernel::end_pilot() {
  if (impl_ == nullptr || frame_open_ || impl_->finalized ||
      !impl_->cfg.full_frame_estimator || impl_->pilot_done)
    return false;
  Impl &im = *impl_;
  const std::size_t np = im.nplane;
  const unsigned int slots = static_cast<unsigned int>(im.res_slots);
  const int nch = im.channels;
  struct Ch {
    std::vector<ForwardDrizzleV2RobustCandidate> cands;
    std::vector<unsigned int> slot;
    std::vector<std::uint8_t> accepted;
    CpuClipBounds bd;
    bool ok = false;
  };
  struct VoteEntry {
    std::uint64_t frame_order = 0;
    int rejected = 0;
    int total = 0;
  };
  std::uint64_t acc_no_bounds = 0;
  std::uint64_t acc_bimodal_rejected = 0;
  std::uint64_t acc_bimodal_pixels = 0;
  std::uint64_t acc_degenerate_pilot = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : acc_no_bounds, acc_bimodal_rejected, \
                                   acc_bimodal_pixels, acc_degenerate_pilot)
#endif
  {
    std::vector<Ch> chs(static_cast<std::size_t>(nch));
    std::vector<unsigned int> kept_order;
    std::vector<VoteEntry> votes;
    std::vector<std::uint8_t> refresh_scratch;
    kept_order.reserve(slots);
    votes.reserve(static_cast<std::size_t>(slots) *
                  static_cast<std::size_t>(nch));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t px = 0; px < np; ++px) {
      for (int ch = 0; ch < nch; ++ch) {
        Ch &c = chs[static_cast<std::size_t>(ch)];
        c.cands.clear();
        c.slot.clear();
        c.ok = false;
        const std::size_t tid = static_cast<std::size_t>(ch) * np + px;
        const unsigned int n_kept = im.kept[tid];
        // Same eligibility as the reservoir finalizer's clip stage (the
        // all-frame contributor guard is evaluated at finalize).
        if (!(im.accB[tid] > 0.0) || n_kept > slots ||
            n_kept < static_cast<unsigned int>(im.cfg.min_clip_contributors)) {
          if (im.contrib[tid] > 0) ++acc_no_bounds;
          continue;
        }
        kept_order.clear();
        for (unsigned int i = 0; i < n_kept; ++i) kept_order.push_back(i);
        std::sort(kept_order.begin(), kept_order.end(),
                  [&](unsigned int i, unsigned int j) {
                    const auto &ri = im.res[tid * slots + i];
                    const auto &rj = im.res[tid * slots + j];
                    if (ri.x != rj.x) return ri.x < rj.x;
                    return ri.order < rj.order;
                  });
        for (unsigned int pos = 0; pos < n_kept; ++pos) {
          const auto &rc = im.res[tid * slots + kept_order[pos]];
          ForwardDrizzleV2RobustCandidate cand;
          cand.frame_order = static_cast<std::size_t>(rc.order);
          cand.x = rc.x;
          cand.b = rc.b;
          c.cands.push_back(cand);
          c.slot.push_back(kept_order[pos]);
        }
        c.accepted.assign(n_kept, std::uint8_t{1});
        c.bd = cpu_sigma_clip_passes(c.cands, c.accepted, im.cfg.robust_passes,
                                     im.cfg.sigma_low, im.cfg.sigma_high,
                                     im.cfg.bimodal_veto,
                                     im.cfg.bimodal_veto_gap_sigma);
        if (c.bd.bimodal_rejected > 0) {
          acc_bimodal_rejected += c.bd.bimodal_rejected;
          ++acc_bimodal_pixels;
          // Freeze bounds recomputed on the post-veto accepted set, but leave
          // that set itself alone (the device twin d_recompute_bounds does
          // not sweep either): one clip pass on a copy yields exactly those
          // bounds, and its accept/reject sweep is discarded.
          refresh_scratch = c.accepted;
          const auto refreshed = cpu_sigma_clip_passes(
              c.cands, refresh_scratch, /*robust_passes=*/1, im.cfg.sigma_low,
              im.cfg.sigma_high);
          c.bd.lower = refreshed.lower;
          c.bd.upper = refreshed.upper;
          c.bd.mad = refreshed.mad;
          c.bd.evaluated = refreshed.evaluated;
        }
        c.ok = true;
      }
      if (im.cfg.shared_frame_rejection && nch > 1) {
        votes.clear();
        for (int ch = 0; ch < nch; ++ch) {
          Ch &c = chs[static_cast<std::size_t>(ch)];
          if (!c.ok) continue;
          for (std::size_t i = 0; i < c.cands.size(); ++i) {
            const std::uint64_t fo = c.cands[i].frame_order;
            VoteEntry *found = nullptr;
            for (auto &v : votes) {
              if (v.frame_order == fo) { found = &v; break; }
            }
            if (!found) {
              votes.push_back(VoteEntry{fo, 0, 0});
              found = &votes.back();
            }
            ++found->total;
            if (!c.accepted[i]) ++found->rejected;
          }
        }
        for (int ch = 0; ch < nch; ++ch) {
          Ch &c = chs[static_cast<std::size_t>(ch)];
          if (!c.ok) continue;
          for (std::size_t i = 0; i < c.cands.size(); ++i) {
            if (!c.accepted[i]) continue;
            const std::uint64_t fo = c.cands[i].frame_order;
            const VoteEntry *found = nullptr;
            for (const auto &v : votes) {
              if (v.frame_order == fo) { found = &v; break; }
            }
            if (!found || found->total <= 1) continue;
            if (static_cast<double>(found->rejected) /
                    static_cast<double>(found->total) >
                static_cast<double>(im.cfg.shared_frame_rejection_consensus))
              c.accepted[i] = 0;
          }
        }
      }
      for (int ch = 0; ch < nch; ++ch) {
        Ch &c = chs[static_cast<std::size_t>(ch)];
        if (!c.ok) continue;
        const std::size_t tid = static_cast<std::size_t>(ch) * np + px;
        CpuFullAcc &f = im.full[tid];
        if (c.bd.evaluated && c.bd.mad > 0.0) {
          f.state = 1;
          f.lo = c.bd.lower;
          f.hi = c.bd.upper;
        } else {
          f.state = 2;
          ++acc_degenerate_pilot;
        }
        for (std::size_t i = 0; i < c.cands.size(); ++i) {
          if (!c.accepted[i]) continue;
          const unsigned int sl = c.slot[i];
          const auto &rc = im.res[tid * slots + sl];
          const auto &qv = im.resq[tid * slots + sl];
          const double g = im.meta[static_cast<std::size_t>(rc.order)].g_eff;
          cpu_full_add(f, rc.b, rc.x, rc.sigma2, g, qv.qc, qv.q0, qv.q1,
                       im.cfg.fine_quality_exponent,
                       im.cfg.medium_quality_exponent);
        }
      }
    }
  }
  stats_.full_frame_no_bounds += acc_no_bounds;
  stats_.bimodal_veto_rejected_candidates += acc_bimodal_rejected;
  stats_.bimodal_veto_pixels += acc_bimodal_pixels;
  stats_.full_frame_degenerate_pilot += acc_degenerate_pilot;
  im.pilot_done = true;
  return true;
}

bool ForwardDrizzleV2CpuKernel::finalize(
    ForwardDrizzleV2PixelResult *results,
    ForwardDrizzleV2ProfileResult *profiles_or_null,
    std::uint64_t *dense_overlap_count) {
  if (impl_ == nullptr || results == nullptr || impl_->finalized ||
      frame_open_)
    return false;
  Impl &im = *impl_;
  if (im.cfg.emit_profiles && profiles_or_null == nullptr) return false;
  if (im.cfg.full_frame_estimator && !im.pilot_done) return false;
  const std::size_t np = im.nplane;
  const unsigned int slots = static_cast<unsigned int>(im.res_slots);
  const int subpixels = im.cfg.internal_scale * im.cfg.internal_scale;
  ForwardDrizzleV2ProfileConfig pcfg;
  pcfg.fine_quality_exponent = im.cfg.fine_quality_exponent;
  pcfg.medium_quality_exponent = im.cfg.medium_quality_exponent;
  std::uint64_t dense = 0;
  const int nch = im.channels;
  // Per-pixel-channel results are independent; only the counters below are
  // cross-iteration state (folded via reduction, order-independent integer
  // sums). Per-pixel arithmetic order is untouched.
  std::uint64_t bimodal_rejected_local = 0;
  std::uint64_t bimodal_pixels_local = 0;
  int reduce_failed = 0;

  // Fast path: shared_frame_rejection is opt-in and defaults to false, so
  // this must stay byte-for-byte (and timing-for-timing) identical to the
  // pre-existing single-pass algorithm for every run that doesn't use it --
  // the two-pass/consensus machinery below has measurable overhead (an
  // extra ForwardDrizzleV2PixelResult copy and per-pixel channel grouping)
  // that has no business affecting a stage as latency-sensitive as this one
  // when the feature is off. See the shared_frame_rejection branch below
  // for the consensus algorithm itself.
  if (!im.cfg.shared_frame_rejection) {
    const int omp_threads = core::omp_effective_threads(
        cpu_worker_cap(im.cfg),
        static_cast<int>(std::min<std::size_t>(
            im.pc_elems, static_cast<std::size_t>(1u << 30))));
#pragma omp parallel num_threads(omp_threads) \
    reduction(+ : dense, bimodal_rejected_local, bimodal_pixels_local) \
    reduction(| : reduce_failed)
    {
    std::vector<ForwardDrizzleV2RobustCandidate> cands;
    std::vector<double> sigma2s;
    std::vector<std::uint8_t> accepted;
    std::vector<ForwardDrizzleV2ProfileCandidate> pcands;
    std::vector<std::uint64_t> kept_order;
    CpuClipScratch clip_scratch;
    ForwardDrizzleV2ProfileScratch pscratch;

#pragma omp for schedule(static)
    for (std::size_t tid = 0; tid < im.pc_elems; ++tid) {
      if (reduce_failed) continue;
      const std::size_t px = tid % np;
      ForwardDrizzleV2PixelResult r;
      const double a_acc = im.accA[tid];
      const double b_acc = im.accB[tid];
      const double b2_acc = im.accB2[tid];
      r.contributors = im.contrib[tid];
      r.conf_degraded = im.degraded[tid];
      r.b = b_acc;
      r.n_eff = b2_acc > 0.0 ? b_acc * b_acc / b2_acc : 0.0;
      const unsigned int mask = im.supp[tid];
      r.geometry_fraction = static_cast<float>(
          static_cast<double>(std::popcount(mask & 0xFu)) / subpixels);
      r.source_fraction = static_cast<float>(
          static_cast<double>(std::popcount((mask >> 4) & 0xFu)) / subpixels);
      r.estimator_fraction = r.source_fraction;
      r.profile_fraction = r.source_fraction;
      if ((tid / np) == 0 && im.footprint[px] == im.frames && im.frames > 0)
        ++dense;

      auto finish_conf = [&](double cb, double cs, double cc) {
        if (!(cb > 0.0)) {
          r.confidence = 0.0;
          r.confidence_state = static_cast<std::uint8_t>(
              ForwardDrizzleV2ConfidenceState::no_source_support);
          return;
        }
        if (cc > 0.0 && std::isfinite(cc)) {
          r.confidence = (cs * cs) / (cs * cs + cc);
          r.confidence_state = static_cast<std::uint8_t>(
              ForwardDrizzleV2ConfidenceState::modeled);
          return;
        }
        r.confidence = r.n_eff > 0.0 ? r.n_eff / (r.n_eff + 1.0) : 0.0;
        r.confidence_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2ConfidenceState::fallback_n_eff);
      };
      auto emit_fallback_profiles = [&]() {
        if (profiles_or_null == nullptr) return;
        ForwardDrizzleV2ProfileResult pr;
        if (b_acc > 0.0) {
          const float v = static_cast<float>(a_acc / b_acc);
          const float w = static_cast<float>(b_acc);
          const float ne = static_cast<float>(r.n_eff);
          for (auto *o : {&pr.uniform, &pr.raw, &pr.fine, &pr.medium}) {
            o->value = v;
            o->weight_sum = w;
            o->n_eff = ne;
            o->support = 1;
          }
        }
        profiles_or_null[tid] = pr;
      };

      const unsigned int n_kept = im.kept[tid];
      const bool no_support = !(b_acc > 0.0);
      const bool overflow = n_kept > slots;
      const bool too_few =
          r.contributors <
              static_cast<unsigned int>(im.cfg.min_candidates) ||
          n_kept < static_cast<unsigned int>(im.cfg.min_clip_contributors);
      if (no_support || overflow || too_few) {
        if (no_support) {
          r.robust_state = static_cast<std::uint8_t>(
              ForwardDrizzleV2RobustState::no_source_support);
          finish_conf(0.0, 0.0, 0.0);
        } else {
          r.value = a_acc / b_acc;
          r.robust_state = static_cast<std::uint8_t>(
              overflow
                  ? ForwardDrizzleV2RobustState::reservoir_overflow_fallback
                  : ForwardDrizzleV2RobustState::too_few_candidates_fallback);
          finish_conf(b_acc, im.confS[tid], im.confC[tid]);
        }
        emit_fallback_profiles();
        results[tid] = r;
        continue;
      }

      // Load + sort the kept set by (x, order); the quality side array
      // moves with the records (it is indexed by reservoir slot).
      cands.clear();
      sigma2s.clear();
      pcands.clear();
      kept_order.clear();
      cands.reserve(n_kept);
      sigma2s.reserve(n_kept);
      kept_order.reserve(n_kept);
      for (unsigned int i = 0; i < n_kept; ++i) kept_order.push_back(i);
      std::sort(kept_order.begin(), kept_order.end(),
                [&](std::uint64_t i, std::uint64_t j) {
                  const auto &ri = im.res[tid * slots + i];
                  const auto &rj = im.res[tid * slots + j];
                  if (ri.x != rj.x) return ri.x < rj.x;
                  return ri.order < rj.order;
                });
      for (unsigned int pos = 0; pos < n_kept; ++pos) {
        const auto &rc = im.res[tid * slots + kept_order[pos]];
        ForwardDrizzleV2RobustCandidate cand;
        cand.frame_order = static_cast<std::size_t>(rc.order);
        cand.x = rc.x;
        cand.b = rc.b;
        cands.push_back(cand);
        sigma2s.push_back(rc.sigma2);
        if (im.cfg.emit_profiles) {
          const auto &qv = im.resq[tid * slots + kept_order[pos]];
          ForwardDrizzleV2ProfileCandidate pc;
          pc.frame_order = cand.frame_order;
          pc.x = rc.x;
          pc.b = rc.b;
          pc.q = qv.qc;
          pc.q0 = qv.q0;
          pc.q1 = qv.q1;
          pc.qa = qv.qa >= 0.0f ? static_cast<double>(qv.qa) : 1.0;
          pc.qa_has_data = qv.qa >= 0.0f;
          pcands.push_back(pc);
        }
      }

      // Iterative clip identical to k_finalize_v2 / robust_frame_oracle_v2:
      // (x, order) order, weighted median at >= total/2, deviation-ordered
      // weighted MAD, asymmetric bounds, early stop on an unchanged mask.
      accepted.assign(n_kept, std::uint8_t{1});
      {
        const auto bd = cpu_sigma_clip_passes(
            cands, accepted, im.cfg.robust_passes, im.cfg.sigma_low,
            im.cfg.sigma_high, im.cfg.bimodal_veto,
            im.cfg.bimodal_veto_gap_sigma, &clip_scratch);
        if (bd.bimodal_rejected > 0) {
          bimodal_rejected_local += bd.bimodal_rejected;
          ++bimodal_pixels_local;
        }
      }

      double ca = 0.0, cb = 0.0, cs = 0.0, cc = 0.0;
      for (unsigned int i = 0; i < n_kept; ++i) {
        if (!accepted[i]) continue;
        ca += cands[i].b * cands[i].x;
        cb += cands[i].b;
        const double s2v = sigma2s[i];
        if (std::isfinite(s2v) && s2v > 0.0) {
          cs += cands[i].b * std::sqrt(s2v);
          cc += cands[i].b * cands[i].b * s2v;
        }
      }
      r.value = cb > 0.0 ? ca / cb : 0.0;
      r.robust_state = static_cast<std::uint8_t>(
          ForwardDrizzleV2RobustState::primary_reservoir_sigma_clip);
      finish_conf(cb, cs, cc);

      if (profiles_or_null != nullptr) {
        const bool fully_degraded =
            r.contributors > 0 && im.degraded[tid] == r.contributors;
        try {
          profiles_or_null[tid] = forward_drizzle_v2_profile_reduce(
              pcands, accepted, im.meta, pcfg, r.confidence, fully_degraded,
              pscratch);
        } catch (const std::invalid_argument &) {
          reduce_failed = 1;
          continue;
        }
      }
      results[tid] = r;
    }
    }  // omp parallel
  } else {
    // shared_frame_rejection path: see
    // config::ReconstructionClippingConfig::shared_frame_rejection for the
    // algorithm. Pixel-major/channel-minor iteration (instead of the flat
    // tid loop above) so every channel of a pixel can reach its own
    // independent clip decision before the cross-channel consensus step
    // revises them; each channel's OWN clip pass is otherwise identical to
    // the fast path above.
    struct ChannelWork {
      std::vector<ForwardDrizzleV2RobustCandidate> cands;
      std::vector<double> sigma2s;
      std::vector<std::uint8_t> accepted;
      std::vector<ForwardDrizzleV2ProfileCandidate> pcands;
      ForwardDrizzleV2PixelResult r{};
      bool has_clip = false;  // false: early-exit path, r already final
    };
    auto finish_conf_for = [](ForwardDrizzleV2PixelResult &rr, double cb,
                              double cs, double cc) {
      if (!(cb > 0.0)) {
        rr.confidence = 0.0;
        rr.confidence_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2ConfidenceState::no_source_support);
        return;
      }
      if (cc > 0.0 && std::isfinite(cc)) {
        rr.confidence = (cs * cs) / (cs * cs + cc);
        rr.confidence_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2ConfidenceState::modeled);
        return;
      }
      rr.confidence = rr.n_eff > 0.0 ? rr.n_eff / (rr.n_eff + 1.0) : 0.0;
      rr.confidence_state = static_cast<std::uint8_t>(
          ForwardDrizzleV2ConfidenceState::fallback_n_eff);
    };

    const int omp_threads = core::omp_effective_threads(
        cpu_worker_cap(im.cfg),
        static_cast<int>(
            std::min<std::size_t>(np, static_cast<std::size_t>(1u << 30))));
#pragma omp parallel num_threads(omp_threads) \
    reduction(+ : dense, bimodal_rejected_local, bimodal_pixels_local) \
    reduction(| : reduce_failed)
    {
    std::vector<ChannelWork> chwork(static_cast<std::size_t>(nch));
    std::vector<std::uint64_t> kept_order;
    // frame_order -> (channels that rejected it, channels that saw it as a
    // clip candidate at all), rebuilt fresh per pixel.
    std::unordered_map<std::uint64_t, std::pair<int, int>> votes;
    CpuClipScratch clip_scratch;
    ForwardDrizzleV2ProfileScratch pscratch;

#pragma omp for schedule(static)
    for (std::size_t px = 0; px < np; ++px) {
    if (reduce_failed) continue;
    for (int ch = 0; ch < nch; ++ch) {
      const std::size_t tid = static_cast<std::size_t>(ch) * np + px;
      ChannelWork &cw = chwork[static_cast<std::size_t>(ch)];
      cw.has_clip = false;
      ForwardDrizzleV2PixelResult r;
      const double a_acc = im.accA[tid];
      const double b_acc = im.accB[tid];
      const double b2_acc = im.accB2[tid];
      r.contributors = im.contrib[tid];
      r.conf_degraded = im.degraded[tid];
      r.b = b_acc;
      r.n_eff = b2_acc > 0.0 ? b_acc * b_acc / b2_acc : 0.0;
      const unsigned int mask = im.supp[tid];
      r.geometry_fraction = static_cast<float>(
          static_cast<double>(std::popcount(mask & 0xFu)) / subpixels);
      r.source_fraction = static_cast<float>(
          static_cast<double>(std::popcount((mask >> 4) & 0xFu)) / subpixels);
      r.estimator_fraction = r.source_fraction;
      r.profile_fraction = r.source_fraction;
      if ((tid / np) == 0 && im.footprint[px] == im.frames && im.frames > 0)
        ++dense;

      auto finish_conf = [&](double cb, double cs, double cc) {
        if (!(cb > 0.0)) {
          r.confidence = 0.0;
          r.confidence_state = static_cast<std::uint8_t>(
              ForwardDrizzleV2ConfidenceState::no_source_support);
          return;
        }
        if (cc > 0.0 && std::isfinite(cc)) {
          r.confidence = (cs * cs) / (cs * cs + cc);
          r.confidence_state = static_cast<std::uint8_t>(
              ForwardDrizzleV2ConfidenceState::modeled);
          return;
        }
        r.confidence = r.n_eff > 0.0 ? r.n_eff / (r.n_eff + 1.0) : 0.0;
        r.confidence_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2ConfidenceState::fallback_n_eff);
      };
      auto emit_fallback_profiles = [&]() {
        if (profiles_or_null == nullptr) return;
        ForwardDrizzleV2ProfileResult pr;
        if (b_acc > 0.0) {
          const float v = static_cast<float>(a_acc / b_acc);
          const float w = static_cast<float>(b_acc);
          const float ne = static_cast<float>(r.n_eff);
          for (auto *o : {&pr.uniform, &pr.raw, &pr.fine, &pr.medium}) {
            o->value = v;
            o->weight_sum = w;
            o->n_eff = ne;
            o->support = 1;
          }
        }
        profiles_or_null[tid] = pr;
      };

      const unsigned int n_kept = im.kept[tid];
      const bool no_support = !(b_acc > 0.0);
      const bool overflow = n_kept > slots;
      const bool too_few =
          r.contributors <
              static_cast<unsigned int>(im.cfg.min_candidates) ||
          n_kept < static_cast<unsigned int>(im.cfg.min_clip_contributors);
      if (no_support || overflow || too_few) {
        if (no_support) {
          r.robust_state = static_cast<std::uint8_t>(
              ForwardDrizzleV2RobustState::no_source_support);
          finish_conf(0.0, 0.0, 0.0);
        } else {
          r.value = a_acc / b_acc;
          r.robust_state = static_cast<std::uint8_t>(
              overflow
                  ? ForwardDrizzleV2RobustState::reservoir_overflow_fallback
                  : ForwardDrizzleV2RobustState::too_few_candidates_fallback);
          finish_conf(b_acc, im.confS[tid], im.confC[tid]);
        }
        emit_fallback_profiles();
        cw.has_clip = false;
        results[tid] = r;
        continue;
      }

      cw.cands.clear();
      cw.sigma2s.clear();
      cw.pcands.clear();
      kept_order.clear();
      cw.cands.reserve(n_kept);
      cw.sigma2s.reserve(n_kept);
      kept_order.reserve(n_kept);
      for (unsigned int i = 0; i < n_kept; ++i) kept_order.push_back(i);
      std::sort(kept_order.begin(), kept_order.end(),
                [&](std::uint64_t i, std::uint64_t j) {
                  const auto &ri = im.res[tid * slots + i];
                  const auto &rj = im.res[tid * slots + j];
                  if (ri.x != rj.x) return ri.x < rj.x;
                  return ri.order < rj.order;
                });
      for (unsigned int pos = 0; pos < n_kept; ++pos) {
        const auto &rc = im.res[tid * slots + kept_order[pos]];
        ForwardDrizzleV2RobustCandidate cand;
        cand.frame_order = static_cast<std::size_t>(rc.order);
        cand.x = rc.x;
        cand.b = rc.b;
        cw.cands.push_back(cand);
        cw.sigma2s.push_back(rc.sigma2);
        if (im.cfg.emit_profiles) {
          const auto &qv = im.resq[tid * slots + kept_order[pos]];
          ForwardDrizzleV2ProfileCandidate pc;
          pc.frame_order = cand.frame_order;
          pc.x = rc.x;
          pc.b = rc.b;
          pc.q = qv.qc;
          pc.q0 = qv.q0;
          pc.q1 = qv.q1;
          pc.qa = qv.qa >= 0.0f ? static_cast<double>(qv.qa) : 1.0;
          pc.qa_has_data = qv.qa >= 0.0f;
          cw.pcands.push_back(pc);
        }
      }

      cw.accepted.assign(n_kept, std::uint8_t{1});
      {
        const auto bd = cpu_sigma_clip_passes(
            cw.cands, cw.accepted, im.cfg.robust_passes, im.cfg.sigma_low,
            im.cfg.sigma_high, im.cfg.bimodal_veto,
            im.cfg.bimodal_veto_gap_sigma, &clip_scratch);
        if (bd.bimodal_rejected > 0) {
          bimodal_rejected_local += bd.bimodal_rejected;
          ++bimodal_pixels_local;
        }
      }

      cw.r = r;
      cw.has_clip = true;
    }  // end per-channel build pass

    // Shared-frame-rejection consensus: each channel's clip pass above is
    // untouched -- this only revises which of its ALREADY-KEPT candidates
    // stay accepted, by requiring more than shared_frame_rejection_
    // consensus of the channels that had a candidate from a given frame to
    // have independently rejected it. A frame seen by only one channel at
    // this pixel is left exactly as that channel's own clip decided
    // (nothing to reach consensus with).
    if (nch > 1) {
      votes.clear();
      for (int ch = 0; ch < nch; ++ch) {
        ChannelWork &cwv = chwork[static_cast<std::size_t>(ch)];
        if (!cwv.has_clip) continue;
        for (std::size_t i = 0; i < cwv.cands.size(); ++i) {
          auto &vote = votes[cwv.cands[i].frame_order];
          ++vote.second;
          if (!cwv.accepted[i]) ++vote.first;
        }
      }
      if (!votes.empty()) {
        for (int ch = 0; ch < nch; ++ch) {
          ChannelWork &cwv = chwork[static_cast<std::size_t>(ch)];
          if (!cwv.has_clip) continue;
          for (std::size_t i = 0; i < cwv.cands.size(); ++i) {
            if (!cwv.accepted[i]) continue;  // already rejected
            const auto it = votes.find(cwv.cands[i].frame_order);
            if (it == votes.end() || it->second.second <= 1) continue;
            const double frac = static_cast<double>(it->second.first) /
                                static_cast<double>(it->second.second);
            if (frac > static_cast<double>(
                           im.cfg.shared_frame_rejection_consensus))
              cwv.accepted[i] = 0;
          }
        }
      }
    }

    for (int ch = 0; ch < nch; ++ch) {
      ChannelWork &cw = chwork[static_cast<std::size_t>(ch)];
      if (!cw.has_clip) continue;
      const std::size_t tid = static_cast<std::size_t>(ch) * np + px;
      ForwardDrizzleV2PixelResult &r = cw.r;
      const unsigned int n_kept = static_cast<unsigned int>(cw.cands.size());
      double ca = 0.0, cb = 0.0, cs = 0.0, cc = 0.0;
      for (unsigned int i = 0; i < n_kept; ++i) {
        if (!cw.accepted[i]) continue;
        ca += cw.cands[i].b * cw.cands[i].x;
        cb += cw.cands[i].b;
        const double s2v = cw.sigma2s[i];
        if (std::isfinite(s2v) && s2v > 0.0) {
          cs += cw.cands[i].b * std::sqrt(s2v);
          cc += cw.cands[i].b * cw.cands[i].b * s2v;
        }
      }
      r.value = cb > 0.0 ? ca / cb : 0.0;
      r.robust_state = static_cast<std::uint8_t>(
          ForwardDrizzleV2RobustState::primary_reservoir_sigma_clip);
      finish_conf_for(r, cb, cs, cc);

      if (profiles_or_null != nullptr) {
        const bool fully_degraded =
            r.contributors > 0 && im.degraded[tid] == r.contributors;
        try {
          profiles_or_null[tid] = forward_drizzle_v2_profile_reduce(
              cw.pcands, cw.accepted, im.meta, pcfg, r.confidence,
              fully_degraded, pscratch);
        } catch (const std::invalid_argument &) {
          reduce_failed = 1;
          break;
        }
      }
      results[tid] = r;
    }
    }  // end for px
    }  // omp parallel
  }
  if (reduce_failed) return false;
  stats_.bimodal_veto_rejected_candidates += bimodal_rejected_local;
  stats_.bimodal_veto_pixels += bimodal_pixels_local;
  if (im.cfg.full_frame_estimator) {
    // Replace the pilot-only value/profiles by the all-frame accepted sums
    // for every pixel-channel that has frozen bounds and did not take a
    // fallback. Alpha/artifact/registration factors stay pilot-derived;
    // a_separation follows the new confidence per the v2 contract.
    for (std::size_t tid = 0; tid < im.pc_elems; ++tid) {
      const CpuFullAcc &f = im.full[tid];
      ForwardDrizzleV2PixelResult &r = results[tid];
      if (f.state == 0 ||
          r.robust_state !=
              static_cast<std::uint8_t>(
                  ForwardDrizzleV2RobustState::primary_reservoir_sigma_clip))
        continue;
      if (f.state == 2) {
        r.robust_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2RobustState::degenerate_scale);
        continue;
      }
      if (!(f.cb > 0.0)) continue;
      r.value = f.ca / f.cb;
      r.robust_state = static_cast<std::uint8_t>(
          ForwardDrizzleV2RobustState::primary_reservoir_pilot_full_frame);
      r.n_eff = f.cb2 > 0.0 ? f.cb * f.cb / f.cb2 : 0.0;
      if (f.cc > 0.0 && std::isfinite(f.cc)) {
        r.confidence = (f.cs * f.cs) / (f.cs * f.cs + f.cc);
        r.confidence_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2ConfidenceState::modeled);
      } else {
        r.confidence = r.n_eff > 0.0 ? r.n_eff / (r.n_eff + 1.0) : 0.0;
        r.confidence_state = static_cast<std::uint8_t>(
            ForwardDrizzleV2ConfidenceState::fallback_n_eff);
      }
      if (profiles_or_null == nullptr) continue;
      ForwardDrizzleV2ProfileResult &pr = profiles_or_null[tid];
      ForwardDrizzleV2ProfileOutput *outs[4] = {&pr.uniform, &pr.raw,
                                                &pr.fine, &pr.medium};
      for (int k = 0; k < 4; ++k) {
        *outs[k] = ForwardDrizzleV2ProfileOutput{};
        if (!(f.w[k] > 0.0)) continue;
        outs[k]->value = static_cast<float>(f.wx[k] / f.w[k]);
        outs[k]->weight_sum = static_cast<float>(f.w[k]);
        outs[k]->n_eff = static_cast<float>(
            f.w2[k] > 0.0 ? (f.w[k] * f.w[k]) / f.w2[k] : 0.0);
        outs[k]->support = 1;
      }
      if (pcfg.emit_alpha_confidence) {
        const bool fully_degraded =
            r.contributors > 0 && im.degraded[tid] == r.contributors;
        pr.a_separation = static_cast<float>(
            fully_degraded ? 0.0 : std::clamp(r.confidence, 0.0, 1.0));
      }
    }
  }
  {
    const int pad_threads = core::omp_effective_threads(
        cpu_worker_cap(im.cfg),
        static_cast<int>(std::min<std::size_t>(
            im.pc_elems, static_cast<std::size_t>(1u << 30))));
#pragma omp parallel for schedule(static) num_threads(pad_threads)
    for (std::size_t tid = 0; tid < im.pc_elems; ++tid) {
      zero_padding(results[tid]);
      if (profiles_or_null != nullptr) zero_padding(profiles_or_null[tid]);
    }
  }
  if (dense_overlap_count != nullptr) *dense_overlap_count = dense;
  im.finalized = true;
  stats_.stream_synchronizations = 1;
  stats_.result_bytes_downloaded =
      im.pc_elems * sizeof(ForwardDrizzleV2PixelResult);
  return true;
}

}  // namespace tile_compile::reconstruction
