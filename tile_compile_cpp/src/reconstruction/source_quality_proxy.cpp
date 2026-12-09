#include "tile_compile/reconstruction/source_quality_proxy.hpp"
#include "tile_compile/core/utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace tile_compile::reconstruction {

namespace {

// cfa_channel_for_source_pixel's result depends only on (sx & 1, sy & 1) for
// a fixed (bayer, cfa_origin_x, cfa_origin_y) --- the origin only shifts
// parity, never the period. Building this 2x2 lookup once (redundant-reload
// analysis C4) instead of re-deriving it from the Bayer-offset switch every
// pixel is exact, not an approximation: it enumerates the same 4 inputs the
// per-pixel calls would ever see.
std::array<std::array<CfaChannel, 2>, 2> build_cfa_channel_2x2_lut(
    BayerPattern bayer, int cfa_origin_x, int cfa_origin_y) {
  std::array<std::array<CfaChannel, 2>, 2> lut{};
  for (int py = 0; py < 2; ++py)
    for (int px = 0; px < 2; ++px)
      lut[py][px] = cfa_channel_for_source_pixel(px, py, bayer, cfa_origin_x,
                                                  cfa_origin_y);
  return lut;
}

// Separable [1,4,6,4,1]/16 pass along one axis, clamp-to-edge boundary.
// Every output is the same double sum over the taps t = -2..2 in that order,
// then / 16 and the float cast; only the clamp is taken out of the interior
// (analysis 2026-12-08 B4), so the result is bit-identical to clamping every
// tap.
constexpr double kB3[5] = {1.0, 4.0, 6.0, 4.0, 1.0};

inline float b3_tap_sum(float a, float b, float c, float d, float e) {
  double sum = 0.0;
  sum += kB3[0] * static_cast<double>(a);
  sum += kB3[1] * static_cast<double>(b);
  sum += kB3[2] * static_cast<double>(c);
  sum += kB3[3] * static_cast<double>(d);
  sum += kB3[4] * static_cast<double>(e);
  return static_cast<float>(sum / 16.0);
}

void b3_pass_rows(const Matrix2Df &in, Matrix2Df &out) {
  const int H = static_cast<int>(in.rows());
  const int W = static_cast<int>(in.cols());
  out.resize(H, W);
  // Interior columns [2, W - 3] need no clamp; the rest clamp each tap.
  const int x_in0 = std::min(2, W);
  const int x_in1 = std::max(x_in0, W - 2);
  auto clamped = [&](const float *row, int x) {
    auto at = [&](int xx) { return row[std::clamp(xx, 0, W - 1)]; };
    return b3_tap_sum(at(x - 2), at(x - 1), at(x), at(x + 1), at(x + 2));
  };
  for (int y = 0; y < H; ++y) {
    const float *row = in.data() + static_cast<std::size_t>(y) * W;
    float *orow = out.data() + static_cast<std::size_t>(y) * W;
    for (int x = 0; x < x_in0; ++x) orow[x] = clamped(row, x);
    for (int x = x_in0; x < x_in1; ++x)
      orow[x] = b3_tap_sum(row[x - 2], row[x - 1], row[x], row[x + 1],
                           row[x + 2]);
    for (int x = x_in1; x < W; ++x) orow[x] = clamped(row, x);
  }
}

// Vertical pass; the clamp depends only on y, so the five source rows are
// chosen once per output row and the x loop runs over contiguous memory.
// `emit(y, x, blurred)` receives each output value.
template <typename Emit>
void b3_pass_cols_emit(const Matrix2Df &in, Emit &&emit) {
  const int H = static_cast<int>(in.rows());
  const int W = static_cast<int>(in.cols());
  for (int y = 0; y < H; ++y) {
    const float *r[5];
    for (int t = -2; t <= 2; ++t)
      r[t + 2] = in.data() +
                 static_cast<std::size_t>(std::clamp(y + t, 0, H - 1)) * W;
    for (int x = 0; x < W; ++x)
      emit(y, x, b3_tap_sum(r[0][x], r[1][x], r[2][x], r[3][x], r[4][x]));
  }
}

void b3_pass_cols(const Matrix2Df &in, Matrix2Df &out) {
  out.resize(in.rows(), in.cols());
  b3_pass_cols_emit(in, [&](int y, int x, float v) { out(y, x) = v; });
}

// kMadToSigma * MAD of the finite samples (reordered in place); 0 if none.
double mad_sigma_inplace(std::vector<float> &finite) {
  if (finite.empty()) return 0.0;
  const double med = tile_compile::core::median_of_or_nan_inplace(finite);
  for (float &v : finite) v = static_cast<float>(std::abs(v - med));
  const double mad = tile_compile::core::median_of_or_nan_inplace(finite);
  return tile_compile::core::kMadToSigma * mad;
}

// median_absolute_deviation_sigma(input - b3_spline_blur(input)) without the
// blurred and high-pass matrices: the vertical pass writes each finite
// float difference straight into the MAD sample vector, in the same
// row-major order (analysis 2026-12-08 B4).
double highpass_mad_sigma(const Matrix2Df &input) {
  Matrix2Df rows_pass;
  b3_pass_rows(input, rows_pass);
  std::vector<float> finite;
  finite.reserve(static_cast<size_t>(input.rows()) *
                 static_cast<size_t>(input.cols()));
  b3_pass_cols_emit(rows_pass, [&](int y, int x, float blurred) {
    const float v = input(y, x) - blurred;
    if (std::isfinite(v)) finite.push_back(v);
  });
  return mad_sigma_inplace(finite);
}

}  // namespace

Matrix2Df b3_spline_blur(const Matrix2Df &input) {
  Matrix2Df rows_pass, result;
  b3_pass_rows(input, rows_pass);
  b3_pass_cols(rows_pass, result);
  return result;
}

double median_absolute_deviation_sigma(const Matrix2Df &values) {
  std::vector<float> finite;
  finite.reserve(static_cast<size_t>(values.rows()) * static_cast<size_t>(values.cols()));
  for (int y = 0; y < values.rows(); ++y)
    for (int x = 0; x < values.cols(); ++x) {
      const float v = values(y, x);
      if (std::isfinite(v)) finite.push_back(v);
    }
  return mad_sigma_inplace(finite);
}

namespace {

// Edge-aware full-resolution green proxy at one R/B site (plan 13.2 step 3):
// prefers the neighbour-pair direction (horizontal or vertical) with the
// lower local gradient, so the proxy never interpolates across an edge.
float edge_aware_green_at(const Matrix2Df &source, int x, int y, int width, int height) {
  const bool have_w = x > 0, have_e = x < width - 1;
  const bool have_n = y > 0, have_s = y < height - 1;
  const double west = have_w ? static_cast<double>(source(y, x - 1)) : 0.0;
  const double east = have_e ? static_cast<double>(source(y, x + 1)) : 0.0;
  const double north = have_n ? static_cast<double>(source(y - 1, x)) : 0.0;
  const double south = have_s ? static_cast<double>(source(y + 1, x)) : 0.0;

  const bool horiz_ok = have_w && have_e;
  const bool vert_ok = have_n && have_s;
  const bool horiz_avail = have_w || have_e;
  const bool vert_avail = have_n || have_s;

  const double horiz_val =
      horiz_ok ? 0.5 * (west + east) : (have_w ? west : (have_e ? east : 0.0));
  const double vert_val =
      vert_ok ? 0.5 * (north + south) : (have_n ? north : (have_s ? south : 0.0));
  const double horiz_grad = horiz_ok ? std::abs(west - east) : std::numeric_limits<double>::infinity();
  const double vert_grad = vert_ok ? std::abs(north - south) : std::numeric_limits<double>::infinity();

  if (!horiz_avail && !vert_avail) return source(y, x);  // 1x1 degenerate case
  if (!vert_avail) return static_cast<float>(horiz_val);
  if (!horiz_avail) return static_cast<float>(vert_val);
  return static_cast<float>(horiz_grad <= vert_grad ? horiz_val : vert_val);
}

}  // namespace

SourceQualityProxyResult compute_source_quality_proxy_v1(const Matrix2Df &source,
                                                          ColorMode color_mode,
                                                          BayerPattern bayer_pattern,
                                                          int cfa_origin_x, int cfa_origin_y) {
  SourceQualityProxyResult result;
  const int H = static_cast<int>(source.rows());
  const int W = static_cast<int>(source.cols());

  if (color_mode == ColorMode::MONO) {
    // Plan 13.2: "MONO verwendet direkt die normalisierte L-Ebene als Proxy
    // ... ohne CFA-Interpolation."
    result.proxy_full = source;
    result.sigma_green = highpass_mad_sigma(source);
    return result;
  }

  // --- Quad-Green grid (plan 13.2 step 1) ---
  const auto cfa_lut = build_cfa_channel_2x2_lut(bayer_pattern, cfa_origin_x, cfa_origin_y);
  const int qw = W / 2, qh = H / 2;
  result.quad_width = qw;
  result.quad_height = qh;
  result.quad_green.resize(qh, qw);
  for (int qy = 0; qy < qh; ++qy) {
    for (int qx = 0; qx < qw; ++qx) {
      const int sx = qx * 2, sy = qy * 2;
      double green_sum = 0.0;
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          // sx is always even, so (sx+dx)&1 == dx (and likewise sy/dy):
          // the lookup key reduces to (dy, dx) directly.
          if (cfa_lut[dy][dx] == CfaChannel::G) {
            green_sum += source(sy + dy, sx + dx);
          }
        }
      }
      result.quad_green(qy, qx) = static_cast<float>(green_sum * 0.5);  // 0.5*(G1+G2)
    }
  }

  // --- global sigma_green (plan 13.2 step 2), on the Quad-Green grid ---
  if (qw > 0 && qh > 0) {
    result.sigma_green =
        highpass_mad_sigma(result.quad_green);
  }

  // --- full-resolution edge-aware green proxy (plan 13.2 step 3) ---
  result.proxy_full.resize(H, W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const CfaChannel c = cfa_lut[y & 1][x & 1];
      result.proxy_full(y, x) =
          (c == CfaChannel::G) ? source(y, x) : edge_aware_green_at(source, x, y, W, H);
    }
  }

  return result;
}

}  // namespace tile_compile::reconstruction
