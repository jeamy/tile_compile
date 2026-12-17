#include "tile_compile/image/hypermetric_stretch.hpp"
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace tile_compile::image {
namespace {

struct ProfileDef {
  const char *name;
  std::array<float, 3> weights;
};

std::string normalize_key(std::string s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (std::isalnum(c)) {
      out.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  return out;
}

const std::vector<ProfileDef> &profiles() {
  static const std::vector<ProfileDef> kProfiles = {
      {"rec709", {0.2126f, 0.7152f, 0.0722f}},
      {"Rec.709 (Recommended)", {0.2126f, 0.7152f, 0.0722f}},
      {"Sony IMX571 (ASI2600/QHY268)", {0.2944f, 0.5021f, 0.2035f}},
      {"Sony IMX455 (ASI6200/QHY600)", {0.2987f, 0.5001f, 0.2013f}},
      {"Sony IMX410 (ASI2400)", {0.3015f, 0.5050f, 0.1935f}},
      {"Sony IMX269 (Altair/ToupTek)", {0.3040f, 0.5010f, 0.1950f}},
      {"Sony IMX294 (ASI294)", {0.3068f, 0.5008f, 0.1925f}},
      {"Sony IMX533 (ASI533)", {0.2910f, 0.5072f, 0.2018f}},
      {"Sony IMX676 (ASI676)", {0.2880f, 0.5100f, 0.2020f}},
      {"Sony IMX585 (ASI585) - STARVIS 2", {0.3431f, 0.4822f, 0.1747f}},
      {"Sony IMX662 (ASI662) - STARVIS 2", {0.3430f, 0.4821f, 0.1749f}},
      {"Sony IMX678 (ASI678) - STARVIS 2", {0.3426f, 0.4825f, 0.1750f}},
      {"Sony IMX415 (DWARF II)", {0.2703f, 0.5405f, 0.1892f}},
      {"Sony IMX462 (ASI462)", {0.3333f, 0.4866f, 0.1801f}},
      {"Sony IMX715 (ASI715)", {0.3410f, 0.4840f, 0.1750f}},
      {"Sony IMX482 (ASI482)", {0.3150f, 0.4950f, 0.1900f}},
      {"Sony IMX183 (ASI183)", {0.2967f, 0.4983f, 0.2050f}},
      {"Sony IMX178 (ASI178)", {0.2346f, 0.5206f, 0.2448f}},
      {"Sony IMX224 (ASI224)", {0.3402f, 0.4765f, 0.1833f}},
      {"Canon EOS (Modern - 60D/600D/500D)", {0.2600f, 0.5200f, 0.2200f}},
      {"Canon EOS (Legacy - 300D/40D/20D)", {0.2450f, 0.5350f, 0.2200f}},
      {"Nikon DSLR (Modern - D5100/D7200)", {0.2650f, 0.5100f, 0.2250f}},
      {"Nikon DSLR (Legacy - D3/D300/D90)", {0.2500f, 0.5300f, 0.2200f}},
      {"Fujifilm X-Trans 5 HR", {0.2800f, 0.5100f, 0.2100f}},
      {"Panasonic MN34230 (ASI1600)", {0.2650f, 0.5250f, 0.2100f}},
      {"ZWO Seestar S50", {0.3333f, 0.4866f, 0.1801f}},
      {"ZWO Seestar S30", {0.2928f, 0.5053f, 0.2019f}},
      {"Narrowband HOO", {0.5000f, 0.2500f, 0.2500f}},
      {"Narrowband SHO", {0.3333f, 0.3400f, 0.3267f}},
  };
  return kProfiles;
}

bool mask_valid(const std::vector<uint8_t> *mask, int rows, int cols, int y,
                int x) {
  if (mask == nullptr || rows <= 0 || cols <= 0) {
    return true;
  }
  if (y < 0 || x < 0 || y >= rows || x >= cols) {
    return false;
  }
  const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(cols) +
                     static_cast<size_t>(x);
  return idx < mask->size() && (*mask)[idx] != 0;
}

float sanitize01(float v) {
  if (!std::isfinite(v)) {
    return 0.0f;
  }
  return std::clamp(v, 0.0f, 1.0f);
}

// Smooth replacement for max(v - anchor, 0): a hard clamp there means any
// pixel whose value dips even slightly below anchor in ALL THREE channels
// (ordinary background sky noise straddles it by design -- anchor IS the
// estimated black point / typical sky level) gets ra=ga=ba=0 exactly, hence
// L=0, hence the stretched luminance Ls=0 -- a pure black pixel, though its
// neighbors just above anchor stretch normally. That turns routine,
// sub-ADU-scale noise into stark black-dot speckle in the shadows/sky
// background instead of a smoothly darker pixel. This is the standard
// smooth approximation to max(d,0) (0.5*(d + sqrt(d^2 + eps^2))): equals d
// for d >> eps, eps/2 at d=0, and approaches 0 asymptotically (never
// negative) for d << -eps, removing the discontinuity at anchor while
// leaving well-above-anchor pixels (nebula, stars) unchanged. eps is tied
// to the same 0.00025 normalized-unit scale calculate_anchor_statistical_
// sample already uses as its anchor safety margin, matching this codebase's
// existing sense of "background noise scale" in this unit.
float soft_floor(float v, float anchor, float eps = 0.00025f) {
  const float d = v - anchor;
  return 0.5f * (d + std::sqrt(d * d + eps * eps));
}

// Applies a known scale (see below) and the output mask to one RGB triple; shared by the working
// image and, when present, the anchor reference (which must end up in the exact same normalized
// units for its statistics to mean anything against the working image's soft_floor anchor).
void apply_scale_and_mask_inplace(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B, float scale,
                                  const std::vector<uint8_t> *output_mask, int mask_rows,
                                  int mask_cols) {
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) {
        R(y, x) = G(y, x) = B(y, x) = 0.0f;
        continue;
      }
      R(y, x) = sanitize01(R(y, x) / scale);
      G(y, x) = sanitize01(G(y, x) / scale);
      B(y, x) = sanitize01(B(y, x) / scale);
    }
  }
}

// Returns the detected scale (1, 65535 or 2^32-1, legacy integer-range detection) so a reference
// image can be normalized with the SAME factor instead of re-detecting its own (denoising can shift
// the max pixel value enough to flip the heuristic, which would put the reference in different units
// than the working image).
float normalize_rgb_input_inplace(
    Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
    const std::vector<uint8_t> *statistics_mask,
    const std::vector<uint8_t> *output_mask, int mask_rows, int mask_cols) {
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  float max_v = 0.0f;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(statistics_mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      const float vals[3] = {R(y, x), G(y, x), B(y, x)};
      for (float v : vals) {
        if (std::isfinite(v)) {
          max_v = std::max(max_v, v);
        }
      }
    }
  }

  float scale = 1.0f;
  if (max_v > 1.1f && max_v < 100000.0f) {
    scale = 65535.0f;
  } else if (max_v >= 100000.0f) {
    scale = 4294967295.0f;
  }

  apply_scale_and_mask_inplace(R, G, B, scale, output_mask, mask_rows, mask_cols);
  return scale;
}

float percentile(std::vector<float> values, float pct) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](float v) { return !std::isfinite(v); }),
               values.end());
  if (values.empty()) {
    return 0.0f;
  }
  pct = std::clamp(pct, 0.0f, 100.0f);
  const double pos = (static_cast<double>(values.size()) - 1.0) *
                     static_cast<double>(pct) / 100.0;
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = static_cast<size_t>(std::ceil(pos));
  std::nth_element(values.begin(), values.begin() + lo, values.end());
  const float vlo = values[lo];
  if (hi == lo) {
    return vlo;
  }
  std::nth_element(values.begin(), values.begin() + hi, values.end());
  const float vhi = values[hi];
  const float t = static_cast<float>(pos - static_cast<double>(lo));
  return vlo * (1.0f - t) + vhi * t;
}

float median(std::vector<float> values) { return percentile(std::move(values), 50.0f); }

float stddev(const std::vector<float> &values, float m) {
  if (values.empty()) {
    return 0.0f;
  }
  double acc = 0.0;
  for (float v : values) {
    const double d = static_cast<double>(v) - static_cast<double>(m);
    acc += d * d;
  }
  return static_cast<float>(std::sqrt(acc / static_cast<double>(values.size())));
}

std::vector<float> sample_luminance(const Matrix2Df &R, const Matrix2Df &G,
                                    const Matrix2Df &B,
                                    const std::array<float, 3> &w,
                                    const std::vector<uint8_t> *mask,
                                    int mask_rows, int mask_cols,
                                    size_t max_samples) {
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t stride = std::max<size_t>(1, total / std::max<size_t>(1, max_samples));
  std::vector<float> out;
  out.reserve(std::min(total, max_samples));
  size_t linear = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x, ++linear) {
      if (linear % stride != 0 ||
          !mask_valid(mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      const float l = w[0] * sanitize01(R(y, x)) +
                      w[1] * sanitize01(G(y, x)) +
                      w[2] * sanitize01(B(y, x));
      out.push_back(l);
    }
  }
  return out;
}

struct RgbSample {
  std::vector<float> r;
  std::vector<float> g;
  std::vector<float> b;
};

RgbSample sample_rgb_pixels(const Matrix2Df &R, const Matrix2Df &G,
                            const Matrix2Df &B,
                            const std::vector<uint8_t> *mask, int mask_rows,
                            int mask_cols, size_t target_pixels) {
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t stride =
      std::max<size_t>(1, total / std::max<size_t>(1, target_pixels));
  RgbSample sample;
  sample.r.reserve(std::min(total, target_pixels));
  sample.g.reserve(std::min(total, target_pixels));
  sample.b.reserve(std::min(total, target_pixels));
  size_t linear = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x, ++linear) {
      if (linear % stride != 0 ||
          !mask_valid(mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      sample.r.push_back(sanitize01(R(y, x)));
      sample.g.push_back(sanitize01(G(y, x)));
      sample.b.push_back(sanitize01(B(y, x)));
    }
  }
  return sample;
}

std::vector<float> luminance_from_sample(const RgbSample &sample,
                                         const std::array<float, 3> &w) {
  const size_t n = std::min({sample.r.size(), sample.g.size(), sample.b.size()});
  std::vector<float> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    out.push_back(w[0] * sample.r[i] + w[1] * sample.g[i] + w[2] * sample.b[i]);
  }
  return out;
}

float calculate_anchor_statistical_sample(const RgbSample &sample) {
  if (sample.r.empty() || sample.g.empty() || sample.b.empty()) {
    return 0.0f;
  }
  const float floor =
      std::min({percentile(sample.r, 0.5f), percentile(sample.g, 0.5f),
                percentile(sample.b, 0.5f)});
  return std::max(0.0f, floor - 0.00025f);
}

float calculate_anchor_adaptive_luminance(std::vector<float> sample) {
  if (sample.empty()) {
    return 0.0f;
  }
  constexpr int kBins = 65536;
  std::vector<float> hist(kBins, 0.0f);
  for (float v : sample) {
    const float c = sanitize01(v);
    int idx = static_cast<int>(c * static_cast<float>(kBins));
    idx = std::clamp(idx, 0, kBins - 1);
    hist[idx] += 1.0f;
  }

  std::vector<float> smooth(kBins, 0.0f);
  constexpr int kWidth = 50;
  // NumPy parity: np.convolve(hist, ones(50)/50, mode='same').
  // For an even kernel this corresponds to full-convolution indices
  // [24, 24 + len(hist)), i.e. histogram bins [i - 25, i + 24].
  for (int i = 0; i < kBins; ++i) {
    float sum = 0.0f;
    const int begin = std::max(0, i - 25);
    const int end = std::min(kBins - 1, i + 24);
    for (int j = begin; j <= end; ++j) {
      sum += hist[j];
    }
    smooth[i] = sum / static_cast<float>(kWidth);
  }

  int search_start = 100;
  if (*std::max_element(smooth.begin(), smooth.begin() + search_start) > 0.0f) {
    search_start = 0;
  }
  auto peak_it = std::max_element(smooth.begin() + search_start, smooth.end());
  const int peak_idx = static_cast<int>(std::distance(smooth.begin(), peak_it));
  const float target = *peak_it * 0.06f;
  int anchor_idx = -1;
  for (int i = 0; i < peak_idx; ++i) {
    if (smooth[i] < target) {
      anchor_idx = i;
    }
  }
  if (anchor_idx >= 0) {
    return static_cast<float>(anchor_idx) / static_cast<float>(kBins);
  }
  return percentile(std::move(sample), 0.5f);
}

float calculate_anchor_statistical(const Matrix2Df &R, const Matrix2Df &G,
                                   const Matrix2Df &B,
                                   const std::vector<uint8_t> *mask,
                                   int mask_rows, int mask_cols) {
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t stride = std::max<size_t>(1, (total * 3u) / 500000u);
  std::vector<float> sr;
  std::vector<float> sg;
  std::vector<float> sb;
  size_t linear = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x, ++linear) {
      if (linear % stride != 0 ||
          !mask_valid(mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      sr.push_back(sanitize01(R(y, x)));
      sg.push_back(sanitize01(G(y, x)));
      sb.push_back(sanitize01(B(y, x)));
    }
  }
  const float floor =
      std::min({percentile(sr, 0.5f), percentile(sg, 0.5f), percentile(sb, 0.5f)});
  return std::max(0.0f, floor - 0.00025f);
}

float calculate_anchor_adaptive(const Matrix2Df &R, const Matrix2Df &G,
                                const Matrix2Df &B,
                                const std::array<float, 3> &w,
                                const std::vector<uint8_t> *mask,
                                int mask_rows, int mask_cols) {
  std::vector<float> sample =
      sample_luminance(R, G, B, w, mask, mask_rows, mask_cols, 2000000u);
  if (sample.empty()) {
    return 0.0f;
  }
  return calculate_anchor_adaptive_luminance(std::move(sample));
}

float estimate_star_pressure(std::vector<float> luma) {
  luma.erase(std::remove_if(luma.begin(), luma.end(),
                            [](float v) { return !std::isfinite(v) || v <= 1e-7f; }),
             luma.end());
  if (luma.size() < 100) {
    return 0.0f;
  }
  const float p999 = percentile(luma, 99.9f);
  const float p9999 = percentile(luma, 99.99f);
  const size_t bright =
      static_cast<size_t>(std::count_if(luma.begin(), luma.end(),
                                        [p999](float v) { return v > p999; }));
  const float bright_frac =
      static_cast<float>(bright) / static_cast<float>(luma.size());
  float p_term = std::clamp(p9999 / (p999 + 1e-9f), 1.0f, 5.0f);
  p_term = (p_term - 1.0f) / 4.0f;
  const float f_term = std::clamp(bright_frac * 200.0f, 0.0f, 1.0f);
  return std::clamp(0.7f * p_term + 0.3f * f_term, 0.0f, 1.0f);
}

float solve_auto_log_d(std::vector<float> valid, float target_bg, float b,
                       float star_pressure, bool ready_to_use) {
  if (valid.empty()) {
    return 2.0f;
  }
  float target = target_bg;
  float best = 2.0f;
  for (int i = 0; i < 15; ++i) {
    best = hypermetric_solve_log_d(valid, target, b);
    if (star_pressure > 0.6f) {
      target *= (1.0f - 0.15f * star_pressure);
    }
    if (!ready_to_use) {
      break;
    }
    const float D = std::pow(10.0f, best);
    std::vector<float> stretched;
    stretched.reserve(valid.size());
    for (float v : valid) {
      stretched.push_back(hypermetric_hyperbolic_stretch_value(v, D, b));
    }
    const float med = median(stretched);
    const float sd = stddev(stretched, med);
    const float min_v = *std::min_element(stretched.begin(), stretched.end());
    const float global_floor = std::max(min_v, med - 2.7f * sd);
    if (global_floor <= 0.001f) {
      break;
    }
    target -= 0.015f;
    if (target < 0.05f) {
      break;
    }
  }
  return best;
}

std::vector<float> build_auto_luma_sample(const Matrix2Df &R, const Matrix2Df &G,
                                          const Matrix2Df &B,
                                          const std::array<float, 3> &w,
                                          bool adaptive_anchor,
                                          const std::vector<uint8_t> *mask,
                                          int mask_rows, int mask_cols) {
  RgbSample sample = sample_rgb_pixels(R, G, B, mask, mask_rows, mask_cols, 100000u);
  const float anchor =
      adaptive_anchor
          ? calculate_anchor_adaptive_luminance(luminance_from_sample(sample, w))
          : calculate_anchor_statistical_sample(sample);
  const size_t n = std::min({sample.r.size(), sample.g.size(), sample.b.size()});
  std::vector<float> valid;
  valid.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const float ra = std::max(sample.r[i] - anchor, 0.0f);
    const float ga = std::max(sample.g[i] - anchor, 0.0f);
    const float ba = std::max(sample.b[i] - anchor, 0.0f);
    const float l = w[0] * ra + w[1] * ga + w[2] * ba;
    if (l > 1e-7f && std::isfinite(l)) {
      valid.push_back(l);
    }
  }
  return valid;
}

float mtf_value(float data, float m) {
  const float denom = (2.0f * m - 1.0f) * data - m;
  if (std::abs(denom) < 1e-12f) {
    return 0.0f;
  }
  const float res = ((m - 1.0f) * data) / denom;
  if (!std::isfinite(res)) {
    return res > 0.0f ? 1.0f : 0.0f;
  }
  return std::clamp(res, 0.0f, 1.0f);
}

void adaptive_output_scaling(
    Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
    const std::array<float, 3> &w, float target_bg,
    const std::vector<uint8_t> *statistics_mask,
    const std::vector<uint8_t> *output_mask, int mask_rows, int mask_cols,
    float highlight_ceiling_percentile = 100.0f,
    HyperMetricStretchDiagnostics *diag = nullptr,
    const HyperMetricDerivedParams *frozen = nullptr) {
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  constexpr float pedestal = 0.001f;

  // Channel floor + shared scale preserves the color relation while retaining
  // headroom for the MTF and soft highlight rolloff.
  auto apply_expand = [&](float floor_r, float floor_g, float floor_b,
                          float scale) {
    auto expand = [scale](float v, float floor_ch) {
      return std::clamp((v - floor_ch) * scale + pedestal, 0.0f, 1.0f);
    };
    for (int y = 0; y < rows; ++y) {
      for (int x = 0; x < cols; ++x) {
        if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) {
          R(y, x) = G(y, x) = B(y, x) = 0.0f;
          continue;
        }
        R(y, x) = expand(R(y, x), floor_r);
        G(y, x) = expand(G(y, x), floor_g);
        B(y, x) = expand(B(y, x), floor_b);
      }
    }
  };
  auto apply_mtf = [&](float m) {
    for (int y = 0; y < rows; ++y) {
      for (int x = 0; x < cols; ++x) {
        if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) {
          continue;
        }
        R(y, x) = mtf_value(R(y, x), m);
        G(y, x) = mtf_value(G(y, x), m);
        B(y, x) = mtf_value(B(y, x), m);
      }
    }
  };

  if (frozen != nullptr && frozen->output_scaling) {
    apply_expand(frozen->floor_r, frozen->floor_g, frozen->floor_b, frozen->scale);
    if (frozen->mtf_applied) apply_mtf(frozen->mtf_midtone);
    if (diag != nullptr) {
      diag->derived.output_scaling = true;
      diag->derived.floor_r = frozen->floor_r;
      diag->derived.floor_g = frozen->floor_g;
      diag->derived.floor_b = frozen->floor_b;
      diag->derived.scale = frozen->scale;
      diag->derived.mtf_applied = frozen->mtf_applied;
      diag->derived.mtf_midtone = frozen->mtf_midtone;
      diag->output_floor_margin = 0.0f;
      diag->output_margin_source = "frozen";
      diag->output_scale = frozen->scale;
      diag->output_scale_source = "frozen";
      diag->output_mtf_midtone = frozen->mtf_applied ? frozen->mtf_midtone : 0.0f;
    }
    return;
  }

  // Sample per-channel statistics for channel-specific floor computation.
  // Using a luma-based floor (with rec709 weights where G=71.5%) causes the
  // floor to exceed the B channel background, clipping B to near-zero and
  // producing a green tint. Use per-channel floors, but keep a shared robust
  // expansion span so the final output scaling does not independently
  // white-balance the channels.
  std::vector<float> sr;
  std::vector<float> sg;
  std::vector<float> sb;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t stride = std::max<size_t>(1, total / 500000u);
  size_t linear = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x, ++linear) {
      if (linear % stride != 0 ||
          !mask_valid(statistics_mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      sr.push_back(sanitize01(R(y, x)));
      sg.push_back(sanitize01(G(y, x)));
      sb.push_back(sanitize01(B(y, x)));
    }
  }
  if (sr.empty()) {
    return;
  }

  auto channel_stats = [](std::vector<float> &vals) {
    const float med = median(vals);
    const float sd = stddev(vals, med);
    const float min_v = *std::min_element(vals.begin(), vals.end());
    const float sky = percentile(vals, 20.0f);
    return std::array<float, 4>{med, sd, min_v, sky};
  };

  const auto stat_r = channel_stats(sr);
  const auto stat_g = channel_stats(sg);
  const auto stat_b = channel_stats(sb);
  // Floors anchor at each channel's own sky level (p20) minus one shared
  // gap, so sky pixels map to the same output level in all channels. A
  // per-channel sigma margin would leave a noise-proportional residual
  // pedestal (Bayer G carries ~2x the samples of R/B, hence a smaller
  // sigma), and a per-channel minimum clamp diverges the floors because
  // CFA coverage holes pull R/B minima to 0 while G's stays near the sky.
  // Both produced a magenta cast in production. Anchoring at p20 also
  // keeps the equal gap on the *sky band*: the channel histograms are
  // asymmetric, so median anchoring equalizes mid-tones but leaves the
  // visible dark sky biased.
  // The shared gap is capped by the widest channel's p20-to-min span --
  // the smallest gap that never clips a channel's own minimum. Floors may
  // go negative; that merely adds headroom below the data.
  const float shared_margin =
      2.7f * std::max({stat_r[1], stat_g[1], stat_b[1]});
  const float margin = std::min(
      shared_margin,
      std::max({stat_r[3] - stat_r[2], stat_g[3] - stat_g[2],
                stat_b[3] - stat_b[2]}));
  if (diag != nullptr) {
    diag->output_floor_margin = margin;
    diag->output_margin_source = shared_margin <= margin ? "sigma" : "minimum";
  }
  const float floor_r = stat_r[3] - margin;
  const float floor_g = stat_g[3] - margin;
  const float floor_b = stat_b[3] - margin;

  // Per-channel soft ceilings define candidate dynamic ranges. The expansion
  // uses a shared span, preventing low-dynamic-range channels from being
  // amplified with a different color scale than the others.
  const float ceil_r = percentile(sr, 99.0f);
  const float ceil_g = percentile(sg, 99.0f);
  const float ceil_b = percentile(sb, 99.0f);
  const float span_r = std::max(ceil_r - floor_r, 1e-6f);
  const float span_g = std::max(ceil_g - floor_g, 1e-6f);
  const float span_b = std::max(ceil_b - floor_b, 1e-6f);
  const float shared_span = std::max({span_r, span_g, span_b});

  // The p99 span supplies contrast, but is not a safe upper bound for an
  // extended bright core. Preserve a real highlight maximum so the following
  // MTF and soft rolloff never begin from already hard-clipped channel data.
  float max_luma = 0.0f;
  float max_r = 0.0f;
  float max_g = 0.0f;
  float max_b = 0.0f;
  int max_y = 0;
  int max_x = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(statistics_mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      const float r = sanitize01(R(y, x));
      const float g = sanitize01(G(y, x));
      const float b = sanitize01(B(y, x));
      max_r = std::max(max_r, r);
      max_g = std::max(max_g, g);
      max_b = std::max(max_b, b);
      const float luma = w[0] * r + w[1] * g + w[2] * b;
      if (luma > max_luma) {
        max_luma = luma;
        max_y = y;
        max_x = x;
      }
    }
  }

  bool physical_highlight = max_luma > 0.001f;
  if (physical_highlight) {
    float neighbor_max = 0.0f;
    int neighbors = 0;
    for (int yy = std::max(0, max_y - 1); yy <= std::min(rows - 1, max_y + 1);
         ++yy) {
      for (int xx = std::max(0, max_x - 1); xx <= std::min(cols - 1, max_x + 1);
           ++xx) {
        if ((yy == max_y && xx == max_x) ||
            !mask_valid(statistics_mask, mask_rows, mask_cols, yy, xx)) {
          continue;
        }
        neighbor_max = std::max(
            neighbor_max,
            w[0] * sanitize01(R(yy, xx)) +
                w[1] * sanitize01(G(yy, xx)) +
                w[2] * sanitize01(B(yy, xx)));
        ++neighbors;
      }
    }
    physical_highlight = neighbors == 0 || neighbor_max >= max_luma * 0.20f;
  }

  // highlight_ceiling_percentile < 100 intentionally trades the "never clip
  // the single brightest real pixel" guarantee above for more contrast: the
  // physical ceiling becomes a per-channel percentile of the sampled data
  // instead of the true max, so a small, bounded fraction of the brightest
  // pixels (stars, a compact bright core) is allowed to clip. Percentile
  // ceilings are already outlier-robust, so the single-pixel neighbour
  // check above (meant to distinguish a real highlight from a hot pixel)
  // does not apply here.
  float ceil_r_phys = max_r;
  float ceil_g_phys = max_g;
  float ceil_b_phys = max_b;
  bool use_physical_ceiling = physical_highlight;
  if (highlight_ceiling_percentile < 99.999f) {
    const float p = std::clamp(highlight_ceiling_percentile, 0.0f, 100.0f);
    ceil_r_phys = percentile(sr, p);
    ceil_g_phys = percentile(sg, p);
    ceil_b_phys = percentile(sb, p);
    use_physical_ceiling = true;
  }

  const float contrast_scale = (0.98f - pedestal) / (shared_span + 1e-9f);
  float scale = contrast_scale;
  if (use_physical_ceiling) {
    const float physical_span = std::max(
        {ceil_r_phys - floor_r, ceil_g_phys - floor_g, ceil_b_phys - floor_b,
         1e-6f});
    const float physical_scale = (0.999f - pedestal) / physical_span;
    scale = std::min(contrast_scale, physical_scale);
  }
  if (diag != nullptr) {
    diag->output_scale = scale;
    diag->output_scale_source = scale < contrast_scale ? "physical_ceiling" : "p99_span";
  }

  apply_expand(floor_r, floor_g, floor_b, scale);

  // The MTF midtone pins the background of the expanded image to target_bg.
  const std::vector<float> scaled_luma = sample_luminance(
      R, G, B, w, statistics_mask, mask_rows, mask_cols, 500000u);
  const float current_bg = median(scaled_luma);
  bool mtf_applied = false;
  float m = 0.5f;
  if (current_bg > 0.0f && current_bg < 1.0f &&
      std::abs(current_bg - target_bg) > 1e-3f) {
    const float denom =
        current_bg * (2.0f * target_bg - 1.0f) - target_bg;
    if (std::abs(denom) > 1e-9f) {
      m = (current_bg * (target_bg - 1.0f)) / denom;
      mtf_applied = true;
      apply_mtf(m);
    }
  }
  if (diag != nullptr) {
    diag->output_mtf_midtone = mtf_applied ? m : 0.0f;
    diag->derived.output_scaling = true;
    diag->derived.floor_r = floor_r;
    diag->derived.floor_g = floor_g;
    diag->derived.floor_b = floor_b;
    diag->derived.scale = scale;
    diag->derived.mtf_applied = mtf_applied;
    diag->derived.mtf_midtone = m;
  }
}

void soft_clip(Matrix2Df &M, float threshold, float rolloff) {
  for (int y = 0; y < M.rows(); ++y) {
    for (int x = 0; x < M.cols(); ++x) {
      float v = M(y, x);
      if (v > threshold) {
        const float t =
            std::clamp((v - threshold) / (1.0f - threshold + 1e-9f), 0.0f, 1.0f);
        v = threshold + (1.0f - threshold) *
                            (1.0f - std::pow(1.0f - t, rolloff));
      }
      M(y, x) = std::clamp(v, 0.0f, 1.0f);
    }
  }
}

void apply_linear_expansion(Matrix2Df &L, float factor,
                            const std::vector<uint8_t> *mask, int mask_rows,
                            int mask_cols) {
  if (factor <= 0.001f) {
    return;
  }
  factor = std::clamp(factor, 0.0f, 1.0f);
  const int rows = static_cast<int>(L.rows());
  const int cols = static_cast<int>(L.cols());

  float abs_max = 0.0f;
  int max_y = 0;
  int max_x = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      const float v = sanitize01(L(y, x));
      if (v > abs_max) {
        abs_max = v;
        max_y = y;
        max_x = x;
      }
    }
  }

  bool use_absolute_max = false;
  if (abs_max > 0.001f) {
    float max_neighbor = -std::numeric_limits<float>::infinity();
    bool has_neighbor = false;
    for (int yy = std::max(0, max_y - 1); yy <= std::min(rows - 1, max_y + 1);
         ++yy) {
      for (int xx = std::max(0, max_x - 1); xx <= std::min(cols - 1, max_x + 1);
           ++xx) {
        if ((yy == max_y && xx == max_x) ||
            !mask_valid(mask, mask_rows, mask_cols, yy, xx)) {
          continue;
        }
        const float v = sanitize01(L(yy, xx));
        if (v < abs_max) {
          max_neighbor = std::max(max_neighbor, v);
          has_neighbor = true;
        }
      }
    }
    if (has_neighbor && max_neighbor >= abs_max * 0.20f) {
      use_absolute_max = true;
    }
  }

  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t stride = std::max<size_t>(1, total / 500000u);
  std::vector<float> sample;
  sample.reserve(std::min<size_t>(total, 500000u));
  size_t linear = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x, ++linear) {
      if (linear % stride != 0 ||
          !mask_valid(mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      sample.push_back(sanitize01(L(y, x)));
    }
  }
  if (sample.empty()) {
    return;
  }
  const float low = percentile(sample, 0.001f);
  const float high =
      use_absolute_max ? abs_max : percentile(std::move(sample), 99.999f);
  if (high <= low) {
    return;
  }
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(mask, mask_rows, mask_cols, y, x)) {
        L(y, x) = 0.0f;
        continue;
      }
      const float normalized = std::clamp((L(y, x) - low) / (high - low),
                                          0.0f, 1.0f);
      L(y, x) = L(y, x) * (1.0f - factor) + normalized * factor;
    }
  }
}

/// @brief Local contrast ("clarity") boost on the near-final output.
/// @details adaptive_output_scaling above applies a single GLOBAL floor/
/// ceiling/MTF curve to hit target_bg -- verified against the linear input
/// (stacked_rgb.fits) that real dynamic range and detail exist at the
/// nebula-filament scale (tens of px) well before this stage, but a single
/// global curve compresses a wide dynamic-range target's midtones/
/// highlights together with the background lift, flattening real local
/// variation. This recovers it: blur luma at the structure scale, take the
/// high-frequency-relative-to-that-scale residual as "detail", and boost it
/// additively into all three channels (same additive-delta reconstruction
/// used throughout this codebase -- see luma_denoise.cpp -- which preserves
/// every channel DIFFERENCE exactly, only local brightness moves). Applied
/// BEFORE soft_clip so the boosted local contrast still has clean headroom
/// to round off, instead of recovering detail from an already-flattened
/// plateau.
void apply_local_contrast(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                          const HyperMetricStretchConfig::LocalContrastConfig &cfg,
                          const std::vector<uint8_t> *output_mask,
                          int mask_rows, int mask_cols,
                          const SupportMaps *support = nullptr,
                          HyperMetricStretchDiagnostics *diag = nullptr) {
  if (diag && cfg.local_noise_shrink)
    diag->local_noise_shrink_status = "local_contrast_off";
  if (!cfg.enabled || cfg.strength <= 0.0f) return;
  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  if (rows <= 0 || cols <= 0) return;

  cv::Mat Rm(rows, cols, CV_32F, R.data());
  cv::Mat Gm(rows, cols, CV_32F, G.data());
  cv::Mat Bm(rows, cols, CV_32F, B.data());
  cv::Mat Y = 0.25f * Rm + 0.5f * Gm + 0.25f * Bm;
  cv::Mat Yblur;
  const float sigma = std::max(1.0f, cfg.radius_px);
  cv::GaussianBlur(Y, Yblur, cv::Size(0, 0), sigma, sigma, cv::BORDER_REFLECT_101);
  cv::Mat detail = Y - Yblur;

  // Gate the boost spatially, not just by magnitude: a pure noise-floor
  // threshold cannot separate faint-but-real nebula gradients from
  // background noise once both have been compressed into a similar
  // amplitude range by the global tone curve above (verified on real M42
  // data -- a magnitude-only gate either left real structure unboosted or
  // let noise leak through, never both at once). Instead, detect the
  // extended-source silhouette directly (same recipe as chroma_denoise/
  // luma_denoise's extended_source_protection: heavily blur to suppress
  // point sources, threshold above sky background, keep only large
  // connected components) and boost detail only inside it, feathered at
  // the boundary. Flat sky far from any real structure is never boosted,
  // regardless of its own noise statistics.
  const float mask_blur_sigma =
      std::max(5.0f, static_cast<float>(std::min(rows, cols)) * 0.02f);
  cv::Mat Ywide;
  cv::GaussianBlur(Y, Ywide, cv::Size(0, 0), mask_blur_sigma, mask_blur_sigma,
                   cv::BORDER_REFLECT_101);
  std::vector<float> sky_sample;
  const int total = rows * cols;
  const int stride = std::max(1, total / 200000);
  sky_sample.reserve(static_cast<size_t>(total / stride) + 1);
  for (int y = 0; y < rows; ++y) {
    const float *row = Ywide.ptr<float>(y);
    for (int x = 0; x < cols; ++x) {
      const int lin = y * cols + x;
      if (lin % stride != 0) continue;
      if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) continue;
      sky_sample.push_back(row[x]);
    }
  }
  cv::Mat spatial_gate = cv::Mat::zeros(Y.size(), CV_32F);
  if (!sky_sample.empty()) {
    const float sky_med = median(sky_sample);
    std::vector<float> abs_dev;
    abs_dev.reserve(sky_sample.size());
    for (float v : sky_sample) abs_dev.push_back(std::abs(v - sky_med));
    const float sky_sigma =
        std::max(1.0e-6f, 1.4826f * median(std::move(abs_dev)));
    const float thr = sky_med + 2.0f * sky_sigma;

    cv::Mat ext;
    cv::threshold(Ywide, ext, static_cast<double>(thr), 1.0, cv::THRESH_BINARY);
    ext.convertTo(ext, CV_8U, 255.0);
    cv::Mat labels, cc_stats, centroids;
    const int n_labels = cv::connectedComponentsWithStats(ext, labels, cc_stats,
                                                           centroids, 8, CV_32S);
    const int min_area = std::max(
        64, static_cast<int>(std::ceil(4.0 * CV_PI * mask_blur_sigma * mask_blur_sigma)));
    for (int label = 1; label < n_labels; ++label) {
      if (cc_stats.at<int>(label, cv::CC_STAT_AREA) >= min_area)
        spatial_gate.setTo(1.0f, labels == label);
    }
    const float feather = std::max(5.0f, mask_blur_sigma / 2.0f);
    cv::GaussianBlur(spatial_gate, spatial_gate, cv::Size(0, 0), feather, feather,
                     cv::BORDER_REFLECT_101);
  }
  // local_noise_shrink (plan part 2, §2.2.4): soft-shrink detail by the
  // excess noise of under-covered areas over the core. Noise adds in
  // quadrature: detail carries sigma_d,core in the core and s * sigma_d,core
  // at the edge, so only sqrt(s^2 - 1) of it is excess. Pixels with s == 1
  // keep their detail exactly.
  if (cfg.local_noise_shrink) {
    const bool usable = support && support->available() &&
                        support->s.rows() == rows && support->s.cols() == cols;
    if (diag) {
      diag->local_noise_shrink_status = usable ? "no_core_sky" : "no_support";
      if (usable) {
        diag->support_source = support->source;
        diag->low_support_pixel_fraction = support->low_support_pixel_fraction;
      }
    }
    if (usable) {
      const float u_full = support->full_support_fraction;
      auto core = [&](int y, int x) {
        return mask_valid(output_mask, mask_rows, mask_cols, y, x) &&
               support->u(y, x) >= u_full;
      };
      // Sky of the unsmoothed stretched Y over the core (not the sky sigma
      // of spatial_gate, which belongs to Ywide and would let star wings in).
      std::vector<float> core_y;
      core_y.reserve(static_cast<size_t>(rows) * cols / 4);
      for (int y = 0; y < rows; ++y) {
        const float *yr = Y.ptr<float>(y);
        for (int x = 0; x < cols; ++x)
          if (core(y, x) && std::isfinite(yr[x])) core_y.push_back(yr[x]);
      }
      if (!core_y.empty()) {
        const float sky_med_y = median(core_y);
        std::vector<float> dev;
        dev.reserve(core_y.size());
        for (float v : core_y) dev.push_back(std::abs(v - sky_med_y));
        const float sky_sigma_y = 1.4826f * median(std::move(dev));
        const float sky_cut = sky_med_y + 3.0f * sky_sigma_y;
        auto collect = [&](bool use_gate) {
          std::vector<float> vals;
          for (int y = 0; y < rows; ++y) {
            const float *yr = Y.ptr<float>(y);
            const float *dr = detail.ptr<float>(y);
            const float *gr = spatial_gate.ptr<float>(y);
            for (int x = 0; x < cols; ++x) {
              if (!core(y, x) || !(yr[x] <= sky_cut) || !std::isfinite(dr[x])) continue;
              if (use_gate && !(gr[x] < 0.05f)) continue;
              vals.push_back(dr[x]);
            }
          }
          return vals;
        };
        std::vector<float> sky_detail = collect(true);
        if (sky_detail.size() < 1024) sky_detail = collect(false);
        if (sky_detail.size() >= 16) {
          const float dmed = median(sky_detail);
          for (float &v : sky_detail) v = std::abs(v - dmed);
          const float sigma_d = 1.4826f * median(std::move(sky_detail));
          if (diag) {
            diag->detail_noise_core = sigma_d;
            diag->local_noise_shrink_status = "applied";
          }
          const float k = cfg.detail_noise_k;
          for (int y = 0; y < rows; ++y) {
            float *dr = detail.ptr<float>(y);
            for (int x = 0; x < cols; ++x) {
              const float s = support->s(y, x);
              if (!(s > 1.0f)) continue;
              const float t = k * sigma_d * std::sqrt(s * s - 1.0f);
              const float a = std::abs(dr[x]) - t;
              dr[x] = a > 0.0f ? std::copysign(a, dr[x]) : 0.0f;
            }
          }
        }
      }
    }
  }

  cv::Mat delta = detail.mul(spatial_gate) * cfg.strength;
  // protect_highlights: soft-limit the positive boost to the headroom.
  if (cfg.protect_highlights) {
    for (int y = 0; y < rows; ++y) {
      float *dr = delta.ptr<float>(y);
      const float *rr = Rm.ptr<float>(y);
      const float *gr = Gm.ptr<float>(y);
      const float *br = Bm.ptr<float>(y);
      for (int x = 0; x < cols; ++x) {
        if (!(dr[x] > 0.0f)) continue;
        const float h = 1.0f - std::max(rr[x], std::max(gr[x], br[x]));
        // h * (1 - exp(-d/h)) <= d; min() keeps that under float rounding.
        dr[x] = h > 0.0f ? std::min(dr[x], h * (1.0f - std::exp(-dr[x] / h))) : 0.0f;
      }
    }
  }

  cv::Mat R_new = Rm + delta;
  cv::Mat G_new = Gm + delta;
  cv::Mat B_new = Bm + delta;
  cv::min(R_new, 1.0f, R_new);
  cv::max(R_new, 0.0f, R_new);
  cv::min(G_new, 1.0f, G_new);
  cv::max(G_new, 0.0f, G_new);
  cv::min(B_new, 1.0f, B_new);
  cv::max(B_new, 0.0f, B_new);

  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) {
        R_new.at<float>(y, x) = Rm.at<float>(y, x);
        G_new.at<float>(y, x) = Gm.at<float>(y, x);
        B_new.at<float>(y, x) = Bm.at<float>(y, x);
      }
    }
  }
  R_new.copyTo(Rm);
  G_new.copyTo(Gm);
  B_new.copyTo(Bm);
}

} // namespace

std::array<float, 3> hypermetric_profile_weights(
    const std::string &profile, const std::string &fallback_profile,
    std::string *resolved_profile, std::string *profile_source) {
  const std::string key = normalize_key(profile == "auto" ? fallback_profile : profile);
  for (const auto &p : profiles()) {
    if (normalize_key(p.name) == key) {
      if (resolved_profile != nullptr) {
        *resolved_profile = p.name;
      }
      if (profile_source != nullptr) {
        *profile_source = profile == "auto" ? "fallback" : "configured";
      }
      return p.weights;
    }
  }
  if (resolved_profile != nullptr) {
    *resolved_profile = "rec709";
  }
  if (profile_source != nullptr) {
    *profile_source = "fallback";
  }
  return {0.2126f, 0.7152f, 0.0722f};
}

float hypermetric_hyperbolic_stretch_value(float value, float D, float b,
                                           float SP) {
  D = std::max(D, 0.1f);
  b = std::max(b, 0.1f);
  const float term1 = std::asinh(D * (value - SP) + b);
  const float term2 = std::asinh(b);
  float norm = std::asinh(D * (1.0f - SP) + b) - term2;
  if (std::abs(norm) < 1e-12f) {
    norm = 1e-6f;
  }
  return (term1 - term2) / norm;
}

float hypermetric_solve_log_d(std::vector<float> luma_sample,
                              float target_median, float b) {
  luma_sample.erase(
      std::remove_if(luma_sample.begin(), luma_sample.end(),
                     [](float v) { return !std::isfinite(v) || v <= 0.0f; }),
      luma_sample.end());
  if (luma_sample.empty()) {
    return 2.0f;
  }
  const float median_in = median(std::move(luma_sample));
  if (median_in < 1e-9f) {
    return 2.0f;
  }
  float low = 0.0f;
  float high = 7.0f;
  float best = 2.0f;
  for (int i = 0; i < 40; ++i) {
    const float mid = (low + high) * 0.5f;
    const float val =
        hypermetric_hyperbolic_stretch_value(median_in, std::pow(10.0f, mid), b);
    best = mid;
    if (std::abs(val - target_median) < 0.0001f) {
      break;
    }
    if (val < target_median) {
      low = mid;
    } else {
      high = mid;
    }
  }
  return best;
}

HyperMetricStretchDiagnostics run_hypermetric_stretch_rgb(
    Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
    const HyperMetricStretchConfig &cfg,
    const std::vector<uint8_t> *statistics_mask, int mask_rows, int mask_cols,
    const std::vector<uint8_t> *output_mask,
    const HyperMetricDerivedParams *frozen,
    const SupportMaps *support) {
  HyperMetricStretchDiagnostics diag;
  if (frozen != nullptr && !frozen->valid) frozen = nullptr;
  diag.params_source = frozen != nullptr ? "frozen" : "image";
  diag.target_bg = cfg.target_bg;
  diag.protect_b = cfg.protect_b;
  diag.convergence_power = cfg.convergence_power;
  diag.linear_expansion = cfg.linear_expansion;
  diag.highlight_ceiling_percentile = cfg.highlight_ceiling_percentile;

  if (R.rows() <= 0 || R.cols() <= 0 || G.rows() != R.rows() ||
      B.rows() != R.rows() || G.cols() != R.cols() || B.cols() != R.cols()) {
    diag.status = "error";
    diag.error_message = "RGB dimensions mismatch";
    return diag;
  }
  const size_t mask_size =
      static_cast<size_t>(R.rows()) * static_cast<size_t>(R.cols());
  if (statistics_mask != nullptr &&
      (mask_rows != R.rows() || mask_cols != R.cols() ||
       statistics_mask->size() != mask_size)) {
    diag.status = "error";
    diag.error_message = "statistics mask dimensions mismatch";
    return diag;
  }
  if (output_mask != nullptr &&
      (mask_rows != R.rows() || mask_cols != R.cols() ||
       output_mask->size() != mask_size)) {
    diag.status = "error";
    diag.error_message = "output mask dimensions mismatch";
    return diag;
  }
  if (output_mask == nullptr) {
    output_mask = statistics_mask;
  }

  // A frozen input scale keeps both images in the same units: denoising can
  // move the brightest pixel enough to flip the legacy-range heuristic.
  float input_scale = 1.0f;
  if (frozen != nullptr) {
    input_scale = frozen->input_scale;
    apply_scale_and_mask_inplace(R, G, B, input_scale, output_mask, mask_rows,
                                 mask_cols);
  } else {
    input_scale = normalize_rgb_input_inplace(R, G, B, statistics_mask,
                                              output_mask, mask_rows, mask_cols);
  }
  diag.derived.input_scale = input_scale;

  std::string resolved_profile;
  std::string profile_source;
  const std::array<float, 3> w = hypermetric_profile_weights(
      cfg.sensor_profile, cfg.fallback_profile, &resolved_profile, &profile_source);
  diag.profile = resolved_profile;
  diag.profile_source = profile_source;
  diag.weights_r = w[0];
  diag.weights_g = w[1];
  diag.weights_b = w[2];

  diag.anchor =
      frozen != nullptr ? frozen->anchor
      : cfg.adaptive_anchor
          ? calculate_anchor_adaptive(R, G, B, w, statistics_mask, mask_rows, mask_cols)
          : calculate_anchor_statistical(R, G, B, statistics_mask, mask_rows, mask_cols);
  diag.derived.anchor = diag.anchor;

  const int rows = static_cast<int>(R.rows());
  const int cols = static_cast<int>(R.cols());
  Matrix2Df L(rows, cols);
  std::vector<float> valid_luma;
  valid_luma.reserve(std::min<size_t>(static_cast<size_t>(rows) *
                                          static_cast<size_t>(cols),
                                      500000u));
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t stride = std::max<size_t>(1, total / 500000u);
  size_t linear = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x, ++linear) {
      if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) {
        L(y, x) = 0.0f;
        continue;
      }
      const float ra = soft_floor(sanitize01(R(y, x)), diag.anchor);
      const float ga = soft_floor(sanitize01(G(y, x)), diag.anchor);
      const float ba = soft_floor(sanitize01(B(y, x)), diag.anchor);
      const float l = w[0] * ra + w[1] * ga + w[2] * ba;
      L(y, x) = l;
      if (linear % stride == 0 && l > 1e-7f &&
          mask_valid(statistics_mask, mask_rows, mask_cols, y, x)) {
        valid_luma.push_back(l);
      }
    }
  }

  diag.star_pressure =
      frozen != nullptr ? frozen->star_pressure : estimate_star_pressure(valid_luma);
  diag.derived.star_pressure = diag.star_pressure;
  float target_bg = cfg.target_bg;
  target_bg = std::clamp(target_bg, 0.05f, 0.50f);
  diag.target_bg = target_bg;

  if (frozen != nullptr) {
    diag.log_d = frozen->log_d;
  } else {
    std::vector<float> auto_luma;
    if (cfg.log_d_mode != "fixed") {
      auto_luma = build_auto_luma_sample(R, G, B, w, cfg.adaptive_anchor,
                                         statistics_mask, mask_rows, mask_cols);
    }
    diag.log_d = cfg.log_d_mode == "fixed"
                     ? std::clamp(cfg.fixed_log_d, 0.0f, 7.0f)
                     : solve_auto_log_d(std::move(auto_luma), target_bg,
                                        cfg.protect_b, diag.star_pressure,
                                        cfg.mode == "ready_to_use");
  }
  diag.derived.log_d = diag.log_d;

  float strategy = cfg.fixed_color_strategy;
  if (cfg.color_strategy == "auto") {
    strategy = cfg.fixed_color_strategy;
  }
  strategy = std::clamp(strategy, -1.0f, 1.0f);
  diag.color_strategy = strategy;
  float color_grip = cfg.color_grip;
  float shadow_conv = cfg.shadow_convergence;
  if (cfg.mode == "ready_to_use") {
    if (strategy < 0.0f) {
      shadow_conv = std::abs(strategy) * 3.0f;
      color_grip = 1.0f;
    } else {
      color_grip = 1.0f - strategy * 0.6f;
      shadow_conv = 0.0f;
    }
  }
  color_grip = std::clamp(color_grip, 0.0f, 1.0f);
  shadow_conv = std::max(0.0f, shadow_conv);
  diag.color_grip = color_grip;
  diag.shadow_convergence = shadow_conv;

  const float D = std::pow(10.0f, diag.log_d);
  // Per-call constants of hypermetric_hyperbolic_stretch_value(., D, b, 0):
  // the asinh(b) and normaliser terms depend only on (D, b). Evaluating them
  // once and keeping (term1 - term2) / norm per pixel reproduces the
  // function value exactly.
  const float hs_D = std::max(D, 0.1f);
  const float hs_b = std::max(cfg.protect_b, 0.1f);
  const float hs_term2 = std::asinh(hs_b);
  float hs_norm = std::asinh(hs_D * (1.0f - 0.0f) + hs_b) - hs_term2;
  if (std::abs(hs_norm) < 1e-12f) hs_norm = 1e-6f;
  auto stretch_fast = [&](float value) -> float {
    const float term1 = std::asinh(hs_D * (value - 0.0f) + hs_b);
    return (term1 - hs_term2) / hs_norm;
  };
  Matrix2Df Ls(rows, cols);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      Ls(y, x) = std::clamp(stretch_fast(L(y, x)), 0.0f, 1.0f);
    }
  }
  if (cfg.mode != "ready_to_use" && cfg.linear_expansion > 0.001f) {
    apply_linear_expansion(Ls, cfg.linear_expansion, output_mask, mask_rows,
                           mask_cols);
  }

#pragma omp parallel for schedule(static)
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(output_mask, mask_rows, mask_cols, y, x)) {
        R(y, x) = G(y, x) = B(y, x) = 0.0f;
        continue;
      }
      const float ra = soft_floor(sanitize01(R(y, x)), diag.anchor);
      const float ga = soft_floor(sanitize01(G(y, x)), diag.anchor);
      const float ba = soft_floor(sanitize01(B(y, x)), diag.anchor);
      const float safe_l = L(y, x) + 1e-9f;
      const float k = std::pow(Ls(y, x), cfg.convergence_power);
      float rf = (ra / safe_l) * (1.0f - k) + k;
      float gf = (ga / safe_l) * (1.0f - k) + k;
      float bf = (ba / safe_l) * (1.0f - k) + k;
      float rv = Ls(y, x) * rf;
      float gv = Ls(y, x) * gf;
      float bv = Ls(y, x) * bf;

      if (color_grip < 1.0f || shadow_conv > 0.01f) {
        const float scalar_r = std::clamp(stretch_fast(ra), 0.0f, 1.0f);
        const float scalar_g = std::clamp(stretch_fast(ga), 0.0f, 1.0f);
        const float scalar_b = std::clamp(stretch_fast(ba), 0.0f, 1.0f);
        float grip = color_grip;
        if (shadow_conv > 0.01f) {
          grip *= std::pow(Ls(y, x), shadow_conv);
        }
        rv = rv * grip + scalar_r * (1.0f - grip);
        gv = gv * grip + scalar_g * (1.0f - grip);
        bv = bv * grip + scalar_b * (1.0f - grip);
      }

      R(y, x) = std::clamp(rv * 0.995f + 0.005f, 0.0f, 1.0f);
      G(y, x) = std::clamp(gv * 0.995f + 0.005f, 0.0f, 1.0f);
      B(y, x) = std::clamp(bv * 0.995f + 0.005f, 0.0f, 1.0f);
    }
  }

  if (cfg.mode == "ready_to_use") {
    adaptive_output_scaling(R, G, B, w, target_bg, statistics_mask,
                            output_mask, mask_rows, mask_cols,
                            cfg.highlight_ceiling_percentile, &diag, frozen);
    apply_local_contrast(R, G, B, cfg.local_contrast, output_mask, mask_rows,
                         mask_cols, support, &diag);
    soft_clip(R, 0.98f, 2.0f);
    soft_clip(G, 0.98f, 2.0f);
    soft_clip(B, 0.98f, 2.0f);
  }

  size_t valid_px = 0;
  size_t black = 0;
  size_t white = 0;
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      if (!mask_valid(statistics_mask, mask_rows, mask_cols, y, x)) {
        continue;
      }
      ++valid_px;
      if (R(y, x) <= 1e-7f || G(y, x) <= 1e-7f || B(y, x) <= 1e-7f) {
        ++black;
      }
      if (R(y, x) >= 1.0f - 1e-7f || G(y, x) >= 1.0f - 1e-7f ||
          B(y, x) >= 1.0f - 1e-7f) {
        ++white;
      }
    }
  }
  if (valid_px > 0) {
    diag.black_clip_percent = 100.0f * static_cast<float>(black) /
                              static_cast<float>(valid_px);
    diag.white_clip_percent = 100.0f * static_cast<float>(white) /
                              static_cast<float>(valid_px);
  }
  diag.success = true;
  diag.derived.valid = true;
  diag.status = "ok";
  return diag;
}

} // namespace tile_compile::image
