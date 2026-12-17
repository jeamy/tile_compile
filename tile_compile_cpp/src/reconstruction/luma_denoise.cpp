#include "tile_compile/reconstruction/luma_denoise.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/metrics/psf_fit.hpp"
#include "denoise_common.hpp"
#include "tile_compile/image/support_maps.hpp"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tile_compile::reconstruction {
namespace {
using namespace denoise_detail;

using tile_compile::image::sky_noise_scale;

/// @brief Local background for the star cut: a morphological opening.
/// @details Opening with a square of side 2r+1 removes every source that the
/// square does not fit into (stars up to that size) and keeps what is broader
/// (nebula and galaxy cores, gradients). The input is smoothed lightly first
/// so that the opening's minimum is not taken from single noise pixels, and
/// the result is smoothed at r/2 to remove the blocks the square leaves.
/// Invalid pixels take the valid median so they neither erode nor dilate
/// into the valid area.
cv::Mat star_local_background(const cv::Mat& y, const cv::Mat& valid, int r) {
  cv::Mat src = masked_gaussian_blur(y, valid, 1.0);
  src.setTo(percentile_from_mat(y, 50.0f, valid), valid == 0);
  const int k = 2 * r + 1;
  const cv::Mat ker = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k));
  cv::Mat bg;
  cv::morphologyEx(src, bg, cv::MORPH_OPEN, ker, cv::Point(-1, -1), 1,
                   cv::BORDER_REPLICATE);
  const double s = std::max(1.0, 0.5 * r);
  cv::GaussianBlur(bg, bg, cv::Size(0, 0), s, s, cv::BORDER_REFLECT_101);
  return bg;
}

/// @brief Fills the holes of a binary mask (CV_32F, 0/1) up to `max_area`
/// pixels. A star whose flat core is wider than the opening of
/// star_local_background counts as background inside and leaves only a ring
/// in the local cut; filling closes it.
void fill_small_holes(cv::Mat& mask, double max_area) {
  cv::Mat holes;
  cv::compare(mask, 0.5f, holes, cv::CMP_LT); // 255 where not star
  cv::Mat labels, comp, centroids;
  const int n = cv::connectedComponentsWithStats(holes, labels, comp, centroids,
                                                 4, CV_32S);
  std::vector<std::uint8_t> fill(static_cast<size_t>(n), 0);
  for (int i = 1; i < n; ++i) {
    const int x = comp.at<int>(i, cv::CC_STAT_LEFT);
    const int y = comp.at<int>(i, cv::CC_STAT_TOP);
    const int w = comp.at<int>(i, cv::CC_STAT_WIDTH);
    const int h = comp.at<int>(i, cv::CC_STAT_HEIGHT);
    const bool touches_border =
        x == 0 || y == 0 || x + w == mask.cols || y + h == mask.rows;
    fill[i] = !touches_border && comp.at<int>(i, cv::CC_STAT_AREA) <= max_area;
  }
  for (int row = 0; row < mask.rows; ++row) {
    const int* lr = labels.ptr<int>(row);
    float* mr = mask.ptr<float>(row);
    for (int col = 0; col < mask.cols; ++col)
      if (fill[lr[col]]) mr[col] = 1.0f;
  }
}

/// @brief Builds the star/structure protection mask for luma denoise.
/// @details Mirrors chroma_denoise's build_protection_mask (star_protection
/// + structure_protection only. Broad smooth emission remains in the final
/// low-pass remainder of the fixed multiscale decomposition; fine extended
/// detail is protected only when its gradient is significant above the local
/// noise floor. There is no background-bias subtraction in the luma path.
/// The edge pass of noise_source "effective_support" (plan part 2, §2.2.3):
/// thresholds are taken as in "global" and only then applied to the signal
/// divided by `s`; where s == 1 the raw star mask is that of the global run.
struct EdgeScale {
  const cv::Mat* s = nullptr;            // CV_32F, >= 1, exactly 1 in the core
  const cv::Mat* stars_global = nullptr; // global raw star mask after fill_small_holes
};

cv::Mat build_protection_mask(const cv::Mat& y,
                              const cv::Mat& valid,
                              const config::LumaDenoiseConfig& cfg,
                              const cv::Mat& noise_scale,
                              LumaDenoiseStats* stats,
                              LumaDenoiseDiagnostics* diagnostics,
                              const EdgeScale* edge = nullptr,
                              cv::Mat* raw_stars_out = nullptr) {
  cv::Mat mask = cv::Mat::zeros(y.size(), CV_32F);
  const double pixels = static_cast<double>(cv::countNonZero(valid));

  if (cfg.star_protection.enabled) {
    // The cut is made against a background: image-wide (sky median) by
    // default, or local (local_background_px > 0) so that a bright smooth
    // nebula or galaxy core, which clears the image-wide cut by its own
    // brightness, is not taken for a star.
    const float sigma = robust_sigma_mad_from_mat(y, valid);
    const float sky_median = percentile_from_mat(y, 50.0f, valid);
    const float thr = sky_median + cfg.star_protection.threshold_sigma *
                                      (sigma + 1.0e-6f);
    cv::Mat stars;
    const int r = cfg.star_protection.local_background_px;
    if (r <= 0) {
      cv::threshold(y, stars, thr, 1.0, cv::THRESH_BINARY);
    } else {
      // The local cut: threshold_sigma above an opening, against the local
      // noise, so that a noisier stretch (a stack edge with less coverage)
      // does not turn into stars.
      cv::Mat detect = y - star_local_background(y, valid, r);
      if (edge) {
        // Level and noise of the cut before the division by s; the core
        // (s == 1) then takes the global run's mask, so fill_small_holes,
        // which is not local, cannot carry an edge change into the core.
        const float s_loc = robust_sigma_mad_from_mat(detect, valid);
        const float level = percentile_from_mat(detect, 50.0f, valid);
        cv::Mat scaled;
        cv::divide(detect, *edge->s, scaled);
        cv::threshold(scaled, stars,
                      level + cfg.star_protection.threshold_sigma * (s_loc + 1.0e-6f),
                      1.0, cv::THRESH_BINARY);
        stars.setTo(0.0f, valid == 0);
        fill_small_holes(stars, static_cast<double>(6 * r + 1) * (6 * r + 1));
        edge->stars_global->copyTo(stars, *edge->s == 1.0f);
      } else {
        cv::Mat scale = noise_scale;
        if (scale.empty())
          scale = sky_noise_scale(y, valid);
        if (!scale.empty()) cv::divide(detect, scale, detect);
        const float s_loc = robust_sigma_mad_from_mat(detect, valid);
        const float level = percentile_from_mat(detect, 50.0f, valid);
        cv::threshold(detect, stars,
                      level + cfg.star_protection.threshold_sigma * (s_loc + 1.0e-6f),
                      1.0, cv::THRESH_BINARY);
        stars.setTo(0.0f, valid == 0);
        fill_small_holes(stars, static_cast<double>(6 * r + 1) * (6 * r + 1));
      }
    }
    if (raw_stars_out) *raw_stars_out = stars.clone();
    stars.convertTo(stars, CV_32F);
    stars.setTo(0.0f, valid == 0);
    if (cfg.star_protection.dilate_px > 0) {
      const int k = std::max(1, cfg.star_protection.dilate_px * 2 + 1);
      cv::Mat ker = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
      cv::dilate(stars, stars, ker);
    }
    if (stats && pixels > 0.0)
      stats->star_protected_fraction = cv::countNonZero(stars > 0.5f) / pixels;
    // Own-scale feather -- see chroma_denoise.cpp's build_protection_mask
    // for why a fixed narrow blur turns the mask boundary into a visible
    // ring, and why the feather must track this component's own dilation
    // radius rather than a combined-mask constant.
    {
      const float star_feather = std::max(
          1.0f, static_cast<float>(cfg.star_protection.dilate_px) / 3.0f);
      cv::GaussianBlur(stars, stars, cv::Size(0, 0), star_feather, star_feather,
                       cv::BORDER_REFLECT_101);
    }
    if (diagnostics) copy_to_matrix(stars, diagnostics->star_mask);
    cv::max(mask, stars, mask);
  }

  if (cfg.structure_protection.enabled) {
    cv::Mat gx, gy, mag;
    const cv::Mat y_grad = masked_gaussian_blur(y, valid, 0.5);
    cv::Sobel(y_grad, gx, CV_32F, 1, 0, 3);
    cv::Sobel(y_grad, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, mag);
    // A gradient is significant against its own neighbourhood's noise: with
    // an image-wide threshold a noisier region would be protected wholesale
    // and left undenoised.
    if (!edge && !noise_scale.empty()) cv::divide(mag, noise_scale, mag);
    const float med = percentile_from_mat(mag, 50.0f, valid);
    const float sig = robust_sigma_mad_from_mat(cv::abs(mag - med), valid);
    const float p = std::max(
        percentile_from_mat(mag, cfg.structure_protection.gradient_percentile,
                            valid),
        med + 3.0f * sig);
    // The edge pass takes p from the unscaled gradient (as "global") and
    // only then divides by s, so that the noisier edge neither shifts p into
    // the core nor is protected wholesale.
    if (edge) cv::divide(mag, *edge->s, mag);
    cv::Mat structures;
    cv::threshold(mag, structures, p, 1.0, cv::THRESH_BINARY);
    structures.convertTo(structures, CV_32F);
    structures.setTo(0.0f, valid == 0);
    if (stats && pixels > 0.0)
      stats->structure_protected_fraction =
          cv::countNonZero(structures > 0.5f) / pixels;
    // Own-scale feather -- see chroma_denoise.cpp's build_protection_mask
    // for why this component was left as a hard per-pixel threshold and why
    // that matters here (it catches scattered single/few-pixel gradient
    // spikes, real edges and noise both).
    cv::GaussianBlur(structures, structures, cv::Size(0, 0), 2.0f, 2.0f,
                     cv::BORDER_REFLECT_101);
    if (diagnostics)
      copy_to_matrix(structures, diagnostics->structure_mask);
    cv::max(mask, structures, mask);
  }

  if (cfg.extended_source_protection.enabled) {
    // Heavily blur Y to suppress point sources; only extended smooth
    // emission survives at this scale (sigma ~= 2% of image short axis).
    // Mirrors chroma_denoise's build_protection_mask extended_source_
    // protection block -- see there for the reasoning on each step.
    const float blur_sigma = std::max(
        5.0f, static_cast<float>(std::min(y.rows, y.cols)) * 0.02f);
    cv::Mat y_smooth = masked_gaussian_blur(y, valid, blur_sigma);

    const float sky_med = percentile_from_mat(y_smooth, 50.0f, valid);
    std::vector<float> sky_vals;
    sky_vals.reserve(static_cast<size_t>(y_smooth.total()));
    for (int row = 0; row < y_smooth.rows; ++row) {
      const float* ptr = y_smooth.ptr<float>(row);
      for (int col = 0; col < y_smooth.cols; ++col)
        if (valid.at<std::uint8_t>(row, col) != 0 && std::isfinite(ptr[col]))
          sky_vals.push_back(ptr[col]);
    }
    const float sky_sigma = tile_compile::core::robust_sigma_mad(sky_vals);
    const float thr =
        sky_med + cfg.extended_source_protection.luma_sigma * sky_sigma;

    cv::Mat ext_src;
    cv::threshold(y_smooth, ext_src, static_cast<double>(thr), 1.0,
                  cv::THRESH_BINARY);
    ext_src.convertTo(ext_src, CV_32F);
    ext_src.setTo(0.0f, valid == 0);
    // A large Gaussian turns bright stars into smooth islands as well; keep
    // only connected regions whose area is large at the detection scale so
    // compact sources stay covered by star_protection instead of inflating
    // this mask into broad stellar discs.
    cv::Mat labels, cc_stats, centroids;
    cv::Mat ext_u8;
    ext_src.convertTo(ext_u8, CV_8U, 255.0);
    const int n_labels = cv::connectedComponentsWithStats(
        ext_u8, labels, cc_stats, centroids, 8, CV_32S);
    cv::Mat extended_only = cv::Mat::zeros(ext_src.size(), CV_32F);
    const int min_component_area = std::max(
        64, static_cast<int>(std::ceil(4.0 * CV_PI * blur_sigma * blur_sigma)));
    // Keep table + one pass over the label image instead of one full-frame
    // setTo(labels == label) per component (O(labels x N)).
    std::vector<std::uint8_t> keep_label(static_cast<std::size_t>(n_labels), 0u);
    for (int label = 1; label < n_labels; ++label) {
      if (cc_stats.at<int>(label, cv::CC_STAT_AREA) >= min_component_area)
          keep_label[static_cast<std::size_t>(label)] = 1u;
    }
    for (int y = 0; y < labels.rows; ++y) {
      const int* lrow = labels.ptr<int>(y);
      float* orow = extended_only.ptr<float>(y);
      for (int x = 0; x < labels.cols; ++x)
          if (keep_label[static_cast<std::size_t>(lrow[x])]) orow[x] = 1.0f;
    }
    ext_src = extended_only;
    if (stats) {
      stats->extended_source_sky_median = sky_med;
      stats->extended_source_sky_sigma = sky_sigma;
      stats->extended_source_threshold = thr;
      if (pixels > 0.0)
        stats->extended_source_raw_fraction =
            cv::countNonZero(ext_src > 0.5f) / pixels;
    }
    if (cfg.extended_source_protection.dilate_px > 0) {
      const int k = std::max(1, cfg.extended_source_protection.dilate_px * 2 + 1);
      cv::Mat ker = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
      cv::dilate(ext_src, ext_src, ker);
    }
    if (stats && pixels > 0.0)
      stats->extended_source_protected_fraction =
          cv::countNonZero(ext_src > 0.5f) / pixels;
    {
      const float ext_feather = std::max(
          1.0f,
          static_cast<float>(cfg.extended_source_protection.dilate_px) / 3.0f);
      cv::GaussianBlur(ext_src, ext_src, cv::Size(0, 0), ext_feather,
                       ext_feather, cv::BORDER_REFLECT_101);
    }
    if (diagnostics) copy_to_matrix(ext_src, diagnostics->extended_source_mask);
    cv::max(mask, ext_src, mask);
  }

  // Final small anti-aliasing pass (star_protection is already feathered at
  // its own scale above; this only smooths the max() seam with
  // structure_protection).
  cv::GaussianBlur(mask, mask, cv::Size(0, 0), 1.0, 1.0, cv::BORDER_REFLECT_101);
  cv::min(mask, 1.0, mask);
  cv::max(mask, 0.0, mask);
  mask.setTo(0.0f, valid == 0);
  if (stats && pixels > 0.0) {
    stats->combined_protected_fraction = cv::countNonZero(mask > 0.5f) / pixels;
    stats->mean_protection = cv::mean(mask, valid)[0];
  }
  if (diagnostics) copy_to_matrix(mask, diagnostics->combined_mask);
  return mask;
}

/// @brief Multi-level Gaussian-pyramid soft-threshold wavelet denoise.
/// @details Identical structure to chroma_denoise's chroma_wavelet stage,
/// applied here to luma instead of a chroma plane.
void denoise_luma_plane_inplace(cv::Mat& y,
                                const config::LumaDenoiseConfig::WaveletConfig& cfg,
                                const cv::Mat& valid, const cv::Mat& protect,
                                const cv::Mat& noise_scale,
                                const cv::Mat* sigma_mask = nullptr) {
  if (!cfg.enabled) return;
  cv::Mat approximation = y.clone();
  std::vector<cv::Mat> details;
  const int levels = std::max(1, cfg.levels);
  for (int lvl = 0; lvl < levels; ++lvl) {
    const double sigma = std::pow(2.0, static_cast<double>(lvl)) * 0.75;
    cv::Mat low;
    low = masked_gaussian_blur(approximation, valid, sigma);
    details.push_back(approximation - low);
    approximation = low;
  }
  cv::Mat noise_mask;
  if (sigma_mask) {
    noise_mask = *sigma_mask;
  } else {
    noise_mask = valid.clone();
    if (!protect.empty()) noise_mask.setTo(0, protect > 0.1f);
  }
  cv::Mat reconstructed = approximation;
  for (cv::Mat& detail : details) {
    const float sigma_n = robust_sigma_mad_from_mat(detail, noise_mask);
    const float tau = cfg.threshold_scale * sigma_n;
    cv::Mat ratio;
    cv::divide(tau, cv::abs(detail) + 1.0e-12f, ratio);
    if (!noise_scale.empty()) ratio = ratio.mul(noise_scale);
    cv::pow(ratio, cfg.soft_k, ratio);
    cv::Mat gain = 1.0f - ratio;
    cv::max(gain, 0.0f, gain);
    if (cfg.boost > 0.0f) {
      // Only coefficients clearly above the noise floor (>= 2*tau) get any
      // extra amplification; the ramp is 0 at 2*tau, reaching cfg.boost as
      // |detail| grows well past it -- coefficients near tau stay at the
      // plain denoised gain above, never boosted.
      cv::Mat boost_ratio;
      cv::divide(2.0f * tau, cv::abs(detail) + 1.0e-12f, boost_ratio);
      if (!noise_scale.empty()) boost_ratio = boost_ratio.mul(noise_scale);
      cv::Mat extra = 1.0f - boost_ratio;
      cv::max(extra, 0.0f, extra);
      gain += extra * cfg.boost;
    }
    reconstructed += detail.mul(gain);
  }
  y = reconstructed;
}

/// @brief Edge-preserving bilateral smoothing, applied after the wavelet
/// stage. Identical structure to chroma_denoise's chroma_bilateral, applied
/// here to luma instead of a chroma plane.
void denoise_luma_bilateral_inplace(
    cv::Mat& y, const config::LumaDenoiseConfig::BilateralConfig& cfg,
    const cv::Mat& valid, const cv::Mat& protect,
    const cv::Mat* sigma_mask = nullptr, float fixed_sigma_noise = -1.0f,
    float* sigma_noise_used = nullptr) {
  if (!cfg.enabled) return;
  cv::Mat noise_mask;
  if (sigma_mask) {
    noise_mask = *sigma_mask;
  } else {
    noise_mask = valid.clone();
    if (!protect.empty()) noise_mask.setTo(0, protect > 0.1f);
  }
  // The edge pass of "effective_support" passes the global run's value: its
  // input differs at the edge, and a sigma measured on it would change the
  // range kernel for the whole image.
  const float sigma_noise = fixed_sigma_noise >= 0.0f
                                ? fixed_sigma_noise
                                : robust_sigma_mad_from_mat(y, noise_mask);
  if (sigma_noise_used) *sigma_noise_used = sigma_noise;
  cv::Mat bilateral_input = y.clone();
  cv::Mat boundary_fill =
      masked_gaussian_blur(y, valid, std::max(0.5f, cfg.sigma_spatial));
  boundary_fill.copyTo(bilateral_input, valid == 0);
  cv::Mat out;
  cv::bilateralFilter(bilateral_input, out, 0,
                      std::max(1.0e-6f, cfg.sigma_range * sigma_noise),
                      cfg.sigma_spatial, cv::BORDER_REFLECT_101);
  y.copyTo(out, valid == 0);
  y = out;
}

/// With `edge_scale`, only pixels with s > 1 are candidates and the cut is
/// raised with s (10 local sigma, not 10 / s), so that edge noise does not
/// turn into guard stars.
std::vector<cv::Point> detect_guard_stars(const cv::Mat& y,
                                          const cv::Mat& valid,
                                          int half_patch = 7,
                                          const cv::Mat* edge_scale = nullptr,
                                          size_t max_stars = 120) {
  std::vector<cv::Point> result;
  const int margin = half_patch + 1;
  if (y.rows < 2 * margin + 3 || y.cols < 2 * margin + 3) return result;

  const float sky_med = percentile_from_mat(y, 50.0f, valid);
  const float sky_sigma = std::max(1.0e-6f, robust_sigma_mad_from_mat(y, valid));
  const float thr = sky_med + 10.0f * sky_sigma;

  struct Cand {
    float peak;
    int x;
    int y;
  };
  std::vector<Cand> cands;
  for (int row = margin; row < y.rows - margin; ++row) {
    const float* prev = y.ptr<float>(row - 1);
    const float* curr = y.ptr<float>(row);
    const float* next = y.ptr<float>(row + 1);
    const std::uint8_t* vrow = valid.ptr<std::uint8_t>(row);
    const float* srow = edge_scale ? edge_scale->ptr<float>(row) : nullptr;
    for (int col = margin; col < y.cols - margin; ++col) {
      if (vrow[col] == 0) continue;
      if (srow && !(srow[col] > 1.0f)) continue;
      const float val = curr[col];
      const float cut = srow ? sky_med + 10.0f * sky_sigma * srow[col] : thr;
      if (!std::isfinite(val) || val <= cut) continue;
      // Local 3x3 maximum and not flat-saturated
      if (val < prev[col - 1] || val < prev[col] || val < prev[col + 1] ||
          val < curr[col - 1] || val < curr[col + 1] ||
          val < next[col - 1] || val < next[col] || val < next[col + 1]) {
        continue;
      }
      if (val <= curr[col - 1] && val <= curr[col + 1] &&
          val <= prev[col] && val <= next[col]) {
        continue;
      }
      cands.push_back({val, col, row});
    }
  }
  if (cands.empty()) return result;

  std::sort(cands.begin(), cands.end(),
            [](const Cand& a, const Cand& b) { return a.peak > b.peak; });

  const int min_sep = 2 * half_patch + 1;
  const int min_sep2 = min_sep * min_sep;
  const int patch_area = (2 * half_patch + 1) * (2 * half_patch + 1);
  const size_t kMaxGuardStars = max_stars;

  for (const auto& c : cands) {
    bool too_close = false;
    for (const auto& p : result) {
      const int dx = c.x - p.x;
      const int dy = c.y - p.y;
      if (dx * dx + dy * dy < min_sep2) {
        too_close = true;
        break;
      }
    }
    if (too_close) continue;
    cv::Rect roi(c.x - half_patch, c.y - half_patch,
                 2 * half_patch + 1, 2 * half_patch + 1);
    if (cv::countNonZero(valid(roi)) < patch_area) continue;
    result.emplace_back(c.x, c.y);
    if (result.size() >= kMaxGuardStars) break;
  }
  return result;
}

struct StarMeasure {
  float fwhm = -1.0f;
  float peak_above_bg = 0.0f;
};

std::vector<StarMeasure> measure_star_metrics(
    const cv::Mat& y, const std::vector<cv::Point>& stars, int half_patch = 7) {
  std::vector<StarMeasure> out(stars.size());
  const int side = 2 * half_patch + 1;
  std::vector<float> border_vals;
  border_vals.reserve(static_cast<size_t>(4 * side));

  for (size_t i = 0; i < stars.size(); ++i) {
    const cv::Rect roi(stars[i].x - half_patch, stars[i].y - half_patch,
                       side, side);
    const cv::Mat patch = y(roi);
    border_vals.clear();
    for (int k = 0; k < side; ++k) {
      border_vals.push_back(patch.at<float>(0, k));
      border_vals.push_back(patch.at<float>(side - 1, k));
      if (k > 0 && k < side - 1) {
        border_vals.push_back(patch.at<float>(k, 0));
        border_vals.push_back(patch.at<float>(k, side - 1));
      }
    }
    const float local_bg = tile_compile::core::median_of(border_vals);
    double min_v = 0.0, max_v = 0.0;
    cv::minMaxLoc(patch, &min_v, &max_v);
    const float peak_above_bg = static_cast<float>(max_v) - local_bg;
    if (!(peak_above_bg > 1.0e-5f)) continue;
    // Threshold at 20% of star peak above local background so outer-patch sky
    // noise (which luma_denoise removes) cannot artificially shrink fwhm_after
    // and mask real star-core blurring.
    const float psf_floor = local_bg + 0.20f * peak_above_bg;
    const auto fit = tile_compile::metrics::fit_elliptical_psf_2d(patch, psf_floor);
    if (std::isfinite(fit.fwhm_major) && std::isfinite(fit.fwhm_minor) &&
        fit.fwhm_major > 0.3f && fit.fwhm_minor > 0.3f &&
        fit.fwhm_major < static_cast<float>(side) &&
        fit.fwhm_minor < static_cast<float>(side)) {
      out[i].fwhm = 0.5f * (fit.fwhm_major + fit.fwhm_minor);
      out[i].peak_above_bg = peak_above_bg;
    }
  }
  return out;
}

struct GuardJudgement {
  int matched = 0;
  double fwhm_delta_pct = 0.0;
  bool fwhm_fail = false;
  bool peak_fail = false;
};

/// The sharpness guard's limits (max_fwhm_increase_pct, peak erosion
/// max(3 %, 3 x that)) on the stars measured in both images.
GuardJudgement judge_guard(const std::vector<StarMeasure>& before,
                           const std::vector<StarMeasure>& after,
                           float max_fwhm_increase_pct) {
  GuardJudgement j;
  std::vector<float> fb, fa, pb, pa;
  for (size_t i = 0; i < before.size() && i < after.size(); ++i) {
    if (before[i].fwhm > 0.0f && after[i].fwhm > 0.0f) {
      fb.push_back(before[i].fwhm);
      fa.push_back(after[i].fwhm);
      pb.push_back(before[i].peak_above_bg);
      pa.push_back(after[i].peak_above_bg);
    }
  }
  j.matched = static_cast<int>(fb.size());
  if (j.matched == 0) return j;
  const double mb = tile_compile::core::median_of(fb);
  const double ma = tile_compile::core::median_of(fa);
  j.fwhm_delta_pct = mb > 1.0e-6 ? (ma - mb) / mb * 100.0 : 0.0;
  const double kb = tile_compile::core::median_of(pb);
  const double ka = tile_compile::core::median_of(pa);
  const double drop = kb > 1.0e-6 ? (kb - ka) / kb * 100.0 : 0.0;
  j.fwhm_fail = j.fwhm_delta_pct > static_cast<double>(max_fwhm_increase_pct);
  j.peak_fail =
      drop > std::max(3.0, 3.0 * static_cast<double>(max_fwhm_increase_pct));
  return j;
}

int gauss_half(double sigma) {
  // OpenCV's kernel size for CV_32F with Size(0,0): cvRound(8 sigma + 1) | 1.
  return ((cvRound(8.0 * sigma + 1.0) | 1) - 1) / 2;
}

} // namespace

int luma_denoise_guard_band_px(const config::LumaDenoiseConfig& cfg) {
  const int r = cfg.star_protection.local_background_px;
  const int dil = std::max(0, cfg.star_protection.dilate_px);
  const int star_branch =
      (cfg.star_protection.enabled && r > 0)
          ? dil + gauss_half(std::max(1.0f, static_cast<float>(dil) / 3.0f))
          : 0;
  const int struct_branch =
      cfg.structure_protection.enabled ? gauss_half(2.0) : 0;
  const int protect_px = (star_branch > 0 || struct_branch > 0)
                             ? std::max(star_branch, struct_branch) + gauss_half(1.0)
                             : 0;
  // The bilateral stage reads its radius, and at the canvas edge the
  // boundary fill, a masked blur at max(0.5, sigma_spatial), around it.
  const int bilateral_px =
      cfg.bilateral.enabled
          ? std::max(1, cvRound(1.5 * cfg.bilateral.sigma_spatial)) +
                gauss_half(std::max(0.5f, cfg.bilateral.sigma_spatial))
          : 0;
  return std::max(protect_px, bilateral_px);
}

LumaDenoiseStats luma_denoise_rgb_inplace(
    Matrix2Df& r, Matrix2Df& g, Matrix2Df& b,
    const config::LumaDenoiseConfig& cfg,
    Matrix2Df* protection_mask_out,
    const std::vector<std::uint8_t>* valid_mask,
    LumaDenoiseDiagnostics* diagnostics,
    const Matrix2Df* support_scale) {
  LumaDenoiseStats stats;
  if (!cfg.enabled) return stats;
  if (r.size() <= 0 || g.size() <= 0 || b.size() <= 0) return stats;
  if (r.rows() != g.rows() || r.cols() != g.cols() ||
      r.rows() != b.rows() || r.cols() != b.cols()) {
    return stats;
  }

  cv::Mat R(r.rows(), r.cols(), CV_32F, r.data());
  cv::Mat G(g.rows(), g.cols(), CV_32F, g.data());
  cv::Mat B(b.rows(), b.cols(), CV_32F, b.data());
  const cv::Mat valid = build_valid_mask(R, G, B, valid_mask);
  const auto valid_pixels = static_cast<std::uint64_t>(cv::countNonZero(valid));
  if (valid_pixels == 0) return stats;

  cv::Mat Y = 0.25f * R + 0.5f * G + 0.25f * B;
  stats.applied = true;
  stats.valid_pixels = valid_pixels;
  stats.input_luma_sigma = high_frequency_sigma(Y, valid);

  // White noise has the same local-to-global ratio on every wavelet level,
  // so the finest detail, where structure contributes least, sets it for the
  // thresholds of all levels and for the structure-protection gradient.
  std::string mode = cfg.wavelet.noise_source;
  // local_noise: true is the older switch for "image" and keeps its meaning
  // whatever noise_source says.
  if (cfg.wavelet.local_noise) mode = "image";
  if (!cfg.wavelet.enabled) mode = "global";
  cv::Mat S;  // noise scale of "effective_support"
  if (mode == "effective_support") {
    if (support_scale != nullptr && support_scale->size() > 0) {
      if (support_scale->rows() != r.rows() || support_scale->cols() != r.cols())
        throw std::invalid_argument("LUMA_DENOISE_SUPPORT_SCALE_SHAPE");
      S = cv::Mat(r.rows(), r.cols(), CV_32F,
                  const_cast<float*>(support_scale->data())).clone();
      cv::patchNaNs(S, 1.0);
      cv::max(S, 1.0f, S);
      cv::min(S, 4.0f, S);
      S.setTo(1.0f, valid == 0);
    } else {
      // Without a coverage map the result is the "global" one: the image
      // scale lowered nebula SNR (863b5986) and is no default fallback.
      mode = "global_fallback";
    }
  }
  stats.noise_source_used = mode;

  cv::Mat noise_scale;
  if (mode == "image")
    noise_scale =
        sky_noise_scale(Y, valid);

  cv::Mat stars_global;
  cv::Mat protect =
      build_protection_mask(Y, valid, cfg, noise_scale, &stats, diagnostics,
                            nullptr, S.empty() ? nullptr : &stars_global);
  if (protection_mask_out != nullptr) {
    protection_mask_out->resize(r.rows(), r.cols());
    cv::Mat out_view(r.rows(), r.cols(), CV_32F, protection_mask_out->data());
    protect.copyTo(out_view);
  }

  cv::Mat Y_denoised = Y.clone();
  denoise_luma_plane_inplace(Y_denoised, cfg.wavelet, valid, protect,
                             noise_scale);
  float bilateral_sigma_global = -1.0f;
  denoise_luma_bilateral_inplace(Y_denoised, cfg.bilateral, valid, protect,
                                 nullptr, -1.0f, &bilateral_sigma_global);

  cv::Mat base_weight = 1.0f - cfg.luma_guard_strength * protect;
  cv::min(base_weight, 1.0, base_weight);
  cv::max(base_weight, 0.0, base_weight);

  std::vector<cv::Point> guard_stars;
  std::vector<StarMeasure> before_metrics;
  if (cfg.sharpness_guard.enabled) {
    guard_stars = detect_guard_stars(Y, valid);
    if (!guard_stars.empty()) {
      before_metrics = measure_star_metrics(Y, guard_stars);
    }
  }

  // Every exit of the gate records why: disabled, passed, insufficient_stars
  // (fewer than min_matched_stars measurable stars: the pass is rejected, as
  // a regression that cannot be measured cannot be excluded),
  // fwhm_regression or star_peak_erosion (still failing after the backoff).
  auto reject = [&](const char* reason) {
    stats.applied = false;
    stats.guard_rejected = true;
    stats.guard_reason = reason;
    stats.effective_blend_amount = 0.0;
    stats.mean_denoise_fraction = 0.0;
    return stats;
  };

  const int max_steps =
      cfg.sharpness_guard.enabled ? std::max(0, cfg.sharpness_guard.max_backoff_steps) : 0;
  cv::Mat amount_map;
  cv::Mat Y_mix;
  float accepted_blend = cfg.blend_amount;
  stats.guard_reason = cfg.sharpness_guard.enabled ? "passed" : "disabled";

  for (int step = 0; step <= max_steps; ++step) {
    const float eff_blend =
        cfg.blend_amount * std::pow(0.5f, static_cast<float>(step));
    amount_map = base_weight * eff_blend;
    cv::min(amount_map, eff_blend, amount_map);
    cv::max(amount_map, 0.0, amount_map);

    cv::Mat one_minus = 1.0f - amount_map;
    Y_mix = Y.mul(one_minus) + Y_denoised.mul(amount_map);
    accepted_blend = eff_blend;

    if (!cfg.sharpness_guard.enabled) break;

    const std::vector<StarMeasure> after_metrics =
        guard_stars.empty() ? std::vector<StarMeasure>{}
                            : measure_star_metrics(Y_mix, guard_stars);
    std::vector<float> paired_before;
    std::vector<float> paired_after;
    std::vector<float> peak_before;
    std::vector<float> peak_after;
    paired_before.reserve(guard_stars.size());
    paired_after.reserve(guard_stars.size());
    peak_before.reserve(guard_stars.size());
    peak_after.reserve(guard_stars.size());
    for (size_t i = 0; i < after_metrics.size(); ++i) {
      if (before_metrics[i].fwhm > 0.0f && after_metrics[i].fwhm > 0.0f) {
        paired_before.push_back(before_metrics[i].fwhm);
        paired_after.push_back(after_metrics[i].fwhm);
        peak_before.push_back(before_metrics[i].peak_above_bg);
        peak_after.push_back(after_metrics[i].peak_above_bg);
      }
    }
    const int matched = static_cast<int>(paired_before.size());
    stats.matched_stars = matched;
    stats.backoff_steps = step;
    if (matched > 0) {
      const double med_before = tile_compile::core::median_of(paired_before);
      const double med_after = tile_compile::core::median_of(paired_after);
      stats.fwhm_before = med_before;
      stats.fwhm_after = med_after;
      stats.fwhm_delta_pct =
          (med_before > 1.0e-6) ? ((med_after - med_before) / med_before * 100.0) : 0.0;
    }
    if (matched < cfg.sharpness_guard.min_matched_stars) {
      return reject("insufficient_stars");
    }
    const double med_pk_before = tile_compile::core::median_of(peak_before);
    const double med_pk_after = tile_compile::core::median_of(peak_after);
    const double peak_drop_pct =
        (med_pk_before > 1.0e-6) ? ((med_pk_before - med_pk_after) / med_pk_before * 100.0) : 0.0;
    const bool fwhm_fail =
        stats.fwhm_delta_pct > static_cast<double>(cfg.sharpness_guard.max_fwhm_increase_pct);
    // Peak erosion limit: max(3 %, 3 x the FWHM tolerance).
    const double max_peak_drop_pct =
        std::max(3.0, 3.0 * static_cast<double>(cfg.sharpness_guard.max_fwhm_increase_pct));
    const bool peak_fail = peak_drop_pct > max_peak_drop_pct;
    if (!fwhm_fail && !peak_fail) break;
    if (step == max_steps) {
      return reject(fwhm_fail ? "fwhm_regression" : "star_peak_erosion");
    }
  }

  if (!S.empty()) {
    // Edge pass (plan part 2, §2.2.3): the result so far is exactly that of
    // "global", core guard included. Only the excess of s at the
    // under-covered edge is added and judged by the edge guard.
    stats.guard_band_px = luma_denoise_guard_band_px(cfg);
    cv::Mat low;
    cv::compare(S, 1.0f, low, cv::CMP_GT);
    low.setTo(0, valid == 0);
    const int low_pixels = cv::countNonZero(low);
    stats.low_support_fraction =
        static_cast<double>(low_pixels) / static_cast<double>(valid_pixels);
    if (low_pixels == 0) {
      stats.edge_guard_reason = "no_low_support";
    } else {
      cv::Mat noise_mask_global = valid.clone();
      noise_mask_global.setTo(0, protect > 0.1f);
      std::vector<cv::Point> edge_stars;
      std::vector<StarMeasure> edge_before;
      if (cfg.sharpness_guard.enabled) {
        edge_stars = detect_guard_stars(Y, valid, 7, &S, 60);
        if (!edge_stars.empty()) edge_before = measure_star_metrics(Y, edge_stars);
      }
      const int min_edge = std::min(8, cfg.sharpness_guard.min_matched_stars);
      const cv::Mat Y_mix_global = Y_mix;
      for (int step = 0; step <= max_steps; ++step) {
        cv::Mat s_step = S;
        if (step > 0)
          s_step = (S - 1.0f) * std::pow(0.5f, static_cast<float>(step)) + 1.0f;
        EdgeScale edge{&s_step, &stars_global};
        cv::Mat protect_e = build_protection_mask(Y, valid, cfg, cv::Mat(),
                                                  nullptr, nullptr, &edge);
        cv::Mat Y_den_e = Y.clone();
        denoise_luma_plane_inplace(Y_den_e, cfg.wavelet, valid, protect_e,
                                   s_step, &noise_mask_global);
        denoise_luma_bilateral_inplace(Y_den_e, cfg.bilateral, valid, protect_e,
                                       &noise_mask_global, bilateral_sigma_global);
        cv::Mat weight_e = 1.0f - cfg.luma_guard_strength * protect_e;
        cv::min(weight_e, 1.0, weight_e);
        cv::max(weight_e, 0.0, weight_e);
        cv::Mat amount_e = weight_e * accepted_blend;
        cv::min(amount_e, accepted_blend, amount_e);
        cv::max(amount_e, 0.0, amount_e);
        cv::Mat Y_mix_e = Y.mul(1.0f - amount_e) + Y_den_e.mul(amount_e);
        stats.edge_backoff_steps = step;
        bool accept = false;
        if (!cfg.sharpness_guard.enabled) {
          stats.edge_guard_reason = "disabled";
          accept = true;
        } else {
          const auto after = edge_stars.empty()
                                 ? std::vector<StarMeasure>{}
                                 : measure_star_metrics(Y_mix_e, edge_stars);
          // Against the input, as the core guard: measured against the
          // "global" result the two broadenings would add up.
          const GuardJudgement j = judge_guard(
              edge_before, after, cfg.sharpness_guard.max_fwhm_increase_pct);
          stats.edge_matched_stars = j.matched;
          stats.edge_fwhm_delta_pct = j.fwhm_delta_pct;
          if (!edge_stars.empty()) {
            const auto after_global = measure_star_metrics(Y_mix_global, edge_stars);
            stats.edge_fwhm_delta_vs_global_pct =
                judge_guard(after_global, after,
                            cfg.sharpness_guard.max_fwhm_increase_pct)
                    .fwhm_delta_pct;
          }
          if (j.matched < min_edge || j.matched == 0) {
            stats.edge_guard_reason = "insufficient_stars";
            accept = true;
          } else if (!j.fwhm_fail && !j.peak_fail) {
            stats.edge_guard_reason = "passed";
            accept = true;
          } else if (step == max_steps) {
            stats.edge_guard_reason = "global_fallback";
            break;  // keep Y_mix_global, amount_map and protect
          }
        }
        if (accept) {
          Y_mix = Y_mix_e;
          amount_map = amount_e;
          protect = protect_e;
          if (protection_mask_out != nullptr) {
            cv::Mat out_view(r.rows(), r.cols(), CV_32F, protection_mask_out->data());
            protect.copyTo(out_view);
          }
          if (diagnostics)
            build_protection_mask(Y, valid, cfg, cv::Mat(), nullptr, diagnostics, &edge);
          break;
        }
      }
    }
  }

  stats.effective_blend_amount = accepted_blend;
  stats.mean_denoise_fraction = cv::mean(amount_map, valid)[0];
  if (diagnostics) copy_to_matrix(amount_map, diagnostics->effective_amount);

  // Preserve each pixel's original per-channel DIFFERENCE from luma (the
  // chroma, R-Y/G-Y/B-Y) rather than its RATIO to luma. A ratio divides two
  // independently-noisy, correlated quantities (R and Y share the same
  // per-pixel noise realisation in each channel), which blows up exactly
  // where noise is proportionally largest -- faint background, and the
  // partially-protected PSF wings around a star where the blend fades in --
  // producing visible dark-pixel speckle and chroma fringing instead of
  // removing them. Adding the same smooth delta (Y_mix - Y) to every
  // channel is mathematically exact (0.25+0.5+0.25 == 1, so the new
  // weighted luma of R+delta/G+delta/B+delta is exactly Y_mix) and leaves
  // every additive channel DIFFERENCE unchanged. This deliberately does not
  // claim invariant RGB ratios or perceptual saturation: a large common offset
  // changes both, so the blend and protection masks remain part of the
  // scientific contract.
  cv::Mat delta = Y_mix - Y;
  cv::Mat R_new = R + delta;
  cv::Mat G_new = G + delta;
  cv::Mat B_new = B + delta;
  R.copyTo(R_new, valid == 0);
  G.copyTo(G_new, valid == 0);
  B.copyTo(B_new, valid == 0);

  R_new.copyTo(R);
  G_new.copyTo(G);
  B_new.copyTo(B);
  return stats;
}

} // namespace tile_compile::reconstruction
