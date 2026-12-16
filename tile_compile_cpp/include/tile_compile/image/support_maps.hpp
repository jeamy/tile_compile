#pragma once

// Relative coverage u(y,x) and the noise scale s(y,x) of a stack, built once
// and shared by luma_denoise and HMS (plan part 2, §2.2.2).

#include "tile_compile/core/types.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace tile_compile::image {

/// @brief Relative local noise scale (1 = the image-wide sigma) from one
/// detail level.
/// @details Robust sigma per 64-px block over the pixels of `noise_mask`,
/// divided by the robust sigma over all of them, bilinearly interpolated
/// between block centres. A block with less than a quarter of its pixels in
/// the mask takes the median scale of the measured blocks. The scale is
/// clamped to [0.25, 4]. Returns an empty Mat when nothing can be measured.
cv::Mat local_noise_scale(const cv::Mat& detail, const cv::Mat& noise_mask);

/// @brief local_noise_scale of the finest detail of `y`, measured on sky.
/// @details Only valid pixels at most 3 robust sigma above the median enter
/// the block estimate. A bright nebula core or star field would otherwise
/// read its structure and its own photon noise as noise, raise the threshold
/// there up to the clamp and smooth real detail (measured on a real M42
/// stack: the Trapezium stars changed visibly). A block that is mostly
/// bright takes the median scale; the noise of the coverage is the sky's.
cv::Mat sky_noise_scale(const cv::Mat& y, const cv::Mat& valid);

struct SupportMapsParams {
  /// u at or above this counts as fully covered: s is exactly 1 there.
  float full_support_fraction = 0.85f;
  /// Mask-aware smoothing of the raw coverage (px).
  double smooth_sigma_px = 8.0;
  /// N_ref = this percentile of n_eff over the common overlap.
  float reference_percentile = 90.0f;
};

struct SupportMaps {
  Matrix2Df u;  ///< relative coverage in [0, 1]; 0 outside the canvas
  Matrix2Df s;  ///< noise scale in [1, 4]; exactly 1 for u >= u_full and outside the canvas
  /// "effective_support" (from n_eff), "local_sky_noise" (image fallback)
  /// or "disabled" (no map).
  std::string source = "disabled";
  float full_support_fraction = 0.85f;
  float reference = 0.0f;  ///< N_ref (n_eff) or S_med (image fallback)
  double low_support_pixel_fraction = 0.0;  ///< canvas pixels with u < u_full

  bool available() const {
    return source != "disabled" && s.size() > 0 && s.rows() == u.rows() &&
           s.cols() == u.cols();
  }
};

/// @brief The maps from the effective sample count n_eff of the stack.
/// @param n_eff per output pixel (0 outside the canvas).
/// @param canvas_mask pixels with data (nullptr: n_eff > 0).
/// @param common_overlap_mask reference area for N_ref (nullptr or empty
/// overlap: the canvas).
SupportMaps build_support_maps_from_neff(
    const Matrix2Df& n_eff, const std::vector<std::uint8_t>* canvas_mask,
    const std::vector<std::uint8_t>* common_overlap_mask,
    const SupportMapsParams& params = {});

/// @brief The image fallback: u = clamp((S_med / S_sky)^2, 0, 1) from the
/// local sky noise scale of the linear luminance `luma` (measured before any
/// denoise), with S_med the median of S_sky over the sky of the common
/// overlap. Same smoothing and dead zone as the n_eff maps. Returns a map
/// with source "disabled" when the noise cannot be measured.
SupportMaps build_support_maps_from_image(
    const Matrix2Df& luma, const std::vector<std::uint8_t>* canvas_mask,
    const std::vector<std::uint8_t>* common_overlap_mask,
    const SupportMapsParams& params = {});

/// @brief s from a (smoothed) relative coverage u:
/// clamp(sqrt(u_full / max(u, 1e-3)), 1, 4).
float support_noise_scale(float u, float full_support_fraction);

}  // namespace tile_compile::image
