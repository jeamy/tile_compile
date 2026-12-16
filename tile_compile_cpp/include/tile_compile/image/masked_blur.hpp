#pragma once

// Mask-aware smoothing and statistics on cv::Mat planes (CV_32F data, CV_8U
// masks), shared by the denoise stages, the support maps and HMS.

#include <opencv2/core.hpp>

namespace tile_compile::image {

/// @brief Gaussian blur normalised within `valid`:
/// G(src * M) / G(M). Pixels whose neighbourhood holds (almost) no valid
/// pixel keep their own value.
cv::Mat masked_gaussian_blur(const cv::Mat& src, const cv::Mat& valid,
                             double sigma);

/// @brief Robust sigma (1.4826 MAD) of the finite pixels of `m` inside
/// `valid` (all pixels when `valid` is empty); 0 when there are none.
float robust_sigma_mad_masked(const cv::Mat& m, const cv::Mat& valid = cv::Mat());

/// @brief Percentile `p` (0..100) of the finite pixels of `m` inside
/// `valid`; 0 when there are none.
float percentile_masked(const cv::Mat& m, float p,
                        const cv::Mat& valid = cv::Mat());

}  // namespace tile_compile::image
