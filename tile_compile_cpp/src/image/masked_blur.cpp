#include "tile_compile/image/masked_blur.hpp"

#include "tile_compile/core/utils.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace tile_compile::image {
namespace {
std::vector<float> masked_values(const cv::Mat& m, const cv::Mat& valid) {
  std::vector<float> vals;
  vals.reserve(m.total());
  for (int y = 0; y < m.rows; ++y) {
    const float* row = m.ptr<float>(y);
    const std::uint8_t* vrow = valid.empty() ? nullptr : valid.ptr<std::uint8_t>(y);
    for (int x = 0; x < m.cols; ++x)
      if ((!vrow || vrow[x] != 0) && std::isfinite(row[x])) vals.push_back(row[x]);
  }
  return vals;
}
}  // namespace

cv::Mat masked_gaussian_blur(const cv::Mat& src, const cv::Mat& valid,
                             double sigma) {
  cv::Mat valid_f;
  valid.convertTo(valid_f, CV_32F);
  cv::Mat numerator, denominator, out;
  cv::GaussianBlur(src.mul(valid_f), numerator, cv::Size(0, 0), sigma, sigma,
                   cv::BORDER_REFLECT_101);
  cv::GaussianBlur(valid_f, denominator, cv::Size(0, 0), sigma, sigma,
                   cv::BORDER_REFLECT_101);
  cv::divide(numerator, denominator + 1.0e-12f, out);
  src.copyTo(out, denominator < 1.0e-6f);
  return out;
}

float robust_sigma_mad_masked(const cv::Mat& m, const cv::Mat& valid) {
  if (m.empty()) return 0.0f;
  std::vector<float> vals = masked_values(m, valid);
  return tile_compile::core::robust_sigma_mad(vals);
}

float percentile_masked(const cv::Mat& m, float p, const cv::Mat& valid) {
  if (m.empty()) return 0.0f;
  std::vector<float> vals = masked_values(m, valid);
  if (vals.empty()) return 0.0f;
  return tile_compile::core::percentile_of(vals, p);
}

}  // namespace tile_compile::image
