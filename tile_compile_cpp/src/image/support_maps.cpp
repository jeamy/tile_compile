#include "tile_compile/image/support_maps.hpp"

#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/masked_blur.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tile_compile::image {

cv::Mat local_noise_scale(const cv::Mat& detail, const cv::Mat& noise_mask) {
  const float global = robust_sigma_mad_masked(detail, noise_mask);
  if (!(global > 0.0f)) return {};
  constexpr int block = 64; // px; a block holds ~4000 samples
  const int by = std::max(1, (detail.rows + block / 2) / block);
  const int bx = std::max(1, (detail.cols + block / 2) / block);
  cv::Mat grid(by, bx, CV_32F, cv::Scalar(-1.0f));
  std::vector<float> measured;
  for (int j = 0; j < by; ++j) {
    const int y0 = j * detail.rows / by, y1 = (j + 1) * detail.rows / by;
    for (int i = 0; i < bx; ++i) {
      const int x0 = i * detail.cols / bx, x1 = (i + 1) * detail.cols / bx;
      const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
      const cv::Mat mask = noise_mask(roi);
      if (cv::countNonZero(mask) * 4 < roi.area()) continue;
      const float sigma = robust_sigma_mad_masked(detail(roi), mask);
      if (!(sigma > 0.0f)) continue;
      const float scale = std::clamp(sigma / global, 0.25f, 4.0f);
      grid.at<float>(j, i) = scale;
      measured.push_back(scale);
    }
  }
  if (measured.empty()) return {};
  const float fill = tile_compile::core::median_of(measured);
  for (int j = 0; j < by; ++j)
    for (int i = 0; i < bx; ++i)
      if (grid.at<float>(j, i) < 0.0f) grid.at<float>(j, i) = fill;
  cv::Mat scale;
  cv::resize(grid, scale, detail.size(), 0.0, 0.0, cv::INTER_LINEAR);
  return scale;
}

cv::Mat sky_noise_scale(const cv::Mat& y, const cv::Mat& valid) {
  const float med = percentile_masked(y, 50.0f, valid);
  const float sig = robust_sigma_mad_masked(y, valid);
  cv::Mat sky;
  cv::compare(y, med + 3.0f * sig, sky, cv::CMP_LE);
  sky.setTo(0, valid == 0);
  return local_noise_scale(y - masked_gaussian_blur(y, valid, 0.75), sky);
}

float support_noise_scale(float u, float full_support_fraction) {
  return std::clamp(std::sqrt(full_support_fraction / std::max(u, 1.0e-3f)),
                    1.0f, 4.0f);
}

namespace {

cv::Mat mask_from(const std::vector<std::uint8_t>* m, int rows, int cols) {
  if (!m || m->size() != static_cast<size_t>(rows) * cols) return {};
  cv::Mat out(rows, cols, CV_8U);
  for (int y = 0; y < rows; ++y) {
    std::uint8_t* o = out.ptr<std::uint8_t>(y);
    for (int x = 0; x < cols; ++x)
      o[x] = (*m)[static_cast<size_t>(y) * cols + x] != 0 ? 1 : 0;
  }
  return out;
}

/// Smooths u_raw within the canvas and derives s; fills `maps`.
void finish_maps(const cv::Mat& u_raw, const cv::Mat& canvas,
                 const SupportMapsParams& params, SupportMaps& maps) {
  const cv::Mat u_s = masked_gaussian_blur(u_raw, canvas, params.smooth_sigma_px);
  const int rows = u_raw.rows, cols = u_raw.cols;
  maps.u = Matrix2Df::Zero(rows, cols);
  maps.s = Matrix2Df::Constant(rows, cols, 1.0f);
  maps.full_support_fraction = params.full_support_fraction;
  std::uint64_t low = 0, total = 0;
  for (int y = 0; y < rows; ++y) {
    const float* ur = u_s.ptr<float>(y);
    const std::uint8_t* cr = canvas.ptr<std::uint8_t>(y);
    for (int x = 0; x < cols; ++x) {
      if (!cr[x]) continue;
      const float u = std::clamp(ur[x], 0.0f, 1.0f);
      maps.u(y, x) = u;
      maps.s(y, x) = support_noise_scale(u, params.full_support_fraction);
      ++total;
      if (u < params.full_support_fraction) ++low;
    }
  }
  maps.low_support_pixel_fraction =
      total ? static_cast<double>(low) / static_cast<double>(total) : 0.0;
}

void check_params(const SupportMapsParams& p) {
  if (!(p.full_support_fraction > 0.0f && p.full_support_fraction <= 1.0f) ||
      !(p.smooth_sigma_px > 0.0) ||
      !(p.reference_percentile > 0.0f && p.reference_percentile <= 100.0f))
    throw std::invalid_argument("build_support_maps: invalid parameters");
}

}  // namespace

SupportMaps build_support_maps_from_neff(
    const Matrix2Df& n_eff, const std::vector<std::uint8_t>* canvas_mask,
    const std::vector<std::uint8_t>* common_overlap_mask,
    const SupportMapsParams& params) {
  check_params(params);
  SupportMaps maps;
  const int rows = static_cast<int>(n_eff.rows());
  const int cols = static_cast<int>(n_eff.cols());
  if (rows <= 0 || cols <= 0) return maps;
  const cv::Mat N(rows, cols, CV_32F, const_cast<float*>(n_eff.data()));
  cv::Mat canvas = mask_from(canvas_mask, rows, cols);
  if (canvas.empty()) {
    cv::compare(N, 0.0f, canvas, cv::CMP_GT);
    canvas /= 255;
  } else {
    cv::Mat positive;
    cv::compare(N, 0.0f, positive, cv::CMP_GT);
    canvas.setTo(0, positive == 0);
  }
  if (cv::countNonZero(canvas) == 0) return maps;
  cv::Mat overlap = mask_from(common_overlap_mask, rows, cols);
  if (!overlap.empty()) overlap.setTo(0, canvas == 0);
  if (overlap.empty() || cv::countNonZero(overlap) == 0) overlap = canvas;
  const float n_ref = percentile_masked(N, params.reference_percentile, overlap);
  const float denom = std::max(n_ref, 1.0f);
  cv::Mat u_raw;
  N.convertTo(u_raw, CV_32F, 1.0 / denom);
  cv::min(u_raw, 1.0f, u_raw);
  cv::max(u_raw, 0.0f, u_raw);
  u_raw.setTo(0.0f, canvas == 0);
  maps.source = "effective_support";
  maps.reference = n_ref;
  finish_maps(u_raw, canvas, params, maps);
  return maps;
}

SupportMaps build_support_maps_from_image(
    const Matrix2Df& luma, const std::vector<std::uint8_t>* canvas_mask,
    const std::vector<std::uint8_t>* common_overlap_mask,
    const SupportMapsParams& params) {
  check_params(params);
  SupportMaps maps;
  const int rows = static_cast<int>(luma.rows());
  const int cols = static_cast<int>(luma.cols());
  if (rows <= 0 || cols <= 0) return maps;
  const cv::Mat Y(rows, cols, CV_32F, const_cast<float*>(luma.data()));
  cv::Mat canvas = mask_from(canvas_mask, rows, cols);
  if (canvas.empty()) canvas = cv::Mat(rows, cols, CV_8U, cv::Scalar(1));
  {
    cv::Mat finite;
    cv::compare(Y, Y, finite, cv::CMP_EQ);  // false for NaN
    canvas.setTo(0, finite == 0);
  }
  if (cv::countNonZero(canvas) == 0) return maps;
  const cv::Mat scale = sky_noise_scale(Y, canvas);
  if (scale.empty()) return maps;
  // S_med over the sky pixels of the common overlap (the same sky cut as
  // sky_noise_scale).
  const float med = percentile_masked(Y, 50.0f, canvas);
  const float sig = robust_sigma_mad_masked(Y, canvas);
  cv::Mat sky;
  cv::compare(Y, med + 3.0f * sig, sky, cv::CMP_LE);
  sky.setTo(0, canvas == 0);
  cv::Mat ref_area = mask_from(common_overlap_mask, rows, cols);
  if (!ref_area.empty()) {
    ref_area.setTo(0, sky == 0);
    if (cv::countNonZero(ref_area) == 0) ref_area = cv::Mat();
  }
  if (ref_area.empty()) ref_area = sky;
  const float s_med = percentile_masked(scale, 50.0f, ref_area);
  if (!(s_med > 0.0f)) return maps;
  cv::Mat u_raw(rows, cols, CV_32F, cv::Scalar(0.0f));
  for (int y = 0; y < rows; ++y) {
    const float* sr = scale.ptr<float>(y);
    const std::uint8_t* cr = canvas.ptr<std::uint8_t>(y);
    float* ur = u_raw.ptr<float>(y);
    for (int x = 0; x < cols; ++x) {
      if (!cr[x]) continue;
      const float q = s_med / sr[x];
      ur[x] = std::clamp(q * q, 0.0f, 1.0f);
    }
  }
  maps.source = "local_sky_noise";
  maps.reference = s_med;
  finish_maps(u_raw, canvas, params, maps);
  return maps;
}

}  // namespace tile_compile::image
