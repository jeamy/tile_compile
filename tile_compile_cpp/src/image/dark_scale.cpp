#include "tile_compile/image/dark_scale.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace tile_compile::image {

namespace {

struct Plane {
  int y0, x0, step;
};

cv::Mat extract(const Matrix2Df &m, const Plane &p) {
  const int h = (static_cast<int>(m.rows()) - p.y0 + p.step - 1) / p.step;
  const int w = (static_cast<int>(m.cols()) - p.x0 + p.step - 1) / p.step;
  cv::Mat out(h, w, CV_32F);
  for (int y = 0; y < h; ++y) {
    float *row = out.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      const float v = m(p.y0 + y * p.step, p.x0 + x * p.step);
      row[x] = std::isfinite(v) ? v : 0.0f;
    }
  }
  return out;
}

float median_of(std::vector<float> &v) {
  if (v.empty()) return 0.0f;
  auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

float robust_sigma(const cv::Mat &m) {
  std::vector<float> v;
  v.reserve(static_cast<std::size_t>(m.total() / 7 + 1));
  for (int y = 0; y < m.rows; y += 3) {
    const float *row = m.ptr<float>(y);
    for (int x = y % 3; x < m.cols; x += 3) v.push_back(row[x]);
  }
  const float med = median_of(v);
  for (float &x : v) x = std::fabs(x - med);
  return 1.4826f * median_of(v);
}

// The plane minus its level, large scales and row and column medians.
cv::Mat pixel_excess(const cv::Mat &plane) {
  cv::Mat med, base;
  cv::medianBlur(plane, med, 5);
  cv::blur(med, base, cv::Size(31, 31), cv::Point(-1, -1), cv::BORDER_REFLECT);
  cv::Mat r = plane - base;
  std::vector<float> line;
  for (int y = 0; y < r.rows; ++y) {
    line.assign(r.ptr<float>(y), r.ptr<float>(y) + r.cols);
    r.row(y) -= median_of(line);
  }
  for (int x = 0; x < r.cols; ++x) {
    line.resize(static_cast<std::size_t>(r.rows));
    for (int y = 0; y < r.rows; ++y) line[static_cast<std::size_t>(y)] = r.at<float>(y, x);
    r.col(x) -= median_of(line);
  }
  return r;
}

}  // namespace

DarkScaleResult scale_master_dark(Matrix2Df &dark, bool osc, std::size_t light_count,
                                  const std::function<Matrix2Df(std::size_t)> &read_light,
                                  std::size_t max_samples) {
  DarkScaleResult res;
  std::vector<Plane> planes;
  if (osc) {
    planes = {{0, 0, 2}, {0, 1, 2}, {1, 0, 2}, {1, 1, 2}};
  } else {
    planes = {{0, 0, 1}};
  }

  std::vector<cv::Mat> excess(planes.size());
  std::vector<float> sigma(planes.size(), 0.0f);
  double sigma_sum = 0.0;
  for (std::size_t i = 0; i < planes.size(); ++i) {
    const cv::Mat plane = extract(dark, planes[i]);
    if (plane.rows < 8 || plane.cols < 8) return res;
    excess[i] = pixel_excess(plane);
    sigma[i] = robust_sigma(excess[i]);
    sigma_sum += sigma[i];
  }
  res.noise_sigma = sigma_sum / static_cast<double>(planes.size());

  if (light_count == 0 || !read_light) return res;
  const std::size_t n = std::min(light_count, std::max<std::size_t>(max_samples, 1));
  // Two halves of the sample: a star crosses a pixel in one of them only.
  std::vector<cv::Mat> half[2] = {std::vector<cv::Mat>(planes.size()),
                                  std::vector<cv::Mat>(planes.size())};
  struct HotPixel {
    int y, x;
    float excess;
    std::array<std::array<float, 2>, 2> temporal{};
  };
  std::vector<std::vector<HotPixel>> hot(planes.size());
  for (std::size_t i = 0; i < planes.size(); ++i) {
    for (int y = 0; y < excess[i].rows; ++y) {
      const float *row = excess[i].ptr<float>(y);
      for (int x = 0; x < excess[i].cols; ++x)
        if (row[x] > 10.0f * sigma[i] && row[x] < 50.0f * sigma[i])
          hot[i].push_back({y, x, row[x]});
    }
  }
  std::array<std::array<int, 2>, 2> temporal_counts{};
  int used = 0, in_half[2] = {0, 0};
  for (std::size_t s = 0; s < n; ++s) {
    const std::size_t k = (n == 1) ? 0 : s * (light_count - 1) / (n - 1);
    const Matrix2Df light = read_light(k);
    if (light.rows() != dark.rows() || light.cols() != dark.cols()) continue;
    const int group = k < light_count / 2 ? 0 : 1;
    const int subset = res.chronological_lights[group]++ % 2;
    ++temporal_counts[group][subset];
    for (std::size_t i = 0; i < planes.size(); ++i) {
      const cv::Mat plane = extract(light, planes[i]);
      cv::Mat med;
      cv::medianBlur(plane, med, 5);
      cv::Mat hp = plane - med;
      cv::Mat &acc = half[used % 2][i];
      if (acc.empty()) acc = hp;
      else acc += hp;
      for (auto &pixel : hot[i])
        pixel.temporal[group][subset] += hp.at<float>(pixel.y, pixel.x);
    }
    ++in_half[used % 2];
    ++used;
  }
  res.light_samples = used;
  if (used < kDarkScaleMinLights) return res;

  std::vector<float> ratios;
  std::array<std::vector<float>, 2> chronological;
  const auto summarize = [](std::vector<float> &values) {
    DarkScaleSample sample;
    sample.pixels = values.size();
    if (sample.pixels >= kDarkScaleMinPixels) sample.factor = median_of(values);
    return sample;
  };
  for (std::size_t i = 0; i < planes.size(); ++i) {
    std::vector<float> plane_ratios;
    for (const auto &pixel : hot[i]) {
      const auto a = half[0][i].at<float>(pixel.y, pixel.x) / in_half[0];
      const auto b = half[1][i].at<float>(pixel.y, pixel.x) / in_half[1];
      plane_ratios.push_back(std::min(a, b) / pixel.excess);
      for (int g = 0; g < 2; ++g) {
        if (res.chronological_lights[g] < kDarkScaleMinLights) continue;
        const auto first = pixel.temporal[g][0] / temporal_counts[g][0];
        const auto second = pixel.temporal[g][1] / temporal_counts[g][1];
        chronological[g].push_back(std::min(first, second) / pixel.excess);
      }
    }
    ratios.insert(ratios.end(), plane_ratios.begin(), plane_ratios.end());
    res.parity.push_back(summarize(plane_ratios));
  }
  for (int g = 0; g < 2; ++g) res.chronological[g] = summarize(chronological[g]);
  res.scale_pixels = static_cast<int>(ratios.size());
  if (res.scale_pixels < kDarkScaleMinPixels) {
    res.status = "skipped_few_hot_pixels";
    return res;
  }
  res.measured = median_of(ratios);
  std::sort(ratios.begin(), ratios.end());
  res.ratio_p16 = ratios[static_cast<std::size_t>(0.16 * (ratios.size() - 1))];
  res.ratio_p84 = ratios[static_cast<std::size_t>(0.84 * (ratios.size() - 1))];
  for (auto &ratio : ratios) ratio = std::abs(ratio - res.measured);
  res.ratio_mad_sigma = 1.4826 * median_of(ratios);
  if (!(res.measured >= kDarkScaleMin && res.measured <= kDarkScaleMax)) {
    res.status = "skipped_out_of_range";
    return res;
  }
  res.scale = res.measured;
  res.status = "applied";

  const float scale = static_cast<float>(res.scale);
  for (const Plane &pl : planes) {
    std::vector<float> v;
    for (int y = pl.y0; y < dark.rows(); y += pl.step * 3)
      for (int x = pl.x0; x < dark.cols(); x += pl.step * 3)
        if (std::isfinite(dark(y, x))) v.push_back(dark(y, x));
    const float level = median_of(v);
    for (int y = pl.y0; y < dark.rows(); y += pl.step)
      for (int x = pl.x0; x < dark.cols(); x += pl.step) {
        float &d = dark(y, x);
        if (std::isfinite(d)) d = level + scale * (d - level);
      }
  }
  return res;
}

}  // namespace tile_compile::image
