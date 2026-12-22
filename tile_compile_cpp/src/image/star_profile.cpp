#include "tile_compile/image/star_profile.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace tile_compile::image {

std::optional<StarProfile> measure_star_profile(const Matrix2Df &image, int x,
                                                int y) {
  constexpr int radius = 6, side = 13, oversample = 4;
  if (x < radius || y < radius || x >= image.cols() - radius ||
      y >= image.rows() - radius)
    return std::nullopt;

  std::array<double, 88> ring{};
  std::array<std::array<double, side>, side> patch{};
  std::size_t n = 0;
  for (int j = 0; j < side; ++j) {
    for (int i = 0; i < side; ++i) {
      const auto v = image(y + j - radius, x + i - radius);
      if (!std::isfinite(v)) return std::nullopt;
      patch[j][i] = v;
      if (i < 2 || j < 2 || i >= side - 2 || j >= side - 2) ring[n++] = v;
    }
  }
  std::sort(ring.begin(), ring.end());
  const double background = (ring[43] + ring[44]) / 2;
  double peak = 0, sum = 0, mx = 0, my = 0, second = 0, flux = 0;
  for (int j = 0; j < side; ++j) {
    for (int i = 0; i < side; ++i) {
      const double v = (patch[j][i] -= background);
      const double w = std::max(0.0, v);
      peak = std::max(peak, v);
      sum += w;
      mx += w * i;
      my += w * j;
      second += w * (i * i + j * j);
      if (std::abs(i - radius) <= 4 && std::abs(j - radius) <= 4) flux += v;
    }
  }
  if (!(peak > 0) || !(flux > 0)) return std::nullopt;

  // Match the paper's grid, including its endpoint samples.
  int above_half = 0;
  for (int j = 0; j <= (side - 1) * oversample; ++j) {
    const int j0 = j / oversample, j1 = std::min(j0 + 1, side - 1);
    const double fy = (j % oversample) / double(oversample);
    for (int i = 0; i <= (side - 1) * oversample; ++i) {
      const int i0 = i / oversample, i1 = std::min(i0 + 1, side - 1);
      const double fx = (i % oversample) / double(oversample);
      const double top = (1 - fx) * patch[j0][i0] + fx * patch[j0][i1];
      const double bottom = (1 - fx) * patch[j1][i0] + fx * patch[j1][i1];
      above_half += (1 - fy) * top + fy * bottom > peak / 2;
    }
  }
  const double var = std::max(0.0, second / sum -
      (mx * mx + my * my) / (sum * sum));
  constexpr double pi = 3.14159265358979323846;
  return StarProfile{2 * std::sqrt(above_half / (oversample * oversample * pi)),
                     2.3548 * std::sqrt(var / 2), peak, flux};
}

} // namespace tile_compile::image
