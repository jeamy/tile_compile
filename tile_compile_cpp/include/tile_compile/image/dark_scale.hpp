#pragma once

// Master dark scaled to the lights (calibration.dark_scale).
//
// A master dark taken at another sensor temperature than the lights holds
// the same structure (hot pixels, glow) at another strength. Subtracted as
// it is, it over- or under-corrects all of it; what is left is fixed on the
// sensor, and a slow drift smears it in the stack into mottle.
//
// The strength is measured at the dark's hot pixels: per CFA parity plane
// the dark minus its level and large scales (box mean of 31 px of the
// 5x5-median plane) and minus its row and column medians gives the excess of
// each pixel; the lights' excess at the same pixel is the mean over a sample
// of lights of each frame minus its 5x5 median, formed in two halves of the
// sample, of which the one nearer to zero counts (a star crosses a pixel in
// one half only). The factor is the median ratio lights/dark over the pixels
// whose dark excess is 10 to 50 robust sigma. The dark then becomes, per
// plane, its median level plus the factor times its deviation from it.
// Without kDarkScaleMinLights lights or kDarkScaleMinPixels such pixels, or
// with a factor outside [kDarkScaleMin, kDarkScaleMax], it stays as it is.

#include "tile_compile/core/types.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>
#include <functional>
#include <string>

namespace tile_compile::image {

inline constexpr int kDarkScaleMinPixels = 200;
inline constexpr int kDarkScaleMinLights = 8;
inline constexpr double kDarkScaleMin = 0.05;
inline constexpr double kDarkScaleMax = 4.0;

struct DarkScaleSample {
  std::size_t pixels = 0;
  std::optional<double> factor;
};

struct DarkScaleResult {
  // applied | skipped_few_lights | skipped_few_hot_pixels | skipped_out_of_range
  std::string status = "skipped_few_lights";
  double scale = 1.0;       // factor applied to the dark's deviation from its level
  double measured = 1.0;    // median ratio lights/dark at the hot pixels (1: not measured)
  int scale_pixels = 0;     // hot pixels the ratio was measured on
  int light_samples = 0;    // lights read
  std::vector<DarkScaleSample> parity;
  std::array<DarkScaleSample, 2> chronological;
  std::array<int, 2> chronological_lights{};
  std::optional<double> ratio_mad_sigma, ratio_p16, ratio_p84;
  double noise_sigma = 0.0; // robust sigma of the dark's pixel residual before scaling
};

// Rewrites `dark` in place. `read_light(k)` returns light k of `light_count`
// in the dark's geometry (an empty matrix when it cannot be read); up to
// `max_samples` lights, spread evenly over the session, are read.
DarkScaleResult scale_master_dark(Matrix2Df &dark, bool osc, std::size_t light_count,
                                  const std::function<Matrix2Df(std::size_t)> &read_light,
                                  std::size_t max_samples = 40);

}  // namespace tile_compile::image
