#pragma once

#include "tile_compile/core/types.hpp"

#include <optional>

namespace tile_compile::image {

struct StarProfile {
  double halfmax_px;
  double moment_fwhm_px;
  double peak;
  double aperture_flux;
};

// Both widths use the same local background and 13x13 window.
std::optional<StarProfile> measure_star_profile(const Matrix2Df &image, int x,
                                                int y);

} // namespace tile_compile::image
