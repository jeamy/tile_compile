#pragma once

// Ensemble star-flux photometric scaling (Methodik v3.3.9 §5.2 step 3a).
//
// The exposure-time ratio (§5.2 step 3b) is only valid when every frame has
// the same optical throughput. Mixed sessions (another gain, another filter,
// another night's transparency) leave frames at very different signal levels
// after normalization: on the 2026-12-17 M16 set the Astro-filter frames sat
// at about R 11.8, G 7.8, B 13.0 times the VIS frames. This module measures
// the remaining scale per frame and channel from a fixed star set:
//
//   1. stars are picked once, on the registration reference frame, and placed
//      on the common canvas;
//   2. every registered frame measures each star's aperture flux per channel
//      (annulus median as local background) at its canvas position mapped
//      through the frame's canvas_to_source warp;
//   3. flux[f, s] = scale[f] * F[s] is solved per channel by alternating
//      medians in log space, so no single noisy reference frame sets the
//      scale; stars with a large scatter are dropped and the fit repeated;
//   4. the scales are normalized to a median of 1 over the measured frames.
//
// Coordinates follow the sampling plan's edge convention: pixel (x, y) has its
// centre at (x + 0.5, y + 0.5).

#include "tile_compile/core/types.hpp"

#include <array>
#include <string>
#include <vector>

namespace tile_compile::image {

struct EnsemblePhotometryParams {
  // Aperture and sky annulus radii in source pixels.
  float aperture_radius_px = 16.0f;
  float annulus_inner_px = 20.0f;
  float annulus_outer_px = 30.0f;
  // Reference star detection.
  int max_stars = 400;
  float detection_sigma = 25.0f;
  // Brightest detections dropped as possibly saturated (fraction).
  float drop_brightest_fraction = 0.05f;
  // A measurement is invalid when any of its channel's aperture pixels
  // reaches this fraction of the frame's channel maximum (saturation guard).
  float saturation_fraction = 0.95f;
  // A star enters the fit when it is measured positive in at least this
  // fraction of the frames.
  float min_star_presence = 0.5f;
  // After the first fit, stars above this percentile of the median absolute
  // log residual are dropped.
  float star_scatter_keep_percentile = 70.0f;
  // A frame needs at least this many measured stars for its own scale.
  int min_stars_per_frame = 8;
  // The whole solution needs at least this many stars in the fit...
  int min_stars_total = 12;
  // ...and own scales for at least this fraction of the frames.
  float min_measured_frame_fraction = 0.5f;
  int iterations = 10;
};

/// Channel layout of a frame: 1 channel (MONO, the whole image) or 3 (R, G, B
/// of a Bayer mosaic; both G sites count as G).
struct PhotometryChannelLayout {
  int channels = 1;
  // For OSC: (row parity, col parity) of R and B; every other site is G.
  int r_row = 0, r_col = 0, b_row = 1, b_col = 1;

  static PhotometryChannelLayout mono();
  static PhotometryChannelLayout osc(const std::string &bayer_pattern);
  int channel_of(int y, int x) const;
};

struct CanvasStar {
  double x = 0.0;  // canvas coordinates (edge convention)
  double y = 0.0;
  float detection_value = 0.0f;
};

/// Picks up to `params.max_stars` isolated, extended sources on a frame. The
/// frame is binned 2x2 (luminance for a mosaic, which also rejects single hot
/// pixels together with the 5x5 box smoothing), local maxima of a 15x15
/// window above `detection_sigma` noise units count, the brightest
/// `drop_brightest_fraction` are dropped. Returns source coordinates (edge
/// convention), brightest first; ties are broken by position.
std::vector<CanvasStar> detect_photometry_stars(const Matrix2Df &frame,
                                                const EnsemblePhotometryParams &params);

/// Aperture flux per star and channel of one frame. `canvas_to_source` maps a
/// canvas coordinate to this frame's source coordinate. Entries are NaN where
/// the aperture or annulus leaves the frame, a pixel is not finite, or the
/// saturation guard trips. Result: [star][channel].
std::vector<std::array<float, 3>> measure_aperture_fluxes(
    const Matrix2Df &frame, const WarpMatrix &canvas_to_source,
    const std::vector<CanvasStar> &stars, const PhotometryChannelLayout &layout,
    const EnsemblePhotometryParams &params);

struct EnsembleChannelSolution {
  // One entry per frame; NaN where the frame had too few measured stars.
  std::vector<float> scale;
  // Median absolute log residual per frame (NaN when unmeasured).
  std::vector<float> residual;
  std::vector<int> stars_used_per_frame;
  int stars_in_fit = 0;
  int measured_frames = 0;
  bool ok = false;
  std::string reason;
};

/// Solves flux[f][s] = scale[f] * F[s] for one channel; `flux` holds a row per
/// frame (NaN or <= 0 is unmeasured). Scales are normalized to a median of 1
/// over the measured frames.
EnsembleChannelSolution solve_ensemble_scales(
    const std::vector<std::vector<float>> &flux,
    const EnsemblePhotometryParams &params);

/// Fills the NaN entries of `scale` from the nearest measured frame by index
/// (frames are in acquisition order; a tie takes the earlier one). Returns the
/// number of filled entries. Leaves `scale` unchanged when nothing is measured.
int fill_unmeasured_scales(std::vector<float> &scale);

}  // namespace tile_compile::image
