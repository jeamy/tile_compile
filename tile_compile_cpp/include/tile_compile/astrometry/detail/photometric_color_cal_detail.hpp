#pragma once

#include "tile_compile/astrometry/photometric_color_cal.hpp"

namespace tile_compile::astrometry::detail {

double measure_aperture_flux(
    const Matrix2Df &image, double cx, double cy,
    double aperture_radius, double annulus_inner_radius,
    double annulus_outer_radius, const std::string &background_model,
    const std::vector<uint8_t> *support_mask = nullptr);

// Applies a fitted diagonal PCC matrix around each channel background, then
// handles background neutralization independently according to the PCC mode.
void apply_diagonal_color_correction(
    Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
    const ColorMatrix &matrix, double chroma_strength,
    const std::string &background_neutralization_mode,
    const std::vector<uint8_t> &analysis_mask,
    const std::vector<uint8_t> *output_mask = nullptr,
    bool verbose = false);

// Plateau of clipped pixels near the top of one channel: in the top 1 % of
// the valid pixels, 400 logarithmic bins between that percentile and the
// maximum; a bin counts if it holds >= 30 pixels and >= 8x the median of
// the 20 bins from 24 to 5 below it. The fullest such bin wins; the level is
// the median of the pixels in it and its two neighbours (up to the
// maximum when the plateau is the top bin). 0 if none. `plateau_pixels`:
// the pixels within 1 % of the level.
double detect_channel_white_plateau(const Matrix2Df &X,
                                    const std::vector<uint8_t> *mask,
                                    int *plateau_pixels = nullptr);

// One white level for the image: the channels' plateaus must agree within
// 3 % of their median in at least two channels (a channel's plateau with
// more pixels above 1.02x its level than within 1 % of it does not count); a channel without its own
// plateau (or one off the others) takes the agreeing channels' median.
WhiteLevel detect_white_level(const Matrix2Df &R, const Matrix2Df &G,
                              const Matrix2Df &B,
                              const std::vector<uint8_t> *mask);

// Blends R,G,B (after the PCC apply) towards a target colour at the same
// Rec.709 luminance with weight smoothstep((t - knee) / (1 - knee)), where t
// is max_c in_c / level_c of the input before the apply, its 5x5 maximum
// averaged over 5x5 (the transition lies outside the clipped area).
// color: ring = the chroma of the unclipped pixels around the clipped area
// (neutral where none are near), neutral = grey. Pixels with t <= knee,
// outside the mask or not finite are left untouched.
void protect_saturated_highlights(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                  const Matrix2Df &R_in, const Matrix2Df &G_in,
                                  const Matrix2Df &B_in,
                                  const WhiteLevel &white, double knee,
                                  const std::vector<uint8_t> *mask,
                                  long long *changed = nullptr,
                                  long long *full = nullptr,
                                  const std::string &color = "ring");

} // namespace tile_compile::astrometry::detail
