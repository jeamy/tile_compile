#pragma once

#include "tile_compile/astrometry/gaia_catalog.hpp"
#include "tile_compile/astrometry/wcs.hpp"
#include "tile_compile/core/types.hpp"

#include <array>
#include <string>
#include <vector>

namespace tile_compile::astrometry {

// 3x3 color correction matrix
using ColorMatrix = std::array<std::array<double, 3>, 3>;

// Result of aperture photometry for one star
struct StarPhotometry {
    double ra, dec;           // sky position
    double px, py;            // pixel position
    double flux_r, flux_g, flux_b;  // instrumental flux
    double cat_r, cat_g, cat_b;     // catalog synthetic flux
    double quality_weight;    // robust-fit weight (currently uniform)
    float  mag;               // catalog magnitude
    float  teff = 0.0f;       // effective temperature (K), 0 = unknown
    bool   valid;             // true if measurement is usable
};

// PCC configuration
struct PCCConfig {
    double aperture_radius_px = 8.0;   // aperture radius in pixels
    double annulus_inner_px   = 12.0;  // sky annulus inner radius
    double annulus_outer_px   = 18.0;  // sky annulus outer radius
    double mag_limit          = 14.0;  // faintest catalog star to use
    double mag_bright_limit   = 6.0;   // brightest (avoid saturation)
    int    min_stars          = 10;    // minimum stars for reliable fit
    double sigma_clip         = 2.5;   // sigma clipping for outlier rejection

    // Local annulus background model
    std::string background_model = "plane"; // median | plane
    double max_condition_number = 3.0; // stability guard (>= 1)
    double max_residual_rms = 0.35;    // robust residual guard

    // Adaptive radii controls (resolved in runner for auto_fwhm)
    std::string radii_mode = "auto_fwhm"; // fixed | auto_fwhm
    double aperture_fwhm_mult = 1.8;
    double annulus_inner_fwhm_mult = 3.0;
    double annulus_outer_fwhm_mult = 5.0;
    double min_aperture_px = 4.0;

    // Optional per-pixel common-overlap support mask from reconstruction.
    // When provided, PCC rejects stars whose aperture/annulus is not
    // sufficiently supported by the common-valid canvas region.
    std::vector<uint8_t> common_valid_mask;
    int common_mask_rows = 0;
    int common_mask_cols = 0;
    double min_aperture_common_fraction = 0.85;
    double min_annulus_common_fraction = 0.70;

    // Optional output canvas mask. Unlike `common_valid_mask`, this governs
    // only which pixels may be written to the visible PCC output.
    std::vector<uint8_t> output_valid_mask;
    int output_mask_rows = 0;
    int output_mask_cols = 0;
    
    bool apply_attenuation = false;
    double chroma_strength = 1.00;
    double k_max = 3.20;
    std::string background_neutralization_mode = "auto"; // always | auto | off

    // Highlight protection after the apply: pixels at the sensor's white
    // level carry no colour (one channel clipped, the others still rising),
    // and the PCC gains turn them into a colour cast (Canon M42 core
    // magenta, R x1.31, B x1.56 on a clipped G). auto: the white level is
    // found as a plateau near the top of each channel's histogram in the
    // input; without one (two channels agreeing within 3 %) nothing changes.
    // Pixels whose input reaches `highlight_knee` of the white level in any
    // channel are blended towards `highlight_color` at the same luminance;
    // all others stay bit-identical.
    // Above the knee: ring = the chroma of the unclipped pixels around the
    // clipped area at the pixel's luminance, neutral = grey at it.
    std::string highlight_protection = "auto"; // auto | off
    double highlight_knee = 0.85;              // (0.5, 0.99)
    std::string highlight_color = "ring";      // ring | neutral

    // Stars left out as saturated, by the 3x3 maximum at their position in
    // any channel. percentile: 0.995 x the channel's 99.9th percentile of the
    // positive pixels, which follows star density rather than saturation.
    // white_level: `saturation_white_fraction` of `saturation_white_level`,
    // the sensor's white level in the units of this image. The caller has to
    // prove it (pcc_white_level.hpp); while a channel is 0, percentile
    // applies and the result names `saturation_unproven`.
    std::string saturation_rule = "percentile"; // percentile | white_level
    double saturation_white_fraction = 0.70;    // [0.30, 0.95]
    std::array<double, 3> saturation_white_level = {{0.0, 0.0, 0.0}};
    std::string saturation_unproven = "white_level_not_given";
};

// Which saturation rule measure_stars applied, and what it did.
struct SaturationGuard {
    std::string rule = "percentile";     // percentile | white_level
    std::string fallback_reason;         // why not the white_level asked for
    std::array<double, 3> threshold = {{0.0, 0.0, 0.0}}; // R, G, B; 0 = none
    int stars_rejected = 0;
};

// White level of the input, one per channel (detail::detect_white_level).
struct WhiteLevel {
    bool found = false;
    std::array<double, 3> level = {{0.0, 0.0, 0.0}};
    std::array<int, 3> plateau_pixels = {{0, 0, 0}};
    int channels_detected = 0;  // channels with a plateau of their own
    int channels_agreeing = 0;  // of those, within 3 % of their median
    int channels_reaching = 0;  // with a single plateau: other channels whose
                                // pixels reach its level without a plateau
};

// PCC result
struct PCCResult {
    ColorMatrix matrix;       // 3x3 color correction matrix
    int    n_stars_matched;   // stars matched in image
    int    n_stars_used;      // stars used after outlier rejection
    double residual_rms;      // RMS of fit residuals
    double determinant;       // determinant of fitted matrix
    double condition_number;  // condition number of fitted matrix
    std::string apply_mode = "linear";
    // The linear part of the transform applied to the pixels (d out / d in,
    // the same for every pixel): the effective diagonal gains in
    // affine_diagonal mode, the matrix in linear mode. Offsets (background
    // pivot, neutralization) are not part of it. Not valid in the attenuated
    // modes, whose gain depends on the pixel.
    bool   applied_linear_valid = false;
    ColorMatrix applied_linear = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    // Highlight protection: off | no_white_level | applied. applied_linear
    // is kept valid: the protection changes only pixels at and just around
    // the white level, where the image is a flat plateau that a post-stack
    // denoise pass barely changes (not measured on a run with denoise on).
    std::string highlight_protection = "off";
    WhiteLevel white_level;
    SaturationGuard saturation;
    long long highlight_pixels = 0;      // pixels changed (weight > 0)
    long long highlight_full_pixels = 0; // pixels made fully neutral
    bool   success;
    std::string error_message;
};

// Perform aperture photometry on catalog stars in the stacked RGB image
std::vector<StarPhotometry> measure_stars(
    const Matrix2Df &R, const Matrix2Df &G, const Matrix2Df &B,
    const WCS &wcs,
    const std::vector<GaiaStar> &catalog_stars,
    const PCCConfig &config = PCCConfig(),
    SaturationGuard *saturation = nullptr);

// Fit a 3x3 color correction matrix from star measurements
PCCResult fit_color_matrix(const std::vector<StarPhotometry> &stars,
                           const PCCConfig &config = PCCConfig());

// Apply the color correction matrix to RGB channels (in-place)
void apply_color_matrix(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                        const ColorMatrix &matrix, bool apply_attenuation = true);

// Full PCC pipeline: catalog query + photometry + matrix fit + apply
// Returns the result; R/G/B are modified in-place if successful
PCCResult run_pcc(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                  const WCS &wcs,
                  const std::vector<GaiaStar> &catalog_stars,
                  const PCCConfig &config = PCCConfig());

} // namespace tile_compile::astrometry
