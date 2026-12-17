#pragma once

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tile_compile::reconstruction {

struct LumaDenoiseStats {
  bool applied = false;
  std::uint64_t valid_pixels = 0;
  double input_luma_sigma = 0.0;
  double star_protected_fraction = 0.0;
  double structure_protected_fraction = 0.0;
  double extended_source_raw_fraction = 0.0;
  double extended_source_protected_fraction = 0.0;
  double extended_source_sky_median = 0.0;
  double extended_source_sky_sigma = 0.0;
  double extended_source_threshold = 0.0;
  double combined_protected_fraction = 0.0;
  double mean_protection = 0.0;
  double mean_denoise_fraction = 0.0;
  double effective_blend_amount = 0.0;
  double fwhm_before = 0.0;
  double fwhm_after = 0.0;
  double fwhm_delta_pct = 0.0;
  int matched_stars = 0;
  bool guard_rejected = false;
  std::string guard_reason;
  int backoff_steps = 0;
  // Plan part 2 (§2.2.3). noise_source_used: "global", "image",
  // "effective_support" or "global_fallback" (effective_support without a
  // map: the "global" result). guard_reason/backoff_steps above are the core guard's (on the
  // s == 1 result, identical to "global"); the edge guard judges only the
  // excess of s at the under-covered edge: "disabled", "passed",
  // "insufficient_stars", "global_fallback" (the "global" result kept) or
  // "no_low_support" (s == 1 everywhere). guard_band_px: beyond this
  // distance from s > 1 the result equals "global" bit for bit.
  std::string noise_source_used = "global";
  std::string edge_guard_reason;
  int edge_backoff_steps = 0;
  int edge_matched_stars = 0;
  double edge_fwhm_delta_pct = 0.0;
  double edge_fwhm_delta_vs_global_pct = 0.0;
  int guard_band_px = 0;
  double low_support_fraction = 0.0;
};

struct LumaDenoiseDiagnostics {
  Matrix2Df star_mask;
  Matrix2Df structure_mask;
  Matrix2Df extended_source_mask;
  Matrix2Df combined_mask;
  Matrix2Df effective_amount;
};

// Denoises the RGB planes' shared luminance in place, reconstructing R/G/B
// by adding the same smooth per-pixel brightness delta to each channel
// (every additive channel difference is preserved exactly; RGB ratios and
// perceptual saturation are not invariant under a common offset). Called on the post-stack linear RGB,
// before BGE/PCC/HMS -- see LumaDenoiseConfig's comment for why this stage
// exists, and why the reconstruction is additive rather than ratio-based.
// `protection_mask_out`, when non-null, is resized to r's shape and filled
// with the combined protection mask used for this call -- see
// chroma_denoise_rgb_inplace's equivalent parameter. `support_scale` is the
// noise scale s(y,x) of image::build_support_maps (r's shape), used only with
// wavelet.noise_source "effective_support".
LumaDenoiseStats luma_denoise_rgb_inplace(
    Matrix2Df& r, Matrix2Df& g, Matrix2Df& b,
    const config::LumaDenoiseConfig& cfg,
    Matrix2Df* protection_mask_out = nullptr,
    const std::vector<std::uint8_t>* valid_mask = nullptr,
    LumaDenoiseDiagnostics* diagnostics = nullptr,
    const Matrix2Df* support_scale = nullptr);

// Distance (px) beyond which the "effective_support" result equals "global"
// bit for bit: max(protect_px, bilateral_px) of the effective configuration
// (plan part 2, §2.2.1, with the bilateral boundary fill added).
int luma_denoise_guard_band_px(const config::LumaDenoiseConfig& cfg);

} // namespace tile_compile::reconstruction
