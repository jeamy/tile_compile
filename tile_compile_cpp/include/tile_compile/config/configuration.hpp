#pragma once

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <yaml-cpp/yaml.h>

namespace tile_compile::config {

namespace fs = std::filesystem;

struct OutputConfig {
  std::string registered_dir = "registered";
  bool write_registered_frames = false;
};

struct DataConfig {
  int image_width = 0;
  int image_height = 0;
  std::string color_mode = "OSC";
  std::string bayer_pattern = "auto";
};

struct LinearityConfig {
  bool enabled = true;
  int max_frames = 8;
  float min_overall_linearity = 0.9f;
  std::string strictness = "strict"; // strict | moderate | permissive
};

// Sensor-fixed pattern measured from the lights themselves and removed from
// every calibrated light before registration (walking-noise suppression).
// Per time segment of the session (input order): the per-pixel temporal median
// of the calibrated lights, each CFA parity plane minus its own median; only
// its small scales (the median minus a clipped box mean of smooth_px sensor
// pixels), set to zero on extended objects and star residues that the motion
// of the sky did not remove. A segment is corrected only when the sky moved
// enough on the sensor (max_shift_density) and when the measured pattern is
// stronger than the noise its own estimate adds (min_gain). Off by default.
struct SensorPatternConfig {
  bool enabled = false;
  int segments = 3;                  // time segments of the session
  int min_frames_per_segment = 60;   // fewer segments when the session is short
  float smooth_px = 30.0f;           // sensor px; scales above it are kept
  float object_sigma = 5.0f;         // extended-object mask threshold
  float star_radius_px = 3.0f;       // sensor px; motion test radius
  float max_shift_density = 0.4f;    // max share of frames within star_radius_px of one position
  float min_gain = 5.0f;             // pattern variance / estimator noise variance
  bool coarse = true;                // also the scales above smooth_px, from the motion
  bool operator==(const SensorPatternConfig &) const = default;
  // Throws ValidationError naming `prefix` (e.g. "calibration.sensor_pattern.").
  void validate(const std::string &prefix) const;
};

struct CalibrationConfig {
  bool use_bias = false;
  bool use_dark = false;
  bool use_flat = false;
  bool bias_use_master = false;
  bool dark_use_master = false;
  bool dark_already_bias_corrected = false;
  // Scale the master dark to the strength its hot pixels have in the lights
  // (image/dark_scale.hpp).
  bool dark_scale = false;
  bool flat_use_master = false;
  bool dark_auto_select = true;
  float dark_match_exposure_tolerance_percent = 5.0f;
  bool dark_match_use_temp = false;
  float dark_match_temp_tolerance_c = 2.0f;
  std::string bias_dir;
  std::string darks_dir;
  std::string flats_dir;
  std::string bias_master;
  std::string dark_master;
  std::string flat_master;
  std::string pattern = "*.fit;*.fits;*.fts;*.fit.fz;*.fits.fz;*.fts.fz";
  // Names of the flats in flats_dir; empty = pattern.
  std::string flat_pattern;
  SensorPatternConfig sensor_pattern;
};

struct NormalizationConfig {
  bool enabled = true;
  std::string mode = "background";
  bool per_channel = true;
  // Photometric scale P of each frame and channel (Methodik v3.3.9 §5.2
  // step 3): ensemble_star_flux measures it from a fixed star set after
  // registration on top of the exposure ratio; exposure_ratio keeps t_f/t_ref.
  std::string photometric_scale = "ensemble_star_flux";
};

struct RegistrationConfig {
  std::string engine = "triangle_star_matching"; // triangle_star_matching |
                                                 // star_similarity | hybrid_phase_ecc |
                                                 // robust_phase_ecc
  std::string transform_model = "similarity";    // similarity | affine
  bool enable_star_pair_fallback = true;
  bool allow_rotation = true;
  // When true, the pipeline detects strong field rotation (Alt/Az mount) from
  // the first few frames and automatically overrides engine to
  // triangle_star_matching + transform_model=affine if the configured engine
  // would likely fail (e.g. robust_phase_ecc with allow_rotation=true).
  bool auto_engine = true;
  // Rotation threshold in degrees per frame above which auto_engine triggers.
  float auto_engine_rotation_threshold_deg = 0.05f;
  int star_topk = 150;
  int star_min_inliers = 4;
  float star_inlier_tol_px = 4.0f;
  float star_dist_bin_px = 5.0f;
  bool reject_outliers = true;
  float reject_cc_min_abs = 0.25f;
  float reject_shift_px_min = 100.0f;
  /// A model-predicted warp (field-rotation model, not measured) whose median
  /// matched-star residual on the registration proxy exceeds this many proxy
  /// pixels, or whose residual cannot be measured, removes the frame from the
  /// stack. 0 disables the check.
  float model_prediction_max_residual_px = 0.7f;
  float reject_shift_median_multiplier = 5.0f;
  float reject_scale_min = 0.92f;
  float reject_scale_max = 1.08f;
  // max_blind_chain_depth and blind_chain_strong_anchor_cc were removed
  // 2026-12-19: the registration never builds a blind chain deeper than one
  // step, so neither limit was ever reached. The migration strips them.
  // Astrometric rescue (§4.13)
  bool use_astrometry = true;                  // Enable astrometric rescue
  // Local background subtraction for star detection (§4.4, §8.D)
  bool enable_local_background_subtraction = false;
  // Shift-consistency filter radius for triangle_star_matching (px on proxy).
  // Must cover the maximum expected inter-frame shift.  For equatorial mounts
  // 60 px is sufficient; for Alt/Az sessions (e.g. DWARF II) use 200-400 px.
  float star_shift_radius_px = 200.0f;
  // Conservative affine fine registration on already aligned proxy stars.
  // Enabled by default; rejected candidates leave the original warp unchanged
  // and are reported in global_registration.json.
  bool affine_refinement_enabled = true;
  // Smooth local inverse displacement field fitted after the affine/global
  // warp. Held-out, coverage, Jacobian, NCC, and overlap gates must all pass;
  // otherwise prewarp uses the unchanged affine/global warp.
  bool smooth_local_refinement_enabled = true;
  // OSC: demosaic before prewarp, then reconstruct the RGB channels directly
  // (instead of CFA prewarp + post-stack debayer).
  bool debayer_first = true;
  // prewarp_interpolation and pre_debayer_method were removed 2026-11-23:
  // parsed and validated, but never passed on (the prewarp always used
  // cubic, no demosaic step read the method). The migration strips them.
};

// §4.1, §8.B — effective blind-chain depth: N/10, at least 12, at most 50.
inline int get_effective_chain_depth(int num_frames) {
  return std::clamp(num_frames / 10, 12, 50);
}

struct ChromaDenoiseConfig {
  struct StarProtectionConfig {
    bool enabled = true;
    float threshold_sigma = 2.2f;
    int dilate_px = 2;
  } star_protection;

  struct StructureProtectionConfig {
    bool enabled = true;
    float gradient_percentile = 85.0f;
  } structure_protection;

  // Protects extended smooth-emission regions (galaxy disks, nebula halos) from
  // chroma denoising.  The protection mask is derived from a heavily-smoothed
  // luma image: any pixel whose smoothed luma exceeds
  //   sky_median + luma_sigma × sky_sigma
  // is treated as extended-source foreground and is blended back to the
  // original chroma (same mechanism as star_protection / luma_guard).
  struct ExtendedSourceProtectionConfig {
    bool enabled = false;
    float luma_sigma = 2.5f; // detection threshold above sky background (in σ)
    int   dilate_px  = 30;   // dilation applied after detection; covers PSF halos
  } extended_source_protection;

  struct ChromaWaveletConfig {
    bool enabled = true;
    int levels = 3;
    float threshold_scale = 1.25f;
    float soft_k = 1.0f;
  } chroma_wavelet;

  struct ChromaBilateralConfig {
    bool enabled = true;
    float sigma_spatial = 1.2f;
    float sigma_range = 2.0f; // multiplier of measured background chroma sigma
  } chroma_bilateral;

  // Luminance-guided Joint Guided Filter (O(N), 32-bit float) for chroma
  // planes. Uses linear luma Y as the guide image so star and nebula edges
  // stop color bleeding while smoothing flat background chroma mottling.
  struct ChromaGuidedConfig {
    bool enabled = false; // off: existing chroma_denoise configs keep their result
    int radius = 4;
    float eps_sigma_scale = 2.0f; // eps = (eps_sigma_scale * sigma_y)^2
  } chroma_guided;

  struct BlendConfig {
    std::string mode = "chroma_only"; // chroma_only
    float amount = 0.85f;
  } blend;

  // Removes smooth, large-scale (block-sized-and-up) chroma bias/variation
  // from the background -- the wavelet/bilateral stages below only shrink
  // *detail* relative to a progressively-blurred low-pass version and by
  // construction never touch that low-pass (DC/large-scale) remainder, so a
  // background color cast/blotch wider than roughly
  // 2^(chroma_wavelet.levels-1) * 0.75 px is architecturally invisible to
  // them. This stage estimates a coarse block-median surface of each chroma
  // plane using ONLY unprotected (background) pixels -- so real extended-
  // source/star color never contributes to the estimate -- smooths it into a
  // continuous field, and subtracts `strength` of its deviation from the
  // surface's own global background median (so the overall background
  // chroma level, e.g. real sky-glow color, is preserved; only spatial
  // *variation* across it is flattened). Default off: opt-in, since it
  // changes pixel values in the background beyond what the previous
  // filters did.
  struct LargeScaleBiasConfig {
    bool enabled = false;
    int block_size = 32;     // px, grid cell size for the block-median estimate
    float blur_sigma = 24.0f; // px, Gaussian smoothing of the block grid -> surface
    float strength = 1.0f;    // 0..1, fraction of the estimated bias removed
  } large_scale_bias;

  bool enabled = false;
  std::string mode = "manual"; // off | manual | auto
  // mode=auto scales blend.amount on the chroma noise excess: the measured
  // chroma/luma sigma ratio divided by the ratio independent channel noise
  // would give (1 = independent channel noise). Provisional defaults: not yet
  // calibrated on a set of runs.
  float auto_min_excess = 0.5f;  // skip in mode=auto at or below this excess
  float auto_full_excess = 1.0f; // full blend in mode=auto at or above this
  std::string color_space = "ycbcr_linear";      // ycbcr_linear | opponent_linear
  std::string apply_stage = "post_pcc"; // post_stack_linear | post_pcc
  bool protect_luma = true;
  float luma_guard_strength = 0.75f;
  // Chroma noise excess at which the wavelet/bilateral strength and the blend
  // are left as configured (see `adapt` in chroma_denoise.cpp): adaptation =
  // clamp(excess / adaptation_reference_excess, 0.8, 1.4). The excess is the
  // measured chroma/luma sigma ratio over the ratio independent channel noise
  // would give, so it is independent of scale, colour space and PCC gains.
  // Was adaptation_reference_ratio on the raw ratio (migrated on load), which
  // put independent channel noise at ~1.9 and so nearly every run at 1.4.
  float adaptation_reference_excess = 1.0f;
  // Luminance the chroma pass keeps unchanged. color_space: the Y of
  // color_space (0.25/0.5/0.25 or 1/3 each), the previous behaviour.
  // hms_profile: the luminance hypermetric_stretch stretches (the weights of
  // its sensor_profile); one common offset per pixel restores it after the
  // pass, the chroma differences stay as denoised. With color_space the HMS
  // luminance takes part of the chroma noise (measured: +14 % on M31).
  // Default hms_profile since 2026-11-23 (only runs with a chroma pass).
  std::string preserve_luminance = "hms_profile"; // color_space | hms_profile
  // Measure the chroma noise excess (mode=auto, adaptation) on the image as
  // it would be without the earlier denoise passes. luma_denoise lowers the
  // luma sigma and so inflates the excess (measured on M42: 0.97 -> 2.40).
  // Off: measured on the image as the pass gets it (previous behaviour).
  // Default on since 2026-11-23.
  bool excess_from_pre_denoise = true;
};

// Luminance noise reduction on the post-stack linear RGB, applied before
// BGE/PCC/HMS. The CFA-forward-drizzle pipeline has no luma denoise stage
// of its own -- the single-method cutover retired the old Classic
// pipeline's per-tile soft-threshold + Wiener denoise (tile_denoise) and it
// was never reimplemented for forward-drizzle output; chroma_denoise only
// ever touches chroma (protect_luma is unconditional there). This closes
// that gap: a multi-level wavelet soft-threshold denoise on the derived
// luma, reconstructed by adding the same smooth per-pixel brightness delta
// to R/G/B (not by rescaling each channel's RATIO to luma -- that divides
// two independently-noisy, correlated quantities and amplifies noise
// exactly where it is proportionally largest: faint background and the
// partially-protected PSF wings around stars). The additive delta leaves
// every additive channel difference exactly. It does not preserve RGB ratios
// or perceptual saturation when the brightness correction is large.
struct LumaDenoiseConfig {
  struct StarProtectionConfig {
    bool enabled = true;
    float threshold_sigma = 6.0f;
    int dilate_px = 8;
    // 0: the cut is threshold_sigma above the image-wide sky median, so a
    // nebula or galaxy core brighter than that is protected like a star and
    // left undenoised. > 0: the cut is above a local background (an opening
    // with a square of side 2r+1, r = local_background_px), so only sources
    // narrower than about 2r are taken for stars, against the local noise
    // (a noisier stack edge does not turn into stars). r should exceed the
    // radius of the largest star core; a saturated core wider than the
    // opening leaves a ring, which is filled. Measured on
    // tests/test_denoise_ground_truth.cpp (10 sigma nebula core): r 12 gives
    // a structure error of 0.55 instead of 0.83 sigma (0.52 without star
    // protection) at the same star error, flux, FWHM and peak; the
    // protected share falls from 10 % to 5 %. On real stacks the M31 and
    // M42 cores and the noisy canvas edges leave the star mask, more faint
    // stars enter it.
    int local_background_px = 0;
  } star_protection;

  struct StructureProtectionConfig {
    bool enabled = true;
    float gradient_percentile = 90.0f;
  } structure_protection;

  // Same concept as chroma_denoise's extended_source_protection: star_
  // protection covers only bright point sources, and structure_protection
  // only pixels with a locally steep gradient (a real edge) -- neither
  // protects broad, smoothly-varying but real nebulosity (diffuse gas,
  // large galaxy discs), whose local point-to-point gradient is often
  // comparable in scale to background noise itself. Off by default.
  struct ExtendedSourceProtectionConfig {
    bool enabled = false;
    float luma_sigma = 2.5f; // detection threshold above sky background (in σ)
    int   dilate_px  = 30;   // dilation applied after detection; covers PSF halos
  } extended_source_protection;

  struct WaveletConfig {
    bool enabled = true;
    int levels = 3;
    float threshold_scale = 1.5f;
    float soft_k = 1.0f;
    // Amplifies (rather than only denoises) per-level detail coefficients
    // that are robustly above the noise floor (> ~2x threshold_scale*sigma
    // at that level). 0 = pure denoise (previous behaviour). Coefficients
    // near the noise floor are never boosted -- only clearly-above-noise
    // ones -- so this is safe at coarser levels where spatial averaging has
    // already improved real-structure-vs-noise separation, but should stay
    // low/off at fine levels on data with poor per-pixel SNR (verified:
    // faint real nebula structure at ~1.5x noise sigma per pixel cannot be
    // boosted at a fine scale without amplifying noise by the same factor).
    float boost = 0.0f;
    // Off: one noise sigma per level for the whole image (the previous
    // behaviour). On: the threshold follows the local noise, estimated per
    // 64 px block from the finest detail level of the sky pixels (valid and
    // at most 3 robust sigma above the median), so a region with less
    // coverage (stack edges, mosaic seams) is thresholded at its own sigma
    // instead of the image-wide one. A bright nebula core is not measured:
    // its structure and photon noise would read as noise, and on a real M42
    // stack the Trapezium stars were smoothed; a mostly bright block takes
    // the median scale.
    // The same scale normalises the structure-protection gradient, which
    // would otherwise protect the noisier region wholesale. Measured on the
    // ground-truth fixture (tests/test_denoise_ground_truth.cpp) with one
    // half at twice the noise: the residual error on flat sky in the noisy
    // half drops from 0.62 to 0.39 of its local sigma; a uniform image
    // reaches 0.36 and is unchanged by the option. The price: the quieter
    // half is no longer thresholded at the mixed image-wide sigma, so its
    // sky error rises from 0.29 to 0.36 of its sigma (the uniform level). On
    // real stacks with uneven coverage (ic434a mosaic, rotated M42) the
    // high-pass sky noise of the noisiest tenth of the blocks falls to 0.22
    // instead of 0.44 / 0.39 of its input, the quietest third keeps 0.22
    // instead of 0.19; an evenly covered M31 stack barely changes. The
    // bilateral stage keeps its image-wide sigma, and so does star_protection
    // unless its local_background_px is set (that cut measures its own local
    // noise).
    bool local_noise = false;
    // Where the per-pixel noise scale of the thresholds comes from (plan
    // part 2, §2.2.3): "global" (none; with local_noise: true it acts as
    // "image"), "image" (sky_noise_scale, the local_noise behaviour) or
    // "effective_support" (s = clamp(sqrt(0.85 / u), 1, 4) from the stack's
    // coverage map: exactly 1 in the fully covered core, so the core keeps
    // the "global" result bit for bit outside guard_band_px, and only
    // under-covered rotation/mosaic edges are thresholded harder). Without a
    // coverage map "effective_support" keeps the "global" result
    // ("global_fallback"); local_noise: true means "image" whatever this says.
    // Default since 2026-12-17: on the 2026-12-16 IC434 and M42 stacks the
    // sky noise of the thinnest edges fell to 0.34-0.81 of the input instead
    // of 0.69-0.93, with the core bit for bit as "global".
    std::string noise_source = "effective_support";
  } wavelet;

  // Edge-preserving spatial smoothing applied after the wavelet stage, same
  // pattern as chroma_denoise's chroma_bilateral. The wavelet stage's
  // soft-thresholded reconstruction always adds back its coarsest
  // Gaussian-pyramid approximation level unmodified (see
  // denoise_luma_plane_inplace) -- that band still carries real background
  // noise the wavelet path structurally cannot remove, no matter how
  // aggressive levels/threshold_scale get. A bilateral pass targets that
  // residual directly instead of pushing wavelet levels past where
  // structure_protection can reliably keep real, low-contrast nebula
  // texture intact (measured on real M42 data: pushing wavelet levels to
  // the schema max stops improving background noise but does measurably
  // reduce nebula-core detail).
  struct BilateralConfig {
    bool enabled = false;
    float sigma_spatial = 1.5f;
    float sigma_range = 2.0f; // multiplier of measured background luma sigma
  } bilateral;

  // Fail-closed matched-star sharpness gate: detects bright stars once on
  // input Y, measures median FWHM and peak at the exact same positions before
  // and after blending, backs off blend_amount on regression, and rejects the
  // pass (output unchanged) when the regression persists or when fewer than
  // min_matched_stars stars can be measured.
  struct SharpnessGuardConfig {
    bool enabled = false; // off: existing luma_denoise configs keep their result
    float max_fwhm_increase_pct = 1.0f;
    int min_matched_stars = 15;
    int max_backoff_steps = 2;
  } sharpness_guard;

  bool enabled = false;
  float luma_guard_strength = 0.85f;
  float blend_amount = 0.85f;
};

struct DitheringConfig {
  bool enabled = false;
  float min_shift_px = 0.5f;
};

struct GlobalMetricsConfig {
  struct Weights {
    float background = 0.4f;
    float noise = 0.3f;
    float gradient = 0.3f;
    float fwhm = 0.0f;
    float roundness = 0.0f;
    float star_count = 0.0f;
  } weights;
  std::array<float, 2> clamp{-3.0f, 3.0f};
  bool adaptive_weights = false;
  float weight_exponent_scale = 1.0f; // G_f = exp(k · Q_f), k>1 → stronger differentiation
  // Multiplies G_f by the frame's inverse noise variance in normalized units,
  // (median sigma / sigma_f)^2: "capped" only lowers frames noisier than the
  // median, "full" also raises quieter ones, "off" leaves G_f alone.
  std::string noise_variance_weighting = "capped";
};

// ---------------------------------------------------------------------------
// Single-method reconstruction contract (CFA forward drizzle + multiband).
// Plan sections 6.1-6.3 / 11.2. This is the public `reconstruction:` config
// root; it is the only reconstruction configuration the pipeline consumes.
// ---------------------------------------------------------------------------

struct ReconstructionDiagnosticsConfig {
  std::string level = "summary";  // "summary" | "full"
};

struct ReconstructionDrizzleConfig {
  int internal_scale = 2;             // {1, 2}
  int output_scale = 1;              // {1, 2}, <= internal_scale
  std::string kernel = "square";     // MVP: only "square"
  float pixfrac = 0.8f;              // (0, 1]
  int robust_passes = 2;            // [1, 6]
  // Pilot + full-frame estimator: the hash-selected reservoir frames only
  // define the sigma-clip bounds; every frame is then tested against the
  // frozen bounds and accumulated. CPU and CUDA; default off.
  bool full_frame_estimator = false;
  int min_clip_contributors = 5;    // >= 2; below this no sigma/MAD clipping
  int chunk_rows = 0;               // 0 = budgeted stripes, <=256 rows; >0 budget-checked
  int chunk_halo_rows = -1;         // compatibility; exact footprint enumeration needs no output halo
  size_t memory_budget_mb = 0;      // MiB; 0 inherits runtime_limits (library: 512 MiB)
};

struct ReconstructionClippingConfig {
  float clip_sigma_low = 3.0f;      // > 0
  float clip_sigma_high = 3.0f;     // > 0
  // The former plan-11.8 step-8 veto (min_fraction / min_n_eff /
  // guard_fallback) is not part of the v2 kernel, which has no post-clip
  // veto: a pixel/channel without source support stays unsupported; below
  // drizzle.min_clip_contributors candidates (or on reservoir overflow) it
  // takes the unclipped weighted mean; otherwise the weighted mean of the
  // sigma-clip survivors. The keys are stripped by the legacy config migration.
  // Off by default (opt-in): the CFA forward-drizzle kernel runs the sigma/
  // MAD clip independently per (output pixel, color channel), because R/G/B
  // are drizzled straight from the raw, still-mosaiced Bayer samples --
  // each channel has its own native sub-pixel sampling grid (R and B each
  // ~1/4 of raw pixels, G ~1/2), by design (see
  // docs/forward_drizzle_v2_zielarchitektur_2026-09-12_de.md). In faint
  // regions, where per-channel candidate counts sit near
  // min_clip_contributors, that independence means the surviving frame set
  // is effectively an independent coin-flip per channel: verified on a
  // real M42 run, corr(R,B) detail = -0.41 in faint sky (negative --
  // anti-correlated -- vs. the positive correlation a real, achromatic
  // source would show), present already in forward_drizzle_multiband_*.fit
  // before any downstream chroma/luma denoise runs.
  //
  // When enabled, a FRAME is rejected consistently across every channel it
  // contributes to at a given output pixel, instead of each channel
  // re-deriving its own independent reject decision: each channel still
  // runs its own weighted-median/MAD clip pass unchanged (per-channel
  // VALUES are never compared against each other -- R and B sample
  // physically different sub-pixel positions, so there is no shared value
  // to test), but a frame is only actually dropped if
  // more than shared_frame_rejection_consensus of the channels that had a
  // candidate from it flagged it as an outlier (a strict comparison; at
  // least two such channels). This targets exactly the
  // failure mode above (independent per-channel noise in the survivor
  // *set*) without touching per-channel weights, footprints, sample
  // counts, or geometry -- so point-source (star) sharpness is
  // structurally unaffected, and a consensus (not union) rule means a
  // frame is kept unless most channels that saw it agree it's bad, so a
  // real per-channel faint-detail difference (not every source is equally
  // bright in R/G/B) does not itself get treated as an outlier vote.
  //
  // Implemented on both the CPU and CUDA forward-drizzle kernels (the CUDA
  // path splits finalize() into three kernels -- build the per-channel
  // clip, vote per pixel across channels, reduce -- since the vote step
  // needs a pixel's channels visible to the same thread; verified
  // bit-exact against the original single-kernel CUDA path at
  // shared_frame_rejection_consensus = 1.0, where the vote is a no-op).
  bool shared_frame_rejection = false;
  // Fraction (0,1] of the channels that had a candidate from a given frame
  // at a given pixel that must be exceeded by the share flagging it as an
  // outlier before it is rejected for ALL of those channels. 0.5 = majority. Lower values reject more
  // aggressively (closer to "any channel objects" = union); higher values
  // reject more conservatively (closer to "every channel must agree").
  float shared_frame_rejection_consensus = 0.5f;
  // Off by default. After the asymmetric median/MAD clip pass converges,
  // check the accepted set for a coherent SECOND population the ordinary
  // bound alone did not separate from the majority (e.g. a subset of frames
  // with a small but real registration/tracking offset at this exact pixel --
  // common with wide clip_sigma_low/clip_sigma_high, since those are
  // deliberately loosened to preserve genuine signal variance and so also
  // admit a coherent minority more readily). If the largest gap between
  // consecutive accepted values exceeds bimodal_veto_gap_sigma times the
  // pass's own MAD and splits off a minority side of at least 2 candidates
  // holding less than half the accepted weight, that minority is dropped.
  // Implemented on both the CPU and CUDA forward-drizzle kernels.
  bool bimodal_veto = false;
  // Multiple of the clip pass's MAD the largest accepted-value gap must
  // exceed before the split counts as a coherent second population rather
  // than ordinary spread. Lower values fire more readily.
  float bimodal_veto_gap_sigma = 2.5f;
};

struct ReconstructionCoverageGateConfig {
  int min_frames = 2;                       // >= 2
  float min_supported_fraction = 0.995f;    // (0, 1]
  float min_channel_n_eff_floor = 3.0f;     // >= 1
  float min_channel_n_eff_fraction = 0.15f; // (0, 1]
  int min_analysis_pixels = 1024;           // >= 1
  long long max_internal_hole_area_px = 0;  // >= 0
};

struct ReconstructionQualityPyramidConfig {
  int scales = 4;                   // [1, 8]
  int base_window_px = 4;           // >= 1
  float sharpness_weight = 0.6f;    // >= 0; sharpness_weight+snr_weight > 0
  float snr_weight = 0.4f;          // >= 0
  float score_scale = 1.8f;         // > 0
  float artifact_sigma = 3.0f;      // > 0
  float max_artifact_fraction = 0.25f;  // (0, 1]
};

struct ReconstructionQualityConfig {
  ReconstructionQualityPyramidConfig pyramid;
};

struct ReconstructionMultibandConfig {
  bool enabled = true;
  int levels = 3;                         // [1, 4]; >=2 needs pyramid.scales>=2
  float alpha_cap = 1.0f;                 // [0, 1]
  float fine_quality_exponent = 4.0f;     // >= 0
  float medium_quality_exponent = 2.0f;   // >= 0
  float min_quality_separation = 0.05f;   // 0 <= min < full <= 1
  float full_quality_separation = 0.20f;
  float min_effective_samples = 8.0f;     // 1 <= min < full
  float full_effective_samples = 24.0f;
};

// Candidate-selection gates of plan 15.3.4/15.3.5. Mirrors
// reconstruction::MultibandValidationConfig; kept in the config layer so the
// runner can populate the validation struct from the effective YAML.
struct ReconstructionMultibandValidationConfig {
  double fwhm_ratio_max = 0.95;               // > 0; multiband median FWHM <= x*raw
  double p90_fwhm_ratio_max = 1.00;           // > 0; vs raw
  double tail_ratio_max = 1.10;               // > 0; vs raw
  double elongation_ratio_max = 1.08;         // > 0; vs raw
  double background_rms_ratio_max = 1.05;     // > 0; vs UNIFORM (raw veto + promotion)
  double seam_ratio_max = 1.05;               // > 0; vs UNIFORM at support boundary
  int min_stars_fwhm = 20;                    // >= 0; stars needed for FWHM metric
  int min_stars_p90_tail_elongation = 30;     // >= 0; stars for p90/tail/elongation
  double max_fwhm_ci_relative_width = 0.10;   // > 0; bootstrap 95% CI width veto
};

struct ReconstructionConfig {
  bool delete_source_cache_after_run = false;
  float common_overlap_required_fraction = 1.0f;  // (0,1], dense frame footprints
  ReconstructionDiagnosticsConfig diagnostics;
  ReconstructionDrizzleConfig drizzle;
  ReconstructionClippingConfig clipping;
  ReconstructionCoverageGateConfig coverage_gate;
  ReconstructionQualityConfig quality;
  ReconstructionMultibandConfig multiband;
  ReconstructionMultibandValidationConfig multiband_validation;

  // Throws tile_compile::ValidationError on a contract violation (plan 6.3).
  void validate() const;
};

// Cross-frame static defect map in sensor space (hot and cold single-site
// defects), built once from up to max_probe_frames pilot frames before
// NORMALIZATION and repaired in memory in every frame before background
// estimation, the normalized-frame cache and the registration proxies.
// Hot pixels are searched only where the sky moved at least min_drift_px
// across the pilot frames (a local displacement map from tile phase
// correlation), so stars that stand still on the sensor are never taken for
// defects. Off by default.
struct StaticDefectMapConfig {
  bool enabled = false;
  float sigma_threshold = 3.8f;           // on z_score (temporal median, parity-normalized)
  float min_presence_fraction = 0.60f;    // share of pilot frames with the same sign
  float isolation_ratio_min = 4.0f;       // moving zone
  float isolation_ratio_slow_drift = 8.0f;  // transition band [min_drift_px, 2*min_drift_px)
  float min_drift_px = 2.0f;              // below: rest zone, no hot detection
  int min_frames = 8;
  int max_probe_frames = 32;
  float max_defect_fraction = 0.005f;     // cap; 4x this vetoes the pass
  float max_defect_density = 0.25f;       // per 32x32 block; above vetoes the pass
  bool correct_cold = true;
  bool operator==(const StaticDefectMapConfig &) const = default;
  // Throws ValidationError naming `prefix` (e.g. "stacking.static_defect_map.").
  void validate(const std::string &prefix) const;
};

struct StackingConfig {
  bool per_frame_cosmetic_correction = false;
  float per_frame_cosmetic_correction_sigma = 5.0f;
  StaticDefectMapConfig static_defect_map;
};

struct AstrometryConfig {
  bool enabled = false;
  std::string astap_bin;          // empty = default path
  std::string astap_data_dir;     // empty = default path
  int search_radius = 180;        // degrees (180 = blind solve)
};

struct BGEConfig {
  // On/off is expressed solely through `method` ("none" == disabled); there
  // is no separate `enabled` flag. A prior `bge.enabled` legacy field was
  // removed because it could disagree with `method` (whichever was set
  // last silently won depending on write order) -- see
  // docs/configuration_reference.md "bge.method" for the migration note.
  std::string method = "none"; // none | classic | autobge | auto

  // Programmatic BGE selection used when method == "auto".
  // The runner measures the background gradient strength of the stacked image
  // before deciding whether AutoBGE is needed.
  struct AutoDetectConfig {
    // Minimum gradient amplitude relative to sky median to trigger AutoBGE.
    // Gradient amplitude = (max − min of linear-plane fit) / median_sky.
    // Values below this threshold skip BGE entirely.
    float gradient_threshold = 0.05f;
    // When an extended source (galaxy, large nebula) is detected in the
    // background grid it is excluded from the AutoBGE sample points so the
    // polynomial/RBF fit uses only real sky pixels.
    // Detection: block-median grid residual > extended_source_sigma × sky_sigma.
    float extended_source_sigma = 3.0f;
    // Morphological dilation (px) applied to the detected extended-source mask
    // before it is used as a sampling exclusion region.
    int extended_source_dilate_px = 50;
  } auto_detect;

  struct AutoBGEConfig {
    int num_sample_points = 0;
    int poly_degree = 2;
    float rbf_smooth = 2.0f;
    int downsample_scale = 4;
    int patch_size = 35;
    std::string patch_estimator = "sigma_clipped_median";
    std::string stretch_mode = "linear";
    float stretch_target_median = 0.25f;
    int border_margin = 10;
    float bright_exclusion_fraction = 0.2f;
    int gradient_descent_max_iters = 100;
    int random_seed = 42;
    bool normalize_between_stages = true;
    bool apply_guards = true;
    std::string mono_mode = "rgb_duplicate";
    std::vector<std::vector<std::array<float, 2>>> exclusion_polygons;
    // Optional manually placed AutoBGE sample points. Normalized [0..1] in
    // the original image space.
    std::vector<std::array<float, 2>> user_sample_points;
  } autobge;
  
  // Tile sampling (v3.3 §6.3.2)
  float sample_quantile = 0.20f;
  std::string sample_estimator = "quantile";
  float min_sample_bg_value = 1.0f;
  float structure_thresh_percentile = 0.65f;
  int min_tiles_per_cell = 3;
  // Minimum robust tile sample coverage required before attempting per-channel
  // BGE fitting/application. Keeps BGE deterministic but tunable for dense
  // fields where masking leaves fewer valid tiles.
  float min_valid_sample_fraction_for_apply = 0.30f;
  int min_valid_samples_for_apply = 96;
  
  // Masks (v3.3 §6.3.2a)
  struct {
    int star_dilate_px = 4;
    int sat_dilate_px = 4;
  } mask;
  
  // Grid (v3.3 §6.3.3, §6.3.8)
  struct {
    int N_g = 32;
    int G_min_px = 64;
    float G_max_fraction = 0.25f;
    std::string insufficient_cell_strategy = "discard";
  } grid;
  
  // Surface fitting (v3.3 §6.3.4, §6.3.7)
  struct {
    std::string method = "rbf"; // poly | spline | bicubic | rbf | modeled_mask_mesh
    std::string robust_loss = "huber"; // huber | tukey
    float huber_delta = 1.5f;
    int irls_max_iterations = 10;
    float irls_tolerance = 1e-4f;
    int polynomial_order = 2;
    std::string rbf_phi = "multiquadric";
    float rbf_mu_factor = 1.0f;
    float rbf_lambda = 1e-6f;
    float rbf_epsilon = 1e-10f;
  } fit;

  // Autotuning (v3.3.6)
  struct {
    bool enabled = false;
    int max_evals = 24;
    float holdout_fraction = 0.25f;
    float alpha_flatness = 0.25f;  // renamed alpha_f in §6.3.7.1
    float beta_roughness = 0.10f;  // renamed beta_r in §6.3.7.1
    std::string strategy = "conservative"; // conservative | extended
  } autotune;

  // Tile reliability weight (§6.3.2c): w_t = exp(-lambda_structure *
  // structure_score_t) * (1 - masked_fraction_t), with dimensionless
  // structure_score_t after local noise normalization.
  float tile_weight_lambda_structure = 1.0f;
};

struct PCCConfig {
  bool enabled = false;
  std::string source = "auto";    // auto | siril | vizier_gaia | vizier_apass
  float mag_limit = 14.0f;
  float mag_bright_limit = 6.0f;
  float aperture_radius_px = 8.0f;
  float annulus_inner_px = 12.0f;
  float annulus_outer_px = 18.0f;
  int min_stars = 10;
  float sigma_clip = 2.5f;

  // Local annulus background model (v3.3.6 §6.4)
  std::string background_model = "plane"; // median | plane
  float max_condition_number = 3.0f; // >= 1, rejects unstable PCC matrices
  float max_residual_rms = 0.35f;    // > 0, rejects noisy PCC fits

  // Adaptive radii (v3.3.6 §6.4)
  std::string radii_mode = "auto_fwhm"; // fixed | auto_fwhm
  float aperture_fwhm_mult = 1.8f;
  float annulus_inner_fwhm_mult = 3.0f;
  float annulus_outer_fwhm_mult = 5.0f;
  float min_aperture_px = 4.0f;

  std::string siril_catalog_dir;  // empty = default path
  
  // apply_attenuation was removed 2026-12-19: the PCC fit is always diagonal,
  // so the attenuated apply never ran. The migration strips it.
  float chroma_strength = 1.00f;
  float k_max = 3.20f;
  std::string background_neutralization_mode = "auto"; // always | auto | off
  // Saturated cores after the apply (astrometry::PCCConfig): auto | off.
  std::string highlight_protection = "auto";
  float highlight_knee = 0.85f; // (0.5, 0.99)
  std::string highlight_color = "ring"; // ring | neutral
  // Which stars the fit leaves out as saturated (astrometry::PCCConfig):
  // percentile = 99.9th percentile of the image, white_level = a fraction of
  // the sensor's white level, percentile again where that is not proven.
  std::string saturation_rule = "percentile"; // percentile | white_level
  float saturation_white_fraction = 0.70f;    // [0.30, 0.95]
};

struct HyperMetricStretchConfig {
  bool enabled = true;
  bool require_successful_pcc = true;
  std::string mode = "ready_to_use";       // ready_to_use | scientific
  std::string sensor_profile = "rec709";   // rec709 | profile name | auto
  std::string fallback_profile = "rec709";
  bool adaptive_anchor = true;
  // When true, the runner stretches the pre-denoise state first (the RGB as
  // HMS would get it with every denoise pass off: the state just before the
  // post_pcc chroma pass, with the post-stack passes taken out through PCC's
  // linear part, runner_downstream post_stack_delta) and applies its
  // derived parameters (image::HyperMetricDerivedParams: input scale, anchor,
  // log D, output floors/scale/midtone) to the denoised image. The output
  // scaling's floor margin follows the per-channel noise extremes, so without
  // this a chroma-only denoise moves the black point and the background gain
  // (IC434 2026-11-22: margin -9%, visible luma noise +12%, stars +2%;
  // docs/hms_anchor_reference_20260927_de.md). Off: the image's own
  // parameters. Replaces anchor_from_reference, which froze only the anchor
  // and had no measurable effect. Default on since 2026-11-23; without a
  // denoise pass it has no effect (phase_end: denoise_inactive).
  bool params_from_pre_denoise = true;
  float target_bg = 0.15f;
  float protect_b = 6.0f;
  float convergence_power = 3.5f;
  std::string log_d_mode = "auto";         // auto | fixed
  float fixed_log_d = 2.0f;
  // color_strategy was removed 2026-12-19: "auto" used fixed_color_strategy
  // as well. The migration strips it.
  float fixed_color_strategy = 0.0f;       // [-1,1]
  float color_grip = 1.0f;
  float shadow_convergence = 0.0f;
  float linear_expansion = 0.0f;
  // Percentile used as the "must not clip" highlight reference in
  // ready_to_use's adaptive output scaling; 100 = true brightest pixel
  // (never clips, previous behaviour). Lowering it (e.g. 99.9) allows a
  // small, bounded top fraction of pixels to clip in exchange for more
  // contrast in stars/highlights; it does not move the mid-tone/background
  // level, which stays pinned to target_bg regardless.
  float highlight_ceiling_percentile = 100.0f;
  // Local contrast ("clarity"): boosts mid/large-scale luma detail that the
  // single GLOBAL tone curve above compresses away when it also has to lift a
  // faint background up to target_bg (the dynamic range is present in the
  // linear input; the compression happens in this stage's global
  // floor/ceiling/MTF curve, which has no per-pixel awareness). Off by default.
  struct LocalContrastConfig {
    bool enabled = false;
    float radius_px = 40.0f;
    float strength = 0.6f;
    // Plan part 2 (§2.2.4): before the boost, detail is soft-shrunk by the
    // excess noise of under-covered areas over the core,
    // t = detail_noise_k * sigma_d,core * sqrt(max(s^2 - 1, 0)), with s the
    // noise scale of image::build_support_maps (exactly 1 in the fully
    // covered core, which stays unchanged).
    bool local_noise_shrink = false;
    float detail_noise_k = 1.0f;
    // Positive boost is soft-limited to the headroom h = 1 - max(R,G,B):
    // d' = h * (1 - exp(-d / h)). Small boosts stay nearly unchanged; a large
    // one approaches the clip instead of crossing it (only a boost many
    // times the headroom reaches it by rounding). Without it a bright core
    // and the stars in it burn out (measured on M42, 2026-12-17: 0.121 % of
    // the pixels above 0.98 instead of 0.010 % without local contrast; with
    // it 0.062 %, at 98 % of the nebula contrast gain).
    bool protect_highlights = true;
  } local_contrast;
  // Adaptive average-neutral colour-cast correction applied to the stretched
  // RGB (see image/color_cast_correction.hpp). Off by default.
  struct ColorCastCorrectionConfig {
    bool enabled = false;
    float max_amount = 1.0f;    // (0, 1]
    float target_ratio = 1.0f;  // (0.5, 1.5]
    float min_excess = 1.02f;   // [1, 2]
    float object_sigma = 3.0f;  // (0, 50]
    int brightness_bins = 8;    // [1, 32]; 1 = one global amount
    bool neutralize_sky = false;  // also shift G so the sky is neutral
  } color_cast_correction;
  bool write_channels = false;
  std::string output_rgb = "stacked_rgb_hms.fits";
};

// Annotated preview of the final image (outputs/annotated_preview.jpg):
// object names, brightest and faintest identified stars and a panel with the
// main image data. Written at the end of HYPERMETRIC_STRETCH when the image
// has a WCS; never changes a FITS output and never fails the run.
struct AnnotationConfig {
  bool enabled = true;
  std::string output = "annotated_preview.jpg";
  int max_width = 2400;      // [800, 8000] px, image part
  int bright_stars = 12;     // [0, 50]
  int faint_stars = 8;       // [0, 50]
  std::string object_catalog_dir;  // empty = Siril's installed catalogue
};

struct RuntimeLimitsConfig {
  float hard_abort_hours = 6.0f;
  int parallel_workers = 4;
  int memory_budget = 512;
  std::string acceleration_backend = "auto";
};

struct Config {
  OutputConfig output;
  DataConfig data;
  LinearityConfig linearity;
  CalibrationConfig calibration;
  NormalizationConfig normalization;
  RegistrationConfig registration;
  DitheringConfig dithering;
  ChromaDenoiseConfig chroma_denoise;
  LumaDenoiseConfig luma_denoise;
  GlobalMetricsConfig global_metrics;
  ReconstructionConfig reconstruction;
  AstrometryConfig astrometry;
  BGEConfig bge;
  PCCConfig pcc;
  HyperMetricStretchConfig hypermetric_stretch;
  AnnotationConfig annotation;
  StackingConfig stacking;
  RuntimeLimitsConfig runtime_limits;

  static Config load(const fs::path &path);
  static Config from_yaml(const YAML::Node &node);
  static Config from_yaml_text(const std::string &yaml_text);

  // Like from_yaml_text but first applies the single-method legacy config
  // migration (plan section 6.5): rejects `method`/engine keys fail-closed
  // (throws tile_compile::ConfigError) and strips removed structural blocks,
  // recording every change in `report` (see legacy_config_migration.hpp). Used
  // by the production run path.
  static Config from_yaml_text_migrated(const std::string &yaml_text,
                                        struct ConfigMigrationReport &report);

  void save(const fs::path &path) const;
  YAML::Node to_yaml() const;

  void validate() const;
};

std::string get_schema_json();

} // namespace tile_compile::config
