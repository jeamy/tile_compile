#pragma once

#include "tile_compile/config/configuration.hpp"

#include <string>
#include <vector>

namespace tile_compile::preprocessing {

enum class Phase {
  INPUT_SCAN,
  CALIBRATION,
  CFA_CHANNEL_PREP,
  REFERENCE_SELECTION,
  REGISTRATION,
  QUALITY_ANALYSIS,
  FRAME_FILTERING,
  STACKING,
  ASTROMETRY,
  BGE,
  PCC,
  HYPERMETRIC_STRETCH,
  REPORT
};

struct RejectionConfig {
  std::string method = "sigma";
  float low = 3.0f;
  float high = 3.0f;
  int max_iters = 3;
  float min_fraction = 0.4f;
};

struct QualityFilterConfig {
  std::string mode = "auto";
  int min_stars = 30;
  float max_fwhm_sigma = 2.0f;
  float max_eccentricity = 0.65f;
  float min_correlation = 0.75f;
};

struct ManualFrameOverride {
  int index = -1;
  std::string filename;
  bool include = true;
};

struct StackingConfig {
  std::string normalization = "addscale";
  std::string weighting = "quality";
  bool cosmetic_correction = false;
  float cosmetic_correction_sigma = 5.0f;
  bool per_frame_cosmetic_correction = false;
  float per_frame_cosmetic_correction_sigma = 5.0f;
  // Same contract as the runner's stacking.static_defect_map; applied in
  // CFA_CHANNEL_PREP before the normalized-frame cache is written.
  tile_compile::config::StaticDefectMapConfig static_defect_map;
};

struct CalibrationConfig {
  bool use_bias = false;
  bool use_dark = false;
  bool use_flat = false;
  bool bias_use_master = false;
  bool dark_use_master = false;
  bool flat_use_master = false;
  bool darkflat_use_master = false;
  bool dark_auto_select = true;
  bool dark_match_use_temp = false;
  float dark_match_exposure_tolerance_percent = 8.0f;
  float dark_match_temp_tolerance_c = 3.0f;
  std::string bias_master;
  std::string dark_master;
  std::string flat_master;
  std::string darkflat_master;
  std::string pattern = "*.fit;*.fits;*.fts;*.fit.fz;*.fits.fz;*.fts.fz";
};

struct PostprocessConfig {
  bool astrometry = true;
  bool bge = true;
  bool pcc = true;
  bool hypermetric_stretch = true;
};

struct HyperMetricStretchConfig {
  bool require_successful_pcc = true;
  std::string mode = "ready_to_use";
  std::string sensor_profile = "rec709";
  std::string fallback_profile = "rec709";
  bool adaptive_anchor = true;
  float target_bg = 0.15f;
  float protect_b = 6.0f;
  float convergence_power = 3.5f;
  std::string log_d_mode = "auto";
  float fixed_log_d = 2.0f;
  float fixed_color_strategy = 0.0f;
  float color_grip = 1.0f;
  float shadow_convergence = 0.0f;
  float linear_expansion = 0.0f;
  float highlight_ceiling_percentile = 100.0f;
  // Same fields and defaults as the runner's hypermetric_stretch.local_contrast;
  // local_noise_shrink uses the image fallback of image::build_support_maps
  // (a raw stack has no coverage map).
  tile_compile::config::HyperMetricStretchConfig::LocalContrastConfig local_contrast;
  bool write_channels = false;
  std::string output_rgb = "stacked_rgb_hms.fits";
};

struct ReportConfig {
  bool detailed = true;
  std::vector<std::string> formats{"json", "markdown", "html"};
};

struct RuntimeLimitsConfig {
  int parallel_workers = 4;
  int memory_budget = 512;
  std::string acceleration_backend = "auto";
};

// Tile grid of the preprocessing stacking contract (its own JSON contract;
// not a tile_compile.yaml section).
struct TileConfig {
  int size_factor = 32;
  int min_size = 64;
  int max_divisor = 6;
  float overlap_fraction = 0.25f;
};

struct Config {
  std::string mode = "linear_prestack";
  std::string lights_dir;
  /// Names of the lights, as globs with `;` between them. Only FITS files count in any case.
  std::string lights_pattern = "*";
  std::string bias_dir;
  std::string darks_dir;
  std::string flats_dir;
  std::string darkflats_dir;
  std::string input_mode = "auto";
  std::string raw_formats = "tile_compile";
  std::string bayer_pattern = "auto";
  std::string cfa_mode = "tile_compile";
  std::string mono_mode = "auto";
  std::string registration_reference = "best_quality";
  CalibrationConfig calibration;
  RejectionConfig rejection;
  QualityFilterConfig quality_filter;
  std::vector<ManualFrameOverride> manual_frame_overrides;
  StackingConfig stacking;
  PostprocessConfig postprocess;
  bool has_astrometry_config = false;
  bool has_bge_config = false;
  bool has_tile_config = false;
  bool has_pcc_config = false;
  config::AstrometryConfig astrometry;
  config::BGEConfig bge;
  TileConfig tile;
  config::PCCConfig pcc;
  HyperMetricStretchConfig hypermetric_stretch;
  ReportConfig report;
  RuntimeLimitsConfig runtime_limits;
};

std::string phase_to_string(Phase phase);
const std::vector<Phase>& phase_order();
const std::vector<std::string>& parameter_groups();
void validate(const Config& config);

/// Where a calibration type takes its master from.
enum class CalibrationSource { NONE, MASTER_FILE, DIRECTORY };

/// `calibration.use_<type>` switches the type on, for the directory and the master file alike;
/// `calibration.<type>_use_master` chooses between the two.
CalibrationSource calibration_source(bool use_type, bool use_master);

/// A calibration source the config names and the run leaves aside.
struct UnusedCalibration {
  std::string key;    ///< "darks_dir", "calibration.dark_master"
  std::string path;   ///< as the config has it
  std::string reason; ///< the switch behind it, and what is used instead
};

/// Every one of them: a calibration that was filled in is never dropped without a word.
std::vector<UnusedCalibration> unused_calibration_sources(const Config& config);

/// Whether the run writes a file of this name into its outputs folder itself, capitals aside.
bool is_own_output_name(const std::string& name);

/// Whether `name` is a plain file name: it stays in the folder it is written to.
bool is_plain_file_name(const std::string& name);

} // namespace tile_compile::preprocessing
