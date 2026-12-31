#include "tile_compile/preprocessing/contract.hpp"

#include "tile_compile/core/errors.hpp"
#include "tile_compile/core/utils.hpp"

#include <algorithm>
#include <cctype>
#include <initializer_list>

namespace tile_compile::preprocessing {

namespace {

bool one_of(const std::string& value, std::initializer_list<const char*> allowed) {
  return std::find_if(allowed.begin(), allowed.end(), [&](const char* item) {
           return value == item;
         }) != allowed.end();
}

bool is_blank(const std::string& text) {
  return text.find_first_not_of(" \t\r\n") == std::string::npos;
}

bool in_unit_interval(float value) {
  return value >= 0.0f && value <= 1.0f;
}

} // namespace

std::string phase_to_string(Phase phase) {
  switch (phase) {
    case Phase::INPUT_SCAN:
      return "INPUT_SCAN";
    case Phase::CALIBRATION:
      return "CALIBRATION";
    case Phase::CFA_CHANNEL_PREP:
      return "CFA_CHANNEL_PREP";
    case Phase::REFERENCE_SELECTION:
      return "REFERENCE_SELECTION";
    case Phase::REGISTRATION:
      return "REGISTRATION";
    case Phase::QUALITY_ANALYSIS:
      return "QUALITY_ANALYSIS";
    case Phase::FRAME_FILTERING:
      return "FRAME_FILTERING";
    case Phase::STACKING:
      return "STACKING";
    case Phase::ASTROMETRY:
      return "ASTROMETRY";
    case Phase::BGE:
      return "BGE";
    case Phase::PCC:
      return "PCC";
    case Phase::HYPERMETRIC_STRETCH:
      return "HYPERMETRIC_STRETCH";
    case Phase::REPORT:
      return "REPORT";
  }
  return "UNKNOWN";
}

const std::vector<Phase>& phase_order() {
  static const std::vector<Phase> phases = {
      Phase::INPUT_SCAN,
      Phase::CALIBRATION,
      Phase::CFA_CHANNEL_PREP,
      Phase::REFERENCE_SELECTION,
      Phase::REGISTRATION,
      Phase::QUALITY_ANALYSIS,
      Phase::FRAME_FILTERING,
      Phase::STACKING,
      Phase::ASTROMETRY,
      Phase::BGE,
      Phase::PCC,
      Phase::HYPERMETRIC_STRETCH,
      Phase::REPORT,
  };
  return phases;
}

const std::vector<std::string>& parameter_groups() {
  static const std::vector<std::string> groups = {
      "input",
      "calibration",
      "cfa_mono",
      "registration",
      "quality_filter",
      "stacking",
      "postprocess",
      "hypermetric_stretch",
      "report",
      "runtime_limits",
  };
  return groups;
}

CalibrationSource calibration_source(bool use_type, bool use_master) {
  if (!use_type) return CalibrationSource::NONE;
  return use_master ? CalibrationSource::MASTER_FILE : CalibrationSource::DIRECTORY;
}

std::vector<UnusedCalibration> unused_calibration_sources(const Config& config) {
  const auto& cal = config.calibration;
  std::vector<UnusedCalibration> unused;
  const auto check = [&](const std::string& kind, const std::string& dir_key, CalibrationSource source,
                         bool use_master, const std::string& off, const std::string& master,
                         const std::string& directory) {
    const std::string master_key = "calibration." + kind + "_master";
    const std::string master_switch = "calibration." + kind + "_use_master";
    if (!is_blank(master) && source != CalibrationSource::MASTER_FILE) {
      std::string reason = off;
      if (!use_master) reason += (reason.empty() ? "" : ", ") + master_switch + " is off";
      if (source == CalibrationSource::DIRECTORY && !is_blank(directory)) {
        reason += "; " + dir_key + " is used instead";
      }
      unused.push_back({master_key, master, reason});
    }
    if (!is_blank(directory) && source != CalibrationSource::DIRECTORY) {
      std::string reason = off;
      if (use_master) reason += (reason.empty() ? "" : ", ") + master_switch + " is on";
      if (source == CalibrationSource::MASTER_FILE) {
        reason += is_blank(master) ? "; " + master_key + " is not set" : "; the master file is used instead";
      }
      unused.push_back({dir_key, directory, reason});
    }
  };
  const auto type_off = [](bool use, const std::string& kind) {
    return use ? std::string() : "calibration.use_" + kind + " is off";
  };
  const auto flat = calibration_source(cal.use_flat, cal.flat_use_master);
  check("bias", "bias_dir", calibration_source(cal.use_bias, cal.bias_use_master),
        cal.bias_use_master, type_off(cal.use_bias, "bias"), cal.bias_master, config.bias_dir);
  check("dark", "darks_dir", calibration_source(cal.use_dark, cal.dark_use_master),
        cal.dark_use_master, type_off(cal.use_dark, "dark"), cal.dark_master, config.darks_dir);
  check("flat", "flats_dir", flat, cal.flat_use_master, type_off(cal.use_flat, "flat"),
        cal.flat_master, config.flats_dir);
  // Dark-flats have no switch of their own: they correct the flat.
  const bool has_flat = flat != CalibrationSource::NONE;
  check("darkflat", "darkflats_dir", calibration_source(has_flat, cal.darkflat_use_master),
        cal.darkflat_use_master, has_flat ? "" : "no flat is applied", cal.darkflat_master, config.darkflats_dir);
  return unused;
}

bool is_own_output_name(const std::string& name) {
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return one_of(lower, {"stacked_linear.fits", "stacked_rgb.fits", "stacked_rgb_bge.fits", "stacked_rgb_pcc.fits",
                        "canvas_mask.fits", "common_overlap_mask.fits", "hms_r.fit", "hms_g.fit", "hms_b.fit"});
}

bool is_plain_file_name(const std::string& name) {
  return !name.empty() && name != "." && name != ".." &&
         name.find_first_of("/\\:") == std::string::npos;
}

void validate(const Config& config) {
  if (config.mode != "linear_prestack") {
    throw ValidationError("preprocessing.mode must be 'linear_prestack'");
  }
  try {
    core::glob_match(config.lights_pattern, "");
  } catch (const std::exception&) {
    throw ValidationError("preprocessing.lights_pattern is not a usable file pattern: " + config.lights_pattern);
  }
  if (!one_of(config.input_mode, {"auto", "cfa_osc", "mono"})) {
    throw ValidationError("preprocessing.input_mode must be auto, cfa_osc, or mono");
  }
  if (config.raw_formats != "tile_compile") {
    throw ValidationError("preprocessing.raw_formats must be 'tile_compile'");
  }
  if (config.cfa_mode != "tile_compile") {
    throw ValidationError("preprocessing.cfa_mode must be 'tile_compile'");
  }
  if (!one_of(config.mono_mode, {"auto", "mono"})) {
    throw ValidationError("preprocessing.mono_mode must be auto or mono");
  }
  if (config.input_mode == "mono" && config.bayer_pattern != "auto" &&
      config.bayer_pattern != "UNKNOWN" && !config.bayer_pattern.empty()) {
    throw ValidationError(
        "preprocessing.input_mode=mono requires bayer_pattern auto, UNKNOWN, or empty");
  }
  if (config.registration_reference != "best_quality") {
    throw ValidationError(
        "preprocessing.registration_reference must be 'best_quality'");
  }
  if (!one_of(config.rejection.method, {"sigma", "median", "winsor"})) {
    throw ValidationError("preprocessing.rejection.method must be sigma, median, or winsor");
  }
  if (config.rejection.low <= 0.0f || config.rejection.high <= 0.0f) {
    throw ValidationError("preprocessing.rejection low/high must be > 0");
  }
  if (config.rejection.max_iters < 1) {
    throw ValidationError("preprocessing.rejection.max_iters must be >= 1");
  }
  if (!in_unit_interval(config.rejection.min_fraction)) {
    throw ValidationError("preprocessing.rejection.min_fraction must be in [0,1]");
  }
  if (!one_of(config.quality_filter.mode, {"auto", "strict", "relaxed", "off"})) {
    throw ValidationError(
        "preprocessing.quality_filter.mode must be auto, strict, relaxed, or off");
  }
  if (config.quality_filter.min_stars < 0) {
    throw ValidationError("preprocessing.quality_filter.min_stars must be >= 0");
  }
  if (config.quality_filter.max_fwhm_sigma <= 0.0f) {
    throw ValidationError("preprocessing.quality_filter.max_fwhm_sigma must be > 0");
  }
  if (!in_unit_interval(config.quality_filter.max_eccentricity)) {
    throw ValidationError(
        "preprocessing.quality_filter.max_eccentricity must be in [0,1]");
  }
  if (!in_unit_interval(config.quality_filter.min_correlation)) {
    throw ValidationError(
        "preprocessing.quality_filter.min_correlation must be in [0,1]");
  }
  for (const auto& override_item : config.manual_frame_overrides) {
    if (override_item.index < 0 && override_item.filename.empty()) {
      throw ValidationError(
          "preprocessing.quality_filter.manual_overrides entries need index or filename");
    }
  }
  if (!one_of(config.stacking.normalization,
              {"addscale", "background", "median", "none"})) {
    throw ValidationError(
        "preprocessing.stacking.normalization must be addscale, background, median, or none");
  }
  if (!one_of(config.stacking.weighting, {"quality", "uniform"})) {
    throw ValidationError("preprocessing.stacking.weighting must be quality or uniform");
  }
  if (config.stacking.cosmetic_correction_sigma <= 0.0f) {
    throw ValidationError("preprocessing.stacking.cosmetic_correction_sigma must be > 0");
  }
  if (config.stacking.per_frame_cosmetic_correction_sigma <= 0.0f) {
    throw ValidationError("preprocessing.stacking.per_frame_cosmetic_correction_sigma must be > 0");
  }
  config.stacking.static_defect_map.validate("preprocessing.stacking.static_defect_map.");
  if (config.calibration.use_bias && config.calibration.bias_use_master &&
      config.calibration.bias_master.empty()) {
    throw ValidationError("preprocessing.calibration.bias_master must be set when bias_use_master=true");
  }
  if (config.calibration.use_dark && config.calibration.dark_use_master &&
      config.calibration.dark_master.empty()) {
    throw ValidationError("preprocessing.calibration.dark_master must be set when dark_use_master=true");
  }
  if (config.calibration.use_flat && config.calibration.flat_use_master &&
      config.calibration.flat_master.empty()) {
    throw ValidationError("preprocessing.calibration.flat_master must be set when flat_use_master=true");
  }
  if (config.calibration.dark_match_exposure_tolerance_percent < 0.0f) {
    throw ValidationError("preprocessing.calibration.dark_match_exposure_tolerance_percent must be >= 0");
  }
  if (config.calibration.dark_match_temp_tolerance_c < 0.0f) {
    throw ValidationError("preprocessing.calibration.dark_match_temp_tolerance_c must be >= 0");
  }
  if (config.postprocess.pcc && !config.postprocess.astrometry) {
    throw ValidationError(
        "preprocessing.postprocess.pcc requires preprocessing.postprocess.astrometry");
  }
  if (!one_of(config.hypermetric_stretch.mode, {"ready_to_use", "scientific"})) {
    throw ValidationError("preprocessing.hypermetric_stretch.mode must be ready_to_use or scientific");
  }
  if (config.hypermetric_stretch.target_bg < 0.05f ||
      config.hypermetric_stretch.target_bg > 0.50f) {
    throw ValidationError("preprocessing.hypermetric_stretch.target_bg must be in [0.05,0.50]");
  }
  if (config.hypermetric_stretch.protect_b < 0.1f) {
    throw ValidationError("preprocessing.hypermetric_stretch.protect_b must be >= 0.1");
  }
  if (config.hypermetric_stretch.convergence_power < 1.0f ||
      config.hypermetric_stretch.convergence_power > 10.0f) {
    throw ValidationError("preprocessing.hypermetric_stretch.convergence_power must be in [1,10]");
  }
  if (!one_of(config.hypermetric_stretch.log_d_mode, {"auto", "fixed"})) {
    throw ValidationError("preprocessing.hypermetric_stretch.log_d_mode must be auto or fixed");
  }
  if (config.hypermetric_stretch.fixed_log_d < 0.0f ||
      config.hypermetric_stretch.fixed_log_d > 7.0f) {
    throw ValidationError("preprocessing.hypermetric_stretch.fixed_log_d must be in [0,7]");
  }
  if (config.hypermetric_stretch.fixed_color_strategy < -1.0f ||
      config.hypermetric_stretch.fixed_color_strategy > 1.0f) {
    throw ValidationError("preprocessing.hypermetric_stretch.fixed_color_strategy must be in [-1,1]");
  }
  if (!in_unit_interval(config.hypermetric_stretch.color_grip)) {
    throw ValidationError("preprocessing.hypermetric_stretch.color_grip must be in [0,1]");
  }
  if (config.hypermetric_stretch.shadow_convergence < 0.0f) {
    throw ValidationError("preprocessing.hypermetric_stretch.shadow_convergence must be >= 0");
  }
  if (!in_unit_interval(config.hypermetric_stretch.linear_expansion)) {
    throw ValidationError("preprocessing.hypermetric_stretch.linear_expansion must be in [0,1]");
  }
  if (config.hypermetric_stretch.highlight_ceiling_percentile < 90.0f ||
      config.hypermetric_stretch.highlight_ceiling_percentile > 100.0f) {
    throw ValidationError(
        "preprocessing.hypermetric_stretch.highlight_ceiling_percentile must be in [90,100]");
  }
  {
    const auto& lc = config.hypermetric_stretch.local_contrast;
    if (!(lc.radius_px > 0.0f) || lc.radius_px > 256.0f)
      throw ValidationError(
          "preprocessing.hypermetric_stretch.local_contrast.radius_px must be in (0,256]");
    if (!(lc.strength >= 0.0f) || lc.strength > 3.0f)
      throw ValidationError(
          "preprocessing.hypermetric_stretch.local_contrast.strength must be in [0,3]");
    if (!(lc.detail_noise_k > 0.0f) || lc.detail_noise_k > 10.0f)
      throw ValidationError(
          "preprocessing.hypermetric_stretch.local_contrast.detail_noise_k must be in (0,10]");
  }
  if (config.hypermetric_stretch.output_rgb.empty()) {
    throw ValidationError("preprocessing.hypermetric_stretch.output_rgb must not be empty");
  }
  if (!is_plain_file_name(config.hypermetric_stretch.output_rgb)) {
    throw ValidationError(
        "preprocessing.hypermetric_stretch.output_rgb must be a file name without a folder; "
        "it is written to the run's outputs folder");
  }
  if (is_own_output_name(config.hypermetric_stretch.output_rgb)) {
    throw ValidationError("preprocessing.hypermetric_stretch.output_rgb: the run writes another image named " +
                          config.hypermetric_stretch.output_rgb);
  }
  if (config.report.formats.empty()) {
    throw ValidationError("preprocessing.report.formats must not be empty");
  }
  for (const auto& format : config.report.formats) {
    if (!one_of(format, {"json", "markdown", "html"})) {
      throw ValidationError(
          "preprocessing.report.formats entries must be json, markdown, or html");
    }
  }
  if (config.tile.size_factor < 1) {
    throw ValidationError("preprocessing.tile.size_factor must be >= 1");
  }
  if (config.tile.min_size < 1) {
    throw ValidationError("preprocessing.tile.min_size must be >= 1");
  }
  if (config.tile.max_divisor < 1) {
    throw ValidationError("preprocessing.tile.max_divisor must be >= 1");
  }
  if (config.tile.overlap_fraction < 0.0f || config.tile.overlap_fraction > 0.5f) {
    throw ValidationError("preprocessing.tile.overlap_fraction must be in [0,0.5]");
  }
  if (config.runtime_limits.parallel_workers < 1) {
    throw ValidationError("preprocessing.runtime_limits.parallel_workers must be >= 1");
  }
  if (config.runtime_limits.memory_budget < 1) {
    throw ValidationError("preprocessing.runtime_limits.memory_budget must be >= 1");
  }
  if (!one_of(config.runtime_limits.acceleration_backend,
              {"auto", "cpu", "opencv_cuda", "opencv_opencl", "opencl",
               "cuda", "metal"})) {
    throw ValidationError(
        "preprocessing.runtime_limits.acceleration_backend is invalid");
  }
}

} // namespace tile_compile::preprocessing
