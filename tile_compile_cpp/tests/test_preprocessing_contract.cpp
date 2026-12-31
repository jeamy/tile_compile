#if __has_include(<catch2/catch_test_macros.hpp>)
#include "../apps/runner_calibration_fallback.hpp"
#include "tile_compile/preprocessing/contract.hpp"

#include "tile_compile/core/errors.hpp"

#include <catch2/catch_test_macros.hpp>

namespace prep = tile_compile::preprocessing;

TEST_CASE("preprocessing_contract_defaults_are_separate_from_main_pipeline") {
  prep::Config cfg;

  REQUIRE(cfg.mode == "linear_prestack");
  REQUIRE(cfg.raw_formats == "tile_compile");
  REQUIRE(cfg.input_mode == "auto");
  REQUIRE(cfg.cfa_mode == "tile_compile");
  REQUIRE(cfg.mono_mode == "auto");
  REQUIRE(cfg.postprocess.astrometry);
  REQUIRE(cfg.postprocess.bge);
  REQUIRE(cfg.postprocess.pcc);
  REQUIRE(cfg.postprocess.hypermetric_stretch);
  REQUIRE(cfg.hypermetric_stretch.require_successful_pcc);
  REQUIRE(cfg.hypermetric_stretch.mode == "ready_to_use");
  REQUIRE(cfg.hypermetric_stretch.sensor_profile == "rec709");
  REQUIRE(cfg.hypermetric_stretch.fallback_profile == "rec709");
  REQUIRE(cfg.hypermetric_stretch.target_bg == 0.15f);
  REQUIRE(cfg.hypermetric_stretch.protect_b == 6.0f);
  REQUIRE(cfg.hypermetric_stretch.convergence_power == 3.5f);
  REQUIRE(cfg.hypermetric_stretch.log_d_mode == "auto");
  REQUIRE(cfg.hypermetric_stretch.fixed_log_d == 2.0f);
  REQUIRE(cfg.hypermetric_stretch.fixed_color_strategy == 0.0f);
  REQUIRE(cfg.hypermetric_stretch.color_grip == 1.0f);
  REQUIRE(cfg.hypermetric_stretch.shadow_convergence == 0.0f);
  REQUIRE(cfg.hypermetric_stretch.linear_expansion == 0.0f);
  REQUIRE_FALSE(cfg.hypermetric_stretch.write_channels);
  REQUIRE(cfg.hypermetric_stretch.output_rgb == "stacked_rgb_hms.fits");
  REQUIRE(cfg.report.detailed);
  REQUIRE(cfg.report.formats.size() == 3);
  REQUIRE(cfg.report.formats[2] == "html");
  REQUIRE(cfg.runtime_limits.parallel_workers == 4);
  REQUIRE(cfg.runtime_limits.acceleration_backend == "auto");
  REQUIRE(cfg.runtime_limits.memory_budget == 512);

  prep::validate(cfg);
}

TEST_CASE("preprocessing_contract_phase_order_is_independent") {
  const auto& phases = prep::phase_order();

  REQUIRE(prep::phase_to_string(phases.front()) == "INPUT_SCAN");
  REQUIRE(prep::phase_to_string(phases.back()) == "REPORT");
  REQUIRE(prep::phase_to_string(prep::Phase::REGISTRATION) == "REGISTRATION");
  REQUIRE(prep::phase_to_string(prep::Phase::PCC) == "PCC");
}

TEST_CASE("preprocessing_contract_parameter_groups_match_studio_sections") {
  const auto& groups = prep::parameter_groups();

  REQUIRE(groups.size() == 10);
  REQUIRE(groups[0] == "input");
  REQUIRE(groups[1] == "calibration");
  REQUIRE(groups[2] == "cfa_mono");
  REQUIRE(groups[3] == "registration");
  REQUIRE(groups[4] == "quality_filter");
  REQUIRE(groups[5] == "stacking");
  REQUIRE(groups[6] == "postprocess");
  REQUIRE(groups[7] == "hypermetric_stretch");
  REQUIRE(groups[8] == "report");
  REQUIRE(groups[9] == "runtime_limits");
}

TEST_CASE("preprocessing_contract_rejects_invalid_cross_option") {
  prep::Config cfg;
  cfg.postprocess.astrometry = false;
  cfg.postprocess.pcc = true;

  REQUIRE_THROWS_AS(prep::validate(cfg), tile_compile::ValidationError);
}

TEST_CASE("preprocessing_contract_uses_a_master_file_only_with_both_switches") {
  using Source = prep::CalibrationSource;
  CHECK(prep::calibration_source(true, true, "") == Source::MASTER_FILE);
  CHECK(prep::calibration_source(true, true, "/made-up/darks") == Source::MASTER_FILE);
  CHECK(prep::calibration_source(true, false, "/made-up/darks") == Source::DIRECTORY);
  CHECK(prep::calibration_source(false, false, "/made-up/darks") == Source::DIRECTORY);
  CHECK(prep::calibration_source(false, true, "/made-up/darks") == Source::NONE);
  CHECK(prep::calibration_source(false, false, "") == Source::NONE);
}

TEST_CASE("preprocessing_contract_keeps_the_stretched_image_in_the_outputs_folder") {
  prep::Config cfg;
  for (const char* name : {"/made-up/elsewhere.fits", "../raw.fits", "sub/raw.fits", "..", "C:\\raw.fits", "C:raw.fits"}) {
    CAPTURE(name);
    cfg.hypermetric_stretch.output_rgb = name;
    CHECK_THROWS_AS(prep::validate(cfg), tile_compile::ValidationError);
  }
  for (const char* name : {"stacked_rgb.fits", "Stacked_Linear.fits", "hms_R.fit", "canvas_mask.fits"}) {
    CAPTURE(name);
    cfg.hypermetric_stretch.output_rgb = name;
    CHECK_THROWS_AS(prep::validate(cfg), tile_compile::ValidationError);
  }
  cfg.hypermetric_stretch.output_rgb = "my stack.v2.fits";
  CHECK_NOTHROW(prep::validate(cfg));
}

TEST_CASE("calibration_warns_when_a_master_comes_from_the_other_source") {
  using tile_compile::runner::calibration_fallback_warning;
  CHECK(calibration_fallback_warning("dark", "darks_dir", false, false, "/d", "").empty());
  CHECK(calibration_fallback_warning("dark", "darks_dir", true, true, "/d.fits", "").empty());
  CHECK(calibration_fallback_warning("dark", "darks_dir", false, true, "/old.fits", "calibration directory not found: /d") ==
        "Calibration dark: the master file /old.fits is used although calibration.dark_use_master is off; "
        "calibration.darks_dir failed: calibration directory not found: /d");
  CHECK(calibration_fallback_warning("bias", "bias_dir", false, true, "/old.fits", "") ==
        "Calibration bias: the master file /old.fits is used although calibration.bias_use_master is off; "
        "calibration.bias_dir is not set");
  CHECK(calibration_fallback_warning("flat", "flats_dir", true, false, "/f", "explicit master not found: /m.fits") ==
        "Calibration flat: the frames in /f are used although calibration.flat_use_master is on; "
        "calibration.flat_master failed: explicit master not found: /m.fits");
}

TEST_CASE("preprocessing_contract_validates_manual_frame_overrides") {
  prep::Config cfg;
  cfg.manual_frame_overrides.push_back({3, "", false});
  cfg.manual_frame_overrides.push_back({-1, "light_0004.fit", true});
  REQUIRE_NOTHROW(prep::validate(cfg));

  prep::Config invalid;
  invalid.manual_frame_overrides.push_back({-1, "", true});
  REQUIRE_THROWS_AS(prep::validate(invalid), tile_compile::ValidationError);
}

TEST_CASE("preprocessing_contract_local_contrast_matches_runner_and_is_validated") {
  prep::Config cfg;
  const tile_compile::config::HyperMetricStretchConfig runner;
  REQUIRE(cfg.hypermetric_stretch.local_contrast.enabled == runner.local_contrast.enabled);
  REQUIRE(cfg.hypermetric_stretch.local_contrast.radius_px == runner.local_contrast.radius_px);
  REQUIRE(cfg.hypermetric_stretch.local_contrast.strength == runner.local_contrast.strength);
  REQUIRE(cfg.hypermetric_stretch.local_contrast.local_noise_shrink ==
          runner.local_contrast.local_noise_shrink);
  REQUIRE(cfg.hypermetric_stretch.local_contrast.detail_noise_k ==
          runner.local_contrast.detail_noise_k);
  REQUIRE(cfg.hypermetric_stretch.local_contrast.protect_highlights ==
          runner.local_contrast.protect_highlights);
  REQUIRE(runner.local_contrast.protect_highlights);
  REQUIRE_NOTHROW(prep::validate(cfg));
  auto bad = cfg;
  bad.hypermetric_stretch.local_contrast.detail_noise_k = 0.0f;
  REQUIRE_THROWS_AS(prep::validate(bad), tile_compile::ValidationError);
  bad = cfg;
  bad.hypermetric_stretch.local_contrast.radius_px = 300.0f;
  REQUIRE_THROWS_AS(prep::validate(bad), tile_compile::ValidationError);
  bad = cfg;
  bad.hypermetric_stretch.local_contrast.strength = -1.0f;
  REQUIRE_THROWS_AS(prep::validate(bad), tile_compile::ValidationError);
}
#else
int tile_compile_tests_preprocessing_contract_stub() { return 0; }
#endif
