// M0 tests for the legacy config migration
// (docs/AQMH/aqmh_cfa_forward_drizzle_multiband_implementierungsplan_de.md
//  section 6.5, decision 2026-09-03).

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/config/legacy_config_migration.hpp"
#include "tile_compile/core/errors.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>

using namespace tile_compile;
using namespace tile_compile::config;

namespace {

YAML::Node load(const std::string& yaml) { return YAML::Load(yaml); }

bool has(const std::vector<std::string>& v, const std::string& s) {
  for (const auto& e : v) if (e == s) return true;
  return false;
}

}  // namespace

TEST_CASE("migration rejects a top-level 'method' key fail-closed (plan 6.5)") {
  YAML::Node n = load("method: aqmh\nnormalization:\n  enabled: true\n");
  ConfigMigrationReport report;
  REQUIRE_THROWS_AS(migrate_legacy_config_node(n, report), ConfigError);
  try {
    YAML::Node n2 = load("method: classic_tile_compile\n");
    ConfigMigrationReport r2;
    migrate_legacy_config_node(n2, r2);
    FAIL("expected throw");
  } catch (const ConfigError& e) {
    REQUIRE_THAT(std::string(e.what()),
                 Catch::Matchers::ContainsSubstring("UNKNOWN_LEGACY_KEY"));
  }
}

TEST_CASE("migration rejects a reconstruction engine key (plan 6.5)") {
  YAML::Node b = load("reconstruction:\n  engine: foo\n");
  ConfigMigrationReport r2;
  REQUIRE_THROWS_AS(migrate_legacy_config_node(b, r2), ConfigError);
}

TEST_CASE("migration strips the removed aqmh block wholesale (plan 6.5)") {
  YAML::Node a = load(
      "aqmh:\n  reconstruction:\n    engine: cuda\n  pyramid:\n    scales: 4\n"
      "normalization:\n  enabled: true\n");
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(a, report));
  REQUIRE(report.applied);
  REQUIRE(has(report.stripped_keys, "aqmh"));
  REQUIRE_FALSE(a["aqmh"]);
  REQUIRE(a["normalization"]);
}

TEST_CASE("migration strips removed structural blocks with a report (plan 6.5)") {
  const std::string yaml =
      "normalization:\n  enabled: true\n"
      "tile:\n  size_factor: 32\n"
      "tile_denoise:\n  wiener:\n    enabled: true\n"
      "local_metrics:\n  k_local: 1\n"
      "synthetic:\n  frames_min: 4\n"
      "output:\n  crop_to_nonzero_bbox: true\n"
      "data:\n  linear_required: true\n"
      "reconstruction:\n  keep_profile_cache_after_run: true\n  clipping:\n    min_n_eff: 2\n    guard_fallback: false\n    clip_sigma_low: 2.5\n  diagnostics:\n    level: full\n    preview_forward_drizzle_uniform: true\n"
      "registration:\n  engine: triangle_star_matching\n";
  YAML::Node n = load(yaml);
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));

  REQUIRE(report.applied);
  REQUIRE(has(report.stripped_keys, "output.crop_to_nonzero_bbox"));
  REQUIRE(has(report.stripped_keys, "data.linear_required"));
  REQUIRE(has(report.stripped_keys, "reconstruction.keep_profile_cache_after_run"));
  REQUIRE_FALSE(n["output"]["crop_to_nonzero_bbox"]);
  REQUIRE_FALSE(n["reconstruction"]["keep_profile_cache_after_run"]);
  REQUIRE(has(report.stripped_keys, "reconstruction.clipping.min_n_eff"));
  REQUIRE(has(report.stripped_keys, "reconstruction.clipping.guard_fallback"));
  REQUIRE_FALSE(n["reconstruction"]["clipping"]["min_n_eff"]);
  REQUIRE(n["reconstruction"]["clipping"]["clip_sigma_low"]);  // untouched sibling
  REQUIRE(has(report.stripped_keys, "reconstruction.diagnostics.preview_forward_drizzle_uniform"));
  REQUIRE(n["reconstruction"]["diagnostics"]["level"]);
  REQUIRE(has(report.stripped_keys, "tile"));
  REQUIRE(has(report.stripped_keys, "tile_denoise"));
  REQUIRE(has(report.stripped_keys, "local_metrics"));
  REQUIRE(has(report.stripped_keys, "synthetic"));

  // stripped from the node
  REQUIRE_FALSE(n["tile"]);
  REQUIRE_FALSE(n["tile_denoise"]);
  REQUIRE_FALSE(n["local_metrics"]);
  REQUIRE_FALSE(n["synthetic"]);
  // kept blocks untouched
  REQUIRE(n["normalization"]);
  REQUIRE(n["registration"]);
  REQUIRE(n["registration"]["engine"].as<std::string>() ==
          "triangle_star_matching");  // not a reconstruction engine
}

TEST_CASE("migration strips removed sub-keys but keeps their parent block "
          "(plan 6.5 / 17.2)") {
  const std::string yaml =
      "dithering:\n  enabled: true\n  min_shift_px: 0.7\n"
      "stacking:\n  method: rej\n  common_overlap_required_fraction: 1\n"
      "  sigma_clip:\n    sigma_low: 2\n"
      "validation:\n  min_fwhm_improvement_percent: 5\n"
      "  require_no_tile_pattern: true\n  min_tile_weight_variance: 0.1\n"
      "runtime_limits:\n  allow_emergency_mode: true\n"
      "  tile_analysis_max_factor_vs_stack: 3\n"
      "  tile_reconstruction_diagnostics: full\n  parallel_workers: 8\n"
      "pipeline:\n  mode: production\n"
      "assumptions:\n  frames_min: 50\n";
  YAML::Node n = load(yaml);
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));

  // dithering.min_shift_px is live config and must survive untouched.
  REQUIRE_FALSE(has(report.stripped_keys, "dithering.min_shift_px"));
  REQUIRE(has(report.stripped_keys, "stacking.method"));
  REQUIRE(has(report.stripped_keys, "stacking.sigma_clip"));
  REQUIRE(has(report.stripped_keys, "validation"));
  REQUIRE(has(report.stripped_keys, "runtime_limits.allow_emergency_mode"));
  REQUIRE(has(report.stripped_keys,
              "runtime_limits.tile_analysis_max_factor_vs_stack"));
  REQUIRE(has(report.stripped_keys,
              "runtime_limits.tile_reconstruction_diagnostics"));
  REQUIRE(has(report.stripped_keys, "pipeline"));
  REQUIRE(has(report.stripped_keys, "assumptions"));

  REQUIRE(n["dithering"]);
  REQUIRE(n["dithering"]["enabled"]);
  REQUIRE(n["dithering"]["min_shift_px"]);

  REQUIRE(n["runtime_limits"]);
  REQUIRE(n["runtime_limits"]["parallel_workers"]);
  REQUIRE_FALSE(n["runtime_limits"]["allow_emergency_mode"]);
  REQUIRE_FALSE(n["runtime_limits"]["tile_analysis_max_factor_vs_stack"]);
  REQUIRE_FALSE(n["runtime_limits"]["tile_reconstruction_diagnostics"]);

  REQUIRE_FALSE(n["pipeline"]);
  REQUIRE_FALSE(n["assumptions"]);

  REQUIRE(n["stacking"]);
  REQUIRE_FALSE(n["stacking"]["common_overlap_required_fraction"]);
  REQUIRE(n["reconstruction"]["common_overlap_required_fraction"]);
  REQUIRE_FALSE(n["stacking"]["method"]);
  REQUIRE_FALSE(n["stacking"]["sigma_clip"]);

  REQUIRE_FALSE(n["validation"]);
}

TEST_CASE("migration renames chroma_denoise.adaptation_reference_ratio to "
          "adaptation_reference_excess") {
  YAML::Node n = load(
      "chroma_denoise:\n  enabled: true\n  adaptation_reference_ratio: 1.2\n");
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));
  REQUIRE(report.applied);
  REQUIRE(report.renamed_keys.size() == 1);
  REQUIRE(report.renamed_keys[0].first == "chroma_denoise.adaptation_reference_ratio");
  REQUIRE(report.renamed_keys[0].second == "chroma_denoise.adaptation_reference_excess");
  REQUIRE_FALSE(n["chroma_denoise"]["adaptation_reference_ratio"]);
  REQUIRE(n["chroma_denoise"]["adaptation_reference_excess"].as<float>() == 1.2f);
  REQUIRE(n["chroma_denoise"]["enabled"].as<bool>());

  // An explicitly set new key wins over the legacy one.
  YAML::Node both = load(
      "chroma_denoise:\n  adaptation_reference_ratio: 1.2\n"
      "  adaptation_reference_excess: 0.9\n");
  ConfigMigrationReport r2;
  migrate_legacy_config_node(both, r2);
  REQUIRE(both["chroma_denoise"]["adaptation_reference_excess"].as<float>() == 0.9f);
  REQUIRE_FALSE(both["chroma_denoise"]["adaptation_reference_ratio"]);

  ConfigMigrationReport r3;
  const auto cfg = tile_compile::config::Config::from_yaml_text_migrated(
      "chroma_denoise:\n  adaptation_reference_ratio: 1.3\n", r3);
  REQUIRE(cfg.chroma_denoise.adaptation_reference_excess == 1.3f);
}

TEST_CASE("migration renames hypermetric_stretch.anchor_from_reference to "
          "params_from_pre_denoise") {
  YAML::Node n = load(
      "hypermetric_stretch:\n  enabled: true\n  anchor_from_reference: true\n");
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));
  REQUIRE(report.renamed_keys.size() == 1);
  REQUIRE(report.renamed_keys[0].first == "hypermetric_stretch.anchor_from_reference");
  REQUIRE(report.renamed_keys[0].second == "hypermetric_stretch.params_from_pre_denoise");
  REQUIRE_FALSE(n["hypermetric_stretch"]["anchor_from_reference"]);
  REQUIRE(n["hypermetric_stretch"]["params_from_pre_denoise"].as<bool>());

  ConfigMigrationReport r2;
  const auto cfg = tile_compile::config::Config::from_yaml_text_migrated(
      "hypermetric_stretch:\n  anchor_from_reference: true\n", r2);
  REQUIRE(cfg.hypermetric_stretch.params_from_pre_denoise);
}

TEST_CASE("migration strips the unused registration.prewarp_interpolation and "
          "pre_debayer_method, keeping debayer_first") {
  // Both were parsed and validated but never passed on (2026-11-23); an old
  // config with them, even with a value the old validation rejected, loads.
  const std::string yaml =
      "registration:\n  prewarp_interpolation: lanczos4\n"
      "  debayer_first: false\n  pre_debayer_method: linear\n";
  YAML::Node n = load(yaml);
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));
  REQUIRE(has(report.stripped_keys, "registration.prewarp_interpolation"));
  REQUIRE(has(report.stripped_keys, "registration.pre_debayer_method"));
  REQUIRE_FALSE(n["registration"]["prewarp_interpolation"]);
  REQUIRE_FALSE(n["registration"]["pre_debayer_method"]);

  ConfigMigrationReport r2;
  const auto cfg = Config::from_yaml_text_migrated(yaml, r2);
  REQUIRE_NOTHROW(cfg.validate());
  REQUIRE_FALSE(cfg.registration.debayer_first);
  const YAML::Node out = cfg.to_yaml();
  REQUIRE_FALSE(out["registration"]["prewarp_interpolation"]);
  REQUIRE_FALSE(out["registration"]["pre_debayer_method"]);
}

TEST_CASE("migration strips the removed hypermetric_stretch.large_scale_contrast") {
  // Removed 2026-12-13 (it burnt the M42 core into the clip); an old config
  // with the block, even with values the old validation rejected, loads, and
  // the rest of hypermetric_stretch is kept.
  const std::string yaml =
      "hypermetric_stretch:\n  target_bg: 0.14\n  large_scale_contrast:\n"
      "    enabled: true\n    amount: 9\n    sigma_px: 48\n";
  YAML::Node n = load(yaml);
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));
  REQUIRE(has(report.stripped_keys, "hypermetric_stretch.large_scale_contrast"));
  REQUIRE_FALSE(n["hypermetric_stretch"]["large_scale_contrast"]);

  ConfigMigrationReport r2;
  const auto cfg = Config::from_yaml_text_migrated(yaml, r2);
  REQUIRE_NOTHROW(cfg.validate());
  REQUIRE(cfg.hypermetric_stretch.target_bg == 0.14f);
  REQUIRE_FALSE(cfg.to_yaml()["hypermetric_stretch"]["large_scale_contrast"]);
}

TEST_CASE("migration is a no-op on an already-clean config (plan 6.5)") {
  YAML::Node n = load(
      "normalization:\n  enabled: true\n"
      "registration:\n  transform_model: affine\n"
      "reconstruction:\n  drizzle:\n    internal_scale: 2\n");
  ConfigMigrationReport report;
  REQUIRE_NOTHROW(migrate_legacy_config_node(n, report));
  REQUIRE_FALSE(report.applied);
  REQUIRE(report.empty());
}

TEST_CASE("ConfigMigrationReport serializes to config_migration.json (plan 6.5)") {
  ConfigMigrationReport report;
  report.applied = true;
  report.stripped_keys = {"tile", "synthetic", "stacking.method"};
  const std::string js = report.to_json_string();
  REQUIRE(js.find("\"schema_version\"") != std::string::npos);
  REQUIRE(js.find("\"applied\": true") != std::string::npos);
  REQUIRE(js.find("\"tile\"") != std::string::npos);
  REQUIRE(js.find("\"stacking.method\"") != std::string::npos);
}
