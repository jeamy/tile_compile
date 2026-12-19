#include "tile_compile/config/legacy_config_migration.hpp"

#include "tile_compile/core/errors.hpp"

#include <nlohmann/json.hpp>

#include <iostream>
#include <tuple>

namespace tile_compile::config {

namespace {

using json = nlohmann::json;

// Top-level structural blocks removed by the single-method cutover (plan 6.5).
// These are dropped with a warning; they carry no semantics the new pipeline
// understands.
constexpr const char* kRemovedTopLevelBlocks[] = {
    "aqmh",           // removed AQMH reconstruction method
    "pipeline",       // production/test mode selector, never consumed at runtime
    "assumptions",    // Classic reduced/emergency frame-count gating
    "tile",           // Classic tile grid
    "tile_denoise",   // Classic tile-level soft-threshold + wiener denoise
    "local_metrics",  // per-tile local metric weighting
    "synthetic",      // Classic tile-weighted synthetic frame synthesis
    "validation",     // tile-era reconstruction acceptance gates
};

// Removed sub-keys under blocks that are otherwise kept. {block, key}.
constexpr std::pair<const char*, const char*> kRemovedSubKeys[] = {
    {"stacking", "method"},                     // STACKING is a pass-through (17.2)
    {"stacking", "sigma_clip"},
    {"stacking", "cluster_quality_weighting"},
    {"stacking", "output_stretch"},
    {"stacking", "tile_common_valid_min_fraction"},
    {"stacking", "cosmetic_correction"},
    {"stacking", "cosmetic_correction_sigma"},
    {"runtime_limits", "allow_emergency_mode"},
    {"runtime_limits", "tile_analysis_max_factor_vs_stack"},
    {"runtime_limits", "tile_reconstruction_diagnostics"},
    // Keys that were parsed but never consumed by the single-method pipeline.
    {"output", "crop_to_nonzero_bbox"},             // never implemented
    {"data", "linear_required"},                    // linearity.enabled is the gate
    {"reconstruction", "keep_profile_cache_after_run"},  // v2 band store is always retained
    {"registration", "blind_chain_drift_threshold_px"},  // no blind chains are built
    {"registration", "prewarp_interpolation"},  // prewarp always used cubic (2026-11-23)
    {"registration", "pre_debayer_method"},     // no demosaic step read it (2026-11-23)
    // Removed 2026-12-13: with amount 2 it burnt the M42 core into the clip
    // (42 % of the central 500x500 px at >= 98 % of the channel maximum).
    {"hypermetric_stretch", "large_scale_contrast"},
    // Removed 2026-12-19: switches without effect. No blind chain goes deeper
    // than one step, the PCC fit is always diagonal (the attenuated apply never
    // ran), and color_strategy "auto" used fixed_color_strategy as well.
    {"registration", "max_blind_chain_depth"},
    {"registration", "blind_chain_strong_anchor_cc"},
    {"pcc", "apply_attenuation"},
    {"hypermetric_stretch", "color_strategy"},
};

// Removed keys two levels deep: {block, sub-block, key}. The plan-11.8 step-8
// veto was never part of the v2 kernel (survivors are always used).
constexpr std::tuple<const char*, const char*, const char*> kRemovedNestedKeys[] = {
    {"reconstruction", "clipping", "min_fraction"},
    {"reconstruction", "clipping", "min_n_eff"},
    {"reconstruction", "clipping", "guard_fallback"},
    // Consumed only by the removed registration-phase prewarp path.
    {"reconstruction", "diagnostics", "preview_forward_drizzle_uniform"},
    {"reconstruction", "diagnostics", "persist_forward_drizzle_uniform_store"},
};

void warn_stripped(const std::string& path, ConfigMigrationReport& report) {
  std::cerr << "[CONFIG-MIGRATION] WARN removed legacy config key '" << path
            << "' (plan section 6.5); run continues with it dropped."
            << std::endl;
  report.stripped_keys.push_back(path);
  report.applied = true;
}

}  // namespace

void migrate_legacy_config_node(YAML::Node& node,
                                ConfigMigrationReport& report) {
  if (!node || !node.IsMap()) {
    return;  // nothing structured to migrate
  }

  // --- 1. semantic legacy keys: fail-closed, never stripped ----------------
  if (node["method"] && node["method"].IsDefined() &&
      !node["method"].IsNull()) {
    throw ConfigError(
        "UNKNOWN_LEGACY_KEY: top-level 'method' is not accepted by the "
        "single-method pipeline. There is exactly one reconstruction "
        "method now (plan section 6.5). Remove the 'method' key, or run "
        "'tile_compile_cli migrate-config <in> <out>'.");
  }
  // A reconstruction-selection 'engine' key, if one ever existed.
  if (node["reconstruction"] && node["reconstruction"].IsMap() &&
      node["reconstruction"]["engine"]) {
    throw ConfigError(
        "UNKNOWN_LEGACY_KEY: 'reconstruction.engine' selects a reconstruction "
        "engine; the single-method pipeline has none (plan section 6.5).");
  }
  // --- 2. removed structural blocks: strip with warning -------------------
  for (const char* block : kRemovedTopLevelBlocks) {
    if (node[block] && node[block].IsDefined()) {
      node.remove(block);
      warn_stripped(block, report);
    }
  }
  for (const auto& [block, key] : kRemovedSubKeys) {
    if (node[block] && node[block].IsMap() && node[block][key] &&
        node[block][key].IsDefined()) {
      node[block].remove(key);
      warn_stripped(std::string(block) + "." + key, report);
    }
  }
  for (const auto& [block, sub, key] : kRemovedNestedKeys) {
    if (node[block] && node[block].IsMap() && node[block][sub] &&
        node[block][sub].IsMap() && node[block][sub][key] &&
        node[block][sub][key].IsDefined()) {
      node[block][sub].remove(key);
      warn_stripped(std::string(block) + "." + sub + "." + key, report);
    }
  }

  // --- 3. renames ---------------------------------------------------------
  // stacking.common_overlap_required_fraction -> reconstruction.* (same knob,
  // moved when STACKING became a pass-through).
  auto move_key = [&](YAML::Node src_parent, const char* src_key,
                      YAML::Node dst_parent, const char* dst_key,
                      const std::string& from, const std::string& to) {
    if (!src_parent || !src_parent.IsMap() || !src_parent[src_key] ||
        !src_parent[src_key].IsDefined()) {
      return;
    }
    // An explicitly set new-style key wins; the legacy value is still dropped.
    if (!dst_parent[dst_key] || !dst_parent[dst_key].IsDefined()) {
      dst_parent[dst_key] = src_parent[src_key];
    }
    src_parent.remove(src_key);
    std::cerr << "[CONFIG-MIGRATION] WARN renamed legacy config key '" << from
              << "' -> '" << to << "'." << std::endl;
    report.renamed_keys.emplace_back(from, to);
    report.applied = true;
  };

  if (node["stacking"] && node["stacking"].IsMap() &&
      node["stacking"]["common_overlap_required_fraction"] &&
      node["stacking"]["common_overlap_required_fraction"].IsDefined()) {
    if (!node["reconstruction"] || !node["reconstruction"].IsMap()) {
      node["reconstruction"] = YAML::Node(YAML::NodeType::Map);
    }
    move_key(node["stacking"], "common_overlap_required_fraction",
             node["reconstruction"], "common_overlap_required_fraction",
             "stacking.common_overlap_required_fraction",
             "reconstruction.common_overlap_required_fraction");
  }
  // chroma_denoise.adaptation_reference_ratio -> adaptation_reference_excess:
  // the adaptation now divides the colour-space- and gain-independent chroma
  // noise excess instead of the raw chroma/luma ratio. Every shipped config
  // used 1.0, which keeps its meaning ("leave the configured strength at the
  // reference noise").
  if (node["chroma_denoise"] && node["chroma_denoise"].IsMap()) {
    move_key(node["chroma_denoise"], "adaptation_reference_ratio",
             node["chroma_denoise"], "adaptation_reference_excess",
             "chroma_denoise.adaptation_reference_ratio",
             "chroma_denoise.adaptation_reference_excess");
  }
  // hypermetric_stretch.anchor_from_reference -> params_from_pre_denoise: the
  // pre-denoise reference now supplies every derived stretch parameter, not
  // only the anchor (same switch, same intent, default off).
  if (node["hypermetric_stretch"] && node["hypermetric_stretch"].IsMap()) {
    move_key(node["hypermetric_stretch"], "anchor_from_reference",
             node["hypermetric_stretch"], "params_from_pre_denoise",
             "hypermetric_stretch.anchor_from_reference",
             "hypermetric_stretch.params_from_pre_denoise");
  }
}

std::string ConfigMigrationReport::to_json_string() const {
  json j;
  j["schema_version"] = 1;
  j["applied"] = applied;
  j["stripped_keys"] = stripped_keys;
  json renames = json::array();
  for (const auto& [from, to] : renamed_keys) {
    renames.push_back({{"from", from}, {"to", to}});
  }
  j["renamed_keys"] = std::move(renames);
  return j.dump(2);
}

}  // namespace tile_compile::config
