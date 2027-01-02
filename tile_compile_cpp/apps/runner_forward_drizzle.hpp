#pragma once
#include "runner_shared.hpp"
#include "tile_compile/core/events.hpp"
#include "tile_compile/registration/registration_sampling_plan.hpp"
namespace tile_compile::runner {
// Fresh: seal cache, geometry, common overlap, quality, paired profile store.
// Resume: validate checkpoint/predecessors before any phase or artifact writes.
// With `fresh_cache` it is one from a phase up to NORMALIZED_CACHE, which begins
// there like a fresh run.
bool run_forward_drizzle_stages(const std::string &run_id, const config::Config &cfg,
    const fs::path &run_dir, const registration::RegistrationSamplingPlan &sampling,
    RunnerFrameCache *fresh_cache, core::EventEmitter &emitter, std::ostream &log,
    const std::string &resume_from = "");
// Throws STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION when the two configs differ
// in stacking.static_defect_map (used by both resume paths).
void require_same_static_defect_map(const config::Config &orig,
                                    const config::Config &cur);
// A resume from NORMALIZATION, REGISTRATION or NORMALIZED_CACHE: checks what
// it needs and the config, and answers the provenance. Nothing is written.
core::json begin_early_resume(const fs::path &dir, const std::string &entry);
// Then notes the config it computes with, and removes all that is made anew.
void clear_for_early_resume(const fs::path &dir, const core::json &provenance,
                            const std::string &entry);
// The config text that produced the run's predecessors, verified against the
// sha256 in run provenance (or the run-start revision); empty when unverifiable.
std::string verified_original_config_yaml(const fs::path &dir,
                                         const core::json &provenance);
// Which config the persisted downstream files were made with, and the latest
// phase a downstream resume may start from so that it reuses only files of
// that config. A downstream resume compares its scope against config_yaml.
struct DownstreamState {
  std::string config_yaml;          // raw YAML text
  std::string latest_resume_phase;  // ASTROMETRY|BGE|PCC|HYPERMETRIC_STRETCH
};
// From artifacts/downstream_state.json (written by every resume), else derived
// from the event log and the saved config revisions.
DownstreamState load_downstream_state(const fs::path &dir,
                                      const core::json &provenance);
void save_downstream_state(const fs::path &dir, const DownstreamState &state,
                           const std::string &resume_from);
}
int resume_forward_drizzle_command(const std::string &run_dir,
                                  const std::string &from_phase);
