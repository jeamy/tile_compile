#include "runner_forward_drizzle.hpp"
#include "runner_downstream.hpp"
#include "runner_photometric_scale.hpp"
#include "tile_compile/config/legacy_config_migration.hpp"
#include "tile_compile/reconstruction/source_quality_artifact.hpp"
#include "tile_compile/reconstruction/source_quality_map_cache.hpp"
#include "tile_compile/reconstruction/multiband_validation.hpp"
#include "tile_compile/reconstruction/post_run_star_shape.hpp"
#include "tile_compile/reconstruction/multiband_fusion.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2_production.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2_store.hpp"
#include "tile_compile/reconstruction/output_scale.hpp"
#include "tile_compile/core/acceleration.hpp"
#include "tile_compile/core/resume_entries.hpp"
#include "tile_compile/core/build_info.hpp"
#include "tile_compile/reconstruction/drizzle_geometry_cache.hpp"
#include "tile_compile/reconstruction/drizzle_geometry_stats.hpp"
#include "tile_compile/registration/sampling_geometry.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cstdlib>
#include "tile_compile/core/utils.hpp"
#include "tile_compile/io/fits_io.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#endif

namespace tile_compile::runner {
namespace {
using core::json;
constexpr const char *scope = "forward_drizzle_m1_m3";

// Worker counts of the phases below. Every phase's output is bit-identical for
// any count; the env variable (>= 1) replaces the count, =1 restores the serial
// reference.
int hardware_workers() {
  const int hw=static_cast<int>(std::thread::hardware_concurrency());
  return hw>=1 ? hw : 1;
}
// runtime_limits.parallel_workers, at least 1, at most the core count.
int configured_workers(int parallel_workers) {
  return std::min(std::max(1,parallel_workers),hardware_workers());
}
int env_workers(const char *name,int workers) {
  if (const char *e=std::getenv(name)) {
    const int v=std::atoi(e);
    if (v>=1) return v;
  }
  return workers;
}

// Process-lifetime peak RSS, in KiB (ru_maxrss is KiB on Linux, bytes on
// macOS). This is a
// LIFETIME maximum -- the difference of two such readings is NOT phase-local
// growth (plan 11.13(4)); it is reported only as `rss_process_peak_kib`.
long long read_maxrss_kb() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
  return static_cast<long long>(pmc.PeakWorkingSetSize / 1024);
#else
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#ifdef __APPLE__
  return static_cast<long long>(ru.ru_maxrss / 1024);
#else
  return static_cast<long long>(ru.ru_maxrss);
#endif
#endif
}
// Current / peak resident set size from /proc/self/status, in KiB. `VmRSS` is
// the live figure used for phase-scoped growth (sampled at phase begin/end);
// `VmHWM` is the process-lifetime high-water mark. 0 if unreadable.
long long read_proc_status_kb(const char *key) {
  std::ifstream st("/proc/self/status");
  std::string line;
  const std::string want = std::string(key) + ":";
  while (std::getline(st, line)) {
    if (line.rfind(want, 0) != 0) continue;
    long long kb = 0;
    bool seen = false;
    for (std::size_t i = want.size(); i < line.size(); ++i) {
      const char ch = line[i];
      if (ch >= '0' && ch <= '9') { kb = kb * 10 + (ch - '0'); seen = true; }
      else if (seen) break;  // stop at the first token boundary after the number
    }
    return kb;
  }
  return 0;
}
long long read_vmrss_kb() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
  return static_cast<long long>(pmc.WorkingSetSize / 1024);
#elif defined(__APPLE__)
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return 0;
  return static_cast<long long>(info.resident_size / 1024);
#else
  return read_proc_status_kb("VmRSS");
#endif
}
long long read_vmhwm_kb() {
#if defined(_WIN32) || defined(__APPLE__)
  return read_maxrss_kb();
#else
  return read_proc_status_kb("VmHWM");
#endif
}
// Plan 11.11 / 11.11.1: the throughput baseline is only comparable on a named
// reference machine, so `forward_drizzle.json` records the CPU model string.
// Linux `/proc/cpuinfo`; empty when unreadable (never fatal).
std::string read_cpu_model_name() {
  std::ifstream ci("/proc/cpuinfo");
  std::string line;
  while (std::getline(ci, line)) {
    if (line.rfind("model name", 0) != 0) continue;
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string v = line.substr(colon + 1);
    const auto b = v.find_first_not_of(" \t");
    const auto e = v.find_last_not_of(" \t\r\n");
    return (b == std::string::npos) ? std::string() : v.substr(b, e - b + 1);
  }
  return {};
}

const std::vector<std::string> geometry_files = {
    "registration_sampling.json", "sampling_geometry.json",
    "sampling_geometry_analysis_common_mask.fits",
    "sampling_geometry_reconstruction_support_mask.fits", "forward_common_overlap.json"};
json checked_json(const fs::path &path) {
  if (!fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path)>16*1024*1024)
    throw std::runtime_error("FORWARD_STAGE_INVALID_JSON_FILE");
  std::ifstream file(path);
  return json::parse(file);
}
reconstruction::GlobalQualityConfig quality_config(const config::Config &cfg) {
  reconstruction::GlobalQualityConfig q;
  q.w_bg=cfg.global_metrics.weights.background;
  q.w_noise=cfg.global_metrics.weights.noise;
  q.w_grad=cfg.global_metrics.weights.gradient;
  q.w_fwhm=cfg.global_metrics.weights.fwhm;
  q.w_roundness=cfg.global_metrics.weights.roundness;
  q.w_star_count=cfg.global_metrics.weights.star_count;
  q.clamp_lo=cfg.global_metrics.clamp[0]; q.clamp_hi=cfg.global_metrics.clamp[1];
  q.adaptive_weights=cfg.global_metrics.adaptive_weights;
  q.weight_exponent_scale=cfg.global_metrics.weight_exponent_scale;
  const auto &nv=cfg.global_metrics.noise_variance_weighting;
  q.noise_variance_mode= nv=="off" ? 0 : nv=="full" ? 2 : 1;
  return q;
}
// The YAML that produced the persisted predecessors: the recorded run-start
// config revision when present (it survives config.yaml edits made for a
// resume), else config.yaml itself iff its sha256 still matches run
// provenance, else any other recorded revision whose sha256 matches run
// provenance (a run started outside the GUI has no run-start revision; the
// GUI saves its config as "resume_previous_config" before writing the
// resume config to config.yaml). Empty when none can be verified.
std::string original_run_config_yaml(const fs::path &dir,
                                     const json &provenance) {
  const auto idx_path = dir/"artifacts/config_revisions/index.json";
  const std::string expected_sha =
      provenance.at("config").at("sha256").get<std::string>();
  std::error_code ec;
  std::vector<fs::path> revisions;
  if (fs::is_regular_file(idx_path,ec)) {
    try {
      const auto idx = json::parse(core::read_text(idx_path));
      for (const auto &e : idx) {
        if (!e.contains("file_name")) continue;
        const auto rev =
            idx_path.parent_path()/fs::path(e["file_name"].get<std::string>()).filename();
        if (e.value("source",std::string())=="run_start") {
          if (fs::is_regular_file(rev,ec)) return core::read_text(rev);
        } else {
          revisions.push_back(rev);
        }
      }
    } catch (...) {
    }
  }
  if (expected_sha==core::sha256_file(dir/"config.yaml"))
    return core::read_text(dir/"config.yaml");
  for (const auto &rev : revisions)
    if (fs::is_regular_file(rev,ec) && core::sha256_file(rev)==expected_sha)
      return core::read_text(rev);
  return {};
}

int downstream_phase_rank(const std::string &p) {
  if (p=="ASTROMETRY") return 0;
  if (p=="BGE") return 1;
  if (p=="PCC") return 2;
  if (p=="HYPERMETRIC_STRETCH"||p=="HMS") return 3;
  return -1;
}

const char *downstream_phase_of_rank(int rank) {
  static const char *names[]={"ASTROMETRY","BGE","PCC","HYPERMETRIC_STRETCH"};
  return names[std::clamp(rank,0,3)];
}

// The checkpoint's final_output of a downstream pass that ended well with HMS
// on. An HMS that was skipped wrote nothing: then it is the last image before
// it, and a warning says so. BGE removes its image when it changes nothing.
json final_output_of(const fs::path &dir, const config::Config &cfg,
                     bool hms_written, const std::string &run_id,
                     core::EventEmitter &emitter, std::ostream &log) {
  const fs::path outputs=dir/"outputs";
  fs::path image(cfg.hypermetric_stretch.output_rgb);
  if (image.is_relative()) image=outputs/image;
  if (!hms_written) {
    image=outputs/"stacked_rgb_bge.fits";
    if (!fs::exists(image)) image=outputs/"stacked_rgb.fits";
    if (!fs::exists(image)) image=outputs/"stacked_rgb_solve.fits";
    emitter.warning(run_id,
        "HYPERMETRIC_STRETCH was skipped and wrote no image; the final image is outputs/"+
            image.filename().string(), log);
  }
  return {{"path",image.string()},{"bytes",fs::file_size(image)}};
}

fs::path downstream_state_path(const fs::path &dir) {
  return dir/"artifacts/downstream_state.json";
}

// The state of a directory without artifacts/downstream_state.json, derived
// from its event log and the config revisions the GUI saved:
//  - config: the newest "resume_selected_config" revision saved at or before
//    the last successful resume (the GUI saves it immediately before it starts
//    the resume), else the original run config;
//  - latest phase: lowered by a resume that started phases after that success
//    without finishing, and to PCC when the last PCC wrote no result.
DownstreamState derive_downstream_state(const fs::path &dir,
                                        const json &provenance) {
  // Second resolution of both time stamps: "2026-12-19T21:10:23".
  const auto second = [](const std::string &ts) {
    return ts.size()>=19 ? ts.substr(0,19) : std::string();
  };
  std::string last_success;
  int unfinished=3;  // lowest phase of an earlier resume that did not finish
  int started=3;     // lowest phase started since the last run_end, ...
  int rebuilt=3;     // ... without ASTROMETRY, which BGE and PCC resumes run too
  bool pcc_current=true, first_run_ended=false;
  try {
    std::ifstream events(dir/"logs/run_events.jsonl");
    std::string line;
    while (std::getline(events,line)) {
      if (line.find("\"run_end\"")==std::string::npos &&
          line.find("\"phase_start\"")==std::string::npos &&
          line.find("\"phase_end\"")==std::string::npos) continue;
      const auto e = json::parse(line,nullptr,false);
      if (!e.is_object()) continue;
      const auto text = [&e](const char *key) {
        const auto it=e.find(key);
        return it!=e.end() && it->is_string() ? it->get<std::string>()
                                              : std::string();
      };
      const auto type=text("type"), phase=text("phase_name");
      if (type=="phase_start") {
        // The first run uses one config throughout; only resumes can mix.
        const int rank = phase=="STACKING" ? 0 : downstream_phase_rank(phase);
        if (first_run_ended && rank>=0) {
          started=std::min(started,rank);
          if (phase!="ASTROMETRY") rebuilt=std::min(rebuilt,rank);
        }
      } else if (type=="phase_end") {
        if (phase=="PCC") pcc_current = text("status")=="ok";
      } else if (type=="run_end") {
        const bool resumed=first_run_ended;
        first_run_ended=true;
        const int entry=std::max(0,downstream_phase_rank(text("resume_from")));
        const int was_started=started, was_rebuilt=rebuilt;
        started=rebuilt=3;
        const auto success=e.find("success");
        if (success==e.end() || !success->is_boolean() || !success->get<bool>()) {
          if (resumed && was_started<3)
            unfinished=std::min(unfinished,std::max(entry,was_started));
          continue;
        }
        // Phases before the entry: a resume that was killed without a run_end.
        if (was_rebuilt<entry) unfinished=std::min(unfinished,was_rebuilt);
        const auto ts=second(text("ts"));
        if (ts.empty() || entry>unfinished) continue;
        last_success=ts;
        unfinished=3;
      }
    }
  } catch (const std::exception &) {
  }
  unfinished=std::min(unfinished,started);
  DownstreamState state{{},downstream_phase_of_rank(
      pcc_current ? unfinished : std::min(unfinished,2))};
  std::error_code ec;
  const auto idx_path = dir/"artifacts/config_revisions/index.json";
  if (!last_success.empty() && fs::is_regular_file(idx_path,ec)) {
    try {
      fs::path best;
      std::string best_ts;
      for (const auto &e : json::parse(core::read_text(idx_path))) {
        if (e.value("source",std::string())!="resume_selected_config" ||
            !e.contains("file_name") || !e.contains("created_at") ||
            !e["created_at"].is_string())
          continue;
        const auto ts = second(e["created_at"].get<std::string>());
        if (ts.empty() || ts>last_success || ts<best_ts) continue;
        const auto rev = idx_path.parent_path()/
            fs::path(e["file_name"].get<std::string>()).filename();
        if (!fs::is_regular_file(rev,ec)) continue;
        best = rev; best_ts = ts;
      }
      if (!best.empty()) state.config_yaml=core::read_text(best);
    } catch (const std::exception &) {
    }
  }
  if (state.config_yaml.empty())
    state.config_yaml=original_run_config_yaml(dir,provenance);
  return state;
}

// The config the predecessors of a resume were made with: that of the last
// resume that may have changed them, else of the run's start.
std::string reference_config_yaml(const fs::path &dir, const json &provenance) {
  const std::string state=core::reconstruction_reference_yaml(dir);
  return state.empty() ? original_run_config_yaml(dir,provenance) : state;
}

// Config sections allowed to differ for a GLOBAL_QUALITY/FORWARD_DRIZZLE
// resume: the reconstruction predecessors (NORMALIZED_CACHE, SAMPLING_
// GEOMETRY, COMMON_OVERLAP, SOURCE_QUALITY_MAPS) are reused from cache and
// never recomputed from the current config on this path -- they are only
// validated against their OWN recorded checkpoint hashes, not against
// these sections -- so a change confined to them cannot desync cache from
// config. Verified by reading every cfg.* access in run_forward_drizzle_
// stages: only reconstruction, global_metrics (GLOBAL_QUALITY only) and
// runtime_limits, plus the astrometry/bge/pcc/hypermetric_stretch
// .enabled/.method booleans (guarded separately, fail loud on mismatch via
// FORWARD_STAGE_NORMALIZATION_PREDECESSOR_MISMATCH), are ever read.
// `reconstruction` itself is deliberately NOT included: reconstruction.
// quality.pyramid is consumed only when SOURCE_QUALITY_MAPS is (re)built,
// which this path skips and reuses unvalidated -- so a pyramid-only edit
// would otherwise be silently ignored instead of failing loud or applying.
//
// The sections of each entry are in tile_compile/core/resume_entries.hpp, the
// table the backend reads as well.

// Everything SAMPLING_GEOMETRY starts from, checked before anything of an
// interrupted or earlier pass is removed. The manifest of the normalized
// frames is written last in NORMALIZED_CACHE (after the photometric scale has
// been applied to the frames and to normalization.json), so a cache with a
// valid manifest is complete and scaled exactly once.
void check_sampling_geometry_predecessors(
    const fs::path &dir, const config::Config &cfg,
    const registration::RegistrationSamplingPlan &sampling,
    size_t memory_budget_mb) {
  const auto need=[](bool ok, const std::string &what) {
    if (!ok)
      throw std::runtime_error(
          "FORWARD_STAGE_GEOMETRY_PREDECESSOR_MISSING: "+what);
  };
  const auto artifact=[&](const std::string &name) {
    try {
      return json::parse(core::read_text(dir/"artifacts"/name));
    } catch (const std::exception &) {
      need(false,"artifacts/"+name);
      throw;
    }
  };
  const size_t frames=sampling.frames.size();
  const std::vector<std::string> channels=sampling.color_mode==ColorMode::OSC
      ? std::vector<std::string>{"r","g","b"} : std::vector<std::string>{"mono"};
  const auto normalization=artifact("normalization.json");
  for (const auto &c : channels)
    for (const char *kind : {"P_","B_"}) {
      const auto it=normalization.find(kind+c);
      need(it!=normalization.end() && it->is_array() && it->size()==frames,
           "artifacts/normalization.json, "+(kind+c));
    }
  // FORWARD_DRIZZLE goes on without the residuals when this file is missing,
  // with another result.
  need(artifact("global_registration.json").value("num_frames",size_t{0})==frames,
       "artifacts/global_registration.json, num_frames");
  if (cfg.normalization.photometric_scale=="ensemble_star_flux")
    need(artifact("photometric_scale.json").is_object(),
         "artifacts/photometric_scale.json");
  const auto cache_dir=dir/"cache/normalized_frames";
  need(fs::is_regular_file(cache_dir/"normalized_source_manifest.json"),
       "cache/normalized_frames was not completed");
  // Checks the manifest against the plan and the size of every frame.
  reconstruction::VerifiedNormalizedSourceCache cache(cache_dir,sampling,memory_budget_mb);
}

// Removes all that a phase from `entry` on writes up to the reconstruction,
// finished or not. The checkpoint goes first: without it nothing can be
// resumed further on.
void remove_from(const fs::path &dir, const std::string &entry) {
  const auto artifacts=dir/"artifacts";
  fs::remove(artifacts/"forward_drizzle_checkpoint.json");
  // geometry_files[0] is the registration's plan.
  for (size_t i=1;i<geometry_files.size();++i) fs::remove(artifacts/geometry_files[i]);
  fs::remove_all(artifacts/"forward_drizzle_geometry");
  fs::remove_all(dir/"cache/source_quality_maps");
  if (entry=="SAMPLING_GEOMETRY") return;
  // Its plan doesn't know of other normalized frames.
  fs::remove_all(artifacts/"forward_drizzle_v2");
  fs::remove(dir/"cache/normalized_frames/normalized_source_manifest.json");
  fs::remove(artifacts/"photometric_scale.json");
  if (entry=="NORMALIZED_CACHE") return;
  fs::remove(artifacts/geometry_files[0]);
  fs::remove(artifacts/"global_registration.json");
  if (entry=="REGISTRATION") return;
  fs::remove_all(dir/"cache/normalized_frames");
  for (const char *name : {"normalization.json","global_metrics.json",
                           "cosmetic_correction.json"})
    fs::remove(artifacts/name);
}

// The memory budget a run raised above its config (runner_pipeline.cpp) is
// only in its effective config. Without it, a resume of the geometry would
// plan with less than the run it continues. 0: nothing raised, or the limits
// were changed for the resume.
size_t raised_memory_budget_mb(const fs::path &dir, const config::Config &cfg) {
  try {
    const auto effective=config::Config::from_yaml_text(
        checked_json(dir/"artifacts/effective_config.json")
            .at("expanded_yaml").get<std::string>());
    if (effective.runtime_limits.memory_budget!=cfg.runtime_limits.memory_budget)
      return 0;
    return effective.reconstruction.drizzle.memory_budget_mb;
  } catch (const std::exception &) {
    return 0;
  }
}

// Top-level config sections for the scoped resume comparisons, serialised
// from the parsed and migrated Config. validate_provenance (reconstruction
// resume) and resume_downstream_command (downstream resume) both compare
// through these helpers, so formatting, comments or defaults written out
// explicitly never count as a change, and a config that does not parse fails
// loud instead of turning into an empty map that matches everything.
std::map<std::string,std::string> config_sections(const config::Config &cfg) {
  std::map<std::string,std::string> out;
  const YAML::Node root = cfg.to_yaml();
  for (const auto &kv : root) {
    YAML::Emitter e;
    e << kv.second;
    out[kv.first.as<std::string>()] = e.c_str();
  }
  return out;
}

std::map<std::string,std::string> config_sections_of_yaml(
    const std::string &yaml_text, const std::string &which) {
  config::ConfigMigrationReport migration;
  try {
    return config_sections(
        config::Config::from_yaml_text_migrated(yaml_text, migration));
  } catch (const std::exception &e) {
    throw std::runtime_error("FORWARD_STAGE_CONFIG_UNPARSEABLE: " + which +
                             " config: " + e.what());
  }
}

// Comma-separated names of the sections outside `allowed` that differ.
std::string out_of_scope_changes(
    const std::map<std::string,std::string> &before,
    const std::map<std::string,std::string> &after,
    const std::set<std::string> &allowed) {
  std::set<std::string> keys;
  for (const auto &[k,v] : before) keys.insert(k);
  for (const auto &[k,v] : after)  keys.insert(k);
  std::string bad;
  for (const auto &k : keys) {
    if (allowed.count(k)) continue;
    const auto ia = before.find(k), ib = after.find(k);
    const std::string va =
        ia==before.end() ? std::string("<absent>") : ia->second;
    const std::string vb =
        ib==after.end() ? std::string("<absent>") : ib->second;
    if (va!=vb) { if (!bad.empty()) bad+=", "; bad+=k; }
  }
  return bad;
}

// stacking.static_defect_map changes the content of the normalized frames
// (repaired before normalization), but "stacking" is an allowed resume
// section and RegistrationSamplingPlan comes from disk on a resume: without
// this check a changed map would be ignored silently.
void check_same_static_defect_map(const config::Config &orig,
                                  const config::Config &cur) {
  if (!(orig.stacking.static_defect_map == cur.stacking.static_defect_map))
    throw std::runtime_error(
        "STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION: stacking.static_defect_map "
        "differs from the original run; it is applied before normalization, so "
        "a new run from NORMALIZATION is required");
  // stacking.per_frame_cosmetic_correction is applied in the same place.
  if (orig.stacking.per_frame_cosmetic_correction !=
          cur.stacking.per_frame_cosmetic_correction ||
      (cur.stacking.per_frame_cosmetic_correction &&
       orig.stacking.per_frame_cosmetic_correction_sigma !=
           cur.stacking.per_frame_cosmetic_correction_sigma))
    throw std::runtime_error(
        "PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION: "
        "stacking.per_frame_cosmetic_correction differs from the original run; "
        "it is applied before normalization, so a new run from NORMALIZATION "
        "is required");
  // calibration.sensor_pattern changes the calibrated frames themselves
  // (subtracted in SCAN_INPUT), and "calibration" is an allowed resume
  // section as well: a changed pattern setting needs a new run.
  if (!(orig.calibration.sensor_pattern == cur.calibration.sensor_pattern))
    throw std::runtime_error(
        "SENSOR_PATTERN_REQUIRES_NEW_RUN: calibration.sensor_pattern differs "
        "from the original run; it is applied to the calibrated frames in "
        "SCAN_INPUT, so a new run is required");
  // calibration.dark_scale changes the dark subtracted in SCAN_INPUT.
  if (orig.calibration.dark_scale != cur.calibration.dark_scale)
    throw std::runtime_error(
        "DARK_SCALE_REQUIRES_NEW_RUN: calibration.dark_scale differs from the "
        "original run; it changes the dark subtracted from the calibrated "
        "frames in SCAN_INPUT, so a new run is required");
}

config::Config parse_migrated_config(const std::string &yaml_text,
                                     const std::string &which) {
  config::ConfigMigrationReport migration;
  try {
    return config::Config::from_yaml_text_migrated(yaml_text, migration);
  } catch (const std::exception &e) {
    throw std::runtime_error("FORWARD_STAGE_CONFIG_UNPARSEABLE: " + which +
                             " config: " + e.what());
  }
}

// Throws when config.yaml differs from what the predecessors of a resume from
// `resume_from` were made with in a section that entry doesn't compute anew.
json check_resume_config(const fs::path &dir, const std::string &resume_from) {
  const auto provenance=checked_json(dir/"artifacts/run_provenance.json");
  if (provenance.at("execution_scope")!=scope)
    throw std::runtime_error("FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH");
  const bool changed=provenance.at("config").at("sha256").get<std::string>()!=
                     core::sha256_file(dir/"config.yaml");
  // A fresh run (resume_from empty) must always match exactly -- there is
  // no earlier phase to have legitimately changed config since.
  if (resume_from.empty()) {
    if (changed)
      throw std::runtime_error("FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH");
    return provenance;
  }
  // The run-start config is no proof either once a resume computed with
  // another one.
  if (!changed && core::reconstruction_reference_yaml(dir).empty())
    return provenance;
  const std::string orig_yaml = reference_config_yaml(dir,provenance);
  if (orig_yaml.empty())
    throw std::runtime_error("FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH");
  const std::string cur_yaml = core::read_text(dir/"config.yaml");
  // NORMALIZATION repairs the frames anew.
  if (resume_from!="NORMALIZATION")
    check_same_static_defect_map(parse_migrated_config(orig_yaml, "reference"),
                                 parse_migrated_config(cur_yaml, "current"));
  const auto before = config_sections_of_yaml(orig_yaml, "reference");
  const auto after = config_sections_of_yaml(cur_yaml, "current");
  const std::string bad = out_of_scope_changes(
      before, after, *core::resume_config_sections(resume_from));
  if (!bad.empty())
    throw std::runtime_error(
        "FORWARD_STAGE_CONFIG_SCOPE_MISMATCH: "+resume_from+
        " resume allows changes only in sections that do not feed the "
        "reused reconstruction predecessors; changed outside scope: "+bad);
  return provenance;
}

// Notes what the predecessors of later resumes are made with from now on: the
// reference, with the sections a resume from `resume_from` computes with as
// config.yaml has them. Nothing is written while that is the run-start config.
void save_reconstruction_reference(const fs::path &dir, const json &provenance,
                                   const std::string &resume_from) {
  const bool changed=provenance.at("config").at("sha256").get<std::string>()!=
                     core::sha256_file(dir/"config.yaml");
  if (!changed && core::reconstruction_reference_yaml(dir).empty()) return;
  YAML::Node reference=YAML::Load(reference_config_yaml(dir,provenance));
  const YAML::Node current=YAML::Load(core::read_text(dir/"config.yaml"));
  for (const auto &section : core::resume_effective_sections(resume_from)) {
    if (current[section]) reference[section]=current[section];
    else reference.remove(section);
  }
  YAML::Emitter text;
  text << reference;
  core::write_text_atomic(dir/core::kReconstructionState,
      json({{"schema_version",1},{"resume_from",resume_from},
            {"recorded_at",core::get_iso_timestamp()},
            {"config_yaml",std::string(text.c_str())}}).dump(2));
}

json validate_provenance(const fs::path &dir,
                         const registration::RegistrationSamplingPlan &plan,
                         const std::string &resume_from) {
  const auto provenance=check_resume_config(dir,resume_from);
  const auto identity=provenance.at("input_manifest").at("sha256").get<std::string>()+":"+
                      provenance.at("config").at("sha256").get<std::string>();
  if (plan.source_identity_hash!=core::sha256_bytes(std::vector<uint8_t>(identity.begin(),identity.end())))
    throw std::runtime_error("FORWARD_STAGE_SOURCE_IDENTITY_MISMATCH");
  registration::RegistrationSamplingPlan parsed;
  std::string error;
  if (!registration::parse_from_json_string(registration::serialize_to_json_string(plan),parsed,error))
    throw std::runtime_error("FORWARD_STAGE_INVALID_SAMPLING_PLAN: "+error);
  return provenance;
}
}

DownstreamState load_downstream_state(const fs::path &dir,
                                      const core::json &provenance) {
  std::error_code ec;
  if (!fs::exists(downstream_state_path(dir),ec))
    return derive_downstream_state(dir,provenance);
  try {
    const auto j=json::parse(core::read_text(downstream_state_path(dir)));
    DownstreamState st{j.at("config_yaml").get<std::string>(),
                       j.at("latest_resume_phase").get<std::string>()};
    if (!st.config_yaml.empty() && downstream_phase_rank(st.latest_resume_phase)>=0)
      return st;
  } catch (const std::exception &) {
  }
  // Unreadable: only a resume that rebuilds all downstream files is safe.
  return {original_run_config_yaml(dir,provenance),"ASTROMETRY"};
}

void save_downstream_state(const fs::path &dir, const DownstreamState &state,
                           const std::string &resume_from) {
  core::write_text_atomic(downstream_state_path(dir),
      json({{"schema_version",1},
            {"resume_from",resume_from},
            {"recorded_at",core::get_iso_timestamp()},
            {"latest_resume_phase",state.latest_resume_phase},
            {"config_yaml",state.config_yaml}}).dump(2));
}

void require_same_static_defect_map(const config::Config &orig,
                                    const config::Config &cur) {
  check_same_static_defect_map(orig, cur);
}

bool run_forward_drizzle_stages(const std::string &run_id,const config::Config &cfg,
    const fs::path &dir,const registration::RegistrationSamplingPlan &sampling,
    RunnerFrameCache *fresh_cache,core::EventEmitter &emitter,std::ostream &log,
    const std::string &resume_from) {
  std::optional<Phase> active;
  // Plan 11.14 P0: geometry instrumentation on for the whole stage. Integer
  // counters + coarse timers only --- no compute-hash / pixel effect (the
  // [cuda-parity] and [forward-runner] gates confirm). Per-variant counters
  // separate SAMPLING_GEOMETRY (coverage_*) from FORWARD_DRIZZLE
  // (production_uniform_raw / contrib_* / hybrid_cpu_geometry). Written to
  // artifacts/forward_drizzle_geometry_profile.json after FORWARD_DRIZZLE.
  reconstruction::geomstats::ScopedEnable geom_p0(true);
  const long long rss_baseline_kb=read_maxrss_kb();
  json phase_seconds=json::object();
  // Plan 11.13(4): phase-scoped RSS growth measured against the live VmRSS at
  // phase start (not a delta of two lifetime maxima).
  json phase_rss=json::object();
  std::chrono::steady_clock::time_point phase_t0;
  long long phase_rss_start_kb=0;
  auto begin=[&](Phase phase) {
    active=phase; phase_t0=std::chrono::steady_clock::now();
    phase_rss_start_kb=read_vmrss_kb();
    emitter.phase_start(run_id,phase,phase_to_string(phase),log);
  };
  auto end=[&](const json &extra=json::object()) {
    const std::string name=phase_to_string(*active);
    phase_seconds[name]=
        std::chrono::duration<double>(std::chrono::steady_clock::now()-phase_t0).count();
    const long long rss_end_kb=read_vmrss_kb();
    phase_rss[name]={{"start_kib",phase_rss_start_kb},
                     {"end_kib",rss_end_kb},
                     {"growth_kib",rss_end_kb-phase_rss_start_kb}};
    emitter.phase_end(run_id,*active,"ok",extra,log); active.reset();
  };
  try {
    if (!resume_from.empty() && !core::is_reconstruction_resume_phase(resume_from))
      throw std::invalid_argument("FORWARD_STAGE_UNSUPPORTED_RESUME_PHASE");
    // Kept as read here: config.yaml may be edited while the resume runs.
    const std::string resume_config_yaml =
        resume_from.empty() ? std::string() : core::read_text(dir/"config.yaml");
    // A run from its start, or a resume from a phase up to NORMALIZED_CACHE,
    // which brings the frames with it (resume_scanned_run).
    const bool scales_frames=fresh_cache!=nullptr;
    if (resume_from.empty() && !scales_frames)
      throw std::runtime_error("FORWARD_STAGE_NORMALIZED_CACHE_REQUIRED");
    if (!scales_frames)
      if (const auto missing=core::resume_obstacle(dir,resume_from))
        throw std::runtime_error("FORWARD_STAGE_RESUME_PREDECESSOR_MISSING: "+
            resume_from+": "+missing->reason+": "+missing->file);
    const auto provenance=validate_provenance(dir,sampling,resume_from);
    if (!scales_frames) save_reconstruction_reference(dir,provenance,resume_from);
    const bool resume_geometry=resume_from=="SAMPLING_GEOMETRY";
    const bool resume_quality_maps=resume_from=="SOURCE_QUALITY_MAPS";
    auto reconstruction_cfg=cfg.reconstruction;
    if (!reconstruction_cfg.drizzle.memory_budget_mb)
      reconstruction_cfg.drizzle.memory_budget_mb=static_cast<size_t>(std::max(1,cfg.runtime_limits.memory_budget));
    if (!scales_frames)
      reconstruction_cfg.drizzle.memory_budget_mb=std::max(
          reconstruction_cfg.drizzle.memory_budget_mb,raised_memory_budget_mb(dir,cfg));
    // §30.81 step 3a-3 baseline sweep: override the FORWARD_DRIZZLE memory
    // budget without editing config.yaml, so `resume-reconstruction
    // --from-phase FORWARD_DRIZZLE` keeps its checkpoint valid across a
    // budget sweep. Affects only the source-LRU capacity and the band
    // planner; the committed store is budget-invariant (CPU path bit-exact).
    if (const char *e=std::getenv("TC_FORWARD_DRIZZLE_MEMORY_BUDGET_MB")) {
      if (const long v=std::atol(e); v>=2)
        reconstruction_cfg.drizzle.memory_budget_mb=static_cast<size_t>(v);
    }
    const auto &drizzle=reconstruction_cfg.drizzle;
    const auto artifacts=dir/"artifacts";
    const bool downstream_requested = cfg.astrometry.enabled || cfg.bge.method != "none" ||
        cfg.pcc.enabled || cfg.hypermetric_stretch.enabled;
    // Recorded in every checkpoint, so a run first made without downstream
    // phases can later be resumed with BGE/PCC/HMS enabled.
    // Recomputed after NORMALIZED_CACHE: the photometric scale rewrites
    // normalization.json there, and the checkpoint must record the file the
    // later phases (and every resume) read.
    auto normalization_id_now = [&] {
      std::error_code ec;
      const auto size = fs::file_size(artifacts/"normalization.json", ec);
      if (ec) {
        if (downstream_requested)
          throw std::runtime_error("FORWARD_STAGE_NORMALIZATION_PREDECESSOR_MISSING");
        return std::string();
      }
      return std::to_string(size);
    };
    std::string normalization_id = normalization_id_now();
    const auto cache_dir=dir/"cache/normalized_frames";
    const auto checkpoint_path=artifacts/"forward_drizzle_checkpoint.json";
    const auto geometry_hash=registration::compute_coverage_geometry_hash(
        sampling,drizzle,reconstruction_cfg.common_overlap_required_fraction);

    // Plan 11.14 P1/P2: authoritative local-warp geometry cache. Built once at
    // SAMPLING_GEOMETRY, then published (thread-local guard) for coverage,
    // GLOBAL_QUALITY and FORWARD_DRIZZLE so no consumer re-runs sample_leaves
    // per stripe. Affine-only runs skip it entirely (behaviour unchanged).
    const reconstruction::ForwardDrizzleSubdivisionParams geom_sub{};
    std::vector<reconstruction::GeometryVariant> geom_variants{
        {drizzle.pixfrac}};
    if (drizzle.pixfrac != 1.0f) geom_variants.push_back({1.0f});
    std::vector<reconstruction::GeometryCacheIdentity> geom_ids;
    for (const auto &gv : geom_variants)
      geom_ids.push_back(reconstruction::make_geometry_cache_identity(
          sampling, drizzle, gv, geom_sub));
    std::vector<std::size_t> geom_local_indices;
    for (const auto &f : sampling.frames)
      if (f.valid && f.has_smooth_local_model)
        geom_local_indices.push_back(f.source_index);
    std::sort(geom_local_indices.begin(), geom_local_indices.end());
    const bool geom_any_local = !geom_local_indices.empty();
    const fs::path geom_cache_root = dir / "artifacts/forward_drizzle_geometry";
    std::optional<reconstruction::DrizzleGeometryCacheReader> geom_reader;
    std::optional<reconstruction::ScopedActiveGeometryCache> geom_guard;
    auto open_geometry_cache = [&](bool from_resume) {
      // On a fresh run the build just fsync'd every file --- the .rows hash +
      // structural offset/length checks are sufficient. A resume re-reads a
      // possibly stale-on-disk cache, so it pays the full .leaves byte
      // verification (one-time, not the per-phase hot path).
      geom_reader.emplace(geom_cache_root, geom_ids, geom_local_indices,
                          /*verify_record_bytes=*/from_resume);
      geom_guard.emplace(&*geom_reader);
    };

    json checkpoint;
    json checkpoint_geometry_cache;  // filled if a local-warp geometry cache is built
    const auto sqm_cache_root=dir/"cache/source_quality_maps";
    if (resume_geometry) {
      check_sampling_geometry_predecessors(dir,cfg,sampling,drizzle.memory_budget_mb);
      remove_from(dir,resume_from);
    }
    if (scales_frames) {
      begin(Phase::NORMALIZED_CACHE);
      // Methodik v3.3.9 §5.2 step 3a: the photometric scale per frame and
      // channel needs the registration, so it is applied here, once, while
      // the cache is still writable (a resume never repeats it).
      const json photometric=apply_ensemble_photometric_scale(
          run_id,cfg,dir,sampling,*fresh_cache,emitter,log);
      fresh_cache->seal_normalized_cache(sampling);
      normalization_id=normalization_id_now();
      end(photometric);
    }
    if (scales_frames || resume_geometry) {
      begin(Phase::SAMPLING_GEOMETRY);
      double geometry_cache_seconds=0.0;
      if (geom_any_local) {
        // Disk pre-flight (plan 11.14.3): a conservative 4 leaves/sample bound
        // per variant, x1.5 margin. Records dominate; the row index is tiny.
        const std::uint64_t sp=
            static_cast<std::uint64_t>(sampling.source_width)*sampling.source_height;
        const std::uint64_t est_bytes=
            static_cast<std::uint64_t>(geom_local_indices.size())*sp*4ull*72ull*
            geom_variants.size();
        std::error_code sec;
        const auto space=std::filesystem::space(dir,sec);
        if (!sec && space.available < est_bytes + est_bytes/2)
          throw std::runtime_error("FORWARD_STAGE_GEOMETRY_CACHE_DISK: need ~"+
              std::to_string(est_bytes/(1024*1024))+" MiB");
        // Plan 11.14.5 P3: each (variant, frame) build task is independent and
        // its per-worker footprint is one source row of records --- safe to
        // parallelise even while the reduction stays single-threaded. The
        // committed store is byte-identical to the 1-worker reference.
        // TC_GEOMETRY_CACHE_WORKERS overrides (=1 restores the reference mode).
        // Starts from the core count, not parallel_workers: a build task
        // holds only one source row.
        int geom_workers=env_workers("TC_GEOMETRY_CACHE_WORKERS",hardware_workers());
        geom_workers=std::min<int>(geom_workers,
            std::max<std::size_t>(1,geom_local_indices.size()*geom_variants.size()));
        const auto gc0=std::chrono::steady_clock::now();
        const auto geom_progress=[&](std::size_t done,std::size_t total,const std::string &detail){
          const float progress = total ? static_cast<float>(done)/static_cast<float>(total) : 1.0f;
          emitter.phase_progress(run_id,Phase::SAMPLING_GEOMETRY,progress,detail,log);
        };
        const auto built=reconstruction::build_drizzle_geometry_cache(
            geom_cache_root,sampling,drizzle,geom_variants,geom_sub,
            static_cast<std::uint64_t>(drizzle.memory_budget_mb)<<20,geom_workers,
            geom_progress);
        geometry_cache_seconds=
            std::chrono::duration<double>(std::chrono::steady_clock::now()-gc0).count();
        open_geometry_cache(false);
        json gc;
        gc["generation"]=built.generation_dir.filename().string();
        gc["manifest_bytes"]=fs::file_size(built.generation_dir/"manifest.json");
        gc["local_source_indices"]=geom_local_indices;
        gc["variants"]=json::array();
        for (size_t i=0;i<geom_variants.size();++i)
          gc["variants"].push_back({{"pixfrac",geom_variants[i].pixfrac},
                                    {"geometry_hash",geom_ids[i].geometry_hash}});
        gc["total_leaves"]=built.total_leaves;
        gc["total_record_bytes"]=built.total_record_bytes;
        gc["workers_used"]=built.workers_used;
        gc["build_sample_leaves_seconds"]=built.sample_leaves_seconds;
        gc["build_write_seconds"]=built.write_seconds;
        checkpoint_geometry_cache=gc;
      }
      // Plan §30.72 O1: SAMPLING_GEOMETRY coverage is stripe-parallel and
      // bit-identical to the serial run; TC_SAMPLING_GEOMETRY_WORKERS=1
      // restores the exact serial reference.
      const int cov_workers=env_workers("TC_SAMPLING_GEOMETRY_WORKERS",
          configured_workers(cfg.runtime_limits.parallel_workers));
      const auto coverage_progress=[&](std::size_t done,std::size_t total,const std::string &detail){
        const float progress = total ? static_cast<float>(done)/static_cast<float>(total) : 1.0f;
        emitter.phase_progress(run_id,Phase::SAMPLING_GEOMETRY,progress,detail,log);
      };
      auto coverage=registration::compute_geometric_coverage(sampling,drizzle.internal_scale,
          drizzle.pixfrac,reconstruction_cfg.coverage_gate,
          reconstruction_cfg.common_overlap_required_fraction,cov_workers,drizzle,false,
          coverage_progress);
      io::FitsHeader header;
      header.set("MASKTYPE",std::string("SAMPLING_GEOMETRY"));
      io::write_fits_mask_rows(artifacts/geometry_files[2],coverage.analysis_common_mask,
                              coverage.internal_height,coverage.internal_width,header);
      io::write_fits_mask_rows(artifacts/geometry_files[3],coverage.reconstruction_support_mask,
                              coverage.internal_height,coverage.internal_width,header);
      core::write_text_atomic(artifacts/"sampling_geometry.json",
          registration::serialize_sampling_geometry_json(sampling,geometry_hash,drizzle.kernel,
              drizzle.pixfrac,drizzle.internal_scale,coverage));
      if (!coverage.gate.passed) throw std::runtime_error("FORWARD_STAGE_COVERAGE_GATE_FAILED");
      {
        json sg_extra={{"analysis_pixels",coverage.gate.analysis_pixels},
                       {"coverage_workers",coverage.gate.workers_used}};
        if (geom_any_local) {
          sg_extra["geometry_cache_seconds"]=geometry_cache_seconds;
          sg_extra["geometry_cache_leaves"]=checkpoint_geometry_cache.value("total_leaves",0);
        }
        end(sg_extra);
      }
      begin(Phase::COMMON_OVERLAP);
      core::write_text_atomic(artifacts/"forward_common_overlap.json",json({
        {"schema_version",1},{"source","sampling_geometry"},{"geometry_hash",geometry_hash},
        {"analysis_mask",geometry_files[2]},{"support_mask",geometry_files[3]},
        {"width",coverage.internal_width},{"height",coverage.internal_height},
        {"analysis_pixels",coverage.gate.analysis_pixels}}).dump(2));
      coverage={};
      reconstruction::VerifiedNormalizedSourceCache cache(cache_dir,sampling,drizzle.memory_budget_mb);
      checkpoint={{"schema_version",1},{"execution_scope",scope},
        {"config_sha256",provenance.at("config").at("sha256")},
        {"sampling_plan_hash",sampling.plan_hash},{"geometry_hash",geometry_hash},
        {"cache_manifest_hash",cache.manifest_hash()},{"artifacts",json::object()}};
      for (const auto &name:geometry_files) checkpoint["artifacts"][name]=fs::file_size(artifacts/name);
      if (!checkpoint_geometry_cache.is_null())
        checkpoint["geometry_cache"]=checkpoint_geometry_cache;
      if (!normalization_id.empty()) checkpoint["normalization_bytes"]=normalization_id;
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
      end();
    } else {
      checkpoint=checked_json(checkpoint_path);
      // A checkpoint written before normalization_bytes was always recorded
      // has no value to compare; one that has it must still match.
      if (downstream_requested && checkpoint.contains("normalization_bytes") &&
          checkpoint.value("normalization_bytes",std::string())!=normalization_id)
        throw std::runtime_error("FORWARD_STAGE_NORMALIZATION_PREDECESSOR_MISMATCH");
      if (checkpoint.at("schema_version")!=1 || checkpoint.at("execution_scope")!=scope ||
          checkpoint.at("config_sha256")!=provenance.at("config").at("sha256") ||
          checkpoint.at("sampling_plan_hash")!=sampling.plan_hash || checkpoint.at("geometry_hash")!=geometry_hash ||
          checkpoint.at("artifacts").size()!=geometry_files.size())
        throw std::runtime_error("FORWARD_STAGE_CHECKPOINT_MISMATCH");
      for (const auto &name:geometry_files)
        if (checkpoint.at("artifacts").at(name)!=fs::file_size(artifacts/name))
          throw std::runtime_error("FORWARD_STAGE_PREDECESSOR_CORRUPT: "+name);
      // Plan 11.14: re-open + verify the local-warp geometry cache before any
      // resumable phase that consumes it. The reader re-checks identity,
      // population and every record offset; the checkpoint pins the generation
      // and its manifest digest so a rebuilt / swapped cache is rejected.
      const bool ckpt_has_geom=checkpoint.contains("geometry_cache") &&
                               !checkpoint.at("geometry_cache").is_null();
      if (geom_any_local != ckpt_has_geom)
        throw std::runtime_error("FORWARD_STAGE_GEOMETRY_CACHE_PRESENCE_MISMATCH");
      if (ckpt_has_geom) {
        const auto &gc=checkpoint.at("geometry_cache");
        if (gc.at("variants").size()!=geom_ids.size())
          throw std::runtime_error("FORWARD_STAGE_GEOMETRY_CACHE_VARIANT_MISMATCH");
        for (size_t i=0;i<geom_ids.size();++i)
          if (gc.at("variants").at(i).at("geometry_hash")!=geom_ids[i].geometry_hash)
            throw std::runtime_error("FORWARD_STAGE_GEOMETRY_CACHE_IDENTITY_MISMATCH");
        std::vector<std::size_t> ckpt_idx=
            gc.at("local_source_indices").get<std::vector<std::size_t>>();
        std::sort(ckpt_idx.begin(),ckpt_idx.end());
        if (ckpt_idx!=geom_local_indices)
          throw std::runtime_error("FORWARD_STAGE_GEOMETRY_CACHE_POPULATION_MISMATCH");
        open_geometry_cache(true);  // throws on any structural / checksum fault
        const fs::path gen_dir=
            geom_cache_root/gc.at("generation").get<std::string>();
        if (!fs::is_regular_file(gen_dir/"manifest.json") ||
            fs::file_size(gen_dir/"manifest.json")!=
                gc.at("manifest_bytes").get<std::uintmax_t>())
          throw std::runtime_error("FORWARD_STAGE_GEOMETRY_CACHE_MANIFEST_CHANGED");
      }
    }
    reconstruction::VerifiedNormalizedSourceCache cache(cache_dir,sampling,drizzle.memory_budget_mb);
    if (checkpoint.at("cache_manifest_hash")!=cache.manifest_hash())
      throw std::runtime_error("FORWARD_STAGE_CACHE_MANIFEST_CHANGED");
    // T1: the pre-phase full-source retention scan is removed. In the trusted-
    // run model the cache is sealed and unchanged; SQM/GQ load on demand. The
    // parallel SQM workers use independent cache clones that would not see
    // these pre-loaded entries anyway.
    const auto qcfg=quality_config(cfg);
    if (resume_quality_maps) {
      // The checkpoint vouches for the geometry; what it says of the phases
      // from here on no longer holds.
      checkpoint={{"schema_version",checkpoint.at("schema_version")},
        {"execution_scope",checkpoint.at("execution_scope")},
        {"config_sha256",checkpoint.at("config_sha256")},
        {"sampling_plan_hash",checkpoint.at("sampling_plan_hash")},
        {"geometry_hash",checkpoint.at("geometry_hash")},
        {"cache_manifest_hash",checkpoint.at("cache_manifest_hash")},
        {"artifacts",checkpoint.at("artifacts")},
        {"geometry_cache",checkpoint.value("geometry_cache",json())},
        {"normalization_bytes",checkpoint.value("normalization_bytes",json())}};
      for (const char *optional : {"geometry_cache","normalization_bytes"})
        if (checkpoint.at(optional).is_null()) checkpoint.erase(optional);
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
      fs::remove_all(sqm_cache_root);
    }
    if (scales_frames || resume_geometry || resume_quality_maps) {
      begin(Phase::SOURCE_QUALITY_MAPS);
      // Plan §30.72 O3: per-frame proxy + quality maps run concurrently; the
      // committed store is byte-identical. TC_SOURCE_QUALITY_WORKERS=1 restores
      // the serial reference.
      const int sqm_workers=env_workers("TC_SOURCE_QUALITY_WORKERS",
          configured_workers(cfg.runtime_limits.parallel_workers));
      // T3: pass star detection parameters so SQM also computes per-frame
      // metrics and writes source_quality_metrics-v1.json.
      reconstruction::SourceQualityMapCacheConfig sqm_cfg;
      sqm_cfg.star_max_corners=qcfg.star_max_corners;
      sqm_cfg.star_patch_radius=qcfg.star_patch_radius;
      const auto &source_quality_pyramid=cfg.reconstruction.quality.pyramid;
      const auto sqm=reconstruction::build_source_quality_map_cache(
          sqm_cache_root,sampling,cache,source_quality_pyramid,sqm_cfg,sqm_workers);
      checkpoint["source_quality_identity_hash"]=sqm.source_identity_hash;
      checkpoint["source_quality_config_hash"]=sqm.source_quality_config_hash;
      checkpoint["source_quality_cache_hash"]=sqm.source_quality_cache_hash;
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
      end({{"frames",sqm.frames},{"computed_scales",sqm.computed_scales},
           {"streams",sqm.streams},{"workers",sqm_workers},
           {"source_quality_cache_hash",sqm.source_quality_cache_hash}});
    } else {
      reconstruction::SourceQualityMapCacheReader sqm_reader(
          sqm_cache_root,checkpoint.value("source_quality_identity_hash",""),
          checkpoint.value("source_quality_config_hash",""));
      if (!sqm_reader.usable())
        throw std::runtime_error("FORWARD_STAGE_SOURCE_QUALITY_CACHE_UNUSABLE: "+
                                 sqm_reader.error());
      if (sqm_reader.metadata().source_quality_cache_hash!=
          checkpoint.value("source_quality_cache_hash",""))
        throw std::runtime_error("FORWARD_STAGE_SOURCE_QUALITY_CACHE_CHANGED");
    }
    const auto quality_path=artifacts/"source_quality_plan.json";
    if (resume_from!="FORWARD_DRIZZLE") {
      begin(Phase::GLOBAL_QUALITY);
      // Plan §30.72 R4: parallel per-frame proxy/metrics; bit-identical.
      // TC_GLOBAL_QUALITY_WORKERS=1 restores the serial reference.
      const int gq_workers=env_workers("TC_GLOBAL_QUALITY_WORKERS",
          configured_workers(cfg.runtime_limits.parallel_workers));
      // T3: use the pre-computed metrics from SOURCE_QUALITY_MAPS instead of
      // reloading and re-running compute_source_quality_proxy_v1 per frame.
      const auto metrics_path=sqm_cache_root/"source_quality_metrics-v1.json";
      const auto quality=reconstruction::persist_source_quality_artifact(
          quality_path,sampling,cache,qcfg,metrics_path,
          drizzle.memory_budget_mb,gq_workers);
      checkpoint["quality_plan_hash"]=quality.plan_hash;
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
      end({{"quality_plan_hash",quality.plan_hash}});
    } else {
      const auto quality=reconstruction::load_source_quality_artifact(
          quality_path,sampling,cache,qcfg,drizzle.memory_budget_mb);
      if (checkpoint.at("quality_plan_hash")!=quality.plan_hash)
        throw std::runtime_error("FORWARD_STAGE_QUALITY_PLAN_CHANGED");
    }
    const bool applied_2x2=drizzle.internal_scale==2 && drizzle.output_scale==1;
    // M6: the single-method path is multiband. FORWARD_DRIZZLE persists
    // uniform+raw+fine+(medium)+the four alpha-confidence maps in one store
    // (2/1 area-averages fine/medium by the 2x2 mean and the channel-min
    // confidence maps by 2x2 min + AND support); MULTIBAND then fuses to
    // the final X_out image.
    const bool want_multiband=reconstruction_cfg.multiband.enabled;

    // Plan 19: resolve the FORWARD_DRIZZLE acceleration intent. `select_*` says
    // whether `cuda` is buildable for this phase; passing "cuda" downstream is
    // an intent, not a guarantee --- persist_forward_drizzle_v2_from_predecessors
    // owns the "is there a usable device" decision and the full-phase CPU
    // restart on a device failure.
    const auto fd_accel=core::select_acceleration_backend(
        cfg.runtime_limits.acceleration_backend,core::AccelerationPhase::forward_drizzle);
    const std::string fd_backend=
        fd_accel.selected==core::AccelerationBackend::cuda ? "cuda"
        : fd_accel.selected==core::AccelerationBackend::metal ? "metal" : "cpu";
    std::string fd_backend_used="cpu", fd_cuda_fallback_reason;
    // The pilot/full-frame estimator is ~25x slower on the host kernel than on
    // CUDA (M42: 9632 s vs 383 s reservoir path); say so up front.
    if (cfg.reconstruction.drizzle.full_frame_estimator &&
        (fd_backend!="cuda" || !reconstruction::forward_drizzle_cuda_runtime_available()))
      emitter.warning(run_id,
          "reconstruction.drizzle.full_frame_estimator is enabled but no CUDA "
          "device is used for FORWARD_DRIZZLE: the host kernel is roughly 25x "
          "slower. Set full_frame_estimator: false or use a CUDA device.",log);

    // Plan 11.11.1: probe the GPU name for the throughput-baseline machine
    // BEFORE any phase begins --- the AccelerationContext ctor calls
    // cv::cuda::setDevice(), which can initialise a CUDA context, and doing that
    // mid-MULTIBAND would land after that phase's RSS start is captured and skew
    // §11.13 phase-growth accounting. The forward-drizzle CUDA path re-selects
    // the device itself, so this adds no perturbation to the actual compute.
    // Only probed when the resolved intent is GPU; never fatal.
    std::string gpu_device_name;
    if (fd_accel.using_gpu) {
      try {
        core::AccelerationContext acc(cfg.runtime_limits.acceleration_backend);
        gpu_device_name = acc.capabilities().device_name;
      } catch (...) { gpu_device_name.clear(); }
    }

    // Requested CPU parallelism. Streaming resolves a budgeted worker count
    // including concurrent clipping/alpha and geometry-reader scratch, then
    // records the actual OpenMP team size separately. CUDA ignores this count.
    // Unlike the phases above, an override is clamped to the core count too.
    const int fd_workers=std::min(env_workers("TC_FORWARD_DRIZZLE_WORKERS",
        configured_workers(cfg.runtime_limits.parallel_workers)),hardware_workers());

    begin(Phase::FORWARD_DRIZZLE);
    // Gate-10 cutover: the banded v2 producer (artifacts/forward_drizzle_v2,
    // Gate-7 transactional store) is the only production path. A
    // checkpoint-recorded v2 plan_hash makes a config/plan change fail
    // closed across a resume.
    const auto v2_root=artifacts/"forward_drizzle_v2";
    reconstruction::DrizzleStoreIdentity mb_identity;
    if (!want_multiband)
      throw std::invalid_argument("FORWARD_DRIZZLE_V2_REQUIRES_MULTIBAND");
    const auto v2_progress=[&](int band,int band_count){
      const float p=band_count>0?static_cast<float>(band)/band_count:1.0f;
      emitter.phase_progress(run_id,Phase::FORWARD_DRIZZLE,p,
          "band "+std::to_string(band)+"/"+std::to_string(band_count),log);
    };
    const auto produce=[&] {
      return reconstruction::persist_forward_drizzle_v2_from_predecessors(
        v2_root,quality_path,sampling,cache,qcfg,drizzle,
        reconstruction_cfg.clipping,reconstruction_cfg.multiband,
        sqm_cache_root,
        sqm_cache_root/"source_quality_metrics-v1.json",
        artifacts/"global_registration.json",
        geom_reader?&*geom_reader:nullptr,geom_sub,
        provenance.at("config").at("sha256").get<std::string>(),
        fd_backend,v2_progress,fd_workers,
        [&](const std::string &words){ emitter.warning(run_id,words,log); });
    };
    // A store of another plan (other weights, geometry or memory budget) is
    // of no use to this one: the phase computes all of its bands anyway.
    reconstruction::ForwardDrizzleV2ProductionResult v2_result=[&] {
      try {
        return produce();
      } catch (const std::runtime_error &e) {
        if (resume_from.empty() ||
            (std::string(e.what()).find("plan_hash mismatch")==std::string::npos &&
             std::string(e.what()).find("plan context mismatch")==std::string::npos))
          throw;
      }
      fs::remove_all(v2_root);
      return produce();
    }();
    fd_backend_used=v2_result.driver.backend_used;
    fd_cuda_fallback_reason=v2_result.driver.cuda_fallback_reason;
    json memory_shortages=json::array();
    for (const auto &s : v2_result.memory_shortages)
      memory_shortages.push_back({{"band_rows",s.band_rows},
                                  {"band_count",s.band_count},
                                  {"required_bytes",s.required_bytes},
                                  {"free_bytes",s.free_bytes}});
    checkpoint["forward_drizzle_v2"]=true;
    checkpoint["forward_drizzle_v2_plan_hash"]=v2_result.plan.plan_hash;
    checkpoint["forward_drizzle_v2_commit_hash"]=v2_result.driver.commit_hash;
    checkpoint["multiband_levels"]=v2_result.plan.multiband_levels;
    checkpoint["v2_frames_participating"]=v2_result.frames_participating;
    checkpoint["v2_frames_skipped_invalid"]=v2_result.frames_skipped_invalid;
    checkpoint["v2_bands_committed"]=v2_result.driver.bands_committed;
    checkpoint["v2_bands_reused"]=v2_result.driver.bands_reused;
    checkpoint["profiles_current_bytes"]=fs::file_size(
        v2_root/"current.json");
    checkpoint["forward_drizzle_backend"]=fd_backend_used;
    // The v2 backends are named "cpu_v2"/"cuda_v2"; the CPU one is serial
    // (the driver owns the band loop), so the resolved worker fields stay 0
    // by construction. The requested count is informational only.
    checkpoint["forward_drizzle_reduction_workers_requested"]=fd_workers;
    checkpoint["forward_drizzle_reduction_workers"]=0;
    checkpoint["forward_drizzle_reduction_workers_budgeted"]=0;
    if (!fd_cuda_fallback_reason.empty())
      checkpoint["forward_drizzle_cuda_fallback_reason"]=fd_cuda_fallback_reason;
    core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
    {
      json extra={{"generation",v2_result.driver.generation_dir.filename().string()},
         {"estimated_peak_bytes",0},
         {"internal_scale",drizzle.internal_scale},
         {"output_scale",drizzle.output_scale},
         {"output_scale_applied",applied_2x2},
         {"multiband",want_multiband},
         {"acceleration_backend",fd_backend_used},
         {"forward_drizzle_v2",true},
         {"reduction_workers_requested",fd_workers},
         {"reduction_workers",0},
         {"reduction_worker_scratch_bytes",0},
         {"kernel_noise_sigma_factor",
          reconstruction::kernel_noise_correlation_sigma_factor(
              drizzle.pixfrac,drizzle.internal_scale)}};
      {
        extra["v2_plan_hash"]=v2_result.plan.plan_hash;
        extra["v2_band_rows"]=v2_result.plan.band_rows;
        extra["v2_band_count"]=v2_result.plan.band_count;
        extra["v2_bands_committed"]=v2_result.driver.bands_committed;
        extra["v2_bands_reused"]=v2_result.driver.bands_reused;
        extra["v2_frames_participating"]=v2_result.frames_participating;
        extra["v2_commit_hash"]=v2_result.driver.commit_hash;
        extra["v2_frames_processed"]=v2_result.driver.totals.frames_processed;
        extra["v2_reservoir_kept"]=v2_result.driver.totals.reservoir_kept_total;
        extra["v2_q_bin_loads"]=v2_result.q_bin_loads;
        extra["v2_q_bin_cells_decoded"]=v2_result.q_bin_cells_decoded;
        extra["v2_local_samples_discarded"]=v2_result.local_model_samples_discarded;
        extra["v2_max_frame_seconds"]=v2_result.driver.max_frame_seconds;
        extra["v2_max_provider_enqueue_seconds"]=
            v2_result.driver.max_provider_enqueue_seconds;
        extra["v2_quality_bytes_uploaded"]=
            v2_result.driver.totals.quality_bytes_uploaded;
        extra["v2_source_samples_launched"]=
            v2_result.driver.totals.source_samples_launched;
        extra["v2_quality_frames_processed"]=
            v2_result.driver.totals.quality_frames_processed;
        extra["v2_estimator"]=v2_result.plan.estimator;
        extra["v2_full_frame_accepted"]=
            v2_result.driver.totals.full_frame_accepted;
        extra["v2_full_frame_rejected"]=
            v2_result.driver.totals.full_frame_rejected;
        extra["v2_full_frame_degenerate_pilot"]=
            v2_result.driver.totals.full_frame_degenerate_pilot;
        extra["v2_full_frame_no_bounds"]=
            v2_result.driver.totals.full_frame_no_bounds;
        extra["v2_bimodal_veto_rejected_candidates"]=
            v2_result.driver.totals.bimodal_veto_rejected_candidates;
        extra["v2_bimodal_veto_pixels"]=
            v2_result.driver.totals.bimodal_veto_pixels;
        extra["v2_upload_seconds"]=v2_result.driver.totals.upload_seconds;
        extra["v2_kernel_seconds"]=v2_result.driver.totals.kernel_seconds;
        extra["v2_download_seconds"]=v2_result.driver.totals.download_seconds;
        extra["v2_reserved_device_bytes"]=
            v2_result.driver.totals.reserved_device_bytes;
        extra["v2_frames_skipped_empty_window"]=
            v2_result.driver.totals.frames_skipped_empty_window;
        extra["v2_quality_expanded_floats"]=
            v2_result.driver.totals.quality_expanded_floats;
        extra["v2_phase_wall_seconds"]=v2_result.driver.phase_wall_seconds;
        extra["v2_commit_seconds"]=v2_result.driver.commit_seconds;
        extra["v2_finalize_seconds"]=v2_result.driver.finalize_seconds;
        extra["v2_cpu_scatter_seconds"]=
            v2_result.driver.totals.cpu_scatter_seconds;
        extra["v2_cpu_fold_seconds"]=v2_result.driver.totals.cpu_fold_seconds;
        extra["v2_provider_source_seconds"]=
            v2_result.provider_source_seconds;
        extra["v2_provider_quality_seconds"]=
            v2_result.provider_quality_seconds;
        extra["v2_provider_source_bytes_read"]=
            v2_result.provider_source_bytes_read;
        extra["v2_provider_source_read_calls"]=
            v2_result.provider_source_read_calls;
        extra["v2_provider_hotpath_allocations"]=
            v2_result.provider_hotpath_allocations;
        extra["v2_provider_quality_cells_read"]=
            v2_result.provider_quality_cells_read;
        extra["v2_provider_quality_expanded_floats"]=
            v2_result.provider_quality_expanded_floats;
        extra["v2_provider_quality_denominator_bytes"]=
            v2_result.provider_quality_denominator_bytes;
        extra["v2_geometry_leaf_records_read"]=
            v2_result.geometry_leaf_records_read;
        extra["v2_geometry_leaf_record_bytes_read"]=
            v2_result.geometry_leaf_record_bytes_read;
        extra["v2_geometry_unique_source_samples"]=
            v2_result.geometry_unique_source_samples;
        extra["v2_geometry_cache_enumerations"]=
            v2_result.geometry_cache_enumerations;
        extra["v2_cached_leaf_records_launched"]=
            v2_result.driver.totals.cached_leaf_records_launched;
        extra["v2_cached_leaf_bytes_uploaded"]=
            v2_result.driver.totals.cached_leaf_bytes_uploaded;
        extra["v2_affine_pieces_processed"]=
            v2_result.driver.totals.affine_pieces_processed;
        extra["v2_empty_affine_tiles"]=v2_result.empty_affine_tiles;
        // Tranche 8: the production affine path is the canonical ragged
        // sample list (one full-target piece per frame); the rectangle
        // target-tile keys are reported as not applicable rather than
        // misleadingly implying 512-column pieces.
        extra["v2_affine_samples_processed"]=
            v2_result.driver.totals.affine_samples_processed;
        extra["v2_affine_span_rows"]=
            v2_result.driver.totals.affine_span_rows;
        extra["v2_affine_sample_path"]=true;
        extra["v2_target_tile_cols_native"]=nullptr;
        extra["v2_target_tile_cols_native_applicable"]=false;
        // Actual-vs-dense-baseline amplifications. Denominators:
        // participating frames x full source frame for source bytes and
        // launched samples; selected frames x present streams x full
        // storage grid (3 B/cell) for quality. null + applicable=false when
        // a denominator is zero.
        {
          const double frames =
              static_cast<double>(v2_result.frames_participating);
          const double src_px =
              static_cast<double>(sampling.source_width) *
              sampling.source_height;
          const double src_den = frames * src_px * sizeof(float);
          if (src_den > 0.0) {
            extra["v2_source_read_amplification"]=
                static_cast<double>(v2_result.provider_source_bytes_read) /
                src_den;
            extra["v2_source_read_amplification_applicable"]=true;
          } else {
            extra["v2_source_read_amplification"]=nullptr;
            extra["v2_source_read_amplification_applicable"]=false;
          }
          const double launched_den = frames * src_px;
          if (launched_den > 0.0) {
            extra["v2_launched_sample_amplification"]=
                static_cast<double>(
                    v2_result.driver.totals.source_samples_launched) /
                launched_den;
            extra["v2_launched_sample_amplification_applicable"]=true;
          } else {
            extra["v2_launched_sample_amplification"]=nullptr;
            extra["v2_launched_sample_amplification_applicable"]=false;
          }
          // Dense baseline computed by the provider: selected frames x
          // present streams x full storage grid at 3 bytes/cell.
          const double q_den = static_cast<double>(
              v2_result.provider_quality_denominator_bytes);
          if (q_den > 0.0) {
            extra["v2_quality_read_amplification"]=
                static_cast<double>(
                    v2_result.provider_quality_cells_read) *
                3.0 / q_den;
            extra["v2_quality_read_amplification_applicable"]=true;
          } else {
            extra["v2_quality_read_amplification"]=nullptr;
            extra["v2_quality_read_amplification_applicable"]=false;
          }
        }
        // One workspace reservation per backend attempt (persistent across
        // bands); the accumulate hot path allocates nothing by contract.
        extra["v2_reserve_allocations"]=v2_result.driver.totals.allocations;
        extra["v2_workspace_reservations"]=
            v2_result.driver.totals.workspace_reservations;
        extra["v2_band_resets"]=v2_result.driver.totals.band_resets;
        extra["v2_driver_hotpath_allocations"]=
            v2_result.driver.driver_hotpath_allocations;
        extra["v2_device_global_syncs"]=
            v2_result.driver.totals.device_global_synchronizations;
      }
      if (!fd_cuda_fallback_reason.empty())
        extra["cuda_fallback_reason"]=fd_cuda_fallback_reason;
      // T1: source-cache diagnostics (trusted run, no SHA counters).
      extra["source_cache"]={
        {"capacity_frames",cache.capacity_frames()},
        {"frames",sampling.frames.size()},
        {"memory_budget_mb",drizzle.memory_budget_mb},
        {"load_calls",cache.load_call_count()},
        {"lru_hits",cache.lru_hit_count()},
        {"evictions",cache.eviction_count()},
        {"bytes_read",cache.bytes_read()}};
      end(extra);
    }

    // Plan 11.14 P0: persist the geometry counters + timers gathered across
    // SAMPLING_GEOMETRY and FORWARD_DRIZZLE. Diagnostic-only; no checkpoint
    // hash guard (like forward_drizzle.json).
    {
      auto geom_profile=json::parse(reconstruction::geomstats::to_json());
      // P3 Teil 2 shared-budget term: the largest per-source-row leaf-record
      // block a band worker seek-reads (one such buffer per concurrent worker).
      if (geom_reader)
        geom_profile["geometry_cache_max_row_record_count"]=
            geom_reader->max_row_record_count();
      core::write_text_atomic(artifacts/"forward_drizzle_geometry_profile.json",
          geom_profile.dump(2));
    }

    bool final_image_available=false;
    {  // multiband is required: FORWARD_DRIZZLE_V2_REQUIRES_MULTIBAND above
      begin(Phase::MULTIBAND);
      // Internal artifact: the multiband X_out in one file (kept for debugging
      // and as the fuse commit target). The canonical deliverables are the
      // plan-16.1 per-channel files under outputs/, written after selection.
      const auto mb_internal=artifacts/"reconstruction_multiband.fits";
      reconstruction::MultibandCandidateLuma cand;
      // Plan 11.13(2): candidate channels stream to a phase-local scratch dir;
      // only the delivered planes are read back (one at a time) for export.
      reconstruction::MultibandCandidateSpool spool;
      spool.dir=artifacts/"multiband_candidate_spool";
      { std::error_code ec; fs::remove_all(spool.dir,ec);
        fs::create_directories(spool.dir,ec); }
      // Plan 11.13(3): the candidate spool is scratch --- remove it on ANY exit
      // from this phase (success or a mid-fuse/-delivery throw), so a failed run
      // never leaves up to 3*nch full-size .f32 planes on the temp filesystem.
      struct SpoolGuard {
        fs::path dir;
        ~SpoolGuard() { std::error_code ec; fs::remove_all(dir,ec); }
      } spool_guard{spool.dir};
      reconstruction::MultibandFusionMemoryPlan mem_plan;
      // Gate-10 cutover: the published v2 store (current.json under
      // artifacts/forward_drizzle_v2) is fused through the v2 adapter path;
      // its committed plan is bound by the checkpoint's
      // forward_drizzle_v2_plan_hash whenever the producer recorded one.
      reconstruction::ForwardDrizzleV2RunPlan v2_store_plan;
      std::string v2_plan_load_error;
      if (!reconstruction::load_forward_drizzle_v2_published_plan(
              v2_root,v2_store_plan,v2_plan_load_error))
        throw std::runtime_error("FORWARD_STAGE_V2_STORE_UNUSABLE: "+
                                 v2_plan_load_error);
      long long pixels=0;
      reconstruction::ForwardDrizzleV2FusionStats v2_fuse_stats;
      {
        if (checkpoint.contains("forward_drizzle_v2_plan_hash") &&
            checkpoint.at("forward_drizzle_v2_plan_hash").get<std::string>()!=
                v2_store_plan.plan_hash)
          throw std::runtime_error("FORWARD_STAGE_V2_PLAN_HASH_MISMATCH");
        std::vector<float> effective_support;
        pixels=reconstruction::fuse_multiband_v2_store_to_image(
            v2_root,v2_store_plan,mb_internal,reconstruction_cfg.multiband,
            drizzle.chunk_rows,drizzle.memory_budget_mb,&cand,&spool,&mem_plan,
            &v2_fuse_stats,&effective_support);
        // Plan part 2 (§2.2.1): n_eff per native output pixel, published as
        // outputs/effective_support.fits by write_forward_downstream_inputs.
        io::write_fits_float_rows(artifacts/"effective_support_native.fits",
            effective_support,v2_store_plan.native_height,
            v2_store_plan.native_width,io::FitsHeader{});
        checkpoint["forward_drizzle_v2"]=true;
        checkpoint["forward_drizzle_v2_plan_hash"]=v2_store_plan.plan_hash;
        checkpoint["v2_fusion_bands_decoded"]=v2_fuse_stats.bands_decoded;
        checkpoint["v2_fusion_record_bytes_read"]=v2_fuse_stats.record_bytes_read;
        // Report identity: the v2 plan_hash IS the reconstruction identity;
        // the "v2:" prefix keeps it unambiguous next to legacy store hashes.
        mb_identity.width=v2_store_plan.native_width;
        mb_identity.height=v2_store_plan.native_height;
        mb_identity.multiband_levels=v2_store_plan.multiband_levels;
        mb_identity.reconstruction_hash="v2:"+v2_store_plan.plan_hash;
      }
      checkpoint["final_image_bytes"]=fs::file_size(mb_internal);

      // Plan 16.4: per-band alpha-confidence summary. `cand.alpha_final_by_band`
      // is freed with the luma buffers below (line ~`cand={}`), so the summary
      // is computed here. An empty inner vector means alpha == 1 across the band
      // (no fallback anywhere). Denominator is the luma support (every active
      // channel co-present) so the fraction is "of the pixels the reconstruction
      // actually delivered", not of the whole canvas.
      json alpha_confidence_summary=json::array();
      {
        // alpha_final_by_band[b] is populated in source_quality_artifact.cpp as
        // either empty (alpha == 1 across the band) or assign(W*H, ...) --- the
        // SAME full-resolution grid as uniform_support (also W*H). Fail loudly if
        // a future change ever breaks that so the fraction never silently means
        // nothing (a coarse alpha buffer indexed with fine-grid indices).
        const std::size_t sup_n=cand.uniform_support.size();
        long long support_px=0;
        for (auto s:cand.uniform_support) if (s) ++support_px;
        for (std::size_t b=0;b<cand.alpha_final_by_band.size();++b) {
          const auto &af=cand.alpha_final_by_band[b];
          json band={{"band",static_cast<int>(b)},
                     {"support_px",support_px}};
          if (af.empty()) {
            band["alpha_below_one_px"]=0;
            band["alpha_below_one_fraction"]=0.0;
            band["mean_alpha_on_support"]=1.0;
            band["min_alpha_on_support"]=1.0;
          } else {
            if (af.size()!=sup_n)
              throw std::runtime_error(
                  "FORWARD_STAGE_ALPHA_GRID_MISMATCH: alpha_final_by_band vs uniform_support");
            long long below=0, counted=0; double sum=0.0, mn=1.0;
            for (std::size_t i=0;i<sup_n;++i) {
              if (!cand.uniform_support[i]) continue;
              const float a=af[i];
              if (!std::isfinite(a)) continue;
              ++counted; sum+=a; if (a<mn) mn=a;
              if (a<1.0f) ++below;
            }
            band["alpha_below_one_px"]=below;
            band["alpha_below_one_fraction"]=
                counted>0 ? static_cast<double>(below)/static_cast<double>(counted) : 0.0;
            band["mean_alpha_on_support"]=
                counted>0 ? sum/static_cast<double>(counted) : 1.0;
            band["min_alpha_on_support"]=mn;
          }
          alpha_confidence_summary.push_back(std::move(band));
        }
      }

      // Plan 15: three-way candidate selection on the fixed working luminance
      // (drizzle_uniform / drizzle_raw / drizzle_multiband), stars detected
      // ONCE on the uniform control (16.3).
      auto to_mat=[](const std::vector<float> &v,int w,int h){
        return Matrix2Df(Eigen::Map<const Matrix2Df>(v.data(), h, w));
      };
      const auto uni_m=to_mat(cand.uniform_luma,cand.width,cand.height);
      const auto raw_m=to_mat(cand.raw_luma,cand.width,cand.height);
      const auto mb_m=to_mat(cand.multiband_luma,cand.width,cand.height);
      const auto stars=reconstruction::prepare_validation_samples(
          uni_m,cand.width,cand.height,cand.uniform_support,cand.alpha_final_by_band);
      // One config object feeds both the selection and its provenance hash, so
      // validation_config_hash is structurally the config that was used.
      reconstruction::MultibandValidationConfig val_cfg{};
      {
        const auto &mv = reconstruction_cfg.multiband_validation;
        val_cfg.fwhm_ratio_max = mv.fwhm_ratio_max;
        val_cfg.p90_fwhm_ratio_max = mv.p90_fwhm_ratio_max;
        val_cfg.tail_ratio_max = mv.tail_ratio_max;
        val_cfg.elongation_ratio_max = mv.elongation_ratio_max;
        val_cfg.background_rms_ratio_max = mv.background_rms_ratio_max;
        val_cfg.seam_ratio_max = mv.seam_ratio_max;
        val_cfg.min_stars_fwhm = mv.min_stars_fwhm;
        val_cfg.min_stars_p90_tail_elongation = mv.min_stars_p90_tail_elongation;
        val_cfg.max_fwhm_ci_relative_width = mv.max_fwhm_ci_relative_width;
      }
      const auto sel=reconstruction::select_reconstruction_candidate(
          uni_m,raw_m,mb_m,cand.width,cand.height,stars,val_cfg,cand.uniform_support);
      const std::string sel_name=
          sel.selected==reconstruction::SelectedCandidate::kDrizzleMultiband ? "drizzle_multiband"
          : sel.selected==reconstruction::SelectedCandidate::kDrizzleRaw ? "drizzle_raw"
          : "drizzle_uniform";

      // ---- Plan 16.1 delivery: per-channel outputs/ in output_scale geometry,
      // in the normalised linear working space (same as
      // reconstruction_multiband.fits). forward_drizzle_raw_* is the IMMUTABLE
      // Raw baseline (always written, regardless of which candidate won);
      // reconstructed_* carries the selected candidate; `full` adds the
      // uniform/multiband control FITS. These are NEW names with no downstream
      // consumer. The STACKING pass-through outputs/stacked[_rgb].fits are the
      // legacy canonical downstream entry points and MUST carry the 17.4
      // normalisation undo (scale_r/g/b, background). The downstream bridge
      // writes them after releasing the reconstruction candidate buffers.
      cand={};  // free the luma buffers; selection is done
      const auto outdir=dir/"outputs";
      { std::error_code ec; fs::create_directories(outdir,ec); }
      const std::vector<std::string> ch=
          spool.mono ? std::vector<std::string>{"L"}
                     : std::vector<std::string>{"R","G","B"};
      json out_list=json::array();
      auto record=[&](const fs::path &p){
        out_list.push_back({{"path","outputs/"+p.filename().string()},
                            {"size",static_cast<long long>(fs::file_size(p))}});
      };
      // Plan 11.13(2): each delivered plane is read back from the spool one at a
      // time (peak = one plane), written straight to FITS, then freed.
      auto emit_set=[&](const std::string &prefix,const std::string &candidate){
        for (std::size_t c=0;c<ch.size();++c) {
          const auto plane=reconstruction::read_candidate_spool_plane(
              spool,candidate,static_cast<int>(c));
          const auto p=outdir/(prefix+"_"+ch[c]+".fit");
          io::FitsHeader h;
          io::write_fits_float_rows(p,plane,spool.height,spool.width,h);
          record(p);
        }
      };
      const std::string sel_candidate=
          sel.selected==reconstruction::SelectedCandidate::kDrizzleUniform ? "uniform"
          : sel.selected==reconstruction::SelectedCandidate::kDrizzleRaw ? "raw"
          : "multiband";
      emit_set("forward_drizzle_raw","raw");
      emit_set("reconstructed",sel_candidate);
      if (reconstruction_cfg.diagnostics.level=="full") {
        emit_set("forward_drizzle_uniform","uniform");
        emit_set("forward_drizzle_multiband","multiband");
      }
      checkpoint["outputs"]=json::object();
      for (const auto &o:out_list)
        checkpoint["outputs"][o.at("path").get<std::string>()]=o.at("size");

      auto metric_json=[](const reconstruction::ValidationMetric &m){
        // A non-applicable metric serialises value:null uniformly, so a
        // consumer can never read a default 0.0 or a NaN as a measurement.
        json j={{"value",(m.applicable && std::isfinite(m.value))
                             ? json(m.value) : json(nullptr)},
                {"applicable",m.applicable},
                {"sample_count",m.sample_count}};
        if (m.ci_low!=0.0 || m.ci_high!=0.0) { j["ci_low"]=m.ci_low; j["ci_high"]=m.ci_high; }
        if (!m.reason_if_not_applicable.empty())
          j["reason_if_not_applicable"]=m.reason_if_not_applicable;
        return j;
      };
      auto cand_json=[&](const reconstruction::CandidateMetrics &c){
        return json{{"median_fwhm",metric_json(c.median_fwhm)},
                    {"p90_fwhm",metric_json(c.p90_fwhm)},
                    {"tail",metric_json(c.tail)},
                    {"elongation",metric_json(c.elongation)},
                    {"background_rms",metric_json(c.background_rms)},
                    {"seam_score",metric_json(c.seam_score)},
                    {"support_ok",c.support_ok},{"numerics_ok",c.numerics_ok}};
      };
      // Plan 16.4 mandatory diagnostics --- only fields actually measured on
      // this run are emitted; per-kernel timing / retries belong to M7 slice 2
      // and stay absent rather than as a misleading {}.
      // Plan 11.13(4): the estimated working set and the phase-scoped RSS peak
      // are reported SEPARATELY. Phase growth is VmRSS-now minus VmRSS at the
      // MULTIBAND phase start (`phase_rss_start_kb`), never a delta of two
      // process-lifetime maxima.
      const long long rss_maxrss_kb=read_maxrss_kb();          // ru_maxrss, lifetime
      const long long rss_process_peak_kb=read_vmhwm_kb();     // VmHWM, lifetime
      const long long mb_phase_rss_now_kb=read_vmrss_kb();
      const long long mb_phase_rss_growth_kb=
          mb_phase_rss_now_kb-phase_rss_start_kb;
      const long long mb_budget_mb=
          static_cast<long long>(drizzle.memory_budget_mb
              ? drizzle.memory_budget_mb : 256);
      // Plan 11.11 envelope: growth <= budget*1.05 + 256 MiB.
      const long long mb_envelope_kb=
          static_cast<long long>(mb_budget_mb*1024*1.05)+256*1024;
      const bool mb_growth_within_envelope=
          mb_phase_rss_growth_kb<=mb_envelope_kb;
      json local_warp={
        {"local_model_samples_total",
         static_cast<long long>(v2_result.local_model_samples_total)},
        {"local_model_samples_discarded",
         static_cast<long long>(v2_result.local_model_samples_discarded)}};
      { json fx=json::array();
        for (const auto &fr:v2_result.frames_excluded_subdivision_error_rate)
          fx.push_back({{"frame_id",fr.first},{"inversion_error_rate",fr.second}});
        local_warp["frames_excluded_subdivision_error_rate"]=fx; }
      json fwd={
        // v2 (2026-09-08, plan M8): additive -- throughput, runtime_environment,
        // flux_space, alpha_confidence_summary. No existing key changed shape;
        // the clipping counters became null (2026-11-21: never measured by
        // v2, and no reader of this file uses them).
        {"schema_version",2},
        {"pipeline_method","cfa_forward_drizzle_multiband"},
        {"pipeline_contract_version",1},
        {"sampling_plan_hash",sampling.plan_hash},
        {"coverage_geometry_hash",geometry_hash},
        {"multiband_reconstruction_hash",mb_identity.reconstruction_hash},
        {"multiband_levels",mb_identity.multiband_levels},
        {"luma_definition",reconstruction::kWorkingLumaDefinition},
        {"geometry",{
          {"source_width",sampling.source_width},
          {"source_height",sampling.source_height},
          {"canvas_width_native",sampling.canvas_width_native},
          {"canvas_height_native",sampling.canvas_height_native},
          {"reconstruction_width",mb_identity.width},
          {"reconstruction_height",mb_identity.height},
          {"internal_scale",drizzle.internal_scale},
          {"output_scale",drizzle.output_scale},
          {"output_scale_applied",applied_2x2},
          {"kernel",drizzle.kernel},
          {"pixfrac",drizzle.pixfrac}}},
        // The v2 path does not count per pixel-channel clipping; null says
        // "not measured" where 0 claimed "measured, none". Its own frame and
        // veto counters are in the FORWARD_DRIZZLE phase_end event (v2_*).
        {"clipping",{
          {"measured",false},
          {"pixel_channel_evaluations",nullptr},
          {"pixel_channel_rejected",nullptr},
          {"candidate_contributions_clipped",nullptr},
          {"counters_in","FORWARD_DRIZZLE phase_end v2_*"}}},
        {"local_warp",local_warp},
        {"pixels_supported",pixels},
        {"acceleration",{
          {"forward_drizzle_backend",fd_backend_used},
          {"cuda_fallback_reason",
           fd_cuda_fallback_reason.empty() ? json(nullptr)
                                           : json(fd_cuda_fallback_reason)},
          // CPU host kernel only: the largest OpenMP thread count any single
          // band's row-parallel scatter actually used (0 on the CUDA path
          // and on the still-serial local-warp/cached-leaf/sample paths).
          {"workers_used",
           static_cast<long long>(v2_result.driver.totals.max_scatter_threads_used)},
          {"band_rows",v2_result.plan.band_rows},
          {"band_count",v2_result.plan.band_count},
          // Band heights the device had too little free memory for, in order.
          {"device_memory_shortages",memory_shortages},
          {"resolved_chunk_rows",0},
          // The v2 driver owns banding; no legacy per-stripe CUDA path exists.
          {"cuda_stripe_path",json(nullptr)}}},
        {"resources",{
          // FORWARD_DRIZZLE store-build estimate (v2 reports 0).
          {"estimated_peak_bytes",0},
          // Plan 11.13(1)+(4): the MULTIBAND fuse/validate/export working-set
          // pre-plan that gated the phase, reported next to (not merged with)
          // the measured RSS.
          {"multiband_estimated_working_set_bytes",
           static_cast<long long>(mem_plan.estimated_peak_bytes)},
          {"multiband_working_set_breakdown",{
            {"final_image_bytes",
             static_cast<long long>(mem_plan.final_image_bytes)},
            {"stripe_working_bytes",
             static_cast<long long>(mem_plan.stripe_working_bytes)},
            {"candidate_luma_bytes",
             static_cast<long long>(mem_plan.candidate_luma_bytes)},
            {"spool_stripe_bytes",
             static_cast<long long>(mem_plan.spool_stripe_bytes)},
            {"delivery_readback_bytes",
             static_cast<long long>(mem_plan.delivery_readback_bytes)},
            {"margin_bytes",static_cast<long long>(mem_plan.margin_bytes)}}},
          {"multiband_working_set_budget_bytes",
           static_cast<long long>(mem_plan.budget_bytes)},
          {"multiband_working_set_fits_budget",mem_plan.fits},
          // Plan 11.11 temp space for the candidate spool.
          {"multiband_spool_temp_bytes",
           static_cast<long long>(mem_plan.spool_temp_bytes)},
          {"multiband_required_free_temp_bytes",
           static_cast<long long>(mem_plan.required_free_temp_bytes)},
          {"multiband_available_temp_bytes",
           static_cast<long long>(mem_plan.available_temp_bytes)},
          {"multiband_temp_space_ok",mem_plan.temp_space_ok},
          // Process-lifetime maxima --- LABELLED as such, never differenced for
          // phase growth.
          {"rss_process_peak_kib",rss_process_peak_kb},
          {"rss_maxrss_kib",rss_maxrss_kb},
          {"rss_baseline_kib",rss_baseline_kb},
          // Phase-scoped: VmRSS at MULTIBAND start vs. now. Computed inline (not
          // read from `phase_rss` below) because this JSON is assembled before
          // the MULTIBAND phase `end()` runs, so `phase_rss` has no MULTIBAND
          // entry yet.
          {"multiband_phase_rss_start_kib",phase_rss_start_kb},
          {"multiband_phase_rss_now_kib",mb_phase_rss_now_kb},
          {"multiband_phase_rss_growth_kib",mb_phase_rss_growth_kb},
          {"multiband_phase_rss_envelope_kib",mb_envelope_kb},
          {"multiband_phase_rss_within_envelope",mb_growth_within_envelope},
          {"phase_rss",phase_rss},
          {"memory_budget_mb",
           static_cast<long long>(drizzle.memory_budget_mb)}}},
        {"timing_seconds",phase_seconds},
        // Plan 11.11 / 11.11.1: the throughput gate is
        //   throughput = processed_source_samples / forward_drizzle_wall_seconds
        // on a NAMED reference machine. `processed_source_samples` is the nominal
        // input CFA sample count (frames actually in the plan x sensor pixels) --
        // a stable, reproducible denominator that needs no hot-loop counter; a
        // post-mask refinement, if added later, is a NEW field and does not
        // redefine this metric.
        {"throughput",{
          {"frames_used",static_cast<long long>(sampling.frames.size())},
          {"source_width",sampling.source_width},
          {"source_height",sampling.source_height},
          {"processed_source_samples",
           static_cast<long long>(sampling.frames.size())*
               static_cast<long long>(sampling.source_width)*
               static_cast<long long>(sampling.source_height)},
          {"forward_drizzle_wall_seconds",
           phase_seconds.value("FORWARD_DRIZZLE",0.0)},
          {"source_samples_per_second",
           phase_seconds.value("FORWARD_DRIZZLE",0.0)>0.0
               ? (static_cast<double>(sampling.frames.size())*
                  static_cast<double>(sampling.source_width)*
                  static_cast<double>(sampling.source_height))/
                     phase_seconds.value("FORWARD_DRIZZLE",0.0)
               : 0.0}}},
        // Plan 11.11 / 23.1: the machine the throughput baseline is pinned to.
        // Build provenance comes from the generated build-info header; hardware
        // and thread counts are read here so a report can state "same machine?"
        // without a second artifact.
        {"runtime_environment",{
          {"build",core::build_info_json(/*include_runtime_binary=*/false)},
          {"hardware",{
            {"cpu_model",read_cpu_model_name()},
            {"logical_cores",
             static_cast<long long>(std::thread::hardware_concurrency())},
            // Emitted only when a CUDA forward-drizzle path actually committed;
            // a run that resolved GPU then fell back to CPU reports gpu:null.
            {"gpu",(!gpu_device_name.empty() && fd_backend_used.rfind("cuda",0)==0)
                       ? json(gpu_device_name) : json(nullptr)}}},
          {"threads",{
            {"parallel_workers_config",cfg.runtime_limits.parallel_workers},
            // Same source as acceleration.workers_used: the largest OpenMP
            // thread count any single band's row-parallel scatter actually
            // used. 0 only on the CUDA forward-drizzle path.
            {"workers_used",
             static_cast<long long>(v2_result.driver.totals.max_scatter_threads_used)}}}}},
        // Plan 23.1 (M4 carry-over -> M8 report): state the flux space of the
        // delivered planes unambiguously. The STACKING 17.4 normalisation undo
        // is applied only to the separate canonical downstream products.
        {"flux_space",{
          {"space","normalised_linear_working"},
          {"luma_definition",reconstruction::kWorkingLumaDefinition},
          {"same_space_as","reconstruction_multiband.fits"},
          {"stacking_normalisation_undo_applied",false},
          {"note","Normalized reconstruction products; restored downstream inputs are recorded separately in forward_downstream_inputs.json"}}},
        {"alpha_confidence_summary",alpha_confidence_summary},
        {"validation",{
          {"version",reconstruction::kMultibandValidationVersion},
          {"validation_config_hash",
           reconstruction::multiband_validation_config_hash(val_cfg)},
          {"stars_total",sel.stars_total},
          {"stars_multiband_effective",sel.stars_multiband_effective},
          {"multiband_star_sample_count",sel.multiband_star_sample_count},
          {"drizzle_uniform",cand_json(sel.uniform)},
          {"drizzle_raw",cand_json(sel.raw)},
          {"drizzle_multiband",cand_json(sel.multiband)}}},
        {"selected_candidate",sel_name},
        {"selection_reason",sel.reason},
        {"fallback_reason",
         sel.selected==reconstruction::SelectedCandidate::kDrizzleMultiband
             ? json(nullptr) : json(sel.reason)},
        {"outputs",out_list},
        {"commit_complete",true}};
      {
        // Gate-10 v2 producer identity + fusion read accounting (the
        // alpha_confidence_summary / validation blocks above already carry
        // the fused v2 products unchanged).
        fwd["forward_drizzle_v2"]={
          {"store","forward_drizzle_v2"},
          {"plan_hash",v2_store_plan.plan_hash},
          {"band_rows",v2_store_plan.band_rows},
          {"band_count",v2_store_plan.band_count},
          {"emit_profiles",v2_store_plan.emit_profiles},
          {"fusion",{
            {"bands_decoded",static_cast<long long>(v2_fuse_stats.bands_decoded)},
            {"record_bytes_read",
             static_cast<long long>(v2_fuse_stats.record_bytes_read)},
            {"record_bytes_no_reuse",
             static_cast<long long>(v2_fuse_stats.record_bytes_no_reuse)},
            {"read_amplification",v2_fuse_stats.read_amplification},
            {"alpha_supported_pixels",
             static_cast<long long>(v2_fuse_stats.alpha.supported_pixels)},
            {"alpha_near_zero_pixels",
             static_cast<long long>(v2_fuse_stats.alpha.near_zero_pixels)},
            {"alpha_near_zero_fraction",v2_fuse_stats.alpha.near_zero_fraction},
            {"alpha_global_near_zero",v2_fuse_stats.alpha.global_near_zero}}}};
      }
      core::write_text_atomic(artifacts/"forward_drizzle.json",fwd.dump(2));
      // No checkpoint hash guard for forward_drizzle.json: MULTIBAND fully
      // regenerates it on every (re)run, so there is nothing to verify on
      // resume (unlike the immutable geometry predecessors).
      checkpoint["selected_candidate"]=sel_name;
      checkpoint["status"]="final_image_ready";
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
      // (spool_guard removes the scratch spool on scope exit.)
      final_image_available=true;
      end({{"final_image",std::string("outputs/reconstructed_")+ch.front()+".fit"},
           {"outputs_count",static_cast<int>(out_list.size())},
           {"pixels_supported",pixels},
           {"selected_candidate",sel_name},
           {"selection_reason",sel.reason},
           {"stars_total",sel.stars_total},
           {"multiband_levels",mb_identity.multiband_levels}});
    }

    if (final_image_available && downstream_requested) {
      // HMS without a successful PCC is decided downstream by
      // hypermetric_stretch.require_successful_pcc (skip or stretch anyway);
      // the run no longer aborts here after the whole reconstruction.
      begin(Phase::STACKING);
      // A resume replaces stacked_rgb and everything after it: from here on
      // the downstream files belong to the current config.
      const bool track_downstream=
          !resume_from.empty() && sampling.color_mode==ColorMode::OSC;
      DownstreamState downstream_state{resume_config_yaml,"ASTROMETRY"};
      if (track_downstream)
        save_downstream_state(dir,downstream_state,resume_from);
      write_forward_downstream_inputs(dir,sampling,drizzle,&emitter,run_id,&log);
      end({{"mode","forward_drizzle_pass_through"},
           {"photometry_applied_once",true},{"output_scale",drizzle.output_scale}});
      checkpoint["downstream_status"]="running";
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
      DownstreamOutcome outcome;
      if (sampling.color_mode == ColorMode::OSC) {
        const auto started=std::chrono::steady_clock::now();
        const auto abort_downstream=[&](const std::string &) {
          return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
              > cfg.runtime_limits.hard_abort_hours*3600.0;
        };
        if (run_rgb_downstream(dir,run_id,cfg,"ASTROMETRY",log,abort_downstream,&outcome)!=0)
          throw std::runtime_error("FORWARD_DOWNSTREAM_FAILED");
        if (track_downstream) {
          downstream_state.latest_resume_phase=
              outcome.pcc_output_written ? "HYPERMETRIC_STRETCH" : "PCC";
          save_downstream_state(dir,downstream_state,resume_from);
        }
      } else {
        for (const auto phase : {Phase::ASTROMETRY,Phase::BGE,Phase::PCC,Phase::HYPERMETRIC_STRETCH}) {
          begin(phase);
          emitter.phase_end(run_id,phase,"skipped",{{"reason","mono_rgb_downstream_not_applicable"}},log);
          active.reset();
        }
      }
      reconstruction::write_post_run_star_shape_artifact(
          dir, cfg.hypermetric_stretch.output_rgb, outcome.hms_output_written);
      checkpoint["downstream_status"]="complete";
      if (sampling.color_mode == ColorMode::OSC && cfg.hypermetric_stretch.enabled)
        checkpoint["final_output"]=final_output_of(
            dir,cfg,outcome.hms_output_written,run_id,emitter,log);
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
    }

    // Cache-lifetime contract (plan 16.2, adapted for the v2 cutover). The v2
    // band store is the only reconstruction store and is always retained: it
    // is a downstream-resume predecessor. The source caches are kept by
    // default; deleting them disables resume-reconstruction and is announced
    // as such. Reported in the run_end event, not as a phase, so the phase
    // sequence is unchanged.
    json cache_actions=json::object();
    if (final_image_available) {
      cache_actions["profile_cache"]="retained";
      checkpoint["profile_cache_retained"]=true;
      if (reconstruction_cfg.delete_source_cache_after_run) {
        std::error_code e1,e2;
        fs::remove_all(sqm_cache_root,e1);
        fs::remove_all(cache_dir,e2);  // cache/normalized_frames
        cache_actions["source_cache"]=(e1||e2) ? "delete_failed" : "deleted";
        cache_actions["resume_reconstruction_disabled"]=true;
        checkpoint["source_cache_retained"]=false;
      } else {
        cache_actions["source_cache"]="retained";
        checkpoint["source_cache_retained"]=true;
      }
      core::write_text_atomic(checkpoint_path,checkpoint.dump(2));
    }

    emitter.run_end(run_id,true,
                    final_image_available?"final_image_ready":"reconstruction_ready",
                    log,{{"execution_scope",scope},
                         {"final_image_available",final_image_available},
                         {"cache_retention",cache_actions}});
    return true;
  } catch (const std::exception &e) {
    if (active) emitter.phase_end(run_id,*active,"error",{{"error",e.what()}},log);
    emitter.run_end(run_id,false,"error",log,{{"message",e.what()}});
    return false;
  }
}
} // namespace tile_compile::runner

namespace {

using namespace tile_compile;
using core::json;
namespace fs = tile_compile::core::fs;

// Downstream-only resume phases handled by run_rgb_downstream directly:
// they reuse the persisted reconstruction outputs and never touch the
// expensive M1-M3 predecessors (sampling geometry / forward drizzle).
bool is_downstream_resume_phase(const std::string &p) {
  return p=="ASTROMETRY"||p=="BGE"||p=="PCC"||
         p=="HYPERMETRIC_STRETCH"||p=="HMS";
}

// Config sections allowed to differ for a downstream-only resume: the
// sections consumed at-or-after the resume entry, plus non-numeric runtime
// limits. Every earlier section must stay identical so the reused
// predecessor artifacts remain valid for the effective configuration.
// "Identical" refers to the config those artifacts were made with
// (DownstreamState), which a previous resume may have changed.
int resume_downstream_command(const fs::path &dir, const json &provenance,
                              const std::string &phase_upper) {
  config::ConfigMigrationReport migration;
  const std::string cfg_yaml = core::read_text(dir/"config.yaml");
  const auto cfg=config::Config::from_yaml_text_migrated(cfg_yaml,migration);
  cfg.validate();

  const std::string orig_yaml = tile_compile::runner::reference_config_yaml(dir,provenance);
  if (orig_yaml.empty())
    throw std::runtime_error("FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH");
  config::ConfigMigrationReport orig_migration;
  const auto orig = config::Config::from_yaml_text_migrated(
      orig_yaml,orig_migration);
  tile_compile::runner::require_same_static_defect_map(orig, cfg);
  // The reused files were made with the config of the last successful run or
  // resume, not necessarily with the run-start config.
  const std::string entry = phase_upper=="HMS" ? "HYPERMETRIC_STRETCH" : phase_upper;
  auto state = runner::load_downstream_state(dir,provenance);
  if (runner::downstream_phase_rank(entry) >
      runner::downstream_phase_rank(state.latest_resume_phase))
    throw std::runtime_error(
        "FORWARD_STAGE_DOWNSTREAM_STATE_INCOMPLETE: "+entry+
        " cannot reuse the files of the previous run or resume (it did not "
        "finish or wrote no new PCC result); resume from "+
        state.latest_resume_phase+" or earlier");
  const auto &allowed = *core::resume_config_sections(entry);
  const std::string bad = tile_compile::runner::out_of_scope_changes(
      tile_compile::runner::config_sections_of_yaml(
          state.config_yaml,"last successful"),
      tile_compile::runner::config_sections(cfg), allowed);
  if (!bad.empty())
    throw std::runtime_error(
        "FORWARD_STAGE_CONFIG_SCOPE_MISMATCH: "+phase_upper+
        " resume allows changes only in the downstream sections; "
        "changed outside scope (compared with the last successful run of "
        "this directory): "+bad+
        ". Resume from the phase that owns the changed section instead.");

  // Fail closed on missing predecessor artifacts BEFORE touching the log.
  const fs::path outputs = dir/"outputs";
  const bool rgb_ok = fs::exists(outputs/"stacked_rgb.fits") ||
                      fs::exists(outputs/"stacked_rgb_solve.fits");
  if (!rgb_ok)
    throw std::runtime_error(
        "FORWARD_STAGE_DOWNSTREAM_INPUT_MISSING: outputs/stacked_rgb.fits");
  if ((phase_upper=="HYPERMETRIC_STRETCH"||phase_upper=="HMS") &&
      !fs::exists(outputs/"stacked_rgb_pcc.fits"))
    throw std::runtime_error(
        "FORWARD_STAGE_DOWNSTREAM_INPUT_MISSING: outputs/stacked_rgb_pcc.fits");

  std::ofstream log(dir/"logs/run_events.jsonl",std::ios::app);
  if (!log) throw std::runtime_error("FORWARD_STAGE_LOG_UNAVAILABLE");
  core::EventEmitter emitter;
  const std::string run_id = runner::run_id_of_directory(dir);
  {
    // Downstream resume never calibrates or registers; ASTAP is read only
    // when ASTROMETRY re-runs, the Siril catalog only up to PCC.
    config::PathCheckScope scope{false, false, phase_upper == "ASTROMETRY",
                                 phase_upper == "ASTROMETRY" ||
                                     phase_upper == "BGE" || phase_upper == "PCC"};
    if (!runner::run_path_preflight(run_id, cfg, fs::current_path(), scope, dir,
                                    emitter, log, /*write_artifact=*/false))
      return 1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto abort_fn = [&](const std::string &) {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now()-t0).count()
        > cfg.runtime_limits.hard_abort_hours*3600.0;
  };
  // Lowered before the first write, raised again on success: an aborted
  // resume never leaves files that a later phase would take for consistent.
  state.latest_resume_phase=entry;
  runner::save_downstream_state(dir,state,entry);
  runner::DownstreamOutcome outcome;
  const int rc = runner::run_rgb_downstream(dir,run_id,cfg,phase_upper,log,
                                            abort_fn,&outcome);
  if (rc==0) {
    state.config_yaml=cfg_yaml;
    state.latest_resume_phase=
        entry=="HYPERMETRIC_STRETCH" || outcome.pcc_output_written
            ? "HYPERMETRIC_STRETCH" : "PCC";
    runner::save_downstream_state(dir,state,entry);
    tile_compile::reconstruction::write_post_run_star_shape_artifact(
        dir, cfg.hypermetric_stretch.output_rgb, outcome.hms_output_written);
    // Refresh the checkpoint's downstream markers (same contract as the
    // full-run tail).
    const auto ckpt = dir/"artifacts/forward_drizzle_checkpoint.json";
    std::error_code ec;
    if (fs::is_regular_file(ckpt,ec)) {
      try {
        auto cp = json::parse(core::read_text(ckpt));
        cp["downstream_status"]="complete";
        if (cfg.hypermetric_stretch.enabled)
          cp["final_output"]=runner::final_output_of(
              dir,cfg,outcome.hms_output_written,run_id,emitter,log);
        core::write_text_atomic(ckpt,cp.dump(2));
      } catch (...) {
      }
    }
  }
  emitter.run_end(run_id, rc==0, rc==0 ? "final_image_ready" : "error", log,
                  {{"execution_scope","forward_drizzle_m1_m3"},
                   {"resume_from",phase_upper}});
  return rc;
}

} // namespace

int resume_forward_drizzle_command(const std::string &path,const std::string &phase) {
  using namespace tile_compile;
  try {
    // "runs/run_001/" has an empty filename(); the run id is the directory name.
    fs::path dir=fs::absolute(path).lexically_normal();
    if (dir.filename().empty()) dir=dir.parent_path();
    std::string phase_upper=phase;
    for (auto &c : phase_upper)
      c=static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    // No logs or artifacts are opened for writing before basic identity checks.
    const auto provenance=runner::checked_json(dir/"artifacts/run_provenance.json");
    if (provenance.at("execution_scope")!="forward_drizzle_m1_m3")
      throw std::runtime_error("FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH");
    if (is_downstream_resume_phase(phase_upper))
      return resume_downstream_command(dir,provenance,phase_upper);
    // The full (possibly section-relaxed) config-vs-provenance check runs
    // once, inside run_forward_drizzle_stages -> validate_provenance, which
    // has the resume phase and can apply
    // core::resume_config_sections; no separate exact-hash gate
    // here to avoid two diverging implementations of the same rule.
    config::ConfigMigrationReport migration;
    const auto cfg=config::Config::from_yaml_text_migrated(core::read_text(dir/"config.yaml"),migration);
    cfg.validate();
    registration::RegistrationSamplingPlan sampling;
    std::string error;
    if (!registration::parse_from_json_string(core::read_text(dir/"artifacts/registration_sampling.json"),sampling,error))
      throw std::runtime_error(error);
    const std::string run_id = runner::run_id_of_directory(dir);
    std::ofstream log(dir/"logs/run_events.jsonl",std::ios::app);
    if (!log) throw std::runtime_error("FORWARD_STAGE_LOG_UNAVAILABLE");
    core::EventEmitter emitter;
    // Reconstruction resume re-runs everything after registration: no
    // calibration, no registration rescue, but ASTROMETRY and PCC.
    if (!runner::run_path_preflight(run_id, cfg, fs::current_path(),
                                    config::PathCheckScope{false, false, true, true},
                                    dir, emitter, log, /*write_artifact=*/false))
      return 1;
    return runner::run_forward_drizzle_stages(run_id,cfg,dir,sampling,
                                             nullptr,emitter,log,phase_upper) ? 0:1;
  } catch (const std::exception &e) { std::cerr<<e.what()<<std::endl; return 1; }
}

namespace tile_compile::runner {
core::json begin_early_resume(const fs::path &dir, const std::string &entry) {
  if (const auto missing=core::resume_obstacle(dir,entry))
    throw std::runtime_error("FORWARD_STAGE_RESUME_PREDECESSOR_MISSING: "+
        entry+": "+missing->reason+": "+missing->file);
  return check_resume_config(dir,entry);
}
void clear_for_early_resume(const fs::path &dir, const core::json &provenance,
                            const std::string &entry) {
  save_reconstruction_reference(dir,provenance,entry);
  remove_from(dir,entry);
}
std::string verified_original_config_yaml(const fs::path &dir,
                                         const core::json &provenance) {
  return original_run_config_yaml(dir, provenance);
}
} // namespace tile_compile::runner
