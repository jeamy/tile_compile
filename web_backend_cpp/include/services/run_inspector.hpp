#pragma once
#include <filesystem>
#include <functional>
#include <string>
#include <vector>
#include <optional>
#include "run_event_file.hpp"
#include <nlohmann/json.hpp>
#include "job_store.hpp"

namespace fs = std::filesystem;

/// @brief Canonical phase order of the single-method forward-drizzle pipeline
/// (`tile_compile_runner reconstruct`). New runs emit these phase names.
static const std::vector<std::string> FORWARD_DRIZZLE_PHASE_ORDER = {
    "SCAN_INPUT",
    "CHANNEL_SPLIT",
    "NORMALIZATION",
    "REGISTRATION",
    "NORMALIZED_CACHE",
    "SAMPLING_GEOMETRY",
    "COMMON_OVERLAP",
    "SOURCE_QUALITY_MAPS",
    "GLOBAL_QUALITY",
    "FORWARD_DRIZZLE",
    "MULTIBAND",
    "ASTROMETRY",
    "BGE",
    "PCC",
    "HYPERMETRIC_STRETCH"
};

/// @brief Phases accepted by resume endpoints and UI selectors.
/// Only phases whose required artifacts persist after a normal run are listed.
/// Reconstruction resume points are GLOBAL_QUALITY and FORWARD_DRIZZLE;
/// downstream resume points (ASTROMETRY, BGE, PCC, HYPERMETRIC_STRETCH)
/// reuse the persisted reconstruction outputs and re-run only the downstream
/// chain. MULTIBAND is not a resume entry: it always re-runs with
/// FORWARD_DRIZZLE.
static const std::vector<std::string> RESUME_FROM_PHASES = {
    "GLOBAL_QUALITY",
    "FORWARD_DRIZZLE",
    "ASTROMETRY",
    "BGE",
    "PCC",
    "HYPERMETRIC_STRETCH"
};

/// @brief Reads events and artifacts from a run directory and builds the public status object.
/// @details As the files have it: a run without an end reads as `running`. For what is told to anybody take
/// live_run_status, which also knows whether something still works on it.
nlohmann::json read_run_status(const fs::path& run_dir);
/// @brief Returns whether a queue JSON document references a run id.
bool queue_contains_run_id(const nlohmann::json& queue, const std::string& run_id);
/// @brief Returns whether a backend job belongs to or mentions the requested run.
bool job_references_run_id(const Job& job, const std::string& run_id);
/// @brief Finds the newest job associated with a run.
/// @param accept When given, only jobs it accepts: the same id may name runs in two directories (job_works_in).
std::optional<Job> latest_run_job(const InMemoryJobStore& store, const std::string& run_id, int limit = 500,
                                  const std::function<bool(const Job&)>& accept = nullptr);
/// @brief Overlays transient backend job state onto a persisted run status JSON object.
void apply_job_state_to_run_status(nlohmann::json& status, const std::optional<Job>& job);
/// @brief Probes the operating system for a still-running tile_compile runner process of this run.
/// @details Compares the canonical run directory; without one the exact --run-id.
bool has_live_runner_process(const std::string& runner_exe, const std::string& run_id, const std::string& run_dir);
/// @brief Marks apparently abandoned active phases as aborted when no runner process is live.
void apply_runtime_liveness_to_run_status(nlohmann::json& status,
                                          const std::optional<Job>& job,
                                          const std::string& runner_exe,
                                          const std::string& run_id,
                                          const std::string& run_dir);
/// @brief Scans the runs directory and returns recent run summaries.
/// @param status_of Reads a run's status; the default knows the files alone, live_run_status also what is computed.
using RunStatusReader = std::function<nlohmann::json(const std::string& run_id, const fs::path& run_dir)>;
std::vector<nlohmann::json> discover_runs(const fs::path& runs_dir, int limit = 50, const RunStatusReader& status_of = nullptr);
/// @brief Marks a run as broken off, and the phase it was in.
void mark_run_aborted(nlohmann::json& status);
/// @brief True once a phase of the run has begun.
bool run_has_begun(const nlohmann::json& status);
/// @brief True if the run left a result picture, also when a later resume was broken off.
bool run_has_result_image(const fs::path& run_dir);
/// @brief Reads the tail of known run log files for display in the UI.
std::string read_run_logs(const fs::path& run_dir, int tail = 250);
/// @brief First `head` non-empty event lines; stops reading after them.
std::string read_run_logs_head(const fs::path& run_dir, int head);
/// @brief Lists reportable files and generated artifacts for a run.
nlohmann::json list_run_artifacts(const fs::path& run_dir);
