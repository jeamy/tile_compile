#pragma once

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tile_compile::core {

/// @brief Why a run cannot be entered at a phase.
struct ResumeObstacle {
  /// `run_scope_unsupported`, `scan_missing`, `calibrated_frames_missing`, `lights_missing`,
  /// `unscaled_frames_missing`, `registration_missing`, `normalization_missing`, `normalized_source_cache_missing`,
  /// `geometry_missing`, `quality_maps_missing`, `quality_plan_missing`, `stacked_image_missing`, `pcc_image_missing`,
  /// or `unsupported_resume_phase`.
  std::string reason;
  /// The first file that is missing or not as it was recorded, below the run's directory.
  std::string file;
};

/// @brief What is asked of a phase: where a run can be entered, in the pipeline's order.
/// @details The one place of this list. MULTIBAND and STACKING run again with FORWARD_DRIZZLE; COMMON_OVERLAP only
/// records the geometry, so a run stopped there is entered at SAMPLING_GEOMETRY, and CHANNEL_SPLIT runs with
/// NORMALIZATION. What SCAN_INPUT does is a new run's.
const std::vector<std::string> &resume_phases();

/// @brief Whether a resume from `phase` computes the reconstruction again, not only what follows it.
bool is_reconstruction_resume_phase(const std::string &phase);

/// @brief The config sections that may differ from the run's for a resume from `phase`; nullptr for no entry.
const std::set<std::string> *resume_config_sections(const std::string &phase);

/// @brief Those of `resume_config_sections` a resume from `phase` really computes with.
/// @details Later entries let sections pass that only phases before them read; what the run was made with stays what it
/// was in these.
std::set<std::string> resume_effective_sections(const std::string &phase);

/// @brief What the predecessors of a resume were made with, as config text: `artifacts/reconstruction_state.json`.
/// @details Written by a resume that may change it; empty while the run-start config is still the reference.
std::string reconstruction_reference_yaml(const std::filesystem::path &run_dir);
extern const char *const kReconstructionState;

/// @brief What SCAN_INPUT found, from the run's event log; empty when it didn't end well.
struct ScanRecord {
  int width = 0;
  int height = 0;
  std::string color_mode;
  std::string bayer_pattern;
  bool calibrated = false;
  std::size_t frames = 0;
};
std::optional<ScanRecord> scan_record(const std::filesystem::path &run_dir);

/// @brief The frames the run computes with, in its order: the calibrated ones, else the lights its provenance names.
/// @details `missing` gets the first that isn't there in its size; the answer is empty then.
std::vector<std::filesystem::path> scanned_frames(const std::filesystem::path &run_dir, const ScanRecord &scan,
                                                  std::string &missing);

/// @brief Tells that `cache/normalized_frames` is complete and has the scale of NORMALIZATION, not yet that of the stars.
/// @details Written at the end of NORMALIZATION, and removed before NORMALIZED_CACHE changes the first frame.
extern const char *const kUnscaledFrames;

/// @brief The first thing a resume from `phase` needs of the phases before it and doesn't find; empty when all is there.
/// @details Presence, and the sizes the run recorded, by metadata alone: nothing large is read. The runner checks the
/// contents as it opens them. What the files were made with (config, state of an unfinished downstream resume) is not
/// asked here.
std::optional<ResumeObstacle> resume_obstacle(const std::filesystem::path &run_dir, const std::string &phase);

} // namespace tile_compile::core
