#pragma once

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tile_compile::core {

/// @brief Why a run cannot be entered at a phase.
struct ResumeObstacle {
  /// `run_scope_unsupported`, `registration_missing`, `normalization_missing`, `normalized_source_cache_missing`,
  /// `geometry_missing`, `quality_maps_missing`, `quality_plan_missing`, `stacked_image_missing`, `pcc_image_missing`,
  /// or `unsupported_resume_phase`.
  std::string reason;
  /// The first file that is missing or not as it was recorded, below the run's directory.
  std::string file;
};

/// @brief What is asked of a phase: where a run can be entered, in the pipeline's order.
/// @details The one place of this list. MULTIBAND and STACKING run again with FORWARD_DRIZZLE; COMMON_OVERLAP only
/// records the geometry, so a run stopped there is entered at SAMPLING_GEOMETRY.
const std::vector<std::string> &resume_phases();

/// @brief Whether a resume from `phase` computes the reconstruction again, not only what follows it.
bool is_reconstruction_resume_phase(const std::string &phase);

/// @brief The config sections that may differ from the run's for a resume from `phase`; nullptr for no entry.
const std::set<std::string> *resume_config_sections(const std::string &phase);

/// @brief The first thing a resume from `phase` needs of the phases before it and doesn't find; empty when all is there.
/// @details Presence, and the sizes the run recorded, by metadata alone: nothing large is read. The runner checks the
/// contents as it opens them. What the files were made with (config, state of an unfinished downstream resume) is not
/// asked here.
std::optional<ResumeObstacle> resume_obstacle(const std::filesystem::path &run_dir, const std::string &phase);

} // namespace tile_compile::core
