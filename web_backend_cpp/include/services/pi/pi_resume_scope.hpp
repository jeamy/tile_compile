#pragma once

#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tile_compile::pi {

// The resume section scope, from the table the runner reads as well (tile_compile/core/resume_entries.hpp). Phases are the names accepted by `resume-reconstruction --from-phase`.
// nullptr: the phase has no section scope (unknown phase).
const std::set<std::string>* resume_allowed_sections(const std::string& phase_upper);

// Resume phases from the latest (cheapest) to the earliest.
const std::vector<std::string>& resume_phases_latest_first();

// The LATEST phase a resume may start at so that a change confined to config section `top_level_section` takes effect.
// std::nullopt: none does (for example `calibration`), so the change needs a new full run. It checks neither caches nor
// provenance (the resume dry run stays the authority for feasibility).
std::optional<std::string> min_resume_phase_for_section(const std::string& top_level_section);

// Same for a dotted config path (`reconstruction.drizzle.pixfrac` -> section `reconstruction`).
std::optional<std::string> min_resume_phase_for_path(const std::string& dotted_path);

} // namespace tile_compile::pi
