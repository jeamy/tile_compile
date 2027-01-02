#include "services/pi/pi_resume_scope.hpp"

#include "tile_compile/core/resume_entries.hpp"

namespace tile_compile::pi {

const std::set<std::string>* resume_allowed_sections(const std::string& phase_upper) {
    return tile_compile::core::resume_config_sections(phase_upper);
}

const std::vector<std::string>& resume_phases_latest_first() {
    static const std::vector<std::string> order(tile_compile::core::resume_phases().rbegin(),
                                                tile_compile::core::resume_phases().rend());
    return order;
}

std::optional<std::string> min_resume_phase_for_section(const std::string& section) {
    for (const auto& phase : resume_phases_latest_first())
        if (tile_compile::core::resume_effective_sections(phase).count(section)) return phase;
    return std::nullopt;
}

std::optional<std::string> min_resume_phase_for_path(const std::string& dotted_path) {
    return min_resume_phase_for_section(dotted_path.substr(0, dotted_path.find('.')));
}

} // namespace tile_compile::pi
