#pragma once

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile {

/// @brief The id of the run in `run_dir`, as the runner wrote it into the run's log.
/// @details A run of a queue is "<queue>/<filter>" and lies in <runs>/<queue>/<filter>; every other run is the name of
/// its directory. The log's id counts only where the two directories agree with it.
inline std::string run_id_of_directory(const std::filesystem::path& run_dir) {
    std::filesystem::path dir = run_dir.lexically_normal();
    if (dir.filename().empty()) dir = dir.parent_path();
    const std::string name = dir.filename().string();
    const std::string nested = dir.parent_path().filename().string() + "/" + name;
    std::ifstream log(dir / "logs" / "run_events.jsonl");
    for (std::string line; std::getline(log, line);) {
        const auto event = nlohmann::json::parse(line, nullptr, false);
        if (!event.is_object() || !event.contains("run_id") || !event["run_id"].is_string()) continue;
        return event["run_id"] == nested ? nested : name;
    }
    return name;
}

}  // namespace tile_compile
