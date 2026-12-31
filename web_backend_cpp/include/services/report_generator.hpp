#pragma once
#include <filesystem>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

/// @brief Builds the HTML report payload and derived chart data for a completed or partial run.
/// @param status The run's status as every route tells it (live_run_status): the files alone don't say that a run was
/// broken off.
nlohmann::json generate_run_report(const fs::path& run_dir, const nlohmann::json& status);
