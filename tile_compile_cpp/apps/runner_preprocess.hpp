#pragma once

#include <string>

/// Run the separate raw-preprocessing pipeline. `check_only`: read the config, print what its paths and calibration
/// switches lead to as {"path_issues": [...], "effective_config": {...}} and write nothing.
int preprocess_command(const std::string& config_path,
                       const std::string& runs_dir,
                       const std::string& project_root,
                       const std::string& run_id_override,
                       bool config_from_stdin,
                       bool check_only = false);
