#pragma once

#include <algorithm>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

/// @brief Subcommands of tile_compile_runner that start or continue a run.
/// @details Must match the subcommands in tile_compile_cpp/apps/runner_main.cpp.
/// The backend uses this to recognise a live runner process for a run.
inline bool is_runner_run_subcommand(const std::string& arg) {
    return arg == "reconstruct" || arg == "resume-reconstruction" || arg == "preprocess";
}

/// @brief True if argv (after the executable) names a run subcommand.
inline bool argv_has_runner_run_subcommand(const std::vector<std::string>& argv) {
    if (argv.size() < 2) return false;
    return std::any_of(argv.begin() + 1, argv.end(), is_runner_run_subcommand);
}

/// @brief A run id with forward slashes and without leading or trailing ones.
inline std::string normalized_run_id(std::string run_id) {
    std::replace(run_id.begin(), run_id.end(), '\\', '/');
    while (!run_id.empty() && run_id.front() == '/') run_id.erase(run_id.begin());
    while (!run_id.empty() && run_id.back() == '/') run_id.pop_back();
    return run_id;
}

/// @brief Canonical form of a run directory; `base` resolves a relative path. Empty stays empty.
inline std::filesystem::path canonical_run_dir(const std::filesystem::path& dir,
                                               const std::filesystem::path& base = {}) {
    namespace fs = std::filesystem;
    if (dir.empty()) return {};
    std::error_code ec;
    fs::path absolute = dir;
    if (!absolute.is_absolute()) absolute = (base.empty() ? fs::current_path(ec) : base) / dir;
    fs::path canonical = fs::weakly_canonical(absolute, ec);
    if (ec) canonical = absolute.lexically_normal();
    // "/runs/M66/" and "/runs/M66" name the same directory.
    if (!canonical.has_filename() && canonical.has_relative_path()) canonical = canonical.parent_path();
    return canonical;
}

/// @brief True if two canonical paths are the same directory, also under two names (bind mount, letter case).
inline bool same_run_dir(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec;
    return std::filesystem::equivalent(a, b, ec) && !ec;
}

/// @brief The runs directory that `run_dir` lies in under the id `run_id`: the id of a queue's run has
/// more than one part ("night/L"). An id the directory does not end with gives its parent.
inline std::filesystem::path runs_dir_of(const std::filesystem::path& run_dir, const std::string& run_id) {
    const std::filesystem::path dir = canonical_run_dir(run_dir);
    std::filesystem::path runs_dir = dir;
    std::filesystem::path rest = normalized_run_id(run_id);
    while (!rest.empty()) {
        if (runs_dir.filename() != rest.filename()) return dir.parent_path();
        runs_dir = runs_dir.parent_path();
        rest = rest.parent_path();
    }
    return runs_dir == dir ? dir.parent_path() : runs_dir;
}

/// @brief The run a runner command works on.
struct RunnerTarget {
    std::string run_id;             ///< value of --run-id, empty without it
    std::filesystem::path run_dir;  ///< --run-dir, or --runs-dir plus --run-id; canonical, empty if neither is given
    std::filesystem::path runs_dir; ///< --runs-dir, canonical. Without --run-id the runner names the run itself
};

/// @brief The run directory an open file tells of: the event log of a run or of a preprocessing. Empty for others.
inline std::filesystem::path run_dir_of_event_log(const std::filesystem::path& file) {
    const auto folder = file.parent_path();
    if (file.filename() == "run_events.jsonl" && folder.filename() == "logs") return folder.parent_path();
    if (file.filename() == "events.jsonl" && folder.filename() == "preprocess" && folder.parent_path().filename() == "artifacts")
        return folder.parent_path().parent_path();
    return {};
}

/// @brief Reads the run from the arguments of a runner command, value by value.
/// @param cwd Working directory of the process, for relative paths.
inline RunnerTarget runner_target_from_argv(const std::vector<std::string>& argv,
                                            const std::filesystem::path& cwd = {}) {
    auto option = [&](const std::string& name) {
        std::string value;
        for (size_t i = 1; i < argv.size(); ++i) {
            if (argv[i] == name) {
                if (i + 1 < argv.size()) value = argv[++i];
            } else if (argv[i].rfind(name + "=", 0) == 0) {
                value = argv[i].substr(name.size() + 1);
            }
        }
        return value;
    };
    RunnerTarget target;
    target.run_id = option("--run-id");
    const std::string run_dir = option("--run-dir");
    const std::string runs_dir = option("--runs-dir");
    if (!runs_dir.empty()) target.runs_dir = canonical_run_dir(runs_dir, cwd);
    if (!run_dir.empty()) {
        target.run_dir = canonical_run_dir(run_dir, cwd);
    } else if (!runs_dir.empty() && !target.run_id.empty()) {
        target.run_dir = canonical_run_dir(std::filesystem::path(runs_dir) / target.run_id, cwd);
    }
    return target;
}
