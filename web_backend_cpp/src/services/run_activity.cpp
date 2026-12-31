#include "services/run_activity.hpp"
#include "services/run_inspector.hpp"

#include <algorithm>
#include <functional>
#include <limits>

namespace fs = std::filesystem;

namespace {

bool is_active(const Job& job) {
    return job.state == JobState::pending || job.state == JobState::running;
}

std::string job_text(const Job& job, const char* key) {
    if (!job.data.is_object()) return "";
    const auto it = job.data.find(key);
    return it != job.data.end() && it->is_string() ? it->get<std::string>() : std::string();
}

std::string job_run_id(const Job& job) {
    const std::string id = job_text(job, "run_id");
    return id.empty() ? job.run_id : id;
}

/// The runner starts in the project root, so that is what a relative path refers to.
fs::path job_runs_dir(const Job& job, const BackendRuntime& runtime) {
    const std::string runs_dir = job_text(job, "runs_dir");
    return canonical_run_dir(runs_dir.empty() ? runtime.runs_dir : fs::path(runs_dir), runtime.project_root);
}

struct JobTarget {
    std::string run_id;
    fs::path run_dir;
};

/// The runs a job works on: one, or for a queue each item (`open_only`: those not finished yet).
std::vector<JobTarget> job_targets(const Job& job, const BackendRuntime& runtime, bool open_only) {
    std::vector<JobTarget> targets;
    const fs::path runs_dir = job_runs_dir(job, runtime);
    if (job.type == "run_queue" && job.data.is_object() && job.data.contains("queue") && job.data["queue"].is_array()) {
        for (const auto& item : job.data["queue"]) {
            if (!item.is_object() || !item.contains("run_id") || !item["run_id"].is_string()) continue;
            const std::string state = item.value("state", std::string("pending"));
            if (open_only && state != "pending" && state != "running") continue;
            const std::string id = item["run_id"].get<std::string>();
            if (!id.empty()) targets.push_back({id, canonical_run_dir(runs_dir / id)});
        }
        return targets;
    }
    const std::string id = job_run_id(job);
    const std::string run_dir = job_text(job, "run_dir");
    if (!run_dir.empty()) targets.push_back({id, canonical_run_dir(run_dir, runtime.project_root)});
    else if (!id.empty()) targets.push_back({id, canonical_run_dir(runs_dir / id)});
    return targets;
}

/// One entry for each run found; entries that share a directory (a queue and its current run) are one.
class RunGroups {
public:
    void add(std::vector<fs::path> dirs) {
        for (auto it = _groups.begin(); it != _groups.end();) {
            const bool shared = std::any_of(it->begin(), it->end(), [&](const fs::path& known) {
                return std::any_of(dirs.begin(), dirs.end(), [&](const fs::path& dir) { return same_run_dir(known, dir); });
            });
            if (!shared) { ++it; continue; }
            dirs.insert(dirs.begin(), it->begin(), it->end());
            it = _groups.erase(it);
        }
        if (!dirs.empty()) _groups.push_back(std::move(dirs));
    }
    bool contains(const fs::path& dir) const {
        return std::any_of(_groups.begin(), _groups.end(), [&](const auto& group) {
            return std::any_of(group.begin(), group.end(), [&](const fs::path& known) { return same_run_dir(known, dir); });
        });
    }
    std::vector<std::string> names() const {
        std::vector<std::string> out;
        for (const auto& group : _groups) out.push_back(group.front().string());
        return out;
    }

private:
    std::vector<std::vector<fs::path>> _groups;
};

std::vector<fs::path> dirs_of(const std::vector<JobTarget>& targets) {
    std::vector<fs::path> dirs;
    for (const auto& target : targets) dirs.push_back(target.run_dir);
    return dirs;
}

std::vector<Job> all_jobs(const AppState& state) { return state.job_store.list((std::numeric_limits<int>::max)()); }

/// True if the item `item_id` in `item_dir` belongs to the queue root named by the request.
bool is_queue_root(const std::string& run_id, const fs::path& run_dir, const JobTarget& item) {
    const std::string id = normalized_run_id(item.run_id);
    const auto slash = id.find_last_of('/');
    if (slash == std::string::npos) return false;
    if (!run_dir.empty()) return same_run_dir(run_dir, item.run_dir.parent_path());
    return id.substr(0, slash) == normalized_run_id(run_id);
}

}  // namespace

std::vector<RunnerProcess> list_runner_processes(const std::string& runner_exe) {
    std::vector<RunnerProcess> found;
#ifndef _WIN32
    const std::string runner_name = fs::path(runner_exe).filename().string();
    if (runner_name.empty()) return found;
    for_each_process([&](int pid, const fs::path& proc_dir, const std::vector<std::string>& argv) {
        if (!argv_is_runner_exe(argv, runner_name)) return true;
        const auto subcommand = std::find_if(argv.begin() + 1, argv.end(), is_runner_run_subcommand);
        if (subcommand == argv.end()) return true;
        std::error_code ec;
        const fs::path cwd = fs::read_symlink(proc_dir / "cwd", ec);
        found.push_back({pid, *subcommand, runner_target_from_argv(argv, ec ? fs::path() : cwd),
                         {static_cast<pid_t>(pid), read_process_stat(proc_dir).start_time, argv}});
        return true;
    });
#else
    (void)runner_exe;
#endif
    return found;
}

bool is_run_writing_job_type(const std::string& type) {
    return type.rfind("run", 0) == 0 || type == "resume" || type == "preprocessing_run";
}

bool job_works_in(const BackendRuntime& runtime, const Job& job, const fs::path& run_dir) {
    const fs::path wanted = canonical_run_dir(run_dir, runtime.project_root);
    const auto targets = job_targets(job, runtime, false);
    return std::any_of(targets.begin(), targets.end(), [&](const JobTarget& target) {
        return same_run_dir(target.run_dir, wanted) || (job.type == "run_queue" && is_queue_root("", wanted, target));
    });
}

/// The first job or process whose run directory `works_there` accepts.
static std::optional<RunActivity> find_activity(const AppState& state, const std::string& own_job_id,
                                                const std::function<bool(const fs::path&)>& works_there) {
    for (const auto& job : all_jobs(state)) {
        if (!is_run_writing_job_type(job.type) || job.job_id == own_job_id) continue;
        // A stopped job is over for the job store at once; its process needs a moment to end.
        const bool stopping = !is_active(job) && state.subprocess_manager.has_live_process(job.job_id);
        if (!is_active(job) && !stopping) continue;
        for (const auto& target : job_targets(job, state.runtime, true)) {
            if (works_there(target.run_dir))
                return RunActivity{stopping ? "job_stopping" : "job_active", job.job_id, job.type, job.pid, target.run_dir};
        }
    }
    for (const auto& process : list_runner_processes(state.runtime.runner_exe)) {
        if (works_there(process.target.run_dir))
            return RunActivity{"process_running", "", "", process.pid, process.target.run_dir};
    }
    return std::nullopt;
}

std::optional<RunActivity> find_run_activity(const AppState& state, const fs::path& run_dir,
                                             const std::string& own_job_id, bool include_below) {
    const fs::path wanted = canonical_run_dir(run_dir, state.runtime.project_root);
    if (wanted.empty()) return std::nullopt;
    if (state.run_dirs_in_deletion.overlaps(wanted)) return RunActivity{"being_deleted", "", "", std::nullopt, wanted};
    // A PCC of the tools page that writes into this directory. It is no run and nothing a stop ends.
    for (const auto& job : all_jobs(state)) {
        if (job.type != "pcc_run" || !(is_active(job) || state.subprocess_manager.has_live_process(job.job_id))) continue;
        const std::string output = job_text(job, "output_rgb");
        if (!output.empty() && BackendRuntime::is_within_root(canonical_run_dir(output, state.runtime.project_root), wanted))
            return RunActivity{is_active(job) ? "job_active" : "job_stopping", job.job_id, job.type, job.pid, wanted};
    }
    return find_activity(state, own_job_id, [&](const fs::path& dir) {
        return same_run_dir(dir, wanted) || (include_below && !dir.empty() && BackendRuntime::is_within_root(dir, wanted));
    });
}

std::optional<RunActivity> find_run_activity_around(const AppState& state, const fs::path& path) {
    const fs::path wanted = canonical_run_dir(path, state.runtime.project_root);
    if (wanted.empty()) return std::nullopt;
    if (state.run_dirs_in_deletion.overlaps(wanted)) return RunActivity{"being_deleted", "", "", std::nullopt, wanted};
    return find_activity(state, "", [&](const fs::path& dir) {
        return !dir.empty() && BackendRuntime::is_within_root(wanted, dir);
    });
}

nlohmann::json live_run_status(const AppState& state, const std::string& run_id, const fs::path& run_dir) {
    // Only jobs of this directory: another run may have the same id elsewhere.
    const auto job = latest_run_job(state.job_store, run_id, 500,
        [&](const Job& candidate) { return job_works_in(state.runtime, candidate, run_dir); });
    auto status = read_run_status(run_dir);
    apply_job_state_to_run_status(status, job);
    status["has_result_image"] = run_has_result_image(run_dir);
    const std::string told = status.value("status", std::string());
    const bool open = told == "running" || told == "pending" || (told == "unknown" && run_has_begun(status));
    if (!open || (job && is_active(*job))) return status;
    // Also a preprocessing, whose events lie below the run directory it works in.
    const auto activity = find_run_activity_around(state, run_dir);
    if (activity && activity->reason != "being_deleted") {
        if (told == "unknown") status["status"] = "running";
    } else {
        mark_run_aborted(status);
    }
    return status;
}

StopSelection select_run_to_stop(const AppState& state, const std::string& run_id, const fs::path& run_dir) {
    StopSelection selection;
    const std::string wanted_id = normalized_run_id(run_id);
    const fs::path given_dir = canonical_run_dir(run_dir, state.runtime.project_root);
    fs::path known_dir = given_dir;
    if (given_dir.empty()) {
        if (wanted_id.empty()) return selection;
        try { known_dir = canonical_run_dir(state.runtime.resolve_run_dir(run_id)); }
        catch (const std::exception&) {}
    }
    auto in_known_dir = [&](const fs::path& dir) { return same_run_dir(dir, known_dir); };
    auto matches_job = [&](const JobTarget& target) {
        return in_known_dir(target.run_dir) || (given_dir.empty() && normalized_run_id(target.run_id) == wanted_id);
    };

    RunGroups groups;
    const auto jobs = all_jobs(state);
    auto select_jobs = [&](bool open_only) {
        for (const auto& job : jobs) {
            if (!is_active(job) || !is_run_writing_job_type(job.type)) continue;
            const auto targets = job_targets(job, state.runtime, open_only);
            const bool hit = std::any_of(targets.begin(), targets.end(), [&](const JobTarget& target) {
                return matches_job(target) ||
                       (job.type == "run_queue" && is_queue_root(run_id, given_dir, target));
            });
            if (!hit) continue;
            selection.jobs.push_back(job);
            groups.add(dirs_of(targets));
        }
    };
    select_jobs(true);
    for (const auto& process : list_runner_processes(state.runtime.runner_exe)) {
        // Preprocessing has its own way to stop; only its job is selected above.
        if (process.subcommand == "preprocess" || !in_known_dir(process.target.run_dir)) continue;
        if (groups.contains(process.target.run_dir)) continue;  // the process of a job selected above
        selection.processes.push_back(process);
        groups.add({process.target.run_dir});
    }
    // A finished item of a queue that goes on: the queue is still what this run belongs to.
    if (selection.jobs.empty() && selection.processes.empty()) select_jobs(false);
    selection.run_dirs = groups.names();
    return selection;
}

StopSelection select_pending_run_to_stop(const AppState& state, const fs::path& runs_dir) {
    StopSelection selection;
    const fs::path wanted = canonical_run_dir(runs_dir, state.runtime.project_root);
    RunGroups groups;
    for (const auto& job : all_jobs(state)) {
        if (!is_active(job) || !is_run_writing_job_type(job.type) || job.type == "preprocessing_run") continue;
        if (!wanted.empty() && !same_run_dir(job_runs_dir(job, state.runtime), wanted)) continue;
        selection.jobs.push_back(job);
        groups.add(dirs_of(job_targets(job, state.runtime, false)));
    }
    selection.run_dirs = groups.names();
    return selection;
}
