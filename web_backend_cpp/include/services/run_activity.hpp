#pragma once
// Which runs are being computed, by run directory: the jobs of this backend and the
// runner processes of the machine (also those a former backend left behind).
#include "app_state.hpp"
#include "proc_scan.hpp"
#include "runner_commands.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

/// @brief A live runner process that starts, continues or preprocesses a run.
struct RunnerProcess {
    int pid{-1};
    std::string subcommand;
    RunnerTarget target;
#ifndef _WIN32
    ProcessIdentity identity;  ///< to be sure, before a signal, that the pid still is this process
#endif
};

/// @brief The runner processes of the machine. Empty where /proc does not exist (macOS, Windows).
std::vector<RunnerProcess> list_runner_processes(const std::string& runner_exe);

/// @brief True for jobs that write into a run directory (run, run_queue, resume, preprocessing_run).
bool is_run_writing_job_type(const std::string& type);

/// @brief True if the job works or worked in `run_dir`, or `run_dir` is the root of its queue.
bool job_works_in(const BackendRuntime& runtime, const Job& job, const std::filesystem::path& run_dir);

/// @brief What keeps a run directory busy.
struct RunActivity {
    std::string reason;  ///< job_active, job_stopping, process_running, process_unknown_run, log_recent or being_deleted
    std::string job_id;
    std::string job_type;
    std::optional<int> pid;
    std::filesystem::path run_dir;  ///< the busy directory
};

/// @brief Finds a job or a runner process that works in `run_dir`, compared by canonical directory.
/// @details `process_unknown_run`: a runner that named its run itself and whose directory can't be told; every
/// run without an end directly in its runs directory counts then. `log_recent`: nothing is seen here, but the
/// log without an end was written a short while ago, by another machine or a container perhaps. Not after an
/// end or a stop this backend knows of.
/// @details To keep the answer true until a new job is registered, hold AppState::run_activity_mutex.
/// @param own_job_id A job that is not counted: the queue that asks for its own next item.
/// @param include_below Also counts runs in directories below `run_dir` (the root of a queue).
std::optional<RunActivity> find_run_activity(const AppState& state, const std::filesystem::path& run_dir,
                                             const std::string& own_job_id = "", bool include_below = false);

/// @brief Finds a job or a runner process whose run directory `path` is or lies in, as `path` a run's config.yaml.
std::optional<RunActivity> find_run_activity_around(const AppState& state, const std::filesystem::path& path);

/// @brief The status of a run as every route tells it: its files, its jobs, and whether it is computed.
/// @details `running` and `pending` only while a job or a process works in the directory; a run without an end
/// on which nothing works is `aborted`. Writes nothing.
nlohmann::json live_run_status(const AppState& state, const std::string& run_id, const std::filesystem::path& run_dir);

/// @brief What a stop request stands for.
struct StopSelection {
    std::vector<Job> jobs;
    std::vector<RunnerProcess> processes;  ///< runners without an active job
    std::vector<std::string> run_dirs;     ///< one directory for each run found
    bool ambiguous() const { return run_dirs.size() > 1; }
};

/// @brief Selects what computes the run `run_id`, never by a part of its name.
/// @details A job of this backend is selected by the same id or the same directory. A process without
/// a job is selected by its directory alone: another backend may compute a run of the same id elsewhere.
/// @param run_dir When given, the directory alone counts, also for jobs.
StopSelection select_run_to_stop(const AppState& state, const std::string& run_id,
                                 const std::filesystem::path& run_dir);

/// @brief Selects the active run jobs, for a client that does not know its run id yet ("pending").
/// @param runs_dir When given, only runs directly in this runs directory.
StopSelection select_pending_run_to_stop(const AppState& state, const std::filesystem::path& runs_dir);
