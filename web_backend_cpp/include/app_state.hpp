#pragma once
#include "access_control.hpp"
#include "backend_runtime.hpp"
#include "job_store.hpp"
#include "subprocess_manager.hpp"
#include "ui_event_store.hpp"
#include "v4_store.hpp"
#include "runner_commands.hpp"
#include "services/config_revisions.hpp"
#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <mutex>
#include <vector>
#include <nlohmann/json.hpp>

/// @brief Run directories whose files are being removed. Nothing may begin in them meanwhile.
/// @details Has a mutex of its own, so the removal itself needs no lock that a start waits for.
class RunDirsInDeletion {
public:
    /// Marks a canonical directory for as long as it lives.
    class Mark {
    public:
        Mark(RunDirsInDeletion& owner, std::filesystem::path dir) : _owner(owner), _dir(std::move(dir)) {
            std::lock_guard<std::mutex> lk(_owner._mutex);
            _owner._dirs.push_back(_dir);
        }
        ~Mark() {
            std::lock_guard<std::mutex> lk(_owner._mutex);
            const auto it = std::find(_owner._dirs.begin(), _owner._dirs.end(), _dir);
            if (it != _owner._dirs.end()) _owner._dirs.erase(it);
        }
        Mark(const Mark&) = delete;
        Mark& operator=(const Mark&) = delete;

    private:
        RunDirsInDeletion& _owner;
        std::filesystem::path _dir;
    };

    /// True if `dir` (canonical) is marked, lies in a marked directory or contains one.
    bool overlaps(const std::filesystem::path& dir) const {
        std::lock_guard<std::mutex> lk(_mutex);
        return std::any_of(_dirs.begin(), _dirs.end(), [&](const std::filesystem::path& marked) {
            const auto [a, b] = std::mismatch(marked.begin(), marked.end(), dir.begin(), dir.end());
            return a == marked.end() || b == dir.end() || same_run_dir(marked, dir);
        });
    }

private:
    mutable std::mutex _mutex;
    std::vector<std::filesystem::path> _dirs;
};

namespace tile_compile::web {
class PreviewCache;
}

/// @brief Shared mutable state for all HTTP, WebSocket, and background-job handlers.
/// @details The backend passes one AppState instance to every route group so runtime paths,
/// transient UI state, job tracking, subprocess control, and revision history stay consistent
/// across request handlers and background worker threads.
struct AppState {
    BackendRuntime runtime;
    InMemoryJobStore job_store;
    SubprocessManager subprocess_manager{job_store};
    UiEventStore ui_event_store;
    V4Store v4_store{ui_event_store};
    access_control::Access access;
    std::shared_ptr<tile_compile::web::PreviewCache> previews;  ///< set by main
    ConfigRevisionStore revision_store;

    mutable std::mutex state_mutex;
    mutable std::mutex config_write_mutex;
    /// Held from the check that nothing works in a run directory until the new job is registered
    /// (start, queue item, resume) or the directory is marked for deletion. Never taken while
    /// state_mutex is held.
    mutable std::mutex run_activity_mutex;
    mutable RunDirsInDeletion run_dirs_in_deletion;
    std::string current_run_id;
    std::string current_run_dir;  // absolute path, if known (e.g. network drive / non-default runs_dir)
    std::string active_config_revision_id;
    std::string last_scan_input_path;
    nlohmann::json ui_state = nlohmann::json::object();
    nlohmann::json preprocessing_parameters = nlohmann::json::object();
    bool ui_state_loaded = false;

    /// Copies taken under state_mutex, for readers outside a locked scope
    /// (routes run on several Crow threads; the fields are written under the lock).
    std::string locked_last_scan_input_path() const {
        std::lock_guard<std::mutex> lk(state_mutex);
        return last_scan_input_path;
    }
    std::string locked_active_config_revision_id() const {
        std::lock_guard<std::mutex> lk(state_mutex);
        return active_config_revision_id;
    }
};
