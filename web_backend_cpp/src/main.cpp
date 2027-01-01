#include "app_state.hpp"
#include "routes/system_routes.hpp"
#include "routes/jobs_routes.hpp"
#include "routes/app_state_routes.hpp"
#include "routes/v4_routes.hpp"
#include "services/ki/ki_modus.hpp"
#include "services/preview_images.hpp"
#include "routes/own_machine_check.hpp"
#include "network_addresses.hpp"
#include "routes/scan_routes.hpp"
#include "routes/pi_routes.hpp"
#include "routes/config_routes.hpp"
#include "routes/runs_routes.hpp"
#include "routes/ws_routes.hpp"
#include "routes/tools_routes.hpp"
#include "routes/preprocessing_routes.hpp"
#include "routes/mcp_routes.hpp"
#include "tile_compile/core/build_info.hpp"
#include "services/ki/ki_altbestand.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include "services/pi/pi_retention_store.hpp"

#define CROW_MAIN
#include "crow_app.hpp"
#include "proc_scan.hpp"

#include <iostream>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <memory>
#include <filesystem>
#include <system_error>
#include <vector>
#include <thread>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <nlohmann/json.hpp>

#ifdef __linux__
#include <signal.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

/// @brief Checks whether queue staging job dir.
/// @details This implementation initializes runtime state, cleans orphaned resources, registers routes, and starts Crow; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool is_queue_staging_job_dir(const fs::path& path) {
    if (path.empty()) return false;
    const std::string name = path.filename().string();
    return name.rfind("job_", 0) == 0;
}

#ifdef __linux__
/// True if any argv element contains target_path.
bool argv_references_path(const std::vector<std::string>& argv,
                          const fs::path& target_path) {
    const std::string target = target_path.string();
    if (target.empty()) return false;
    return std::any_of(argv.begin(), argv.end(), [&target](const std::string& arg) {
        return arg.find(target) != std::string::npos;
    });
}

bool process_cmdline_references_path(const fs::path& target_path,
                                     const std::string& runner_name,
                                     int self_pid) {
    bool found = false;
    for_each_process([&](int pid, const fs::path&, const std::vector<std::string>& argv) {
        if (pid == self_pid || !argv_is_runner_exe(argv, runner_name)) return true;
        found = argv_references_path(argv, target_path);
        return !found;
    });
    return found;
}

/// @brief Parent pid from /proc/<pid>/stat (-1 if unreadable).
int read_parent_pid(const fs::path& proc_entry) {
    const std::string stat = read_proc_text(proc_entry / "stat");
    // "pid (comm) state ppid ...": comm may contain spaces and parentheses.
    const auto close = stat.rfind(')');
    if (close == std::string::npos) return -1;
    std::istringstream rest(stat.substr(close + 1));
    std::string state;
    int ppid = -1;
    if (!(rest >> state >> ppid)) return -1;
    return ppid;
}

bool is_backend_managed_process(const std::vector<std::string>& argv,
                                const BackendRuntime& runtime,
                                int parent_pid) {
    if (argv.empty()) return false;
    // Only CLI helpers. A runner is never killed: an orphaned runner is the
    // live run of a backend that died, and it finishes on its own.
    const std::string exe_name = fs::path(argv.front()).filename().string();
    const std::string cli_name = fs::path(runtime.cli_exe).filename().string();
    const bool matches_cli =
        exe_name == cli_name || exe_name.find("tile_compile_cli") != std::string::npos;
    if (!matches_cli) return false;
    // Only real orphans: reparented to init after their backend died. A
    // process whose parent is alive belongs to another backend instance (or
    // a test harness, or the user's shell) and must survive this start.
    if (parent_pid != 1) return false;

    return argv_references_path(argv, runtime.project_root) ||
           argv_references_path(argv, runtime.runs_dir) ||
           argv_references_path(argv, runtime.runtime_dir) ||
           argv_references_path(argv, runtime.default_config_path);
}

/// @brief Implements cleanup orphan backend processes.
/// @details This implementation initializes runtime state, cleans orphaned resources, registers routes, and starts Crow; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void cleanup_orphan_backend_processes(const BackendRuntime& runtime) {
    int killed = 0;
    int failed = 0;
    for_each_process([&](int pid, const fs::path& proc_dir, const std::vector<std::string>& argv) {
        if (!is_backend_managed_process(argv, runtime, read_parent_pid(proc_dir))) return true;
        if (terminate_process_group({static_cast<pid_t>(pid), read_process_stat(proc_dir).start_time, argv})) {
            ++killed;
        } else {
            ++failed;
        }
        return true;
    });

    if (killed > 0 || failed > 0) {
        std::cout << "[tile_compile_web_backend] Startup process cleanup: killed="
                  << killed << " failed=" << failed << std::endl;
    }
}
#endif

/// @brief Implements cleanup orphan queue staging.
/// @details This implementation initializes runtime state, cleans orphaned resources, registers routes, and starts Crow; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void cleanup_orphan_queue_staging(const BackendRuntime& runtime) {
    const fs::path staging_root = runtime.runs_dir / ".queue_staging";
    std::error_code ec;
    if (!fs::exists(staging_root, ec) || !fs::is_directory(staging_root, ec)) return;

    const std::string runner_name = fs::path(runtime.runner_exe).filename().string();
    int removed = 0;
    int kept = 0;
    int failed = 0;

    for (const auto& entry : fs::directory_iterator(staging_root, ec)) {
        if (ec) break;
        if (!entry.is_directory()) continue;
        if (!is_queue_staging_job_dir(entry.path())) continue;

        bool is_live = false;
#ifdef __linux__
        is_live = process_cmdline_references_path(entry.path(), runner_name, static_cast<int>(::getpid()));
#endif
        if (is_live) {
            ++kept;
            continue;
        }

        fs::remove_all(entry.path(), ec);
        if (ec) {
            ++failed;
            std::cerr << "[tile_compile_web_backend] Failed to remove stale queue staging dir: "
                      << entry.path() << " (" << ec.message() << ")" << std::endl;
            ec.clear();
            continue;
        }
        ++removed;
    }

    bool root_empty = false;
    if (!ec) {
        root_empty = fs::is_empty(staging_root, ec);
    }
    if (!ec && root_empty) {
        fs::remove(staging_root, ec);
        ec.clear();
    }

    if (removed > 0 || kept > 0 || failed > 0) {
        std::cout << "[tile_compile_web_backend] Queue staging cleanup: removed="
                  << removed << " kept_live=" << kept << " failed=" << failed
                  << std::endl;
    }
}

}  // namespace

/// @brief Starts the backend process and wires runtime services.
/// @details This implementation initializes runtime state, cleans orphaned resources, registers routes, and starts Crow; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
int main(int argc, char* argv[]) {
    bool version_requested = false;
    bool version_json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        version_requested = version_requested || arg == "--version";
        version_json = version_json || arg == "--json";
    }
    if (version_requested) {
        if (version_json) {
            std::cout << tile_compile::core::build_info_json(true).dump(2)
                      << std::endl;
        } else {
            std::cout << tile_compile::core::build_info_text() << std::endl;
        }
        return 0;
    }
    try {
#ifndef _WIN32
        // A child that closes its stdin early, or a client that drops its
        // connection, must cost an EPIPE on that write, not the backend.
        std::signal(SIGPIPE, SIG_IGN);
#endif
        auto state = std::make_shared<AppState>();
        state->runtime = BackendRuntime::from_env();
        for (const auto& root : state->runtime.broad_roots) {
            std::cerr << "[tile_compile_web_backend] Warning: the allowed root " << root
                      << " opens the whole system or every drive to this backend. It stays in force; to withdraw it, remove it from "
                      << state->runtime.allowed_roots_file.string() << " or TILE_COMPILE_ALLOWED_ROOTS." << std::endl;
        }
        state->job_store.configure_retention(state->runtime.guard_limits.retained_jobs);
        state->subprocess_manager.configure_limits(state->runtime.guard_limits);
        state->subprocess_manager.configure_output_dir(state->runtime.runtime_dir / "run_output");
        state->ui_event_store.configure(state->runtime.ui_events_path);
        state->revision_store.configure(state->runtime.runtime_dir / "config_revisions.json");
        state->v4_store.configure(state->runtime.runtime_dir / "v4");
        state->runtime.closed_paths = {tile_compile::ki::ki_config_dir() / "ki_keys.json"};
        {
            std::uint64_t disk_mb = 512;
            try { disk_mb = std::stoull(tile_compile::ki::grenze_env("TILE_COMPILE_PREVIEW_CACHE_MB")); } catch (...) {}
            constexpr std::uint64_t mb = 1024 * 1024;
            state->previews = std::make_shared<tile_compile::web::PreviewCache>(
                state->runtime.runtime_dir / "preview_cache", 64 * mb, std::min<std::uint64_t>(disk_mb, 1024 * 1024) * mb);
        }
#ifdef __linux__
        cleanup_orphan_backend_processes(state->runtime);
#endif
        cleanup_orphan_queue_staging(state->runtime);

        // Altbestand der frueheren KI entfernen: vor dem ersten Oeffnen der PI-Datenbank, vor dem
        // Listener und vor der Aufbewahrung (docs/api/ki_mcp_contract_de.md, 10.5).
        const bool pi_gesperrt = tile_compile::ki::altbestand_bereinigen(state).value("gesperrt", false);

        CrowApp app;
        app.get_middleware<OrderMiddleware>().store = &state->v4_store;
        const auto own = own_machine::settings_from_env(state->runtime.host);
        app.get_middleware<OwnMachineMiddleware>().settings = own;
        app.get_middleware<OwnMachineMiddleware>().reserved_field = [state](const crow::request& req) { return reserved_field(state, req); };

        register_system_routes(app, state);
        register_jobs_routes(app, state);
        register_app_state_routes(app, state);
        register_v4_routes(app, state);
        register_scan_routes(app, state);
        tile_compile::routes::register_pi_routes(app, state);
        register_config_routes(app, state);
        register_runs_routes(app, state);
        register_ws_routes(app, state);
        register_tools_routes(app, state);
        register_preprocessing_routes(app, state);
        tile_compile::routes::register_mcp_routes(app, state);

        auto read_ui_file = [&state](const fs::path& relative_path) -> std::optional<std::pair<fs::path, std::string>> {
            if (relative_path.is_absolute() || relative_path.has_root_name()) return std::nullopt;
            fs::path f = (state->runtime.ui_dir / relative_path).lexically_normal();
            std::error_code ec;
            // Component-wise on the resolved paths: a string prefix would let
            // "ui_evil/..." pass for "ui", and a symlink could point outside.
            if (!BackendRuntime::is_within_root(f, state->runtime.ui_dir)) return std::nullopt;
            if (!fs::exists(f, ec) || fs::is_directory(f, ec)) return std::nullopt;
            std::ifstream in(f, std::ios::binary);
            if (!in) return std::nullopt;
            std::string body((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
            return std::make_pair(f, std::move(body));
        };

        auto serve_ui_file = [&read_ui_file](const fs::path& relative_path, bool spa_fallback = true) {
            auto loaded = read_ui_file(relative_path);
            if (!loaded && spa_fallback) loaded = read_ui_file("index.html");
            if (!loaded) return crow::response(404);
            const auto& [f, body] = *loaded;
            crow::response res(200, body);
            std::string ext = f.extension().string();
            if      (ext == ".html") res.set_header("Content-Type", "text/html");
            else if (ext == ".js")   res.set_header("Content-Type", "application/javascript");
            else if (ext == ".css")  res.set_header("Content-Type", "text/css");
            else if (ext == ".json") res.set_header("Content-Type", "application/json");
            else if (ext == ".png")  res.set_header("Content-Type", "image/png");
            else if (ext == ".svg")  res.set_header("Content-Type", "image/svg+xml");
            else                     res.set_header("Content-Type", "application/octet-stream");
            // The page's files change with every update: the browser asks again instead of using a stored copy.
            res.set_header("Cache-Control", "no-cache");
            return res;
        };

        // The old interface (v3). The web interface at /ui/ is in routes/v4_routes.cpp.
        if (fs::is_directory(state->runtime.ui_dir)) {
            CROW_ROUTE(app, "/v3/<path>")
            ([&serve_ui_file](const crow::request&, std::string path) {
                return serve_ui_file(path);
            });

            CROW_ROUTE(app, "/v3")
            ([](const crow::request& req) {
                crow::response res;
                redirect_here(req, res, "/v3/");
                return res;
            });
        }

        const bool ui_there = fs::is_directory(state->runtime.ui_dir);
        CROW_ROUTE(app, "/<path>")
        ([&serve_ui_file, &state, ui_there](const crow::request& req, std::string path) {
            if (path == "ui/") return serve_ui_page(*state);
            if (path == "v4/") return redirect_v4_to_ui(req);
            if (!ui_there) return crow::response(404);
            if (path == "v3/") return serve_ui_file("index.html");
            return serve_ui_file(path, false);
        });

        CROW_ROUTE(app, "/api/<path>")
        ([](const crow::request&, std::string) {
            nlohmann::json body = {
                {"error", {
                    {"code", "NOT_FOUND"},
                    {"message", "Not Found"}
                }}
            };
            crow::response res(404, body.dump());
            res.set_header("Content-Type", "application/json");
            return res;
        });

        // The web interface is the start page where it is installed, else the old one.
        CROW_ROUTE(app, "/")
        ([&state](const crow::request& req) {
            crow::response res;
            redirect_here(req, res, is_ui_installed(*state) ? "/ui/" : "/v3/");
            return res;
        });

        int port = state->runtime.port;
        std::cout << "[tile_compile_web_backend] Starting on http://"
                  << state->runtime.host << ":" << port << "/" << std::endl;
        // One line for each address, to be opened on a phone.
        const std::string& bound = state->runtime.host;
        const bool new_there = is_ui_installed(*state);
        const auto tell = [&](const std::string& address, const std::string& where) {
            std::cout << "  http://" << address << ":" << port << (new_there ? "/ui/" : "/v3/") << "  (" << where << ")" << std::endl;
        };
        if (!own.container && !tile_compile::ki::lauscht_auf_loopback(bound)) {
            std::cout << "[tile_compile_web_backend] Open:" << std::endl;
            if (bound == "0.0.0.0" || bound == "::") tell("127.0.0.1", "this computer");
            for (const auto& one : network_addresses())
                if (bound == "0.0.0.0" || bound == "::" || bound == one.address)
                    tell(one.address, one.kind == "vpn" ? "VPN, at home and away" : one.kind == "wifi" ? "Wi-Fi" : one.kind == "lan" ? "home network" : one.interface);
            if (new_there) std::cout << "[tile_compile_web_backend] The old interface (v3): the same addresses with /v3/ instead of /ui/" << std::endl;
            std::cout << "[tile_compile_web_backend] Everyone in these networks can use it, without a login. Only this computer: --host 127.0.0.1" << std::endl;
        }

        // Run deletion-journal recovery before binding the HTTP listener: a crash after the
        // durable external marker but before the SQLite commit must never expose stale PI rows.
        if (!pi_gesperrt) {
            tile_compile::pi::PiRetentionStore recovery(tile_compile::pi::pi_storage_dir(state));
        }

        std::atomic<bool> stop_retention{false};
        std::mutex retention_mutex;
        std::condition_variable retention_cv;
        std::thread retention_worker([&]() {
            while (!pi_gesperrt && !stop_retention.load()) {
                try {
                    const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
                    const auto result = store.maintain(now);
                    std::cout << "[PI retention] maintenance complete: " << result["counts"].dump() << std::endl;
                } catch (const std::exception& e) {
                    std::cerr << "[PI retention] maintenance failed: " << e.what() << std::endl;
                }
                std::unique_lock<std::mutex> lock(retention_mutex);
                retention_cv.wait_for(lock, std::chrono::hours(24), [&]() { return stop_retention.load(); });
            }
        });

        try {
            app.bindaddr(state->runtime.host)
               .port(port)
               .multithreaded()
               .run();
        } catch (...) {
            stop_retention = true;
            retention_cv.notify_all();
            if (retention_worker.joinable()) retention_worker.join();
            throw;
        }

        stop_retention = true;
        retention_cv.notify_all();
        if (retention_worker.joinable()) retention_worker.join();
        return 0;
    } catch (const std::system_error& e) {
        std::cerr << "[tile_compile_web_backend] Fatal system error: "
                  << e.what() << std::endl;
        if (e.code() == std::errc::address_in_use) {
            std::cerr << "[tile_compile_web_backend] Port already in use. "
                      << "Stop the existing listener or start with another PORT."
                      << std::endl;
        } else if (e.code() == std::errc::permission_denied) {
            std::cerr << "[tile_compile_web_backend] Permission denied while opening "
                      << "the listening socket or runtime files." << std::endl;
        } else if (e.code() == std::errc::address_not_available) {
            std::cerr << "[tile_compile_web_backend] Bind address is not available on "
                      << "this host." << std::endl;
        }
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[tile_compile_web_backend] Fatal error: "
                  << e.what() << std::endl;
        return 1;
    }
}
