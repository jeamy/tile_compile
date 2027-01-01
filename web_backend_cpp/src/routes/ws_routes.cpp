#include "base64url.hpp"
#include "routes/ws_routes.hpp"
#include "time_utils.hpp"
#include "services/run_inspector.hpp"
#include "services/run_activity.hpp"
#include "routes/access_routes.hpp"
#include "routes/route_utils.hpp"
#include "runner_commands.hpp"
#include <nlohmann/json.hpp>
#include <thread>
#include <chrono>
#include <atomic>
#include <fstream>
#include <sstream>
#include <optional>
#include <iomanip>
#include <cctype>

namespace fs = std::filesystem;

namespace {

using json = nlohmann::json;

/// @brief Implements to pct.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double to_pct(const json& raw) {
    for (const auto& key : {"pct", "progress"}) {
        if (!raw.contains(key)) continue;
        try {
            double v = raw.at(key).get<double>();
            if (v <= 1.0) v *= 100.0;
            if (v < 0.0) v = 0.0;
            if (v > 100.0) v = 100.0;
            return std::round(v * 1000.0) / 1000.0;
        } catch (...) {}
    }
    return 0.0;
}

/// @brief Resolves string.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string resolve_string(const json& raw, const std::string& a, const std::string& b = "") {
    if (raw.contains(a) && raw.at(a).is_string()) return raw.at(a).get<std::string>();
    if (!b.empty() && raw.contains(b) && raw.at(b).is_string()) return raw.at(b).get<std::string>();
    return "";
}

/// @brief Normalizes event.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json normalize_event(const json& raw, const std::string& fallback_run_id) {
    if (!raw.is_object()) {
        return {
            {"type", "log_line"},
            {"run_id", fallback_run_id},
            {"phase", nullptr},
            {"filter", nullptr},
            {"pct", nullptr},
            {"ts", utc_now_iso()},
            {"payload", {{"message", raw.dump()}, {"raw", raw}}}
        };
    }

    std::string type = resolve_string(raw, "type");
    if (type.empty()) type = "log_line";
    std::string run_id = resolve_string(raw, "run_id");
    if (run_id.empty()) run_id = fallback_run_id;
    std::string phase = resolve_string(raw, "phase", "phase_name");
    std::string filter = resolve_string(raw, "filter", "filter_name");

    json payload = raw;
    for (const auto& key : {"type", "run_id", "phase", "phase_name", "filter", "filter_name", "ts", "pct"}) {
        payload.erase(key);
    }

    if (type != "phase_start" && type != "phase_progress" && type != "phase_end" &&
        type != "run_start" && type != "run_end" &&
        type != "resume_start" && type != "resume_end" &&
        type != "queue_progress" &&
        type != "warning" && type != "error" &&
        type != "log_line") {
        return {
            {"type", "log_line"},
            {"run_id", run_id},
            {"phase", phase.empty() ? json(nullptr) : json(phase)},
            {"filter", filter.empty() ? json(nullptr) : json(filter)},
            {"pct", to_pct(raw)},
            {"ts", raw.value("ts", utc_now_iso())},
            {"payload", {{"message", raw.value("message", type)}, {"raw", raw}}}
        };
    }

    json ev = {
        {"type", type},
        {"run_id", run_id},
        {"phase", phase.empty() ? json(nullptr) : json(phase)},
        {"filter", filter.empty() ? json(nullptr) : json(filter)},
        {"pct", raw.contains("pct") || raw.contains("progress") ? json(to_pct(raw)) : json(nullptr)},
        {"ts", raw.value("ts", utc_now_iso())},
        {"payload", payload}
    };
    if (type == "phase_progress") {
        if (raw.contains("current")) ev["current"] = raw["current"];
        if (raw.contains("total")) ev["total"] = raw["total"];
        if (raw.contains("eta_s")) ev["eta_s"] = raw["eta_s"];
    }
    return ev;
}

fs::path find_event_file(const fs::path& run_dir) {
    return find_run_event_file(run_dir).value_or(fs::path{});
}

/// @brief Implements count existing event lines.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
size_t count_existing_event_lines(const fs::path& run_dir) {
    const fs::path event_file = find_event_file(run_dir);
    if (event_file.empty()) return 0;
    std::ifstream in(event_file);
    if (!in) return 0;

    size_t line_count = 0;
    std::string line;
    while (std::getline(in, line)) {
        ++line_count;
    }
    return line_count;
}

struct RunWsContext {
    std::shared_ptr<AppState> state;
    std::string device;  ///< the paired device at the other end; empty for the own computer
    std::string run_id;
    std::string alt_runs_dir;
    std::atomic<bool> stop{false};
    size_t cursor{0};
    std::string last_terminal_state;
    std::string last_queue_fingerprint;
    std::string last_status_fingerprint;
    std::thread worker;
};

struct JobWsContext {
    std::shared_ptr<AppState> state;
    std::string device;  ///< the paired device at the other end; empty for the own computer
    std::string job_id;
    std::atomic<bool> stop{false};
    std::thread worker;
};

struct SystemWsContext {
    std::shared_ptr<AppState> state;
    std::string device;  ///< the paired device at the other end; empty for the own computer
    bool events{false};  ///< also the UI events after `cursor`
    int cursor{0};
    std::atomic<bool> stop{false};
    std::thread worker;
};

/// @brief Implements last path component.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string last_path_component(const std::string& path) {
    auto pos = path.find_last_of('/');
    if (pos == std::string::npos) return path;
    return path.substr(pos + 1);
}

/// @brief Implements url decode.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string url_decode(std::string value) {
    std::string out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        const char ch = value[i];
        if (ch == '%' && i + 2 < value.size() &&
            std::isxdigit(static_cast<unsigned char>(value[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(value[i + 2]))) {
            const std::string hex = value.substr(i + 1, 2);
            out.push_back(static_cast<char>(std::stoi(hex, nullptr, 16)));
            i += 2;
            continue;
        }
        if (ch == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(ch);
    }
    return out;
}

/// @brief Implements run id from ws url.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string run_id_from_ws_url(const std::string& url) {
    static const std::string prefix = "/api/ws/runs/";
    const size_t start = url.find(prefix);
    if (start == std::string::npos) return last_path_component(url);
    std::string suffix = url.substr(start + prefix.size());
    const size_t query_pos = suffix.find('?');
    if (query_pos != std::string::npos) {
        suffix = suffix.substr(0, query_pos);
    }
    suffix = url_decode(suffix);
    return decode_b64_run_id(suffix);
}

/// @brief Builds run ctx.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::shared_ptr<RunWsContext> make_run_ctx(const std::shared_ptr<AppState>& state,
                                           const std::string& run_id,
                                           const std::string& requested_run_dir = "") {
    auto ctx = std::make_shared<RunWsContext>();
    ctx->state = state;
    ctx->run_id = run_id;
    if (!requested_run_dir.empty()) {
        ctx->alt_runs_dir = runs_dir_of(requested_run_dir, run_id).string();
    }
    // Get alt_runs_dir from job data so we can find runs in custom runs_dir locations
    const auto newest = latest_run_job(state->job_store, run_id);
    if (ctx->alt_runs_dir.empty() && newest && newest->data.is_object()) {
        ctx->alt_runs_dir = newest->data.value("runs_dir", "");
    }
    try {
        const fs::path run_dir = state->runtime.resolve_run_dir(run_id, ctx->alt_runs_dir);
        // Stream only events appended after the websocket is opened.
        // Historical logs are loaded via the REST endpoints and replaying old
        // terminal events breaks resume monitoring by closing the fresh stream.
        ctx->cursor = count_existing_event_lines(run_dir);
        const auto job = latest_run_job(state->job_store, run_id, 500,
            [&](const Job& candidate) { return job_works_in(state->runtime, candidate, run_dir); });
        if (job && job->type == "resume" && job->data.is_object() &&
            job->data.contains("event_cursor_before_resume") &&
            job->data["event_cursor_before_resume"].is_number_unsigned()) {
            ctx->cursor = job->data["event_cursor_before_resume"].get<size_t>();
        }
    } catch (...) {
        ctx->cursor = 0;
    }
    return ctx;
}

/// @brief Builds job ctx.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::shared_ptr<JobWsContext> make_job_ctx(const std::shared_ptr<AppState>& state, const std::string& job_id) {
    auto ctx = std::make_shared<JobWsContext>();
    ctx->state = state;
    ctx->job_id = job_id;
    return ctx;
}

/// @brief Builds system ctx.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::shared_ptr<SystemWsContext> make_system_ctx(const std::shared_ptr<AppState>& state) {
    auto ctx = std::make_shared<SystemWsContext>();
    ctx->state = state;
    return ctx;
}

/// @brief Builds queue event for run.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json queue_event_for_run(const AppState& state, const std::string& run_id, const fs::path& run_dir) {
    for (const auto& job : state.job_store.list(200)) {
        if (job.type != "run_queue") continue;
        if (!job.data.is_object()) continue;
        if (!job_references_run_id(job, run_id) || !job_works_in(state.runtime, job, run_dir)) continue;
        const auto queue = job.data.value("queue", json::array());
        int total = static_cast<int>(queue.is_array() ? queue.size() : 0);
        int done = 0;
        std::string running_filter;
        std::string current_run_id = job.data.value("run_id", std::string());
        if (queue.is_array()) {
            for (const auto& item : queue) {
                if (!item.is_object()) continue;
                std::string s = item.value("state", std::string());
                if (s == "ok") done++;
                if (s == "running" && running_filter.empty()) running_filter = item.value("filter", std::string());
            }
        }
        double pct = total > 0 ? std::round((100.0 * done / total) * 100.0) / 100.0 : 100.0;
        return {
            {"type", "queue_progress"},
            {"run_id", run_id},
            {"phase", nullptr},
            {"filter", running_filter.empty() ? json(nullptr) : json(running_filter)},
            {"pct", pct},
            {"ts", utc_now_iso()},
            {"payload", {
                {"current_run_id", current_run_id.empty() ? json(nullptr) : json(current_run_id)},
                {"current_index", job.data.value("current_index", -1)},
                {"total", total},
                {"done", done},
                {"queue", queue}
            }}
        };
    }
    return json();
}

std::optional<json> pending_run_status_event(const std::shared_ptr<AppState>& state,
                                             const std::string& run_id) {
    const auto latest_job = latest_run_job(state->job_store, run_id, 200);
    if (!latest_job.has_value()) return std::nullopt;

    json payload = {
        {"status", "unknown"},
        {"current_phase", nullptr},
        {"progress", 0.0},
        {"phases", json::array()},
        {"events", json::array()},
    };
    apply_job_state_to_run_status(payload, latest_job);
    const std::string state_text = payload.value("status", std::string("unknown"));
    if (state_text == "unknown") return std::nullopt;
    return json{
        {"type", "run_status"},
        {"run_id", run_id},
        {"state", state_text},
        {"phase", payload.contains("current_phase") ? payload["current_phase"] : json(nullptr)},
        {"pct", payload.value("progress", 0.0)},
        {"ts", utc_now_iso()},
        {"payload", payload}
    };
}

/// @brief Sends json.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool send_json(crow::websocket::connection& conn, const json& j) {
    try {
        conn.send_text(j.dump());
        return true;
    } catch (...) {
        return false;
    }
}

/// @brief Ends a channel whose device was revoked meanwhile. True if it was.
template <typename T>
bool ended_by_access(crow::websocket::connection& conn, const std::shared_ptr<T>& ctx) {
    if (ctx->device.empty() || ctx->state->access.device(ctx->device)) return false;
    ctx->stop.store(true);
    try { conn.close("access ended"); } catch (...) {}
    return true;
}

/// @brief Streams run.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void stream_run(crow::websocket::connection& conn, const std::shared_ptr<RunWsContext>& ctx) {
    while (!ctx->stop.load()) {
        try {
            const auto run_dir = ctx->state->runtime.resolve_run_dir(ctx->run_id, ctx->alt_runs_dir);
            const auto event_file = find_event_file(run_dir);
            if (!event_file.empty()) {
                std::ifstream in(event_file);
                std::string line;
                size_t line_no = 0;
                while (std::getline(in, line) && !ctx->stop.load()) {
                    ++line_no;
                    if (line_no <= ctx->cursor) continue;
                    if (line.empty()) continue;
                    try {
                        if (!send_json(conn, normalize_event(json::parse(line), ctx->run_id))) {
                            ctx->stop.store(true);
                            break;
                        }
                    } catch (...) {
                        if (!send_json(conn, {
                            {"type", "log_line"},
                            {"run_id", ctx->run_id},
                            {"phase", nullptr},
                            {"filter", nullptr},
                            {"pct", nullptr},
                            {"ts", utc_now_iso()},
                            {"payload", {{"message", line}, {"raw", line}}}
                        })) {
                            ctx->stop.store(true);
                            break;
                        }
                    }
                    ctx->cursor = line_no;
                }
            }
            if (ctx->stop.load()) break;

            const auto queue_event = queue_event_for_run(*ctx->state, ctx->run_id, run_dir);
            if (!queue_event.is_null()) {
                // Without the timestamp: it changes every tick and would resend
                // the unchanged queue every second.
                json fingerprint_json = queue_event;
                fingerprint_json.erase("ts");
                const std::string fingerprint = fingerprint_json.dump();
                if (fingerprint != ctx->last_queue_fingerprint) {
                    if (!send_json(conn, queue_event)) {
                        ctx->stop.store(true);
                        break;
                    }
                    ctx->last_queue_fingerprint = fingerprint;
                }
            }

            const auto status = live_run_status(*ctx->state, ctx->run_id, run_dir);
            const std::string state = status.value("status", std::string("unknown"));
            const json status_fingerprint_json = {
                {"state", state},
                {"phase", status.contains("current_phase") ? status["current_phase"] : json(nullptr)},
                {"pct", to_pct(status)},
                {"payload", status}
            };
            const std::string status_fingerprint = status_fingerprint_json.dump();
            if (status_fingerprint != ctx->last_status_fingerprint) {
                if (!send_json(conn, {
                    {"type", "run_status"},
                    {"run_id", ctx->run_id},
                    {"state", state},
                    {"phase", status.contains("current_phase") ? status["current_phase"] : json(nullptr)},
                    {"pct", to_pct(status)},
                    {"ts", utc_now_iso()},
                    {"payload", status}
                })) {
                    ctx->stop.store(true);
                    break;
                }
                ctx->last_status_fingerprint = status_fingerprint;
            }

            if ((state == "completed" || state == "failed" || state == "cancelled" || state == "aborted") &&
                ctx->last_terminal_state != state) {
                if (!send_json(conn, {
                    {"type", "run_end"},
                    {"run_id", ctx->run_id},
                    {"status", state == "completed" ? "ok" : "error"},
                    {"ts", utc_now_iso()},
                    {"payload", {
                        {"state", state},
                        {"progress", status.value("progress", 0.0)},
                        {"current_phase", status.contains("current_phase") ? status["current_phase"] : json(nullptr)},
                        {"status", state}
                    }}
                })) {
                    ctx->stop.store(true);
                    break;
                }
                ctx->last_terminal_state = state;
            }
        } catch (const std::exception& e) {
            if (auto pending = pending_run_status_event(ctx->state, ctx->run_id)) {
                if (!send_json(conn, *pending)) {
                    ctx->stop.store(true);
                    break;
                }
            } else {
                if (!send_json(conn, {
                    {"type", "run_stream_error"},
                    {"run_id", ctx->run_id},
                    {"ts", utc_now_iso()},
                    {"payload", {{"message", e.what()}}}
                })) {
                    ctx->stop.store(true);
                    break;
                }
            }
        }
        for (int i = 0; i < 10 && !ctx->stop.load(); ++i) {
            if (ended_by_access(conn, ctx)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

/// @brief Streams job.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void stream_job(crow::websocket::connection& conn, const std::shared_ptr<JobWsContext>& ctx) {
    while (!ctx->stop.load()) {
        auto job = ctx->state->job_store.get(ctx->job_id);
        json ev = {
            {"type", "job_progress"},
            {"job_id", ctx->job_id},
            {"state", job ? job_state_str(job->state) : std::string("unknown")},
            {"pid", job && job->pid.has_value() ? json(*job->pid) : json(nullptr)},
            {"exit_code", job && job->data.contains("exit_code") ? job->data["exit_code"] : json(nullptr)},
            {"ts", utc_now_iso()},
            {"data", job ? job->data : json::object()}
        };
        if (!send_json(conn, ev)) {
            ctx->stop.store(true);
            break;
        }
        for (int i = 0; i < 10 && !ctx->stop.load(); ++i) {
            if (ended_by_access(conn, ctx)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

/// @brief Streams system.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void stream_system(crow::websocket::connection& conn, const std::shared_ptr<SystemWsContext>& ctx) {
    const auto& events = ctx->state->ui_event_store;
    // Sends what happened after the cursor. False when the connection is gone.
    const auto send_events = [&]() {
        const int latest = events.latest_seq();
        if (latest == ctx->cursor) return true;
        const auto news = latest > ctx->cursor ? events.list(ctx->cursor, 200) : std::vector<UiEvent>{};
        if (news.empty() || news.front().seq != ctx->cursor + 1) {
            // Older than what is kept, or of a time this backend knows nothing of.
            ctx->cursor = latest;
            return send_json(conn, {{"type", "ui_events_gap"}, {"latest_seq", latest}});
        }
        for (const auto& event : news) {
            json message = ui_event_to_json(event);
            message["type"] = "ui_event";
            if (!send_json(conn, message)) return false;
            ctx->cursor = event.seq;
        }
        return true;
    };
    while (!ctx->stop.load()) {
        json heartbeat = {
            {"type", "system_heartbeat"},
            {"ts", utc_now_iso()},
            {"status", "ok"},
            {"payload", {
                {"cli", ctx->state->runtime.cli_exe},
                {"runner", ctx->state->runtime.runner_exe}
            }}
        };
        if (ctx->events) {
            heartbeat["latest_seq"] = events.latest_seq();
            heartbeat["backend_id"] = ctx->state->v4_store.backend_id();
        }
        if (!send_json(conn, heartbeat)) {
            ctx->stop.store(true);
            break;
        }
        for (int i = 0; i < 50 && !ctx->stop.load(); ++i) {
            if (ended_by_access(conn, ctx)) break;
            if (ctx->events && !send_events()) {
                ctx->stop.store(true);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

template <typename T>
/// @brief Takes ctx.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::shared_ptr<T> take_ctx(crow::websocket::connection& conn) {
    auto holder = static_cast<std::shared_ptr<T>*>(conn.userdata());
    if (!holder) return {};
    return *holder;
}

template <typename T>
/// @brief Destroys ctx.
/// @details This implementation streams run, job, and system updates over WebSockets; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void destroy_ctx(crow::websocket::connection& conn) {
    auto holder = static_cast<std::shared_ptr<T>*>(conn.userdata());
    if (!holder) return;
    (*holder)->stop.store(true);
    if ((*holder)->worker.joinable()) {
        if ((*holder)->worker.get_id() == std::this_thread::get_id()) {
            (*holder)->worker.detach();
        } else {
            (*holder)->worker.join();
        }
    }
    delete holder;
    conn.userdata(nullptr);
}

} // namespace

/// @brief Registers WebSocket endpoints that stream run, job, and system updates.
/// @details This is the route-group entry point called from main during Crow setup.
void register_ws_routes(CrowApp& app,
                         std::shared_ptr<AppState> state) {

    CROW_WEBSOCKET_ROUTE(app, "/api/ws/runs/<string>")
    .onopen([](crow::websocket::connection& conn) {
        auto ctx = take_ctx<RunWsContext>(conn);
        if (!ctx) return;
        ctx->worker = std::thread([&conn, ctx]() { stream_run(conn, ctx); });
    })
    .onmessage([](crow::websocket::connection&, const std::string&, bool) {})
    .onclose([](crow::websocket::connection& conn, const std::string&) {
        destroy_ctx<RunWsContext>(conn);
    })
    .onaccept([state](const crow::request& req, void** userdata) -> bool {
        const auto caller = channel_caller(state, req);
        if (!caller) return false;
        std::string run_id = run_id_from_ws_url(req.url);
        if (run_id.empty()) return false;  // a refused upgrade never reaches onclose
        const std::string run_dir = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
        auto ctx = make_run_ctx(state, run_id, run_dir);
        ctx->device = caller->device_id;
        *userdata = new std::shared_ptr<RunWsContext>(ctx);
        return true;
    });

    CROW_WEBSOCKET_ROUTE(app, "/api/ws/jobs/<string>")
    .onopen([](crow::websocket::connection& conn) {
        auto ctx = take_ctx<JobWsContext>(conn);
        if (!ctx) return;
        ctx->worker = std::thread([&conn, ctx]() { stream_job(conn, ctx); });
    })
    .onmessage([](crow::websocket::connection&, const std::string&, bool) {})
    .onclose([](crow::websocket::connection& conn, const std::string&) {
        destroy_ctx<JobWsContext>(conn);
    })
    .onaccept([state](const crow::request& req, void** userdata) -> bool {
        const auto caller = channel_caller(state, req);
        if (!caller) return false;
        std::string job_id = last_path_component(req.url);
        if (job_id.empty()) return false;  // a refused upgrade never reaches onclose
        auto ctx = make_job_ctx(state, job_id);
        ctx->device = caller->device_id;
        *userdata = new std::shared_ptr<JobWsContext>(ctx);
        return true;
    });

    CROW_WEBSOCKET_ROUTE(app, "/api/ws/system")
    .onopen([](crow::websocket::connection& conn) {
        auto ctx = take_ctx<SystemWsContext>(conn);
        if (!ctx) return;
        ctx->worker = std::thread([&conn, ctx]() { stream_system(conn, ctx); });
    })
    .onmessage([](crow::websocket::connection&, const std::string&, bool) {})
    .onclose([](crow::websocket::connection& conn, const std::string&) {
        destroy_ctx<SystemWsContext>(conn);
    })
    .onaccept([state](const crow::request& req, void** userdata) -> bool {
        const auto caller = channel_caller(state, req);
        if (!caller) return false;
        auto ctx = make_system_ctx(state);
        ctx->device = caller->device_id;
        const char* wanted = req.url_params.get("events");
        ctx->events = wanted && std::string(wanted) == "1";
        ctx->cursor = std::max(0, tile_compile::routes::parse_int_param(req, "after_seq", state->ui_event_store.latest_seq()));
        *userdata = new std::shared_ptr<SystemWsContext>(ctx);
        return true;
    });
}
