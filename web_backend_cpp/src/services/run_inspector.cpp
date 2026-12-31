#include "services/run_inspector.hpp"
#include "services/run_activity.hpp"
#include "runner_commands.hpp"
#include "time_utils.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <functional>
#include <iomanip>
#include <map>
#include <optional>
#include <unordered_set>
#include <yaml-cpp/yaml.h>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

bool visit_jsonl(const fs::path& path,
                 const std::function<bool(const nlohmann::json&)>& visitor) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto parsed = nlohmann::json::parse(line, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) continue;
        if (!visitor(parsed)) break;
    }
    return true;
}

std::string normalize_phase_name(std::string phase_name);

std::string phase_name_from_id(int phase_id) {
    switch (phase_id) {
        case 0: return "SCAN_INPUT";
        case 1: return "REGISTRATION";
        case 2: return "PREWARP";
        case 3: return "CHANNEL_SPLIT";
        case 4: return "NORMALIZATION";
        case 7: return "COMMON_OVERLAP";
        case 12: return "STACKING";
        case 14: return "ASTROMETRY";
        case 15: return "BGE";
        case 16: return "PCC";
        case 17: return "HYPERMETRIC_STRETCH";
        case 24: return "NORMALIZED_CACHE";
        case 25: return "SAMPLING_GEOMETRY";
        case 26: return "GLOBAL_QUALITY";
        case 27: return "FORWARD_DRIZZLE";
        case 28: return "SOURCE_QUALITY_MAPS";
        case 29: return "MULTIBAND";
        default: return "";
    }
}

/// @brief Implements phase name from event.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string raw_phase_name_from_event(const nlohmann::json& ev) {
    if (ev.contains("phase_name") && ev["phase_name"].is_string()) return ev["phase_name"].get<std::string>();
    if (ev.contains("phase")) {
        if (ev["phase"].is_string()) return ev["phase"].get<std::string>();
        if (ev["phase"].is_number_integer()) return phase_name_from_id(ev["phase"].get<int>());
    }
    return "";
}

std::string phase_name_from_event(const nlohmann::json& ev) {
    return raw_phase_name_from_event(ev);
}

} // namespace

// Public functions declared in run_inspector.hpp

namespace {

/// @brief Implements phase order index.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
int phase_order_index(const std::string& phase_name, const std::vector<std::string>& phase_order) {
    auto it = std::find(phase_order.begin(), phase_order.end(), phase_name);
    if (it == phase_order.end()) return -1;
    return static_cast<int>(std::distance(phase_order.begin(), it));
}

/// @brief Implements overall progress.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double overall_progress(const nlohmann::json& phases,
                        const std::string& current_phase,
                        const nlohmann::json& progress_map,
                        const std::vector<std::string>& phase_order) {
    if (phase_order.empty()) return 0.0;
    int completed = 0;
    for (const auto& phase : phase_order) {
        for (const auto& entry : phases) {
            const std::string status = entry.contains("status") && entry["status"].is_string()
                ? entry["status"].get<std::string>()
                : std::string();
            const std::string entry_phase = entry.contains("phase") && entry["phase"].is_string()
                ? entry["phase"].get<std::string>()
                : std::string();
            if (entry_phase == phase && (status == "ok" || status == "skipped")) {
                ++completed;
                break;
            }
        }
    }
    double current_component = 0.0;
    if (!current_phase.empty() && progress_map.contains(current_phase)) {
        current_component = progress_map[current_phase].get<double>();
    } else if (!current_phase.empty()) {
        for (const auto& entry : phases) {
            const std::string entry_phase = entry.contains("phase") && entry["phase"].is_string()
                ? entry["phase"].get<std::string>()
                : std::string();
            if (entry_phase == current_phase) {
                current_component = entry.value("pct", 0.0);
                break;
            }
        }
    }
    double progress = (completed + current_component) / static_cast<double>(phase_order.size());
    if (progress < 0.0) return 0.0;
    if (progress > 1.0) return 1.0;
    return progress;
}

/// @brief Epoch seconds of an event's ISO-8601 "ts".
std::optional<double> event_ts_seconds(const nlohmann::json& ev) {
    if (!ev.contains("ts") || !ev["ts"].is_string()) return std::nullopt;
    return parse_iso_utc_seconds(ev["ts"].get<std::string>());
}

void normalize_phase_list_for_status(nlohmann::json& phase_list) {
    if (!phase_list.is_array()) return;
    for (auto& item : phase_list) {
        if (!item.is_object()) continue;
        if (!item.contains("phase") || !item["phase"].is_string()) {
            if (item.contains("phase") && item["phase"].is_number_integer()) {
                const std::string phase_name = phase_name_from_id(item["phase"].get<int>());
                item["phase"] = phase_name.empty() ? std::to_string(item["phase"].get<int>()) : phase_name;
            } else if (item.contains("phase")) {
                item["phase"] = item["phase"].dump();
            } else {
                item["phase"] = "";
            }
        }
        if (!item.contains("status") || !item["status"].is_string()) {
            item["status"] = "pending";
        }
        if (!item.contains("pct") || !item["pct"].is_number()) {
            item["pct"] = 0.0;
        }
    }
}

std::string normalize_current_phase_for_status(const std::string& raw_phase) {
    return normalize_phase_name(raw_phase);
}

double clamp_progress(const nlohmann::json& value) {
    double v = 0.0;
    try { v = value.get<double>(); } catch (...) { return -1.0; }
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

bool json_bool_value(const nlohmann::json& object, const std::string& key, bool fallback) {
    if (!object.contains(key)) return fallback;
    const auto& value = object.at(key);
    if (value.is_boolean()) return value.get<bool>();
    if (value.is_number_integer()) return value.get<int>() != 0;
    if (value.is_number_unsigned()) return value.get<unsigned int>() != 0;
    return fallback;
}

/// @brief Reads run color mode.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string read_run_color_mode(const fs::path& run_dir) {
    fs::path config_path = run_dir / "config.yaml";
    std::ifstream f(config_path);
    if (f) {
        try {
            YAML::Node root = YAML::Load(f);
            if (root["data"] && root["data"].IsMap() && root["data"]["color_mode"]) {
                std::string color_mode = root["data"]["color_mode"].as<std::string>();
                if (!color_mode.empty()) {
                    std::transform(color_mode.begin(), color_mode.end(), color_mode.begin(), ::toupper);
                    return color_mode;
                }
            }
        } catch (...) {}
    }
    auto event_file = find_run_event_file(run_dir);
    if (!event_file) return "UNKNOWN";
    std::string detected = "UNKNOWN";
    visit_jsonl(*event_file, [&](const nlohmann::json& ev) {
        if (ev.contains("color_mode") && ev["color_mode"].is_string()) {
            std::string color_mode = ev["color_mode"].get<std::string>();
            if (!color_mode.empty()) {
                std::transform(color_mode.begin(), color_mode.end(), color_mode.begin(), ::toupper);
                detected = color_mode;
                return false;
            }
        }
        if (ev.contains("payload") && ev["payload"].is_object() && ev["payload"].contains("color_mode") && ev["payload"]["color_mode"].is_string()) {
            std::string color_mode = ev["payload"]["color_mode"].get<std::string>();
            if (!color_mode.empty()) {
                std::transform(color_mode.begin(), color_mode.end(), color_mode.begin(), ::toupper);
                detected = color_mode;
                return false;
            }
        }
        return true;
    });
    return detected;
}

/// @brief Extracts run id from events.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string extract_run_id_from_events(const fs::path& event_file) {
    std::string run_id;
    visit_jsonl(event_file, [&](const nlohmann::json& ev) {
        if (ev.contains("run_id") && ev["run_id"].is_string()) {
            run_id = ev["run_id"].get<std::string>();
            if (!run_id.empty()) return false;
        }
        return true;
    });
    return run_id;
}

/// @brief Normalizes phase name.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string normalize_phase_name(std::string phase_name) {
    std::transform(phase_name.begin(), phase_name.end(), phase_name.begin(), ::toupper);
    return phase_name;
}

/// @brief Checks whether run tracking job type.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool is_run_tracking_job_type(const std::string& type) {
    return type.rfind("run", 0) == 0 || type == "resume";
}

/// @brief Normalizes run id path.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string normalize_run_id_path(std::string run_id) {
    std::replace(run_id.begin(), run_id.end(), '\\', '/');
    while (!run_id.empty() && run_id.front() == '/') run_id.erase(run_id.begin());
    while (!run_id.empty() && run_id.back() == '/') run_id.pop_back();
    return run_id;
}

/// @brief Implements parent run id.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string parent_run_id(const std::string& run_id) {
    const std::string normalized = normalize_run_id_path(run_id);
    const auto slash = normalized.find_last_of('/');
    if (slash == std::string::npos) return "";
    return normalized.substr(0, slash);
}

/// @brief Implements run id matches queue item.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool run_id_matches_queue_item(const std::string& run_id, const std::string& item_run_id) {
    const std::string normalized_run_id = normalize_run_id_path(run_id);
    const std::string normalized_item_run_id = normalize_run_id_path(item_run_id);
    if (normalized_run_id.empty() || normalized_item_run_id.empty()) return false;
    if (normalized_run_id == normalized_item_run_id) return true;
    return normalized_run_id == parent_run_id(normalized_item_run_id);
}

/// @brief Ensures phase array.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void ensure_phase_array(nlohmann::json& status) {
    if (status.contains("phases") && status["phases"].is_array()) return;
    status["phases"] = nlohmann::json::array();
    for (const auto& phase : FORWARD_DRIZZLE_PHASE_ORDER) {
        status["phases"].push_back(nlohmann::json{{"phase", phase}, {"status", "pending"}, {"pct", 0.0}});
    }
}

/// @brief Applies resume job overlay.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void apply_resume_job_overlay(nlohmann::json& status, const Job& job) {
    if (!job.data.is_object()) return;

    std::string resume_phase = normalize_phase_name(job.data.value("from_phase", std::string()));
    if (resume_phase.empty()) return;
    const auto& phase_order = FORWARD_DRIZZLE_PHASE_ORDER;

    ensure_phase_array(status);
    status["current_phase"] = resume_phase;

    const int resume_idx = phase_order_index(resume_phase, phase_order);
    for (auto& phase_state : status["phases"]) {
        if (!phase_state.is_object()) continue;
        const std::string phase_name = normalize_phase_name(phase_state.value("phase", std::string()));
        const int phase_idx = phase_order_index(phase_name, phase_order);
        if (phase_idx < 0 || resume_idx < 0) continue;

        if (phase_idx < resume_idx) {
            const std::string phase_status = phase_state.value("status", std::string("pending"));
            if (phase_status == "pending") {
                phase_state["status"] = "ok";
                phase_state["pct"] = 1.0;
            }
            continue;
        }

        if (phase_idx == resume_idx) {
            phase_state["status"] = "running";
            phase_state["pct"] = 0.0;
            continue;
        }

        phase_state["status"] = "pending";
        phase_state["pct"] = 0.0;
    }
}

/// @brief Implements iso utc from file time.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string iso_utc_from_file_time(const fs::file_time_type& file_time) {
    const auto system_now = std::chrono::system_clock::now();
    const auto file_now = fs::file_time_type::clock::now();
    const auto system_tp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(file_time - file_now + system_now);
    const auto tt = std::chrono::system_clock::to_time_t(system_tp);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &tt);
#else
    gmtime_r(&tt, &tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

/// The phase that was at work when nothing went on: broken off, whatever the log says.
void abort_running_phases(nlohmann::json& status) {
    std::string current_phase;
    if (status.contains("current_phase") && status["current_phase"].is_string()) {
        current_phase = status["current_phase"].get<std::string>();
    }
    if (status.contains("phases") && status["phases"].is_array()) {
        for (auto& item : status["phases"]) {
            if (!item.is_object()) continue;
            const std::string phase_name = item.value("phase", std::string());
            const std::string phase_status = item.value("status", std::string());
            if (phase_status == "running" || (!current_phase.empty() && phase_name == current_phase && phase_status == "pending")) {
                item["status"] = "aborted";
            }
        }
    }
}

}

/// @brief Builds queue contains run id.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool queue_contains_run_id(const nlohmann::json& queue, const std::string& run_id) {
    if (!queue.is_array() || run_id.empty()) return false;
    for (const auto& item : queue) {
        if (!item.is_object()) continue;
        if (!item.contains("run_id") || !item["run_id"].is_string()) continue;
        if (run_id_matches_queue_item(run_id, item["run_id"].get<std::string>())) return true;
    }
    return false;
}

/// @brief Implements job references run id.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool job_references_run_id(const Job& job, const std::string& run_id) {
    if (run_id.empty()) return false;
    const std::string job_run_id = job.data.is_object()
        ? job.data.value("run_id", job.run_id)
        : job.run_id;
    if (run_id_matches_queue_item(run_id, job_run_id)) return true;
    if (!job.data.is_object()) return false;
    return queue_contains_run_id(job.data.value("queue", nlohmann::json::array()), run_id);
}

/// @brief Implements latest run job.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<Job> latest_run_job(const InMemoryJobStore& store, const std::string& run_id, int limit,
                                  const std::function<bool(const Job&)>& accept) {
    if (run_id.empty()) return std::nullopt;
    const std::string normalized_run_id = normalize_run_id_path(run_id);
    std::optional<Job> active_queue_job;
    std::optional<Job> exact_match;
    std::optional<Job> fallback_match;
    for (const auto& job : store.list(limit)) {
        if (!is_run_tracking_job_type(job.type)) continue;
        if (!job_references_run_id(job, run_id)) continue;
        if (accept && !accept(job)) continue;

        const std::string job_run_id = normalize_run_id_path(
            job.data.is_object() ? job.data.value("run_id", job.run_id) : job.run_id);
        const bool is_exact_match = !normalized_run_id.empty() && job_run_id == normalized_run_id;
        const bool is_active_queue_job =
            job.type == "run_queue" &&
            (job.state == JobState::pending || job.state == JobState::running);

        if (is_exact_match && job.type != "run_queue" &&
            (job.state == JobState::pending || job.state == JobState::running)) {
            return job;
        }
        if (is_active_queue_job && !active_queue_job.has_value()) {
            active_queue_job = job;
            continue;
        }
        if (is_exact_match && !exact_match.has_value()) {
            exact_match = job;
            continue;
        }
        if (!fallback_match.has_value()) fallback_match = job;
    }
    if (active_queue_job.has_value()) return active_queue_job;
    if (exact_match.has_value()) return exact_match;
    return fallback_match;
}

/// @brief Applies job state to run status.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void apply_job_state_to_run_status(nlohmann::json& status, const std::optional<Job>& job) {
    if (!job.has_value()) return;

    const std::string state = job_state_str(job->state);

    // A `resume` job is a SECONDARY action taken against an already-existing
    // run, potentially long after that run itself finished. If the run's own
    // event log (read_run_status, already applied to `status` before this
    // call) already shows a terminal outcome, a later resume attempt's own
    // result must not silently overwrite it -- most importantly, a resume
    // that fails before writing a single event to the run's log (e.g. a
    // config/scope mismatch caught at startup) would otherwise permanently
    // relabel an already-completed run as "failed". Surface the resume
    // attempt's own outcome in a separate field instead and leave the
    // primary status alone. A still-pending/running resume is unaffected
    // (handled below) since that IS the run's current live activity.
    static const std::unordered_set<std::string> kTerminalRunStates = {
        "completed", "failed", "cancelled"};
    const std::string pre_job_status = status.value("status", std::string());
    if (job->type == "resume" && state != "pending" && state != "running" &&
        kTerminalRunStates.count(pre_job_status) > 0) {
        nlohmann::json resume_attempt = {
            {"state", state},
            {"started_at", job->started_at},
            {"ended_at", job->ended_at},
        };
        if (!job->error_message.empty()) resume_attempt["error"] = job->error_message;
        if (job->data.is_object() && job->data.contains("exit_code")) {
            resume_attempt["exit_code"] = job->data["exit_code"];
        }
        status["resume_attempt"] = std::move(resume_attempt);
        return;
    }

    if (state == "pending" || state == "running") {
        status["status"] = state;
        if (!status.contains("progress") || !status["progress"].is_number()) {
            status["progress"] = 0.0;
        }
        const double job_progress = std::clamp(job->progress / 100.0, 0.0, 1.0);
        try {
            const double current = status["progress"].get<double>();
            status["progress"] = std::max(current, job_progress);
        } catch (...) {
            status["progress"] = job_progress;
        }
        if (job->type == "resume") apply_resume_job_overlay(status, *job);
        if (status.contains("current_phase") && status["current_phase"].is_string() &&
            status.contains("phases") && status["phases"].is_array()) {
            const std::string normalized_current_phase = normalize_current_phase_for_status(
                status["current_phase"].get<std::string>());
            status["current_phase"] = normalized_current_phase.empty()
                ? nlohmann::json(nullptr)
                : nlohmann::json(normalized_current_phase);
        }
        return;
    }

    if (state == "cancelled") {
        abort_running_phases(status);
        status["status"] = "cancelled";
        status["current_phase"] = nullptr;
        return;
    }

    if (state == "error") {
        status["status"] = "failed";
        status["current_phase"] = nullptr;
        // Surface the child runner's stderr/exit code when it died before
        // writing any run artifacts (e.g. config rejected fail-closed at
        // startup), so the UI does not show an unexplained "failed".
        const bool has_artifact_error = status.contains("error") &&
            status["error"].is_string() && !status["error"].get<std::string>().empty();
        if (!has_artifact_error && !job->error_message.empty()) {
            status["error"] = job->error_message;
        }
        if (job->data.is_object() && job->data.contains("exit_code") &&
            !status.contains("exit_code")) {
            status["exit_code"] = job->data["exit_code"];
        }
        return;
    }

    if (state == "ok") {
        status["status"] = "completed";
        status["current_phase"] = nullptr;
        status["progress"] = 1.0;
    }
}

bool has_live_runner_process(const std::string& runner_exe,
                             const std::string& run_id,
                             const std::string& run_dir) {
    const fs::path wanted_dir = canonical_run_dir(run_dir);
    const std::string wanted_id = normalized_run_id(run_id);
    for (const auto& process : list_runner_processes(runner_exe)) {
        // The directory decides: the same id may exist in two runs directories.
        if (wanted_dir.empty() ? !wanted_id.empty() && normalized_run_id(process.target.run_id) == wanted_id
                               : same_run_dir(process.target.run_dir, wanted_dir))
            return true;
    }
    return false;
}

void apply_runtime_liveness_to_run_status(nlohmann::json& status,
                                          const std::optional<Job>& job,
                                          const std::string& runner_exe,
                                          const std::string& run_id,
                                          const std::string& run_dir) {
    const std::string state = status.value("status", std::string());
    if (state != "running" && state != "pending") return;
    if (job.has_value()) {
        const std::string job_state = job_state_str(job->state);
        if (job_state == "running" || job_state == "pending") return;
    }
    if (has_live_runner_process(runner_exe, run_id, run_dir)) return;
    mark_run_aborted(status);
}

void mark_run_aborted(nlohmann::json& status) {
    abort_running_phases(status);
    status["status"] = "aborted";
    status["current_phase"] = nullptr;
    status["stale_incomplete"] = true;
    status["stale_reason"] = "no_live_job_or_process";
}

bool run_has_begun(const nlohmann::json& status) {
    if (!status.contains("phases") || !status["phases"].is_array()) return false;
    return std::any_of(status["phases"].begin(), status["phases"].end(), [](const nlohmann::json& phase) {
        return phase.is_object() && phase.value("status", std::string("pending")) != "pending";
    });
}

bool run_has_result_image(const fs::path& run_dir) {
    std::error_code ec;
    for (fs::directory_iterator it(run_dir / "outputs", ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string(), ext = it->path().extension().string();
        std::error_code file_ec;
        if (name.rfind("stacked", 0) == 0 && (ext == ".fits" || ext == ".fit" || ext == ".fts") && it->is_regular_file(file_ec)) return true;
    }
    return false;
}

/// What the built-in KI or an MCP client did to this run (docs/api/ki_mcp_contract_de.md 6.4):
/// `source` of the start and the noted actions, from `pi_run_provenance.json` or, for a run
/// without that provenance, from `ki_aktionen.json`. Null when nothing is noted.
nlohmann::json read_run_ki_origin(const fs::path& run_dir) {
    // The run list passes the folder of the event file, which is often `artifacts` itself.
    const fs::path artifacts = run_dir.filename() == "artifacts" ? run_dir : run_dir / "artifacts";
    for (const char* name : {"pi_run_provenance.json", "ki_aktionen.json"}) {
        std::ifstream in(artifacts / name);
        if (!in) continue;
        const auto parsed = nlohmann::json::parse(in, nullptr, false);
        if (!parsed.is_object()) continue;
        const std::string source = parsed.value("source", std::string());
        nlohmann::json actions = nlohmann::json::array();
        if (parsed.contains("ki_aktionen") && parsed["ki_aktionen"].is_array()) {
            for (const auto& entry : parsed["ki_aktionen"]) {
                if (!entry.is_object()) continue;
                actions.push_back({{"aktion", entry.value("aktion", std::string())},
                                   {"source", entry.value("source", std::string())},
                                   {"zeit", entry.value("zeit", std::string())}});
            }
        }
        const bool from_ki = source == "ki" || source == "mcp";
        if (!from_ki && actions.empty()) continue;
        return {{"source", from_ki ? source : std::string()}, {"aktionen", std::move(actions)}};
    }
    return nullptr;
}

/// @brief Reads run status.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
nlohmann::json read_run_status(const fs::path& run_dir) {
    auto event_file = find_run_event_file(run_dir);
    const auto& phase_order = FORWARD_DRIZZLE_PHASE_ORDER;
    nlohmann::json result = {
        {"run_dir", run_dir.string()},
        {"exists", fs::exists(run_dir)},
        {"status", "unknown"},
        {"method", "cfa_forward_drizzle_multiband"},
        {"color_mode", read_run_color_mode(run_dir)},
        {"ki_herkunft", read_run_ki_origin(run_dir)},
        {"current_phase", nullptr},
        {"progress", 0.0},
        {"phases", nlohmann::json::array()},
        {"events", nlohmann::json::array()},
    };
    for (const auto& phase : phase_order) {
        result["phases"].push_back(nlohmann::json{{"phase", phase}, {"status", "pending"}, {"pct", 0.0}});
    }

    if (!event_file) return result;

    nlohmann::json phases = nlohmann::json::object();
    for (const auto& phase : phase_order) phases[phase] = nlohmann::json{{"phase", phase}, {"status", "pending"}, {"pct", 0.0}};
    nlohmann::json extra_phases = nlohmann::json::object();
    nlohmann::json progress_map = nlohmann::json::object();
    std::deque<nlohmann::json> events_tail;
    // Phase durations are derived from the whole event file: the 200-event tail
    // drops early phases (SCAN_INPUT, NORMALIZATION) once later phases emit many
    // progress events.
    std::map<std::string, double> phase_start_secs;
    std::string run_status = "unknown";
    std::string current_phase;
    std::string resume_from_phase;
    bool resume_active = false;
    bool ended = false;             // the log had an end since the last beginning
    // Such a log tells its end itself (run_end). Only of an older one the last phase has to be taken for it.
    bool writes_an_end = false;

    auto reset_phase_tracking = [&]() {
        phases = nlohmann::json::object();
        for (const auto& phase : phase_order) {
            phases[phase] = nlohmann::json{{"phase", phase}, {"status", "pending"}, {"pct", 0.0}};
        }
        extra_phases = nlohmann::json::object();
        progress_map = nlohmann::json::object();
        phase_start_secs.clear();
        run_status = "unknown";
        current_phase.clear();
        resume_from_phase.clear();
        resume_active = false;
        ended = false;
    };

    auto is_resume_prereq_phase = [&](const std::string& phase_name) {
        if (!resume_active || resume_from_phase.empty() || phase_name.empty() || phase_name == resume_from_phase) {
            return false;
        }
        const int phase_idx = phase_order_index(phase_name, phase_order);
        const int resume_idx = phase_order_index(resume_from_phase, phase_order);
        return phase_idx >= 0 && resume_idx >= 0 && phase_idx < resume_idx;
    };

    visit_jsonl(*event_file, [&](const nlohmann::json& ev) {
        events_tail.push_back(ev);
        if (events_tail.size() > 200) events_tail.pop_front();
        std::string event_type = ev.value("type", std::string());
        std::string phase_name = phase_name_from_event(ev);

        if (event_type == "run_start") {
            // An in-place resume launches the normal `run` command, which emits
            // run_start after the resume marker. Preserve that marker's phase
            // reset and current phase instead of treating it as a new run.
            if (!resume_active) reset_phase_tracking();
            writes_an_end = true;
            run_status = "running";
        }

        if (!phase_name.empty()) {

            nlohmann::json* phase_state = nullptr;
            if (phases.contains(phase_name)) phase_state = &phases[phase_name];
            else {
                if (!extra_phases.contains(phase_name)) extra_phases[phase_name] = nlohmann::json{{"phase", phase_name}, {"status", "pending"}, {"pct", 0.0}};
                phase_state = &extra_phases[phase_name];
            }

            if (event_type == "phase_start" && ended && !resume_active) {
                // The runner's resume begins with its first phase: what comes from here on is made anew.
                ended = false;
                run_status = "running";
                const auto from = std::find(phase_order.begin(), phase_order.end(), phase_name);
                for (auto later = from; later != phase_order.end(); ++later) {
                    phases[*later]["status"] = "pending";
                    phases[*later]["pct"] = 0.0;
                    phases[*later].erase("duration_s");
                    progress_map.erase(*later);
                }
            }
            if (event_type == "phase_start") {
                if (run_status == "completed") run_status = "running";  // of a run whose PCC is not its last phase
                phase_state->erase("duration_s");
                if (const auto secs = event_ts_seconds(ev)) phase_start_secs[phase_name] = *secs;
                else phase_start_secs.erase(phase_name);
                if ((*phase_state).value("status", std::string()) != "running" ||
                    (*phase_state).value("pct", 0.0) >= 1.0) {
                    (*phase_state)["pct"] = 0.0;
                }
                (*phase_state)["status"] = "running";
                if (!is_resume_prereq_phase(phase_name)) current_phase = phase_name;
                if (run_status == "unknown" || run_status == "pending") run_status = "running";
            } else if (event_type == "phase_progress") {
                double progress = ev.contains("progress") ? clamp_progress(ev["progress"]) : -1.0;
                if (progress >= 0.0) {
                    double current_pct = (*phase_state).value("pct", 0.0);
                    (*phase_state)["pct"] = std::max(current_pct, progress);
                    progress_map[phase_name] = (*phase_state)["pct"];
                }
                (*phase_state)["status"] = "running";
                if (!is_resume_prereq_phase(phase_name)) current_phase = phase_name;
                if (run_status == "unknown" || run_status == "pending") run_status = "running";
            } else if (event_type == "phase_end") {
                const std::string previous_status = (*phase_state).value("status", std::string());
                std::string raw = ev.value("status", std::string("unknown"));
                std::transform(raw.begin(), raw.end(), raw.begin(), ::tolower);
                std::string reason = ev.value("reason", std::string());
                if (reason.empty() && ev.contains("payload") && ev["payload"].is_object()) {
                    reason = ev["payload"].value("reason", std::string());
                }
                std::transform(reason.begin(), reason.end(), reason.begin(), ::tolower);
                if (resume_active && phase_name == "ASTROMETRY" &&
                    resume_from_phase != "ASTROMETRY" && raw == "skipped" &&
                    reason == "existing_wcs") {
                    raw = "ok";
                }
                (*phase_state)["status"] = raw;
                if (const auto start_it = phase_start_secs.find(phase_name); start_it != phase_start_secs.end()) {
                    if (const auto end_secs = event_ts_seconds(ev)) {
                        (*phase_state)["duration_s"] = std::round(std::max(0.0, *end_secs - start_it->second) * 1000.0) / 1000.0;
                    }
                    phase_start_secs.erase(start_it);
                }
                if (raw == "ok" || raw == "skipped") (*phase_state)["pct"] = 1.0;
                if (!is_resume_prereq_phase(phase_name) &&
                    current_phase == phase_name &&
                    (raw == "ok" || raw == "skipped" || raw == "error" || raw == "aborted")) {
                    current_phase.clear();
                }
                if (raw == "error" || raw == "aborted") run_status = "failed";
                if ((phase_name == "PCC" || phase_name == "DONE") &&
                    (raw == "ok" || raw == "skipped") &&
                    !resume_active && !writes_an_end) {
                    run_status = "completed";
                }
            }
        }

        if (event_type == "resume_start") {
            if (ev.contains("from_phase") && ev["from_phase"].is_string()) {
                resume_from_phase = ev["from_phase"].get<std::string>();
            } else if (ev.contains("payload") && ev["payload"].is_object() && ev["payload"].contains("from_phase") && ev["payload"]["from_phase"].is_string()) {
                resume_from_phase = ev["payload"]["from_phase"].get<std::string>();
            }
            std::transform(resume_from_phase.begin(), resume_from_phase.end(), resume_from_phase.begin(), ::toupper);
            if (!resume_from_phase.empty()) {
                resume_active = true;
                ended = false;
                current_phase = resume_from_phase;
                if (run_status == "unknown" || run_status == "pending" || run_status == "completed") run_status = "running";
                auto it = std::find(phase_order.begin(), phase_order.end(), resume_from_phase);
                if (it != phase_order.end()) {
                    for (auto pit = phase_order.begin(); pit != it; ++pit) {
                        if (phases.contains(*pit) && phases[*pit].value("status", std::string()) == "pending") {
                            phases[*pit]["status"] = "ok";
                            phases[*pit]["pct"] = 1.0;
                        }
                    }
                    for (auto pit = it; pit != phase_order.end(); ++pit) {
                        if (phases.contains(*pit)) {
                            phases[*pit]["status"] = (*pit == resume_from_phase) ? "running" : "pending";
                            phases[*pit]["pct"] = 0.0;
                            phases[*pit].erase("duration_s");
                        }
                    }
                }
            }
        }

        if (event_type == "resume_end") {
            bool success = json_bool_value(ev, "success", false);
            if (!success && ev.contains("payload") && ev["payload"].is_object()) success = json_bool_value(ev["payload"], "success", false);
            run_status = success ? "completed" : "failed";
            if (success) {
                if (!resume_from_phase.empty()) {
                    nlohmann::json* phase_state = nullptr;
                    if (phases.contains(resume_from_phase)) phase_state = &phases[resume_from_phase];
                    else if (extra_phases.contains(resume_from_phase)) phase_state = &extra_phases[resume_from_phase];
                    if (phase_state) {
                        const std::string status_text = (*phase_state).value("status", std::string());
                        if (status_text == "running" || status_text == "pending" || status_text == "skipped") {
                            (*phase_state)["status"] = "ok";
                            (*phase_state)["pct"] = 1.0;
                        }
                    }
                }
                if (current_phase == resume_from_phase) current_phase.clear();
            }
            resume_active = false;
            ended = true;
        }

        if (event_type == "run_end") {
            ended = writes_an_end = true;
            run_status = json_bool_value(ev, "success", false) ? "completed" : "failed";
        }
        return true;
    });

    if (run_status == "running" && current_phase.empty()) {
        run_status = "unknown";
    }

    if (run_status == "unknown") {
        if (!current_phase.empty()) {
            run_status = "running";
        } else if (!writes_an_end) {
            if (phases.contains("PCC")) {
                const std::string pcc_status = phases["PCC"].value("status", std::string());
                if (pcc_status == "ok" || pcc_status == "skipped") {
                    run_status = "completed";
                }
            }
            if (run_status == "unknown" && extra_phases.contains("DONE")) {
                const std::string done_status = extra_phases["DONE"].value("status", std::string());
                if (done_status == "ok" || done_status == "skipped") {
                    run_status = "completed";
                }
            }
        }
    }

    nlohmann::json phase_list = nlohmann::json::array();
    for (const auto& phase : phase_order) phase_list.push_back(phases[phase]);
    for (auto it = extra_phases.begin(); it != extra_phases.end(); ++it) phase_list.push_back(it.value());
    normalize_phase_list_for_status(phase_list);
    double progress = overall_progress(phase_list, current_phase, progress_map, phase_order);
    if (run_status == "completed") progress = 1.0;

    result["status"] = run_status;
    const std::string normalized_current_phase =
        normalize_current_phase_for_status(current_phase);
    result["current_phase"] = normalized_current_phase.empty() ? nlohmann::json(nullptr) : nlohmann::json(normalized_current_phase);
    result["progress"] = std::round(progress * 10000.0) / 10000.0;
    result["phases"] = phase_list;
    result["events"] = nlohmann::json::array();
    for (const auto& ev : events_tail) result["events"].push_back(ev);
    return result;
}

/// @brief Discovers runs.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::vector<nlohmann::json> discover_runs(const fs::path& runs_dir, int limit, const RunStatusReader& status_of) {
    std::vector<nlohmann::json> result;
    if (!fs::exists(runs_dir)) return result;
    if (limit <= 0) return result;

    std::unordered_set<std::string> seen_run_dirs;
    for (auto& entry : fs::recursive_directory_iterator(runs_dir)) {
        if (!entry.is_regular_file()) continue;
        auto name = entry.path().filename().string();
        if (name != "run_events.jsonl" && name != "events.jsonl") continue;
        const fs::path event_file = entry.path();
        fs::path run_dir = (name == "run_events.jsonl" && entry.path().parent_path().filename() == "logs")
            ? entry.path().parent_path().parent_path()
            : entry.path().parent_path();
        if (!seen_run_dirs.insert(run_dir.string()).second) continue;
        if (!fs::exists(run_dir)) continue;
        std::string run_id = extract_run_id_from_events(event_file);
        if (run_id.empty()) {
            std::error_code ec;
            run_id = fs::relative(run_dir, runs_dir, ec).string();
            if (ec) run_id = run_dir.filename().string();
        }
        auto status = status_of ? status_of(run_id, run_dir) : read_run_status(run_dir);
        auto modified_time = fs::last_write_time(event_file);
        result.push_back({
            {"name", run_id.find('/') == std::string::npos ? run_id : run_id.substr(run_id.find_last_of('/') + 1)},
            {"path", run_dir.string()},
            {"run_id", run_id},
            {"modified", iso_utc_from_file_time(modified_time)},
            {"status", status.value("status", "unknown")},
            {"has_result_image", run_has_result_image(run_dir)},
            {"method", "cfa_forward_drizzle_multiband"},
            {"ki_herkunft", status.contains("ki_herkunft") ? status["ki_herkunft"] : nlohmann::json(nullptr)},
        });
    }
    // Sort once after collecting all entries (newest first).
    std::sort(result.begin(), result.end(), [](const nlohmann::json& a, const nlohmann::json& b) {
        return a.value("modified", std::string()) > b.value("modified", std::string());
    });
    if (result.size() > static_cast<size_t>(limit)) result.resize(static_cast<size_t>(limit));
    return result;
}

/// @brief Reads run logs.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string read_run_logs(const fs::path& run_dir, int tail) {
    auto event_file = find_run_event_file(run_dir);
    if (!event_file) return "";

    std::ifstream in(*event_file);
    if (!in) return "";

    std::deque<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        lines.push_back(line);
        if (lines.size() > static_cast<size_t>(std::max(1, tail))) lines.pop_front();
    }

    std::ostringstream oss;
    for (const auto& item : lines) oss << item << "\n";
    return oss.str();
}

std::string read_run_logs_head(const fs::path& run_dir, int head) {
    auto event_file = find_run_event_file(run_dir);
    if (!event_file) return "";
    std::ifstream in(*event_file);
    if (!in) return "";
    std::ostringstream oss;
    std::string line;
    int taken = 0;
    const int limit = std::max(1, head);
    while (taken < limit && std::getline(in, line)) {
        if (line.empty()) continue;
        oss << line << "\n";
        ++taken;
    }
    return oss.str();
}

/// @brief Lists run artifacts.
/// @details This implementation derives run status, progress, logs, and artifacts from run directories; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
nlohmann::json list_run_artifacts(const fs::path& run_dir) {
    nlohmann::json items = nlohmann::json::array();
    if (!fs::is_directory(run_dir)) return items;

    static const std::vector<std::string> ARTIFACT_EXTS = {
        ".json", ".jsonl", ".html", ".md", ".yaml", ".yml", ".csv", ".txt", ".png", ".fits", ".fit", ".fts", ".log"
    };

    std::function<void(const fs::path&, const std::string&)> scan =
        [&](const fs::path& dir, const std::string& prefix) {
            for (auto& entry : fs::directory_iterator(dir)) {
                std::string name = entry.path().filename().string();
                std::string rel = prefix.empty() ? name : prefix + "/" + name;
                if (entry.is_directory()) {
                    scan(entry.path(), rel);
                } else if (entry.is_regular_file()) {
                    std::string ext = entry.path().extension().string();
                    for (auto& e : ARTIFACT_EXTS) {
                        if (ext == e) {
                            int64_t size_bytes = static_cast<int64_t>(fs::file_size(entry.path()));
                            items.push_back({
                                {"path",          rel},
                                {"relative_path", rel},
                                {"name",          name},
                                {"filename",      name},
                                {"size",          size_bytes},
                                {"size_bytes",    size_bytes},
                                {"group",         "artifacts"},
                                {"group_label",   "Artifacts"},
                            });
                            break;
                        }
                    }
                }
            }
        };
    scan(run_dir, "");
    return items;
}
