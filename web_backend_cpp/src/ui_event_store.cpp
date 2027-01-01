#include "ui_event_store.hpp"
#include "time_utils.hpp"
#include <algorithm>
#include <fstream>

/// @brief Implements ui event to json.
/// @details This implementation persists and serves bounded UI event streams; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
nlohmann::json ui_event_to_json(const UiEvent& e) {
    return {
        {"seq", e.seq},
        {"ts", e.ts},
        {"event", e.event},
        {"source", e.source},
        {"run_id", e.run_id.has_value() ? nlohmann::json(*e.run_id) : nlohmann::json(nullptr)},
        {"job_id", e.job_id.has_value() ? nlohmann::json(*e.job_id) : nlohmann::json(nullptr)},
        {"payload", e.payload},
    };
}

/// @brief Implements configure.
/// @details This implementation persists and serves bounded UI event streams; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void UiEventStore::configure(const fs::path& path) {
    std::lock_guard<std::mutex> lk(_mutex);
    _path = path;
    _events.clear();
    _seq = 0;
    _log_out.close();
    if (!_path.empty()) {
        std::error_code ec;
        fs::create_directories(_path.parent_path(), ec);
        if (ec) {
            // Directory creation failed; log appending will be silently disabled.
            _path.clear();
            return;
        }
        load_jsonl_locked();
        _log_out.clear();
        _log_out.open(_path, std::ios::app);
    }
}

void UiEventStore::push(const std::string& event,
                        const std::string& source,
                        const nlohmann::json& payload,
                        const std::optional<std::string>& run_id,
                        const std::optional<std::string>& job_id) {
    std::lock_guard<std::mutex> lk(_mutex);
    UiEvent e;
    e.seq = ++_seq;
    e.ts = utc_now_iso();
    e.event = event;
    e.source = source;
    e.payload = payload.is_object() ? payload : nlohmann::json::object();
    e.run_id = run_id;
    e.job_id = job_id;
    _events.push_back(std::move(e));
    while ((int)_events.size() > _max_size) _events.pop_front();
    append_jsonl(_events.back());
}

/// @brief Lists list.
/// @details This implementation persists and serves bounded UI event streams; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::vector<UiEvent> UiEventStore::list(int since_seq, int limit) const {
    std::lock_guard<std::mutex> lk(_mutex);
    std::vector<UiEvent> result;
    if (limit <= 0) return result;
    auto it = std::lower_bound(
        _events.begin(), _events.end(), since_seq + 1,
        [](const UiEvent& e, int target) { return e.seq < target; });
    for (; it != _events.end() && static_cast<int>(result.size()) < limit; ++it) {
        result.push_back(*it);
    }
    return result;
}

/// @brief Implements latest seq.
/// @details This implementation persists and serves bounded UI event streams; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
int UiEventStore::latest_seq() const {
    std::lock_guard<std::mutex> lk(_mutex);
    return _seq;
}

/// @brief Implements append jsonl.
/// @details This implementation persists and serves bounded UI event streams; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void UiEventStore::append_jsonl(const UiEvent& e) {
    if (_path.empty()) return;
    if (!_log_out) {
        // The disk was full, perhaps in the middle of a line. A failed stream writes nothing any more.
        _log_out = std::ofstream(_path, std::ios::app);
        _log_out << '\n';
    }
    _log_out << ui_event_to_json(e).dump() << '\n';
    _log_out.flush();
}

/// @brief Loads jsonl locked.
/// @details This implementation persists and serves bounded UI event streams; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
void UiEventStore::load_jsonl_locked() {
    if (_path.empty() || !fs::exists(_path)) return;

    std::ifstream in(_path);
    if (!in) return;

    std::string line;
    while (std::getline(in, line)) {
        auto parsed = nlohmann::json::parse(line, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) continue;

        UiEvent e;
        e.seq = parsed.value("seq", 0);
        if (e.seq <= 0) e.seq = _seq + 1;
        e.ts = parsed.value("ts", std::string());
        e.event = parsed.value("event", std::string());
        e.source = parsed.value("source", std::string());
        if (parsed.contains("payload")) e.payload = parsed["payload"];
        else if (parsed.contains("data")) e.payload = parsed["data"];
        else e.payload = nlohmann::json::object();
        if (parsed.contains("run_id") && parsed["run_id"].is_string()) e.run_id = parsed["run_id"].get<std::string>();
        if (parsed.contains("job_id") && parsed["job_id"].is_string()) e.job_id = parsed["job_id"].get<std::string>();

        _seq = std::max(_seq, e.seq);
        _events.push_back(std::move(e));
        while (static_cast<int>(_events.size()) > _max_size) _events.pop_front();
    }
}
