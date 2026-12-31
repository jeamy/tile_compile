#include "services/pi/pi_live_image_session.hpp"

#include <opencv2/imgcodecs.hpp>

#include <random>
#include <sstream>
#include <iomanip>
#include <algorithm>

namespace tile_compile::pi {

namespace {

/// Lets go of the oldest states held: each is a whole picture.
void hold_latest(std::vector<cv::Mat>& states) {
    for (size_t i = 0; i + kHeldStates < states.size(); ++i) states[i].release();
}

/// The picture before step `at` of undo_stack, exactly: held, or made of the nearest one before it that is held, at the
/// latest of the source. The operations give the same picture for the same input. Holds the last ones it comes by.
/// Empty with `error` set when a step can't be applied.
cv::Mat state_before(LiveImageSession& s, size_t at, std::string& error) {
    if (at < s.undo_snapshots.size() && !s.undo_snapshots[at].empty()) return s.undo_snapshots[at];
    const size_t dropped = s.operation_history.size() - s.undo_stack.size();
    size_t step = at;
    while (step > 0 && s.undo_snapshots[step - 1].empty()) --step;
    cv::Mat image;
    // `step` counts in operation_history from here on.
    if (step > 0) {
        image = s.undo_snapshots[step - 1];
        step += dropped - 1;
    } else {
        image = s.original_fits;
    }
    const size_t wanted = dropped + at;
    for (; step < wanted; ++step) {
        if (step >= dropped && step + kHeldStates > wanted) s.undo_snapshots[step - dropped] = image;
        auto next = apply_image_op_fits(image, s.operation_history[step]);
        if (!next.success) {
            error = "step " + std::to_string(step + 1) + " can't be applied again: " + next.error;
            return {};
        }
        image = std::move(next.image);
    }
    if (at < s.undo_snapshots.size()) s.undo_snapshots[at] = image;
    return image;
}

} // namespace

void push_step(LiveImageSession& session, const nlohmann::json& step, const cv::Mat& before) {
    session.undo_stack.push_back(step);
    session.undo_snapshots.push_back(before);
    session.operation_history.push_back(step);
    if (session.undo_stack.size() > kMaxHistorySnapshots) {
        session.undo_stack.erase(session.undo_stack.begin());
        session.undo_snapshots.erase(session.undo_snapshots.begin());
    }
    hold_latest(session.undo_snapshots);
}

std::shared_ptr<LiveImageSessionStore::Entry> LiveImageSessionStore::find(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(m_mutex);
    for (const auto& entry : m_sessions) {
        if (entry->session.session_id != session_id) continue;
        entry->last_accessed = std::chrono::steady_clock::now();
        return entry;
    }
    return nullptr;
}

bool LiveImageSessionStore::has_session_of(const std::filesystem::path& run_dir) {
    return !sessions_of(run_dir).empty();
}

std::vector<std::string> LiveImageSessionStore::sessions_of(const std::filesystem::path& run_dir) {
    std::vector<std::string> ids;
    std::lock_guard<std::mutex> lock(m_mutex);
    for (const auto& entry : m_sessions)
        if (entry->session.run_dir == run_dir) ids.push_back(entry->session.session_id);
    return ids;
}

std::vector<std::string> LiveImageSessionStore::unsaved() {
    std::vector<std::string> ids;
    std::lock_guard<std::mutex> lock(m_mutex);
    for (const auto& entry : m_sessions)
        if (entry->session.copy_outdated) ids.push_back(entry->session.session_id);
    return ids;
}

std::string LiveImageSessionStore::generate_uuid() const {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint32_t> dist(0, 0xFFFFFFFF);

    auto hex = [&](uint32_t v) {
        std::ostringstream ss;
        ss << std::hex << std::setfill('0') << std::setw(8) << v;
        return ss.str();
    };

    return hex(dist(gen)) + "-" + hex(dist(gen)) + "-" +
           hex(dist(gen)) + "-" + hex(dist(gen));
}

std::string LiveImageSessionStore::create(const std::string& run_id, cv::Mat fits) {
    return create(run_id, fits, fits);
}

std::string LiveImageSessionStore::create(const std::string& run_id, cv::Mat original, cv::Mat current,
                                          const std::function<void(LiveImageSession&)>& fill) {
    // Not copied: no operation writes into the picture it is given.
    auto entry = std::make_shared<Entry>();
    auto& session = entry->session;
    session.session_id = generate_uuid();
    session.run_id = run_id;
    session.original_fits = std::move(original);
    session.current_fits = std::move(current);
    session.created_at = std::chrono::steady_clock::now();
    entry->last_accessed = session.created_at;
    // Whole before anyone can find it.
    if (fill) fill(session);
    const std::string id = session.session_id;

    std::lock_guard<std::mutex> lock(m_mutex);
    m_sessions.push_back(std::move(entry));
    return id;
}

void LiveImageSessionStore::close(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(m_mutex);
    std::erase_if(m_sessions, [&](const auto& entry) { return entry->session.session_id == session_id; });
}

void LiveImageSessionStore::evict_expired(int max_age_seconds, size_t max_sessions) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto now = std::chrono::steady_clock::now();
    // Steps that could not be saved are nowhere else: such a session stays, however old it is.
    const auto may_go = [](const std::shared_ptr<Entry>& entry) { return !entry->session.copy_outdated; };
    std::erase_if(m_sessions, [&](const auto& entry) {
        return may_go(entry) && now - entry->last_accessed > std::chrono::seconds(max_age_seconds);
    });
    // Beyond the limit those go that were not used for longest.
    std::stable_sort(m_sessions.begin(), m_sessions.end(),
                     [](const auto& a, const auto& b) { return a->last_accessed > b->last_accessed; });
    for (size_t at = m_sessions.size(); at > 0 && m_sessions.size() > max_sessions; --at)
        if (may_go(m_sessions[at - 1])) m_sessions.erase(m_sessions.begin() + static_cast<std::ptrdiff_t>(at - 1));
}

bool LiveImageSessionStore::with_session(const std::string& session_id,
                                         const std::function<void(LiveImageSession&)>& fn) {
    const auto entry = find(session_id);
    if (!entry) return false;
    std::lock_guard<std::mutex> lock(entry->mutex);
    fn(entry->session);
    return true;
}

ImageOpResult LiveImageSessionStore::apply_operation(const std::string& session_id,
                                                      const nlohmann::json& op) {
    ImageOpResult result;
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            const cv::Mat before = s->current_fits;
            result = apply_image_op_fits(s->current_fits, op);
            if (result.success) {
                if (op.value("type", "") == "reset") {
                    s->current_fits = s->original_fits;
                    s->undo_stack.clear();
                    s->redo_stack.clear();
                    s->undo_snapshots.clear();
                    s->redo_snapshots.clear();
                    s->operation_history.clear();
                    s->edit_history.clear();
                    s->chat_history = nlohmann::json::array();
                    s->adjust_count = 0;
                    s->adjust_base_size = 0;
                    s->last_adjust_step = nullptr;
                    s->last_repeat_operation = nullptr;
                } else {
                    s->current_fits = std::move(result.image);
                    nlohmann::json stack_entry = op;
                    stack_entry["source"] = op.value("source", std::string("chat"));
                    push_step(*s, stack_entry, before);
                    s->redo_stack.clear();
                    s->redo_snapshots.clear();
                    s->edit_history.push_back({{"action", "apply"}, {"operation", stack_entry}});
                    s->last_repeat_operation = op;
                }
            }
            return result;
        }
    }
    result.error = "session not found";
    return result;
}

ImageOpResult LiveImageSessionStore::apply_preset(const std::string& session_id,
                                                   const nlohmann::json& operations) {
    ImageOpResult result;
    if (!operations.is_array()) {
        result.error = "preset operations must be an array";
        return result;
    }
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        const cv::Mat original_current = s->current_fits;
        const auto original_undo = s->undo_stack;
        const auto original_redo = s->redo_stack;
        const auto original_undo_snapshots = s->undo_snapshots;
        const auto original_redo_snapshots = s->redo_snapshots;
        const auto original_operation_history = s->operation_history;
        const auto original_edit_history = s->edit_history;
        const auto original_last_repeat = s->last_repeat_operation;
        const auto original_last_adjust = s->last_adjust_step;
        const int original_adjust_count = s->adjust_count;
        const size_t original_adjust_base = s->adjust_base_size;
        for (const auto& raw_op : operations) {
            if (!raw_op.is_object() || !raw_op.contains("type")) continue;
            nlohmann::json op = raw_op;
            op["source"] = "preset";
            const cv::Mat before = s->current_fits;
            auto op_result = apply_image_op_fits(s->current_fits, op);
            if (!op_result.success) {
                s->current_fits = original_current;
                s->undo_stack = original_undo;
                s->redo_stack = original_redo;
                s->undo_snapshots = original_undo_snapshots;
                s->redo_snapshots = original_redo_snapshots;
                s->operation_history = original_operation_history;
                s->edit_history = original_edit_history;
                s->last_repeat_operation = original_last_repeat;
                s->last_adjust_step = original_last_adjust;
                s->adjust_count = original_adjust_count;
                s->adjust_base_size = original_adjust_base;
                result.error = op_result.error;
                return result;
            }
            s->current_fits = std::move(op_result.image);
            push_step(*s, op, before);
            s->edit_history.push_back({{"action", "apply"}, {"operation", op}});
            s->last_repeat_operation = op;
        }
        s->redo_stack.clear();
        s->redo_snapshots.clear();
        result.image = s->current_fits;
        result.success = true;
        return result;
    }
    result.error = "session not found";
    return result;
}

ImageOpResult LiveImageSessionStore::repeat_operation(const std::string& session_id) {
    ImageOpResult result;
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        if (s->last_repeat_operation.is_null() || s->last_repeat_operation.empty()) {
            result.error = "no repeatable operation set";
            return result;
        }
        result = apply_image_op_fits(s->current_fits, s->last_repeat_operation);
        if (!result.success) return result;
        const cv::Mat before = s->current_fits;
        s->current_fits = std::move(result.image);
        result.image = s->current_fits;
        nlohmann::json stack_entry = s->last_repeat_operation;
        stack_entry["source"] = "repeat";
        push_step(*s, stack_entry, before);
        s->redo_stack.clear();
        s->redo_snapshots.clear();
        s->edit_history.push_back({{"action", "apply"}, {"operation", stack_entry}});
        return result;
    }
    result.error = "session not found";
    return result;
}

ImageOpResult LiveImageSessionStore::apply_adjust(const std::string& session_id,
                                                   const std::string& direction) {
    ImageOpResult result;
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            if (s->last_adjust_step.is_null() || s->last_adjust_step.empty()) {
                result.error = "no adjust step set";
                return result;
            }
            if (direction != "increase" && direction != "decrease") {
                result.error = "invalid adjust direction";
                return result;
            }
            const int new_count = direction == "increase"
                ? std::min(20, s->adjust_count + 1)
                : std::max(0, s->adjust_count - 1);
            // The state before the first adjusted step is among the snapshots, unless it is the present one.
            const size_t dropped = s->operation_history.size() - s->undo_stack.size();
            if (s->adjust_base_size < dropped) { result.error = "missing undo snapshot"; return result; }
            const size_t base = std::min(s->adjust_base_size - dropped, s->undo_stack.size());
            cv::Mat rebuilt = s->current_fits;
            if (base < s->undo_stack.size()) {
                rebuilt = state_before(*s, base, result.error);
                if (rebuilt.empty()) return result;
            }
            std::vector<cv::Mat> befores;
            for (int i = 0; i < new_count; ++i) {
                auto op_result = apply_image_op_fits(rebuilt, s->last_adjust_step);
                if (!op_result.success) { result.error = op_result.error; return result; }
                befores.push_back(rebuilt);
                rebuilt = std::move(op_result.image);
            }
            s->undo_stack.resize(base);
            s->undo_snapshots.resize(base);
            while (s->operation_history.size() > dropped + base) s->operation_history.erase(s->operation_history.size() - 1);
            nlohmann::json stack_entry = s->last_adjust_step;
            stack_entry["source"] = "adjust";
            for (const auto& before : befores) push_step(*s, stack_entry, before);
            s->current_fits = rebuilt;
            s->redo_stack.clear();
            s->redo_snapshots.clear();
            s->adjust_count = new_count;
            s->edit_history.push_back({{"action", "adjust"}, {"direction", direction},
                                       {"operation", s->last_adjust_step}});
            result.image = s->current_fits;
            result.success = true;
            return result;
        }
    }
    result.error = "session not found";
    return result;
}

UndoRedoResult LiveImageSessionStore::undo(const std::string& session_id) {
    UndoRedoResult result;
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            result.can_undo = !s->undo_stack.empty();
            result.can_redo = !s->redo_stack.empty();
            if (s->undo_stack.empty()) {
                result.image = s->current_fits;
                return result;
            }
            nlohmann::json entry = s->undo_stack.back();
            cv::Mat before = state_before(*s, s->undo_stack.size() - 1, result.error);
            if (before.empty()) return result;
            cv::Mat after = s->current_fits;
            s->undo_stack.pop_back();
            s->undo_snapshots.pop_back();
            s->current_fits = before;
            s->redo_stack.push_back(entry);
            s->redo_snapshots.push_back(std::move(after));
            hold_latest(s->redo_snapshots);
            hold_latest(s->undo_snapshots);
            s->operation_history.erase(s->operation_history.size() - 1);
            s->edit_history.push_back({{"action", "undo"}, {"operation", entry}});
            if (entry.value("source", "") == "adjust")
                s->adjust_count = std::max(0, s->adjust_count - 1);

            result.image = s->current_fits;
            result.summary = "Ruckgangig";
            result.can_undo = !s->undo_stack.empty();
            result.can_redo = true;
            result.count = static_cast<int>(s->undo_stack.size());
            return result;
        }
    }
    result.summary = "session not found";
    return result;
}

UndoRedoResult LiveImageSessionStore::redo(const std::string& session_id) {
    UndoRedoResult result;
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            result.can_undo = !s->undo_stack.empty();
            result.can_redo = !s->redo_stack.empty();
            if (s->redo_stack.empty()) {
                result.image = s->current_fits;
                return result;
            }
            nlohmann::json entry = s->redo_stack.back();
            cv::Mat before = s->current_fits;
            cv::Mat after = s->redo_snapshots.back();
            if (after.empty()) {
                auto again = apply_image_op_fits(before, entry);
                if (!again.success) {
                    result.error = "the step can't be applied again: " + again.error;
                    return result;
                }
                after = std::move(again.image);
            }
            s->redo_stack.pop_back();
            s->redo_snapshots.pop_back();
            push_step(*s, entry, before);
            s->current_fits = after;
            s->edit_history.push_back({{"action", "redo"}, {"operation", entry}});
            if (entry.value("source", "") == "adjust") ++s->adjust_count;

            result.image = s->current_fits;
            result.summary = "Wiederhergestellt";
            result.can_undo = true;
            result.can_redo = !s->redo_stack.empty();
            result.count = static_cast<int>(s->redo_stack.size());
            return result;
        }
    }
    result.summary = "session not found";
    return result;
}

cv::Mat LiveImageSessionStore::reset(const std::string& session_id) {
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            s->current_fits = s->original_fits;
            s->undo_stack.clear();
            s->redo_stack.clear();
            s->undo_snapshots.clear();
            s->redo_snapshots.clear();
            s->adjust_count = 0;
            s->operation_history.clear();
            s->edit_history.clear();
            s->chat_history = nlohmann::json::array();
            s->last_adjust_step = nullptr;
            s->last_repeat_operation = nullptr;
            s->adjust_base_size = 0;
            return s->current_fits;
        }
    }
    return {};
}

void LiveImageSessionStore::set_adjust_step(const std::string& session_id,
                                             const nlohmann::json& step) {
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            s->last_adjust_step = step;
            s->adjust_count = 0;
            s->adjust_base_size = s->operation_history.size();
            return;
        }
    }
}

void LiveImageSessionStore::append_chat(const std::string& session_id,
                                         const std::string& role,
                                         const std::string& content,
                                         const nlohmann::json& operations) {
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            nlohmann::json msg = {
                {"role", role},
                {"content", content}
            };
            if (operations.is_array() && !operations.empty()) {
                msg["operations"] = operations;
            }
            s->chat_history.push_back(msg);
            return;
        }
    }
}

nlohmann::json LiveImageSessionStore::get_chat_history(const std::string& session_id) {
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            return s->chat_history;
        }
    }
    return nlohmann::json::array();
}

nlohmann::json LiveImageSessionStore::get_operation_history(const std::string& session_id) {
    if (const auto entry = find(session_id)) {
        std::lock_guard<std::mutex> lock(entry->mutex);
        auto* const s = &entry->session;
        {
            return s->operation_history;
        }
    }
    return nlohmann::json::array();
}

} // namespace tile_compile::pi
