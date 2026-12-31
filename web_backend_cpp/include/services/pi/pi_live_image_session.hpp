#pragma once
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <atomic>
#include <string>
#include <vector>
#include <mutex>
#include <memory>
#include <chrono>
#include <functional>
#include "pi_image_ops.hpp"
#include "pi_live_image_files.hpp"

namespace tile_compile::pi {

struct LiveImageSession {
    std::string session_id;
    std::string run_id;
    std::filesystem::path run_dir;
    // The run's result as it was opened.
    FileMark result;
    // What original_fits was read from: the result, or the older working copy that was chosen to go on with.
    FileMark source;
    // Set when that choice was made. The steps from before are part of the picture; "operations" names them.
    nlohmann::json kept = nullptr;
    // The version both files on the disk have, as far as this session knows. `list_id` and `copy_id` are what was found
    // there: other values by now mean that someone else has written.
    long revision = 0;
    std::string list_id;
    std::string copy_id;
    // The working copy that is there is to stay under another name before it is replaced.
    bool keep_old_copy = false;
    // current_fits is not in outputs/live_edit.fits: a write failed, or it is still to come.
    std::atomic<bool> copy_outdated = false;
    // original_fits and current_fits hold linear float data (CV_32F, BGR,
    // values in [0,1]) derived from the source FITS. All image operations are
    // applied to this data; the 8-bit preview JPEG is rendered on demand.
    cv::Mat original_fits;
    cv::Mat current_fits;
    // The latest steps, as many as there are snapshots of; operation_history has them all.
    std::vector<nlohmann::json> undo_stack;
    std::vector<nlohmann::json> redo_stack;
    // Exact pixel states: one pre-operation snapshot per undo entry and one
    // post-operation snapshot per redo entry. This is required for lossy or
    // non-invertible operations such as threshold, crop and denoise. Only the
    // latest kHeldStates are held; an empty one is made anew when it is needed.
    std::vector<cv::Mat> undo_snapshots;
    std::vector<cv::Mat> redo_snapshots;
    nlohmann::json chat_history = nlohmann::json::array();
    nlohmann::json operation_history = nlohmann::json::array();
    // Complete editing timeline, including undo/redo actions. This is kept
    // separate from operation_history, which represents only the active stack
    // used to reconstruct the current image.
    nlohmann::json edit_history = nlohmann::json::array();
    nlohmann::json last_adjust_step;
    nlohmann::json last_repeat_operation;
    int adjust_count = 0;
    // Steps in operation_history before the first adjusted one.
    size_t adjust_base_size = 0;
    std::chrono::steady_clock::time_point created_at;
};

// So many states are kept to go back to. Older steps can't be taken back one by one; they stay in operation_history,
// from which the picture can be made anew.
inline constexpr size_t kMaxHistorySnapshots = 100;
// Of these, so many pictures are held for undo and as many for redo: 175 MB each at 14.5 megapixels.
inline constexpr size_t kHeldStates = 6;
// Notes a step that led from `before` to the present picture.
void push_step(LiveImageSession& session, const nlohmann::json& step, const cv::Mat& before);

struct UndoRedoResult {
    cv::Mat image;
    // Why there is no image, although there was a step.
    std::string error;
    std::string summary;
    bool can_undo = false;
    bool can_redo = false;
    int count = 0;
};

class LiveImageSessionStore {
public:
    std::string create(const std::string& run_id, cv::Mat image);
    // `fill` completes the session before anyone else can reach it.
    std::string create(const std::string& run_id, cv::Mat original, cv::Mat current,
                       const std::function<void(LiveImageSession&)>& fill = {});
    void close(const std::string& session_id);
    // Whether a session of this run directory is open.
    bool has_session_of(const std::filesystem::path& run_dir);
    std::vector<std::string> sessions_of(const std::filesystem::path& run_dir);
    // The sessions with steps that could not be saved.
    std::vector<std::string> unsaved();
    // Drops sessions unused for so long, and beyond so many; never one with steps that could not be saved.
    void evict_expired(int max_age_seconds = 1800, size_t max_sessions = 5);

    bool with_session(const std::string& session_id,
                      const std::function<void(LiveImageSession&)>& fn);

    ImageOpResult apply_operation(const std::string& session_id,
                                  const nlohmann::json& op);
    ImageOpResult apply_preset(const std::string& session_id,
                               const nlohmann::json& operations);
    ImageOpResult apply_adjust(const std::string& session_id,
                               const std::string& direction);
    ImageOpResult repeat_operation(const std::string& session_id);
    UndoRedoResult undo(const std::string& session_id);
    UndoRedoResult redo(const std::string& session_id);
    cv::Mat reset(const std::string& session_id);

    void set_adjust_step(const std::string& session_id,
                         const nlohmann::json& step);
    void append_chat(const std::string& session_id,
                     const std::string& role, const std::string& content,
                     const nlohmann::json& operations = nullptr);
    nlohmann::json get_chat_history(const std::string& session_id);
    nlohmann::json get_operation_history(const std::string& session_id);

private:
    // Operations on a large picture take seconds: each session has its own lock, and m_mutex is held for the list alone.
    // `session_id` and `run_dir` stay as they were when the session was put into the list.
    struct Entry {
        std::mutex mutex;
        LiveImageSession session;
        std::chrono::steady_clock::time_point last_accessed; // with m_mutex
    };
    std::shared_ptr<Entry> find(const std::string& session_id);
    std::mutex m_mutex;
    std::vector<std::shared_ptr<Entry>> m_sessions;
    std::string generate_uuid() const;
};

} // namespace tile_compile::pi
