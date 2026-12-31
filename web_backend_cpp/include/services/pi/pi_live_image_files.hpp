#pragma once
// The files of the Live Editor: which FITS file of a run is its result, and writing so that a file is either the old one
// or the whole new one, never half of it.
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace tile_compile::pi {

/// A new version of a file, written beside it. commit() puts it in the place of the old one in one step; without it the
/// new version is removed and the old file stays as it is. commit() first has the disk take the bytes in, so that no loss
/// of power leaves a name without its content.
class ReplacementFile {
public:
    explicit ReplacementFile(std::filesystem::path target);
    ~ReplacementFile();
    ReplacementFile(const ReplacementFile&) = delete;
    ReplacementFile& operator=(const ReplacementFile&) = delete;

    /// Where the new version is written. Its name ends in none of the suffixes a run's files are listed by.
    const std::filesystem::path& path() const { return m_path; }
    const std::filesystem::path& target() const { return m_target; }
    void commit();

private:
    std::filesystem::path m_target;
    std::filesystem::path m_path;
    bool m_done = false;
};

/// Which version of the working copy this is. The list of steps carries the same id: two that differ don't belong together.
struct CopyMark {
    long revision = 0;
    std::string id;     ///< Random; empty in files of versions that wrote none.
    std::string source; ///< SHA-256 of the file the steps were made on.
};

/// A file as it was when it was read: what the steps of the editor were made on.
struct FileMark {
    std::string file; ///< Relative to the run directory, with forward slashes.
    std::uintmax_t size = 0;
    std::int64_t modified = 0; ///< Nanoseconds since 1970.
    std::string sha256;

    /// The content counts: a copied run has other times.
    bool same_content(const FileMark& other) const { return !sha256.empty() && sha256 == other.sha256 && size == other.size; }
    nlohmann::json to_json() const;
    static FileMark from_json(const nlohmann::json& value);
};

/// Reads the whole file. Throws std::runtime_error when it can't be read or is written to meanwhile.
FileMark mark_file(const std::filesystem::path& run_dir, const std::string& file);
/// Whether size and time are still those of `mark`. Cheap; a file that is gone is not unchanged.
bool is_unchanged(const std::filesystem::path& run_dir, const FileMark& mark);

/// The mark of a working copy, with an empty id when it has none. nullopt when the file can't be read as FITS.
std::optional<CopyMark> read_copy_mark(const std::filesystem::path& path);

/// Keeps the file under another name beside it, which no list of a run's pictures shows, and returns that name. The file
/// itself stays until it is replaced. Throws std::runtime_error.
std::string set_aside(const std::filesystem::path& path);

struct KeptCopy {
    std::string name;
    std::uintmax_t bytes = 0;
    std::int64_t modified = 0; ///< Seconds since 1970.
};
/// What set_aside kept in `dir`, the oldest first. Nothing removes these by itself.
std::vector<KeptCopy> kept_copies(const std::filesystem::path& dir);

/// Memory the system can still give, in bytes. nullopt where that isn't known.
std::optional<std::uintmax_t> available_memory();

/// Removes what a process that ended while writing left beside `target_prefix`…: files only ReplacementFile names so,
/// of a process that is gone, or of this one where `own` says that none of them is in use.
void remove_leftovers(const std::filesystem::path& dir, const std::string& target_prefix, bool own);

/// Held while a run's working copy and steps are read or written. One lock per key; several are taken in one order.
class LiveEditLock {
public:
    explicit LiveEditLock(std::vector<std::string> keys);
    LiveEditLock(LiveEditLock&&) = default;

private:
    std::vector<std::shared_ptr<std::mutex>> m_mutexes;
    std::vector<std::unique_lock<std::mutex>> m_locks;
};

/// Replaces `target` by `bytes`. Throws std::runtime_error when not all of them could be written.
void replace_file(const std::filesystem::path& target, const std::string& bytes);

/// Writes linear BGR or single-channel float data as a FITS file (R, G, B planes) to `path`, closes it and compares what
/// is there with the data. Throws std::runtime_error with the reason.
void write_verified_fits(const cv::Mat& img, const std::filesystem::path& path, const CopyMark* mark = nullptr);

/// As write_verified_fits, beside `target` and then in its place.
void replace_fits(const cv::Mat& img, const std::filesystem::path& target);

struct RunResult {
    /// Empty when there is none to open; `code` and `message` then say why.
    std::optional<std::filesystem::path> path;
    /// Relative to the run directory, with forward slashes.
    std::string file;
    /// What named it: "events" (the run log), "checkpoint" (final_output of the reconstruction checkpoint) or "name"
    /// (nothing in the run names it; it is the file with the pipeline's own name for the furthest step).
    std::string source;
    std::string code;
    std::string message;
    std::vector<std::string> candidates;
};

/// The run's result as the run itself names it. Never guesses between files that could each be meant.
RunResult find_run_result(const std::filesystem::path& run_dir);

} // namespace tile_compile::pi
