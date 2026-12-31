#pragma once
// The files of the Live Editor: which FITS file of a run is its result, and writing so that a file is either the old one
// or the whole new one, never half of it.
#include <filesystem>
#include <functional>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace tile_compile::pi {

/// A new version of a file, written beside it. commit() puts it in the place of the old one in one step; without it the
/// new version is removed and the old file stays as it is.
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

/// Replaces `target` by `bytes`. Throws std::runtime_error when not all of them could be written.
void replace_file(const std::filesystem::path& target, const std::string& bytes);

/// Writes linear BGR or single-channel float data as a FITS file (R, G, B planes) to `path`, closes it and compares what
/// is there with the data. Throws std::runtime_error with the reason.
void write_verified_fits(const cv::Mat& img, const std::filesystem::path& path);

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
