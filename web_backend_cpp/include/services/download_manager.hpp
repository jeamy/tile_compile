#pragma once
#include <filesystem>
#include <string>
#include <functional>
#include <cstdint>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

/// CA bundle for libcurl where its build has no usable default (CURL_CA_BUNDLE, a bundle next to
/// the executable, known locations on macOS and Windows); empty when libcurl's own default applies.
std::string find_ca_bundle();

/// The mirror's address in the page SourceForge shows before a download, `fallback` when there is none over https.
std::string sourceforge_mirror_url(const std::string& html, const std::string& fallback);

/// @brief User-facing network download policy.
/// @details Configures timeout, retry count, backoff, resume behavior, and user agent for
/// tool/catalog downloads started by backend routes.
struct DownloadOptions {
    long timeout_s{120};
    int retry_count{2};
    double retry_backoff_s{1.5};
    bool resume{true};
    std::string user_agent{"Mozilla/5.0 (compatible; TileCompileGUI/1.0)"};
    long max_redirects{20};
};

/// @brief Final outcome and transfer metadata for a download attempt sequence.
struct DownloadResult {
    bool ok{false};
    fs::path dest_path;
    std::string error;
    int attempts{0};
    std::uintmax_t bytes_written{0};
    std::uintmax_t bytes_total{0};
    long status_code{0};
    bool resumed{false};
};

/// @brief Callback checked periodically to stop a download cooperatively.
using DownloadShouldCancel = std::function<bool()>;
/// @brief Callback receiving transferred and total byte counts.
using DownloadProgressCallback = std::function<void(std::uintmax_t, std::uintmax_t)>;
/// @brief Callback receiving structured state changes for job data overlays.
using DownloadStateCallback = std::function<void(const nlohmann::json&)>;

/// @brief Downloads a URL to disk with retry, resume, progress, and cancellation support.
/// @details Follows redirects to https alone. A partial file that turns out to be complete is taken as it is; one the
/// server can't continue is emptied, and the next attempt begins anew.
DownloadResult download_file_with_retry(const std::string& url,
                                        const fs::path& dest,
                                        const DownloadOptions& options,
                                        DownloadShouldCancel should_cancel = {},
                                        DownloadProgressCallback on_progress = {},
                                        DownloadStateCallback on_state = {});
