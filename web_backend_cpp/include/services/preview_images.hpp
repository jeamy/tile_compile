#pragma once
// Pictures in the size a screen needs (docs/api/v4_previews_de.md). Made once for each state of a file, kept in memory and
// in a folder of the backend, both bounded; never in a run's folder. Each has an ETag, so a phone loads none twice.
#include <crow.h>
#include <opencv2/core.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace tile_compile::web {

/// The longest edge of a picture: 480, 960, 1600 or 2400. Any wish is rounded up to one of them, so that few pictures serve all.
std::optional<int> preview_step(long long wanted);
/// The step asked for with `edge=` in the query; 0 if none is. Nothing for a value that is no size.
std::optional<int> preview_step_of(const crow::request& req);
/// As before, with "edge" in a JSON body.
std::optional<int> preview_step_of(const nlohmann::json& body);

/// Reduced to `edge`, never enlarged.
cv::Mat shrink_to(const cv::Mat& image, int edge);
/// An 8-bit BGR picture as JPEG, `about` with its size and that of the original.
struct PreviewImage {
    std::string jpeg;
    nlohmann::json about = nlohmann::json::object();
};
PreviewImage make_preview_image(const cv::Mat& bgr8, int edge);

/// Path, size and time of a file: another content has another mark.
std::string file_mark(const std::filesystem::path& path);

/// A picture that can't be made, with the answer the route gives for it.
struct PreviewFailed : std::runtime_error {
    PreviewFailed(int http_status, std::string error_code, const std::string& message)
        : std::runtime_error(message), status(http_status), code(std::move(error_code)) {}
    int status;
    std::string code;
};

class PreviewCache {
public:
    /// @param dir Kept there up to `disk_bytes`; 0 keeps pictures in memory only.
    PreviewCache(std::filesystem::path dir, std::uint64_t memory_bytes, std::uint64_t disk_bytes);

    static std::string etag_of(const std::string& key);

    /// The picture of `key`, made by `make` if it isn't there. Asked for twice at a time it is made once.
    std::shared_ptr<const PreviewImage> get(const std::filesystem::path& run_dir, const std::string& key, bool keep_on_disk,
                                            const std::function<PreviewImage()>& make);

    /// The answer to a request for the picture of `key`: 304 if the client has it already. Throws what `make` throws.
    crow::response respond(const crow::request& req, const std::filesystem::path& run_dir, const std::string& key, bool keep_on_disk,
                           const std::function<PreviewImage()>& make);

    /// Forgets the pictures of a run that was deleted.
    void forget(const std::filesystem::path& run_dir);

private:
    struct Held {
        std::shared_ptr<const PreviewImage> image;
        std::string group;
        std::list<std::string>::iterator place;
    };
    struct OnDisk {
        std::uint64_t bytes{0};
        std::uint64_t used{0};
    };
    using Made = std::shared_future<std::shared_ptr<const PreviewImage>>;

    static std::string group_of(const std::filesystem::path& run_dir);
    void hold_locked(const std::string& name, const std::string& group, const std::shared_ptr<const PreviewImage>& image);
    std::shared_ptr<const PreviewImage> read(const std::string& file);
    void write(const std::string& file, const PreviewImage& image);

    std::filesystem::path _dir;
    std::uint64_t _memory_limit, _disk_limit;
    std::mutex _mutex;
    std::list<std::string> _order;  ///< of what is held, the latest used first
    std::map<std::string, Held> _held;
    std::uint64_t _memory{0};
    std::map<std::string, Made> _making;
    std::map<std::string, OnDisk> _files;  ///< by "<group>/<name>"
    std::uint64_t _disk{0}, _clock{0};
    std::counting_semaphore<8> _slots{2};  ///< a full picture takes hundreds of MB while it is read
};

}  // namespace tile_compile::web
