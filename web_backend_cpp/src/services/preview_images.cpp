#include "services/preview_images.hpp"

#include "sha256_hex.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace tile_compile::web {

namespace {
constexpr std::array<int, 4> kSteps = {480, 960, 1600, 2400};
constexpr int kQuality = 88;
// Part of each key: to be raised when the same file gives another picture.
const std::string kVersion = "1\n";
}  // namespace

std::optional<int> preview_step(long long wanted) {
    if (wanted < 1) return std::nullopt;
    for (const int step : kSteps)
        if (wanted <= step) return step;
    return kSteps.back();
}

std::optional<int> preview_step_of(const crow::request& req) {
    const char* text = req.url_params.get("edge");
    if (!text) return 0;
    long long wanted = 0;
    const auto [end, error] = std::from_chars(text, text + std::strlen(text), wanted);
    if (error != std::errc() || *end != '\0') return std::nullopt;
    return preview_step(wanted);
}

std::optional<int> preview_step_of(const json& body) {
    if (!body.is_object() || !body.contains("edge") || body["edge"].is_null()) return 0;
    if (!body["edge"].is_number_integer()) return std::nullopt;
    return preview_step(body["edge"].get<long long>());
}

cv::Mat shrink_to(const cv::Mat& image, int edge) {
    const int longest = std::max(image.rows, image.cols);
    if (edge <= 0 || longest <= edge) return image;
    const double scale = static_cast<double>(edge) / longest;
    cv::Mat out;
    cv::resize(image, out, cv::Size(std::max(1, static_cast<int>(std::lround(image.cols * scale))), std::max(1, static_cast<int>(std::lround(image.rows * scale)))), 0, 0,
               cv::INTER_AREA);
    return out;
}

PreviewImage make_preview_image(const cv::Mat& bgr8, int edge) {
    const cv::Mat small = shrink_to(bgr8, edge);
    std::vector<unsigned char> bytes;
    if (small.empty() || !cv::imencode(".jpg", small, bytes, {cv::IMWRITE_JPEG_QUALITY, kQuality})) throw std::runtime_error("JPEG encoding failed");
    return {std::string(bytes.begin(), bytes.end()), {{"width", small.cols}, {"height", small.rows}, {"full_width", bgr8.cols}, {"full_height", bgr8.rows}}};
}

std::string file_mark(const fs::path& path) {
    return path.string() + ":" + std::to_string(fs::file_size(path)) + ":" + std::to_string(static_cast<long long>(fs::last_write_time(path).time_since_epoch().count())) + "\n";
}

PreviewCache::PreviewCache(fs::path dir, std::uint64_t memory_bytes, std::uint64_t disk_bytes)
    : _dir(std::move(dir)), _memory_limit(memory_bytes), _disk_limit(disk_bytes) {
    std::error_code ec;
    if (_disk_limit == 0) {
        fs::remove_all(_dir, ec);
        return;
    }
    fs::create_directories(_dir, ec);
    std::vector<std::pair<fs::file_time_type, std::string>> found;
    for (auto at = fs::recursive_directory_iterator(_dir, ec); !ec && at != fs::recursive_directory_iterator(); at.increment(ec)) {
        std::error_code file_ec;
        if (!at->is_regular_file(file_ec)) continue;
        if (at->path().extension() == ".tmp") {
            fs::remove(at->path(), file_ec);
            continue;
        }
        found.emplace_back(fs::last_write_time(at->path(), file_ec), at->path().lexically_relative(_dir).generic_string());
    }
    std::sort(found.begin(), found.end());
    for (const auto& [time, name] : found) {
        const auto bytes = fs::file_size(_dir / name, ec);
        if (ec) continue;
        _files[name] = {bytes, ++_clock};
        _disk += bytes;
    }
}

std::string PreviewCache::etag_of(const std::string& key) { return "\"" + sha256_hex(kVersion + key).substr(0, 32) + "\""; }

std::string PreviewCache::group_of(const fs::path& run_dir) {
    std::error_code ec;
    const auto real = fs::weakly_canonical(run_dir, ec);
    return sha256_hex((ec ? run_dir : real).string()).substr(0, 16);
}

void PreviewCache::hold_locked(const std::string& name, const std::string& group, const std::shared_ptr<const PreviewImage>& image) {
    if (image->jpeg.size() > _memory_limit || _held.count(name)) return;
    _order.push_front(name);
    _held[name] = {image, group, _order.begin()};
    _memory += image->jpeg.size();
    while (_memory > _memory_limit) {
        const auto last = _held.find(_order.back());
        _memory -= last->second.image->jpeg.size();
        _held.erase(last);
        _order.pop_back();
    }
}

/// A file holds one line of JSON, then the picture.
std::shared_ptr<const PreviewImage> PreviewCache::read(const std::string& file) {
    {
        std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _files.find(file);
        if (it == _files.end()) return nullptr;
        it->second.used = ++_clock;
    }
    std::ifstream in(_dir / file, std::ios::binary);
    std::string line;
    if (!in || !std::getline(in, line)) return nullptr;
    auto about = json::parse(line, nullptr, false);
    std::string jpeg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!about.is_object() || about.value("bytes", std::size_t{0}) != jpeg.size() || jpeg.empty()) return nullptr;
    about.erase("bytes");
    std::error_code ec;
    fs::last_write_time(_dir / file, fs::file_time_type::clock::now(), ec);
    return std::make_shared<const PreviewImage>(PreviewImage{std::move(jpeg), std::move(about)});
}

void PreviewCache::write(const std::string& file, const PreviewImage& image) {
    json about = image.about;
    about["bytes"] = image.jpeg.size();
    const std::string text = about.dump(-1, ' ', false, json::error_handler_t::replace) + "\n" + image.jpeg;
    const fs::path path = _dir / file, temp = path.string() + ".tmp";
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        out << text;
        out.close();
        if (!out) {
            fs::remove(temp, ec);  // a full disk: the picture is made again next time
            return;
        }
    }
    fs::rename(temp, path, ec);
    if (ec) {
        fs::remove(temp, ec);
        return;
    }
    std::lock_guard<std::mutex> lock(_mutex);
    auto& entry = _files[file];
    _disk += text.size() - entry.bytes;
    entry = {text.size(), ++_clock};
    while (_disk > _disk_limit && !_files.empty()) {
        const auto oldest = std::min_element(_files.begin(), _files.end(), [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
        fs::remove(_dir / oldest->first, ec);
        _disk -= oldest->second.bytes;
        _files.erase(oldest);
    }
}

std::shared_ptr<const PreviewImage> PreviewCache::get(const fs::path& run_dir, const std::string& key, bool keep_on_disk, const std::function<PreviewImage()>& make) {
    const std::string name = etag_of(key).substr(1, 32), group = group_of(run_dir), file = group + "/" + name;
    std::promise<std::shared_ptr<const PreviewImage>> promise;
    Made other;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (const auto it = _held.find(name); it != _held.end()) {
            _order.splice(_order.begin(), _order, it->second.place);
            return it->second.image;
        }
        if (const auto it = _making.find(name); it != _making.end()) other = it->second;
        else _making[name] = promise.get_future().share();
    }
    if (other.valid()) return other.get();
    try {
        const bool disk = keep_on_disk && _disk_limit > 0;
        auto image = disk ? read(file) : nullptr;
        if (!image) {
            _slots.acquire();
            try {
                image = std::make_shared<const PreviewImage>(make());
            } catch (...) {
                _slots.release();
                throw;
            }
            _slots.release();
            if (disk) write(file, *image);
        }
        {
            std::lock_guard<std::mutex> lock(_mutex);
            hold_locked(name, group, image);
            _making.erase(name);
        }
        promise.set_value(image);
        return image;
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(_mutex);
            _making.erase(name);
        }
        promise.set_exception(std::current_exception());
        throw;
    }
}

crow::response PreviewCache::respond(const crow::request& req, const fs::path& run_dir, const std::string& key, bool keep_on_disk, const std::function<PreviewImage()>& make) {
    const std::string etag = etag_of(key);
    crow::response res(200);
    res.set_header("ETag", etag);
    // The browser keeps it, and asks each time whether it is still the same.
    res.set_header("Cache-Control", "private, no-cache");
    if (req.get_header_value("If-None-Match").find(etag) != std::string::npos) {
        res.code = 304;
        return res;
    }
    const auto image = get(run_dir, key, keep_on_disk, make);
    res.set_header("Content-Type", "image/jpeg");
    res.set_header("X-Preview", image->about.dump(-1, ' ', true, json::error_handler_t::replace));
    res.body = image->jpeg;
    return res;
}

void PreviewCache::forget(const fs::path& run_dir) {
    const std::string group = group_of(run_dir);
    std::lock_guard<std::mutex> lock(_mutex);
    for (auto it = _held.begin(); it != _held.end();) {
        if (it->second.group != group) {
            ++it;
            continue;
        }
        _memory -= it->second.image->jpeg.size();
        _order.erase(it->second.place);
        it = _held.erase(it);
    }
    for (auto it = _files.lower_bound(group + "/"); it != _files.end() && it->first.rfind(group + "/", 0) == 0; it = _files.erase(it)) _disk -= it->second.bytes;
    std::error_code ec;
    fs::remove_all(_dir / group, ec);
}

}  // namespace tile_compile::web
