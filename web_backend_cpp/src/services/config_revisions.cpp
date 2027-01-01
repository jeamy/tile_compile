#include "services/config_revisions.hpp"
#include "time_utils.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using json = nlohmann::json;

// now_compact_utc() bleibt lokal – anderes Format als utc_utc_now_iso()

/// @brief Implements now compact utc.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string now_compact_utc() {
    auto now = std::chrono::system_clock::now();
    auto t   = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y%m%dT%H%M%SZ");
    return oss.str();
}

/// @brief Implements run config revisions index path.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
fs::path run_config_revisions_index_path(const fs::path& run_dir) {
    return run_config_revisions_dir(run_dir) / "index.json";
}

/// @brief Reads run revision index.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json read_run_revision_index(const fs::path& run_dir) {
    const fs::path index_path = run_config_revisions_index_path(run_dir);
    std::ifstream in(index_path);
    if (!in) return json::array();
    json parsed = json::parse(in, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_array()) return json::array();
    return parsed;
}

/// @brief Writes run revision index.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool write_run_revision_index(const fs::path& run_dir, const json& index) {
    std::error_code ec;
    fs::create_directories(run_config_revisions_dir(run_dir), ec);
    std::ofstream out(run_config_revisions_index_path(run_dir), std::ios::out | std::ios::trunc);
    if (!out) return false;
    out << index.dump(2);
    return static_cast<bool>(out);
}

/// @brief Implements next run revision id.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string next_run_revision_id(const fs::path& run_dir) {
    const fs::path dir = run_config_revisions_dir(run_dir);
    const std::string stamp = now_compact_utc();
    for (int suffix = 0; suffix < 1000; ++suffix) {
        std::ostringstream oss;
        oss << "run_cfg_" << stamp;
        if (suffix > 0) oss << "_" << suffix;
        const std::string candidate = oss.str();
        if (!fs::exists(dir / (candidate + ".yaml"))) return candidate;
    }
    return "run_cfg_" + stamp + "_overflow";
}

/// @brief Implements revision from index entry.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
ConfigRevision revision_from_index_entry(const json& item, const fs::path& run_dir) {
    ConfigRevision revision;
    revision.revision_id = item.value("revision_id", std::string());
    std::string file_name = item.value("file_name", revision.revision_id + ".yaml");
    revision.path = (run_config_revisions_dir(run_dir) / file_name).string();
    revision.source = item.value("source", std::string("run_config"));
    revision.created_at = item.value("created_at", std::string());
    if (item.contains("run_id") && item["run_id"].is_string()) {
        revision.run_id = item["run_id"].get<std::string>();
    }
    return revision;
}

} // namespace

/// @brief Implements config revision to json.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
nlohmann::json config_revision_to_json(const ConfigRevision& r) {
    nlohmann::json out = {
        {"revision_id", r.revision_id},
        {"path",        r.path},
        {"created_at",  r.created_at},
        {"source",      r.source},
        {"run_id",      r.run_id.has_value() ? nlohmann::json(*r.run_id) : nlohmann::json(nullptr)},
        {"has_snapshot", !r.yaml_text.empty()},
    };
    if (!r.preview_id.empty()) out["preview_id"] = r.preview_id;
    if (!r.gespraech_id.empty()) out["gespraech_id"] = r.gespraech_id;
    return out;
}

std::string ConfigRevisionStore::add(const fs::path& path,
                                     const std::string& yaml_text,
                                     const std::string& source,
                                     const std::optional<std::string>& run_id) {
    std::lock_guard<std::mutex> lk(_mutex);
    // The same text for the same place right after itself is no new version.
    for (auto it = _revisions.rbegin(); it != _revisions.rend(); ++it) {
        if (it->path != path.string()) continue;
        if (it->yaml_text == yaml_text && it->run_id == run_id) return it->revision_id;
        break;
    }
    ConfigRevision r;
    // With the time, so that no id equals one a run's provenance holds from before the list was kept (cfg_<n>).
    r.revision_id = "cfg_" + now_compact_utc() + "_" + std::to_string(++_counter);
    r.path = path.string();
    r.source = source;
    r.created_at = utc_now_iso();
    r.run_id = run_id;
    r.yaml_text = yaml_text;
    _revisions.push_back(r);
    if (_revisions.size() > _kept) _revisions.erase(_revisions.begin(), _revisions.end() - _kept);
    persist_locked();
    return r.revision_id;
}

void ConfigRevisionStore::keep_current(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return;
    std::ostringstream text;
    text << in.rdbuf();
    if (text.str().empty()) return;
    {
        std::lock_guard<std::mutex> lk(_mutex);
        for (auto it = _revisions.rbegin(); it != _revisions.rend(); ++it) {
            if (it->path != path.string()) continue;
            if (it->yaml_text == text.str()) return;
            break;
        }
    }
    add(path, text.str(), "found_on_disk");
}

void ConfigRevisionStore::configure(const fs::path& file, std::size_t kept) {
    std::lock_guard<std::mutex> lk(_mutex);
    _file = file;
    _kept = std::max<std::size_t>(1, kept);
    _revisions.clear();
    std::error_code ec;
    if (!fs::exists(_file, ec)) return;
    try {
        std::ifstream in(_file, std::ios::binary);
        const json stored = json::parse(in);
        _counter = stored.at("counter").get<long long>();
        for (const auto& item : stored.at("revisions")) {
            ConfigRevision r;
            r.revision_id = item.at("revision_id").get<std::string>();
            r.path = item.at("path").get<std::string>();
            r.source = item.at("source").get<std::string>();
            r.created_at = item.at("created_at").get<std::string>();
            if (item.at("run_id").is_string()) r.run_id = item["run_id"].get<std::string>();
            r.yaml_text = item.at("config").get<std::string>();
            r.preview_id = item.value("preview_id", std::string());
            r.gespraech_id = item.value("gespraech_id", std::string());
            _revisions.push_back(std::move(r));
        }
    } catch (const std::exception& e) {
        _revisions.clear();
        const fs::path aside = _file.string() + ".damaged-" + now_compact_utc();
        fs::rename(_file, aside, ec);
        std::cerr << "[tile_compile_web_backend] Warning: the list of config versions can't be read (" << e.what()
                  << "); put aside as " << aside.string() << std::endl;
        // Not to be written over where it couldn't be moved.
        if (ec) _file.clear();
    }
    if (_revisions.size() > _kept) _revisions.erase(_revisions.begin(), _revisions.end() - _kept);
}

void ConfigRevisionStore::persist_locked() const {
    if (_file.empty()) return;
    json items = json::array();
    for (const auto& r : _revisions) {
        json item = config_revision_to_json(r);
        item["config"] = r.yaml_text;
        items.push_back(std::move(item));
    }
    const std::string text = json{{"counter", _counter}, {"revisions", std::move(items)}}.dump();
    const fs::path beside = _file.string() + ".new";
    std::error_code ec;
    fs::create_directories(_file.parent_path(), ec);
    bool written = false;
#ifdef _WIN32
    {
        std::ofstream out(beside, std::ios::binary | std::ios::trunc);
        written = static_cast<bool>(out << text << std::flush);
    }
#else
    // The texts may name paths of this machine: for its user alone.
    const int fd = ::open(beside.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd >= 0) {
        std::size_t done = 0;
        while (done < text.size()) {
            const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
            if (n <= 0) break;
            done += static_cast<std::size_t>(n);
        }
        written = done == text.size() && ::fsync(fd) == 0;
        written = ::close(fd) == 0 && written;
    }
#endif
    if (written) fs::rename(beside, _file, ec);
    if (!written || ec) {
        std::cerr << "[tile_compile_web_backend] Warning: the list of config versions could not be written to "
                  << _file.string() << std::endl;
        return;
    }
#ifndef _WIN32
    const int folder = ::open(_file.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (folder >= 0) {
        ::fsync(folder);
        ::close(folder);
    }
#endif
}

bool ConfigRevisionStore::set_source(const std::string& revision_id, const std::string& source,
                                     const std::string& preview_id, const std::string& gespraech_id) {
    std::lock_guard<std::mutex> lk(_mutex);
    for (auto& r : _revisions) {
        if (r.revision_id != revision_id) continue;
        r.source = source;
        r.preview_id = preview_id;
        r.gespraech_id = gespraech_id;
        persist_locked();
        return true;
    }
    return false;
}

/// @brief Implements get.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ConfigRevision> ConfigRevisionStore::get(const std::string& revision_id) const {
    std::lock_guard<std::mutex> lk(_mutex);
    for (auto it = _revisions.rbegin(); it != _revisions.rend(); ++it)
        if (it->revision_id == revision_id) return *it;
    return std::nullopt;
}

/// @brief Lists list.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::vector<ConfigRevision> ConfigRevisionStore::list() const {
    std::lock_guard<std::mutex> lk(_mutex);
    return std::vector<ConfigRevision>(_revisions.rbegin(), _revisions.rend());
}

/// @brief Implements count.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
int ConfigRevisionStore::count() const {
    std::lock_guard<std::mutex> lk(_mutex);
    return (int)_revisions.size();
}

/// @brief Implements run config revisions dir.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
fs::path run_config_revisions_dir(const fs::path& run_dir) {
    return run_dir / "artifacts" / "config_revisions";
}

std::string add_run_config_revision(const fs::path& run_dir,
                                    const std::string& yaml_text,
                                    const std::string& source,
                                    const std::optional<std::string>& run_id) {
    if (yaml_text.empty()) return "";

    std::error_code ec;
    fs::create_directories(run_config_revisions_dir(run_dir), ec);

    const std::string revision_id = next_run_revision_id(run_dir);
    const fs::path yaml_path = run_config_revisions_dir(run_dir) / (revision_id + ".yaml");
    std::ofstream yaml_out(yaml_path, std::ios::out | std::ios::trunc);
    if (!yaml_out) return "";
    yaml_out << yaml_text;
    yaml_out.close();
    if (!yaml_out) return "";

    json index = read_run_revision_index(run_dir);
    index.push_back({
        {"revision_id", revision_id},
        {"file_name", yaml_path.filename().string()},
        {"source", source},
        {"created_at", utc_now_iso()},
        {"run_id", run_id.has_value() ? json(*run_id) : json(nullptr)},
    });
    if (!write_run_revision_index(run_dir, index)) return "";
    return revision_id;
}

/// @brief Lists run config revisions.
/// @details This implementation stores configuration revision snapshots in memory and on disk; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::vector<ConfigRevision> list_run_config_revisions(const fs::path& run_dir) {
    std::vector<ConfigRevision> revisions;
    json index = read_run_revision_index(run_dir);
    if (!index.is_array()) return revisions;
    revisions.reserve(index.size());
    for (const auto& item : index) {
        if (!item.is_object()) continue;
        ConfigRevision revision = revision_from_index_entry(item, run_dir);
        if (!revision.revision_id.empty()) revisions.push_back(std::move(revision));
    }
    std::reverse(revisions.begin(), revisions.end());
    return revisions;
}

std::optional<ConfigRevision> get_run_config_revision(const fs::path& run_dir,
                                                      const std::string& revision_id) {
    if (revision_id.empty()) return std::nullopt;
    json index = read_run_revision_index(run_dir);
    if (!index.is_array()) return std::nullopt;
    for (auto it = index.rbegin(); it != index.rend(); ++it) {
        if (!it->is_object()) continue;
        if (it->value("revision_id", std::string()) != revision_id) continue;
        ConfigRevision revision = revision_from_index_entry(*it, run_dir);
        std::ifstream in(revision.path);
        if (in) {
            revision.yaml_text.assign((std::istreambuf_iterator<char>(in)),
                                      std::istreambuf_iterator<char>());
        }
        return revision;
    }
    return std::nullopt;
}
