#include "services/astap_catalog.hpp"

#include <fstream>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool starts_with(const std::string& text, const std::string& prefix) { return text.rfind(prefix, 0) == 0; }

/// The archives of all platforms: a data directory may be shared.
bool is_archive_of(const std::string& name, const std::string& catalog_id) {
    return starts_with(name, catalog_id + "_star_database.");
}

} // namespace

ScopedFolder::ScopedFolder(fs::path path) : _path(std::move(path)) {
    std::error_code ec;
    fs::remove_all(_path, ec);
    fs::create_directories(_path);
}

ScopedFolder::~ScopedFolder() {
    std::error_code ec;
    fs::remove_all(_path, ec);
}

std::string astap_catalog_filename(const std::string& catalog_id) {
    if (catalog_id == "d05") return "d05_star_database.zip";
    if (catalog_id == "d20") return "d20_star_database.zip";
    if (catalog_id == "d50") return "d50_star_database.zip";
    if (catalog_id == "d80") {
#ifdef _WIN32
        return "d80_star_database.exe";
#elif defined(__APPLE__)
        return "d80_star_database.pkg";
#else
        return "d80_star_database.deb";
#endif
    }
    return {};
}

bool is_astap_catalog_installed(const fs::path& catalog_dir, const std::string& catalog_id) {
    if (!fs::exists(catalog_dir)) return false;
    bool has_files = false;
    for (const auto& entry : fs::directory_iterator(catalog_dir)) {
        if (!entry.is_regular_file()) continue;
        const auto name = entry.path().filename().string();
        if (!starts_with(name, catalog_id + "_")) continue;
        if (is_archive_of(name, catalog_id)) return false;
        has_files = true;
    }
    return has_files;
}

void discard_astap_archive(const fs::path& archive) {
    std::error_code ec;
    if (fs::exists(archive, ec)) std::ofstream(archive, std::ios::binary | std::ios::trunc);
}

AstapArchivePlace::AstapArchivePlace(const fs::path& data_dir, const std::string& catalog_id, bool restart) {
    const bool is_complete = is_astap_catalog_installed(data_dir, catalog_id);
    if (is_complete) _refetch.emplace(data_dir / ("." + catalog_id + "_refetch"));
    _archive = (_refetch ? _refetch->path() : data_dir) / astap_catalog_filename(catalog_id);
    if (!is_complete && restart) discard_astap_archive(_archive);
}

void install_astap_catalog(
    const std::function<bool(const fs::path&, const fs::path&, std::string&)>& extract,
    const fs::path& archive, const fs::path& data_dir, const std::string& catalog_id) {
    const ScopedFolder staging(data_dir / ("." + catalog_id + "_unpack"));
    std::string error;
    if (!extract(archive, staging.path(), error)) {
        throw std::runtime_error(error.empty() ? "unpacking " + archive.filename().string() + " failed" : error);
    }
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(staging.path())) {
        if (!fs::is_regular_file(entry.symlink_status())) continue;
        const auto name = entry.path().filename().string();
        if (starts_with(name, catalog_id + "_") && !is_archive_of(name, catalog_id)) files.push_back(entry.path());
    }
    if (files.empty()) {
        throw std::runtime_error(archive.filename().string() + " holds no file of the catalog " + catalog_id);
    }
    const fs::path mark = data_dir / archive.filename();
    if (archive != mark) fs::rename(archive, mark);
    for (const auto& file : files) {
        const fs::path target = data_dir / file.filename();
        std::error_code ec;
        fs::rename(file, target, ec);
        if (ec) fs::copy_file(file, target, fs::copy_options::overwrite_existing);
    }
    // Last: until here the catalog counts as incomplete. An archive of another platform or an older download would keep
    // it so for good.
    std::vector<fs::path> archives;
    for (const auto& entry : fs::directory_iterator(data_dir)) {
        if (entry.is_regular_file() && is_archive_of(entry.path().filename().string(), catalog_id)) {
            archives.push_back(entry.path());
        }
    }
    for (const auto& one : archives) fs::remove(one);
}
