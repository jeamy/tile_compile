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

/// Removes the staging folder however its user ends.
struct StagingFolder {
    fs::path path;
    explicit StagingFolder(fs::path folder) : path(std::move(folder)) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~StagingFolder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    StagingFolder(const StagingFolder&) = delete;
    StagingFolder& operator=(const StagingFolder&) = delete;
};

} // namespace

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

void install_astap_catalog(
    const std::function<bool(const fs::path&, const fs::path&, std::string&)>& extract,
    const fs::path& archive, const fs::path& data_dir, const std::string& catalog_id) {
    const StagingFolder staging(data_dir / ("." + catalog_id + "_unpack"));
    std::string error;
    if (!extract(archive, staging.path, error)) {
        throw std::runtime_error(error.empty() ? "unpacking " + archive.filename().string() + " failed" : error);
    }
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(staging.path)) {
        if (!fs::is_regular_file(entry.symlink_status())) continue;
        const auto name = entry.path().filename().string();
        if (starts_with(name, catalog_id + "_") && !is_archive_of(name, catalog_id)) files.push_back(entry.path());
    }
    if (files.empty()) {
        throw std::runtime_error(archive.filename().string() + " holds no file of the catalog " + catalog_id);
    }
    for (const auto& file : files) {
        const fs::path target = data_dir / file.filename();
        std::error_code ec;
        fs::rename(file, target, ec);
        if (ec) fs::copy_file(file, target, fs::copy_options::overwrite_existing);
    }
    // Last: until here the catalog counts as incomplete.
    fs::remove(archive);
}
