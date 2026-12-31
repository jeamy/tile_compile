#pragma once
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

/// An empty folder that is gone with its object, whatever it holds by then.
class ScopedFolder {
public:
    explicit ScopedFolder(std::filesystem::path path);
    ~ScopedFolder();
    ScopedFolder(const ScopedFolder&) = delete;
    ScopedFolder& operator=(const ScopedFolder&) = delete;
    const std::filesystem::path& path() const { return _path; }

private:
    std::filesystem::path _path;
};

/// The archive a star catalog is delivered in on this platform, empty for an unknown id.
std::string astap_catalog_filename(const std::string& catalog_id);

/// True once the catalog is unpacked completely. The archive lies beside the catalog's files until then: as long as it
/// is there, the download or the unpacking was broken off, whatever else begins like the catalog.
bool is_astap_catalog_installed(const std::filesystem::path& catalog_dir, const std::string& catalog_id);

/// Marks the catalog as incomplete before it is loaded anew: an archive that is there is emptied, not removed.
void discard_astap_archive(const std::filesystem::path& archive);

/// Where a catalog's archive is loaded to. One that is incomplete is continued in the data directory, or begun anew with
/// `restart`. A complete one is loaded in a folder of its own, gone with this object: it stays installed until the new
/// files take its place, however the download ends.
class AstapArchivePlace {
public:
    AstapArchivePlace(const std::filesystem::path& data_dir, const std::string& catalog_id, bool restart);
    const std::filesystem::path& archive() const { return _archive; }

private:
    std::optional<ScopedFolder> _refetch;
    std::filesystem::path _archive;
};

/// Unpacks `archive` into a folder of its own in `data_dir`, moves the catalog's files ("<catalog_id>_*") out of it and
/// removes the archive last, with every other archive of this catalog. While files are moved, the archive lies in
/// `data_dir`: broken off there, the catalog counts as incomplete. Throws when unpacking fails or the archive holds no such
/// file; the archive then stays.
void install_astap_catalog(
    const std::function<bool(const std::filesystem::path& archive, const std::filesystem::path& dest, std::string& error)>& extract,
    const std::filesystem::path& archive, const std::filesystem::path& data_dir, const std::string& catalog_id);
