#pragma once
#include <filesystem>
#include <functional>
#include <string>

/// The archive a star catalog is delivered in on this platform, empty for an unknown id.
std::string astap_catalog_filename(const std::string& catalog_id);

/// True once the catalog is unpacked completely. The archive lies beside the catalog's files until then: as long as it
/// is there, the download or the unpacking was broken off, whatever else begins like the catalog.
bool is_astap_catalog_installed(const std::filesystem::path& catalog_dir, const std::string& catalog_id);

/// Marks the catalog as incomplete before it is loaded anew: an archive that is there is emptied, not removed.
void discard_astap_archive(const std::filesystem::path& archive);

/// Unpacks `archive` into a folder of its own in `data_dir`, moves the catalog's files ("<catalog_id>_*") out of it and
/// removes the archive last. Throws when unpacking fails or the archive holds no such file; the archive then stays.
void install_astap_catalog(
    const std::function<bool(const std::filesystem::path& archive, const std::filesystem::path& dest, std::string& error)>& extract,
    const std::filesystem::path& archive, const std::filesystem::path& data_dir, const std::string& catalog_id);
