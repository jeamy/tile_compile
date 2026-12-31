#pragma once
// Finds what is mounted below a directory, and removes a directory without entering what is mounted.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <cstdint>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/// A mount point as /proc/self/mountinfo writes it: space, tab, line end and backslash as \\ooo.
inline std::string decode_mount_point(const std::string& text) {
    auto octal = [](char c) { return c >= '0' && c <= '7'; };
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 3 < text.size() && octal(text[i + 1]) && octal(text[i + 2]) && octal(text[i + 3])) {
            out.push_back(static_cast<char>((text[i + 1] - '0') * 64 + (text[i + 2] - '0') * 8 + (text[i + 3] - '0')));
            i += 3;
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

/// @brief The mount points at or below `dir`, a canonical path. Links are not followed.
/// @details The mount table knows a bind mount from the same device, and that a btrfs subvolume, though a
/// device of its own, is none. Only where there is no table (macOS) a folder on another device than `dir`
/// counts as mounted. Empty on Windows.
inline std::vector<std::filesystem::path> mounts_below(const std::filesystem::path& dir,
                                                       const std::filesystem::path& mount_table = "/proc/self/mountinfo") {
    namespace fs = std::filesystem;
    std::vector<fs::path> found;
#ifndef _WIN32
    std::ifstream table(mount_table);
    const bool has_table = table.is_open();
    std::string line;
    while (std::getline(table, line)) {
        std::istringstream fields(line);
        std::string id, parent, device, root, point;
        if (!(fields >> id >> parent >> device >> root >> point)) continue;
        const fs::path mounted = decode_mount_point(point);
        const auto [a, b] = std::mismatch(dir.begin(), dir.end(), mounted.begin(), mounted.end());
        if (a == dir.end() && std::find(found.begin(), found.end(), mounted) == found.end()) found.push_back(mounted);
    }
    if (has_table) return found;

    struct stat info{};
    if (lstat(dir.c_str(), &info) != 0) return found;
    const dev_t own = info.st_dev;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code type_ec;
        if (it->symlink_status(type_ec).type() != fs::file_type::directory || type_ec) continue;
        if (lstat(it->path().c_str(), &info) == 0 && info.st_dev != own) {
            found.push_back(it->path());
            it.disable_recursion_pending();
        }
    }
#else
    (void)dir;
    (void)mount_table;
#endif
    return found;
}

/// @brief A folder that turned out to be mounted while its parent was being removed. It was not entered.
class MountFound : public std::runtime_error {
public:
    explicit MountFound(std::filesystem::path where)
        : std::runtime_error("mounted: " + where.string()), mount_point(std::move(where)) {}
    std::filesystem::path mount_point;
};

#ifndef _WIN32
/// Which mount an open folder belongs to; the device where the kernel doesn't tell the mount.
inline std::pair<bool, std::uint64_t> mount_of(int fd) {
#if defined(__linux__) && defined(STATX_MNT_ID)
    struct statx extended{};
    if (statx(fd, "", AT_EMPTY_PATH | AT_NO_AUTOMOUNT, STATX_MNT_ID, &extended) == 0 && (extended.stx_mask & STATX_MNT_ID))
        return {true, extended.stx_mnt_id};
#endif
    struct stat info{};
    if (fstat(fd, &info) != 0) throw std::filesystem::filesystem_error("cannot read folder", std::error_code(errno, std::generic_category()));
    return {false, static_cast<std::uint64_t>(info.st_dev)};
}

/// Removes `name` in the open folder `parent`. A link is removed, never followed: each step is opened from
/// the folder above it, so nothing put in the place of a folder meanwhile leads out of the tree.
inline void remove_entry(int parent, const std::string& name, const std::filesystem::path& shown, const std::pair<bool, std::uint64_t>& mount) {
    namespace fs = std::filesystem;
    const auto fail = [&](const char* what) { throw fs::filesystem_error(what, shown, std::error_code(errno, std::generic_category())); };
    struct stat info{};
    if (fstatat(parent, name.c_str(), &info, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) return;
        fail("cannot remove");
    }
    if (!S_ISDIR(info.st_mode)) {
        if (unlinkat(parent, name.c_str(), 0) != 0) {
            if (errno == EBUSY) throw MountFound(shown);  // a file may be mounted as well
            if (errno != ENOENT) fail("cannot remove");
        }
        return;
    }
    const int fd = openat(parent, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) fail("cannot open folder");
    DIR* folder = fdopendir(fd);
    if (!folder) { close(fd); fail("cannot open folder"); }
    struct Close { DIR* folder; ~Close() { closedir(folder); } } close_folder{folder};
    if (mount_of(fd) != mount) throw MountFound(shown);
    std::vector<std::string> names;
    while (const dirent* entry = readdir(folder)) {
        const std::string child = entry->d_name;
        if (child != "." && child != "..") names.push_back(child);
    }
    for (const auto& child : names) remove_entry(fd, child, shown / child, mount);
    if (unlinkat(parent, name.c_str(), AT_REMOVEDIR) != 0) {
        if (errno == EBUSY) throw MountFound(shown);
        if (errno != ENOENT) fail("cannot remove folder");
    }
}
#endif

/// @brief Removes a directory and all in it like remove_all, but throws MountFound at a folder that is
/// mounted, also when it was mounted after the check with mounts_below. What came before is gone then.
inline void remove_tree_here(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
#ifdef _WIN32
    fs::remove_all(dir);
#else
    const fs::path plain = dir.has_filename() ? dir : dir.parent_path();
    const int parent = open(plain.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (parent < 0) throw fs::filesystem_error("cannot open folder", plain.parent_path(), std::error_code(errno, std::generic_category()));
    struct Close { int fd; ~Close() { close(fd); } } close_parent{parent};
    remove_entry(parent, plain.filename().string(), plain, mount_of(parent));
#endif
}
