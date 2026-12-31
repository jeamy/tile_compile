#pragma once
// Finds what is mounted below a directory. Removing the directory would empty it as well.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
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
/// @details The mount table also knows a bind mount from the same device. Where there is none (macOS), and
/// for what is not in it, a folder on another device than `dir` counts as mounted. Empty on Windows.
inline std::vector<std::filesystem::path> mounts_below(const std::filesystem::path& dir,
                                                       const std::filesystem::path& mount_table = "/proc/self/mountinfo") {
    namespace fs = std::filesystem;
    std::vector<fs::path> found;
#ifndef _WIN32
    std::ifstream table(mount_table);
    std::string line;
    while (std::getline(table, line)) {
        std::istringstream fields(line);
        std::string id, parent, device, root, point;
        if (!(fields >> id >> parent >> device >> root >> point)) continue;
        const fs::path mounted = decode_mount_point(point);
        const auto [a, b] = std::mismatch(dir.begin(), dir.end(), mounted.begin(), mounted.end());
        if (a == dir.end() && std::find(found.begin(), found.end(), mounted) == found.end()) found.push_back(mounted);
    }
    // What the table names is not touched any more: a drive that doesn't answer would hold this up.
    if (!found.empty()) return found;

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
