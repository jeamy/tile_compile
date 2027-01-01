#pragma once
// Small files that must be on the disk, whole, before the backend goes on.
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/// Writes `text` and has it on the disk when it returns true. `only_owner`: nobody else may read the file.
inline bool write_durably(const std::filesystem::path& path, const char* mode, const std::string& text, bool only_owner = false) {
    std::FILE* file = std::fopen(path.string().c_str(), mode);
    if (!file) return false;
#ifdef _WIN32
    (void)only_owner;
    bool ok = true;
#else
    bool ok = !only_owner || fchmod(fileno(file), 0600) == 0;
#endif
    ok = ok && std::fwrite(text.data(), 1, text.size(), file) == text.size() && std::fflush(file) == 0;
#ifdef _WIN32
    ok = ok && _commit(_fileno(file)) == 0;
#else
    ok = ok && fsync(fileno(file)) == 0;
#endif
    return std::fclose(file) == 0 && ok;
}

/// Replaces `path` whole, or leaves it as it was.
inline bool replace_durably(const std::filesystem::path& path, const std::string& text, bool only_owner = false) {
    std::filesystem::path temp = path;
    temp += ".tmp";
    std::error_code ec;
    if (!write_durably(temp, "wb", text, only_owner)) {
        std::filesystem::remove(temp, ec);
        return false;
    }
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        return false;
    }
#ifndef _WIN32
    const int dir = ::open(path.parent_path().c_str(), O_RDONLY | O_CLOEXEC);
    if (dir >= 0) {
        (void)fsync(dir);
        ::close(dir);
    }
#endif
    return true;
}
