#pragma once
// Process helpers over /proc (Linux) shared by the startup cleanup, the run
// stop route and the run inspector.
#ifndef _WIN32

#include <signal.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

/// Text of a file below /proc, empty if unreadable. The process may end after the file was opened: the
/// read then fails, which a stream buffer read directly throws.
inline std::string read_proc_text(const std::filesystem::path& file) {
    try {
        std::ifstream in(file, std::ios::binary);
        if (!in) return {};
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    } catch (const std::exception&) {
        return {};
    }
}

/// argv of a process from /proc/<pid>/cmdline (empty if unreadable). An empty argument is kept: it is
/// the value of the option before it.
inline std::vector<std::string> read_process_argv(const std::filesystem::path& proc_dir) {
    const std::string raw = read_proc_text(proc_dir / "cmdline");
    std::vector<std::string> argv;
    size_t start = 0;
    while (start < raw.size()) {
        size_t end = raw.find('\0', start);
        if (end == std::string::npos) end = raw.size();
        argv.push_back(raw.substr(start, end - start));
        start = end + 1;
    }
    if (!argv.empty() && argv.front().empty()) return {};
    return argv;
}

/// Calls fn(pid, proc_dir, argv) for every other process with a readable,
/// non-empty argv; fn returns false to stop the scan.
template <typename Fn>
void for_each_process(Fn&& fn) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const int self_pid = static_cast<int>(::getpid());
    for (fs::directory_iterator it("/proc", ec), end; !ec && it != end; it.increment(ec)) {
        const std::string pid_text = it->path().filename().string();
        if (pid_text.empty() || pid_text.size() > 9 ||
            !std::all_of(pid_text.begin(), pid_text.end(),
                         [](unsigned char ch) { return std::isdigit(ch) != 0; }))
            continue;
        const int pid = std::stoi(pid_text);
        if (pid == self_pid) continue;
        const std::vector<std::string> argv = read_process_argv(it->path());
        if (argv.empty()) continue;
        if (!fn(pid, it->path(), argv)) return;
    }
}

/// argv joined by spaces.
inline std::string join_argv(const std::vector<std::string>& argv) {
    std::string joined;
    for (const auto& part : argv) {
        if (!joined.empty()) joined += ' ';
        joined += part;
    }
    return joined;
}

/// True if argv[0] is the runner binary (by the configured name or the
/// tile_compile_runner stem).
inline bool argv_is_runner_exe(const std::vector<std::string>& argv, const std::string& runner_name) {
    if (argv.empty()) return false;
    const std::string exe_name = std::filesystem::path(argv.front()).filename().string();
    return exe_name == runner_name || exe_name.find("tile_compile_runner") != std::string::npos;
}

/// A process as it was found. The kernel gives a pid out again: only the same start time and the
/// same arguments mean the same process.
struct ProcessIdentity {
    pid_t pid{-1};
    unsigned long long start_time{0};  ///< clock ticks since boot, 0 if unreadable
    std::vector<std::string> argv;
};

struct ProcessStat {
    pid_t group{-1};
    unsigned long long start_time{0};
};

/// Process group and start time from /proc/<pid>/stat.
inline ProcessStat read_process_stat(const std::filesystem::path& proc_dir) {
    const std::string stat = read_proc_text(proc_dir / "stat");
    // "pid (comm) state ppid pgrp ... starttime": comm may contain spaces and parentheses.
    const auto close = stat.rfind(')');
    if (close == std::string::npos) return {};
    std::istringstream rest(stat.substr(close + 1));
    std::string field;
    ProcessStat out;
    for (int number = 3; number <= 22 && rest >> field; ++number) {
        try {
            if (number == 5) out.group = static_cast<pid_t>(std::stol(field));
            if (number == 22) out.start_time = std::stoull(field);
        } catch (const std::exception&) {
            return {};
        }
    }
    return out;
}

inline ProcessIdentity read_process_identity(pid_t pid) {
    const std::filesystem::path proc_dir = std::filesystem::path("/proc") / std::to_string(pid);
    return {pid, read_process_stat(proc_dir).start_time, read_process_argv(proc_dir)};
}

/// True while the process found then still runs. A zombie has no arguments and counts as ended.
inline bool is_same_process(const ProcessIdentity& found) {
    if (found.pid <= 0 || found.start_time == 0 || found.argv.empty()) return false;
    const ProcessIdentity now = read_process_identity(found.pid);
    return now.start_time == found.start_time && now.argv == found.argv;
}

/// Ends the process and the group it leads: SIGTERM, after 2 s SIGKILL. Before each signal it looks
/// whether the pid still belongs to the process found then. False if that one was gone already or
/// could not be signalled.
inline bool terminate_process_group(const ProcessIdentity& found) {
    if (!is_same_process(found)) return false;
    std::vector<ProcessIdentity> members{found};
    for_each_process([&](int pid, const std::filesystem::path& proc_dir, const std::vector<std::string>& argv) {
        const ProcessStat stat = read_process_stat(proc_dir);
        if (pid != found.pid && stat.group == found.pid) members.push_back({static_cast<pid_t>(pid), stat.start_time, argv});
        return true;
    });
    auto signal_members = [&](int signal) {
        bool sent = false;
        for (const auto& member : members) {
            if (is_same_process(member) && kill(member.pid, signal) == 0) sent = true;
        }
        return sent;
    };
    if (!signal_members(SIGTERM)) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::none_of(members.begin(), members.end(), is_same_process)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    signal_members(SIGKILL);
    return true;
}

#endif  // _WIN32
