#include "subprocess_manager.hpp"
#include "descriptors.hpp"
#include "proc_scan.hpp"
#include "runner_commands.hpp"
#include <cerrno>
#include <csignal>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <array>
#include <optional>
#include <stdexcept>
#include <thread>
#include <chrono>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <unistd.h>
#  include <sys/stat.h>
#  include <sys/wait.h>
#  include <fcntl.h>
#  include <signal.h>
#  include <poll.h>
#endif

namespace {

using json = nlohmann::json;
constexpr size_t MAX_JSON_STRING_BYTES = 8 * 1024;
constexpr size_t MAX_JSON_ARRAY_ITEMS = 256;
constexpr size_t MAX_JSON_OBJECT_ITEMS = 256;
constexpr int MAX_JSON_DEPTH = 8;
namespace fs = std::filesystem;

struct CapturedText {
    std::string text;
    size_t total_bytes{0};
    bool truncated{false};
};

std::string fnv1a_hex(const std::string& value) {
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char ch : value) {
        hash ^= ch;
        hash *= 1099511628211ull;
    }
    std::ostringstream out;
    out << std::hex << hash;
    return out.str();
}

void write_scan_metrics_cache(const std::string& cwd,
                              const std::string& job_id,
                              const json& data,
                              const json& result) {
    if (!data.contains("cache_key") || !data["cache_key"].is_string()) return;
    if (!result.is_object() || !result.value("ok", false)) return;
    const std::string cache_key = data["cache_key"].get<std::string>();
    if (cache_key.empty()) return;
    try {
        fs::path cache_dir = fs::path(cwd) / "runs" / ".pi_memory" / "scan_metrics_cache";
        fs::create_directories(cache_dir);
        json payload = {
            {"schema_version", "tile_compile.scan_metrics_cache.v1"},
            {"cache_key", cache_key},
            {"job_id", job_id},
            {"created_at", data.value("ended_at", data.value("updated_at", std::string()))},
            {"input_path", data.value("input_path", std::string())},
            {"object_name", data.value("object_name", std::string())},
            {"frame_count", data.value("frame_count", 0)},
            {"result", result}
        };
        std::ofstream out(cache_dir / (fnv1a_hex(cache_key) + ".json"));
        out << payload.dump(2);
    } catch (...) {
        // Cache write failures must not fail the scan-metrics job.
    }
}

/// @brief Implements truncate text.
/// @details This implementation captures subprocess output and coordinates asynchronous cancellable jobs; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string truncate_text(const std::string& raw, size_t max_bytes) {
    if (raw.size() <= max_bytes) return raw;
    if (max_bytes == 0) return {};
    static const std::string suffix = "\n...[truncated]";
    if (max_bytes <= suffix.size()) return raw.substr(0, max_bytes);
    return raw.substr(0, max_bytes - suffix.size()) + suffix;
}

/// @brief The end of what a process said, from the beginning of a line where one fits: why it failed stands there.
std::string last_words(const std::string& raw, size_t max_bytes) {
    const size_t end = raw.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) return {};
    const std::string text = raw.substr(0, end + 1);
    if (text.size() <= max_bytes) return text;
    size_t start = text.size() - max_bytes;
    const size_t line = text.find('\n', start);
    if (line != std::string::npos) start = line + 1;
    // Not from within a character.
    while (start < text.size() && (static_cast<unsigned char>(text[start]) & 0xC0) == 0x80) ++start;
    return text.substr(start);
}

json compact_json_for_job_storage(const json& value,
                                  const BackendGuardLimits& limits,
                                  int depth = 0);

json compact_json_array(const json& value,
                        size_t max_items,
                        const BackendGuardLimits& limits,
                        int depth = 0) {
    json out = json::array();
    if (!value.is_array()) return out;
    const size_t limit = std::min(value.size(), max_items);
    for (size_t i = 0; i < limit; ++i) out.push_back(compact_json_for_job_storage(value[i], limits, depth + 1));
    return out;
}

json compact_json_for_job_storage(const json& value,
                                  const BackendGuardLimits& limits,
                                  int depth) {
    if (depth >= MAX_JSON_DEPTH) return "[truncated depth]";
    if (value.is_string()) return truncate_text(value.get<std::string>(), MAX_JSON_STRING_BYTES);
    if (value.is_array()) return compact_json_array(value, MAX_JSON_ARRAY_ITEMS, limits, depth);
    if (value.is_object()) {
        json out = json::object();
        size_t count = 0;
        for (auto it = value.begin(); it != value.end() && count < MAX_JSON_OBJECT_ITEMS; ++it, ++count) {
            out[it.key()] = compact_json_for_job_storage(it.value(), limits, depth + 1);
        }
        if (value.size() > MAX_JSON_OBJECT_ITEMS) {
            out["_truncated_fields"] = static_cast<long long>(value.size() - MAX_JSON_OBJECT_ITEMS);
        }
        return out;
    }
    return value;
}

/// @brief Compacts common scan fields (errors, warnings, frames, color_mode_candidates).
/// @details Shared logic between compact_scan_per_dir_result and compact_scan_job_result.
static void compact_scan_common_fields(json& out, const json& raw, const BackendGuardLimits& limits, size_t frames_preview) {
    if (raw.contains("errors") && raw["errors"].is_array()) {
        out["errors"] = compact_json_array(raw["errors"], limits.scan_messages_preview, limits);
        out["errors_total"] = raw["errors"].size();
        out["errors_truncated"] = raw["errors"].size() > limits.scan_messages_preview;
    }
    if (raw.contains("warnings") && raw["warnings"].is_array()) {
        out["warnings"] = compact_json_array(raw["warnings"], limits.scan_messages_preview, limits);
        out["warnings_total"] = raw["warnings"].size();
        out["warnings_truncated"] = raw["warnings"].size() > limits.scan_messages_preview;
    }
    if (raw.contains("frames") && raw["frames"].is_array()) {
        out["frames"] = compact_json_array(raw["frames"], frames_preview, limits);
        out["frames_total"] = raw["frames"].size();
        out["frames_truncated"] = raw["frames"].size() > frames_preview;
    } else if (!out.contains("frames")) {
        out["frames"] = json::array();
        out["frames_total"] = 0;
        out["frames_truncated"] = false;
    }
    if (raw.contains("color_mode_candidates") && raw["color_mode_candidates"].is_array()) {
        out["color_mode_candidates"] = compact_json_array(raw["color_mode_candidates"], limits.scan_color_candidates_preview, limits);
        out["color_mode_candidates_total"] = raw["color_mode_candidates"].size();
        out["color_mode_candidates_truncated"] = raw["color_mode_candidates"].size() > limits.scan_color_candidates_preview;
    }
}

/// @brief Compacts scan per dir result.
/// @details This implementation captures subprocess output and coordinates asynchronous cancellable jobs; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json compact_scan_per_dir_result(const json& raw, const BackendGuardLimits& limits) {
    json out = compact_json_for_job_storage(raw, limits);
    if (!raw.is_object()) return out;
    compact_scan_common_fields(out, raw, limits, limits.scan_per_dir_frames_preview);
    return out;
}

/// @brief Compacts scan job result.
/// @details This implementation captures subprocess output and coordinates asynchronous cancellable jobs; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json compact_scan_job_result(const json& raw, const BackendGuardLimits& limits) {
    json out = compact_json_for_job_storage(raw, limits);
    if (!raw.is_object()) return out;
    compact_scan_common_fields(out, raw, limits, limits.scan_frames_preview);
    if (raw.contains("per_dir_results") && raw["per_dir_results"].is_array()) {
        json per_dir = json::array();
        const size_t limit = std::min(raw["per_dir_results"].size(), limits.scan_per_dir_results_preview);
        for (size_t i = 0; i < limit; ++i) per_dir.push_back(compact_scan_per_dir_result(raw["per_dir_results"][i], limits));
        out["per_dir_results"] = std::move(per_dir);
        out["per_dir_results_total"] = raw["per_dir_results"].size();
        out["per_dir_results_truncated"] = raw["per_dir_results"].size() > limits.scan_per_dir_results_preview;
    }
    return out;
}

json compact_scan_metrics_job_result(const json& raw, const BackendGuardLimits& limits) {
    json out = compact_json_for_job_storage(raw, limits);
    if (!raw.is_object()) return out;
    if (raw.contains("frames") && raw["frames"].is_array()) {
        out["frames"] = raw["frames"];
        out["frames_metrics_total"] = raw["frames"].size();
        out["frames_metrics_truncated"] = false;
    }
    if (raw.contains("aggregate")) out["aggregate"] = compact_json_for_job_storage(raw["aggregate"], limits);
    return out;
}

void store_process_output(json& data,
                          const char* key,
                          const std::string& text,
                          size_t total_bytes,
                          bool truncated,
                          const BackendGuardLimits& limits) {
    data[key] = truncate_text(text, limits.job_stdio_store_bytes);
    data[std::string(key) + "_bytes"] = total_bytes;
    data[std::string(key) + "_truncated"] = truncated || text.size() > limits.job_stdio_store_bytes;
}

#ifndef _WIN32
struct SpawnedProcess {
    pid_t pid{-1};
    int stdout_fd{-1};
    int stderr_fd{-1};
    bool output_in_files{false};  ///< the two are files to be read once the process has ended, not pipes
};

/// @brief Implements drain fd.
/// @details This implementation captures subprocess output and coordinates asynchronous cancellable jobs; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
CapturedText drain_fd(int fd, size_t capture_limit_bytes) {
    CapturedText out;
    if (fd < 0) return out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(fd, buf, sizeof(buf))) > 0) {
        out.total_bytes += static_cast<size_t>(n);
        const size_t remaining = out.text.size() < capture_limit_bytes
            ? (capture_limit_bytes - out.text.size())
            : 0;
        const size_t to_copy = std::min(static_cast<size_t>(n), remaining);
        if (to_copy > 0) out.text.append(buf, to_copy);
        if (to_copy < static_cast<size_t>(n) || out.total_bytes > capture_limit_bytes) out.truncated = true;
    }
    close(fd);
    return out;
}

/// @brief A pipe that no other program started meanwhile inherits: a foreign copy of its end would keep
/// the output open after the process it belongs to has ended. dup2 in the child clears the flag.
bool open_private_pipe(int fds[2]) {
#ifdef __linux__
    return pipe2(fds, O_CLOEXEC) == 0;
#else
    if (pipe(fds) != 0) return false;
    for (int i = 0; i < 2; ++i) fcntl(fds[i], F_SETFD, FD_CLOEXEC);
    return true;
#endif
}

/// @brief Creates the three stdio pipes, or none: on a partial failure the
/// pipes already created are closed again.
bool open_stdio_pipes(int out[2], int err[2], int in[2]) {
    int* pipes[] = {out, err, in};
    for (int i = 0; i < 3; ++i) {
        if (open_private_pipe(pipes[i])) continue;
        for (int j = 0; j < i; ++j) { close(pipes[j][0]); close(pipes[j][1]); }
        return false;
    }
    return true;
}

/// @brief A file without a name in `dir`, gone with its last user. -1 if there can be none.
int open_nameless_file_in(const fs::path& dir) {
    if (dir.empty()) return -1;
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::string name = (dir / "tile_compile_output_XXXXXX").string();
    const int fd = mkstemp(name.data());
    if (fd < 0) return -1;
    unlink(name.c_str());
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    return fd;
}

/// The folder for temporary files is the last choice: it is often kept in memory.
int open_nameless_file(const fs::path& dir) {
    const int fd = open_nameless_file_in(dir);
    if (fd >= 0) return fd;
    std::error_code ec;
    const fs::path temp = fs::temp_directory_path(ec);
    return ec ? -1 : open_nameless_file_in(temp);
}

/// @brief Puts files in the place of the two output pipes. False leaves the pipes as they were.
bool use_output_files(const fs::path& dir, int out[2], int err[2]) {
    int files[4] = {open_nameless_file(dir), -1, open_nameless_file(dir), -1};
    for (int i : {0, 2}) if (files[i] >= 0) files[i + 1] = fcntl(files[i], F_DUPFD_CLOEXEC, 0);
    if (std::any_of(std::begin(files), std::end(files), [](int fd) { return fd < 0; })) {
        for (int fd : files) if (fd >= 0) close(fd);
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        close(out[i]);
        close(err[i]);
        out[i] = files[i];
        err[i] = files[2 + i];
    }
    return true;
}

/// @param outlives The process goes on when the backend ends. Its output goes into files then: a pipe
/// without a reader would end it with SIGPIPE, or cut the event log that the runner writes along with it.
bool spawn_subprocess(const std::vector<std::string>& args,
                      const std::string& cwd,
                      const std::string& stdin_text,
                      bool outlives,
                      const fs::path& output_dir,
                      SpawnedProcess& proc_out) {
    int pfd_out[2], pfd_err[2], pfd_in[2];
    if (!open_stdio_pipes(pfd_out, pfd_err, pfd_in)) return false;
    proc_out.output_in_files = outlives && use_output_files(output_dir, pfd_out, pfd_err);

    pid_t pid = fork();
    if (pid < 0) {
        // Close all pipe ends to avoid FD leak.
        close(pfd_out[0]); close(pfd_out[1]);
        close(pfd_err[0]); close(pfd_err[1]);
        close(pfd_in[0]);  close(pfd_in[1]);
        return false;
    }

    if (pid == 0) {
        signal(SIGPIPE, SIG_DFL);  // the backend ignores it; an ignored signal survives exec
        close(pfd_out[0]); close(pfd_err[0]); close(pfd_in[1]);
        dup2(pfd_out[1], STDOUT_FILENO);
        dup2(pfd_err[1], STDERR_FILENO);
        dup2(pfd_in[0], STDIN_FILENO);
        close(pfd_out[1]); close(pfd_err[1]); close(pfd_in[0]);
        close_inherited_descriptors();
        setpgid(0, 0);
        if (!cwd.empty() && chdir(cwd.c_str()) != 0) _exit(126);

        std::vector<const char*> argv;
        for (auto& a : args) argv.push_back(a.c_str());
        argv.push_back(nullptr);
        execvp(argv[0], const_cast<char* const*>(argv.data()));
        _exit(127);
    }

    setpgid(pid, pid);
    close(pfd_out[1]); close(pfd_err[1]); close(pfd_in[0]);
    if (!stdin_text.empty()) {
        ssize_t total = 0;
        while (total < static_cast<ssize_t>(stdin_text.size())) {
            ssize_t n = write(pfd_in[1], stdin_text.data() + total, stdin_text.size() - static_cast<size_t>(total));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;  // e.g. EPIPE: the child closed stdin early (SIGPIPE is ignored, see main.cpp)
            total += n;
        }
    }
    close(pfd_in[1]);

    proc_out.pid = pid;
    proc_out.stdout_fd = pfd_out[0];
    proc_out.stderr_fd = pfd_err[0];
    return true;
}

void terminate_spawned_process(int pid, int signal) {
    if (pid <= 0) return;
    // Send to the entire process group (pgid == pid, set via setpgid above)
    // so all child processes spawned by the runner are also terminated.
    if (kill(-static_cast<pid_t>(pid), signal) != 0) {
        kill(static_cast<pid_t>(pid), signal);
    }
}

/// @brief One end of a job's output, read as it comes.
struct OutputReader {
    int fd{-1};
    size_t limit{0};
    CapturedText text;

    /// Reads once. Returns false at the end, or when nothing is there on a non-blocking end.
    bool read_some() {
        char buf[16384];
        ssize_t n = 0;
        do { n = read(fd, buf, sizeof(buf)); } while (n < 0 && errno == EINTR);
        if (n <= 0) {
            if (n == 0 || errno != EAGAIN) finish();
            return false;
        }
        const size_t count = static_cast<size_t>(n);
        text.total_bytes += count;
        const size_t room = text.text.size() < limit ? limit - text.text.size() : 0;
        text.text.append(buf, std::min(count, room));
        if (count > room) text.truncated = true;
        return true;
    }
    void finish() {
        if (fd >= 0) close(fd);
        fd = -1;
    }
};

/// @brief The beginning of an output file, as much as is kept of it.
CapturedText read_output_file(int fd, size_t limit) {
    CapturedText out;
    struct stat info{};
    if (fstat(fd, &info) == 0) out.total_bytes = static_cast<size_t>(info.st_size);
    out.text.resize(std::min(out.total_bytes, limit));
    size_t done = 0;
    while (done < out.text.size()) {
        const ssize_t n = pread(fd, out.text.data() + done, out.text.size() - done, static_cast<off_t>(done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += static_cast<size_t>(n);
    }
    out.text.resize(done);
    out.truncated = out.total_bytes > done;
    close(fd);
    return out;
}

/// @brief True while another process of the group that `leader` leads still runs. Known on Linux alone.
bool group_has_others(pid_t leader) {
    bool found = false;
    for_each_process([&](int pid, const fs::path& proc_dir, const std::vector<std::string>&) {
        found = pid != leader && read_process_stat(proc_dir).group == leader;
        return !found;
    });
    return found;
}

/// @brief Waits for the process, reads its output and carries a stop out. Returns its wait status, -1 if unknown.
/// @details The process decides when the job is over, not its output: a program it started may live on
/// and hold the output open. Such programs are ended with it. Until that is done the process is
/// not reaped, so its pid, and with it the group's number, can't belong to anything else.
int supervise_process(BackgroundProcess& proc, OutputReader& out, OutputReader& err) {
    using clock = std::chrono::steady_clock;
    constexpr auto kKillAfter = std::chrono::seconds(3);        // SIGTERM of a stop -> SIGKILL
    constexpr auto kStragglerGrace = std::chrono::seconds(2);   // SIGTERM of what is left -> SIGKILL
    const pid_t pid = static_cast<pid_t>(proc.pid.load());
    std::optional<clock::time_point> stopped, ended;
    int status = -1;
    bool known = true;
    while (true) {
        pollfd fds[2] = {{out.fd, POLLIN, 0}, {err.fd, POLLIN, 0}};  // a negative fd is skipped
        if (poll(fds, 2, 100) > 0) {
            if (fds[0].revents) out.read_some();
            if (fds[1].revents) err.read_some();
        }
        if (!ended) {
            siginfo_t info{};
            const int rc = waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOHANG | WNOWAIT);
            if (rc == 0 && info.si_pid == pid) {
                ended = clock::now();
                kill(-pid, SIGTERM);
            } else if (rc < 0 && errno != EINTR) {
                known = false;  // reaped elsewhere: the pid may be reused, so nothing is signalled any more
                break;
            }
        }
        if (ended) {
            if (out.fd < 0 && err.fd < 0 && !group_has_others(pid)) break;
            if (clock::now() - *ended >= kStragglerGrace) break;
        } else if (proc.cancelled.load()) {
            if (!stopped) {
                terminate_spawned_process(pid, SIGTERM);
                stopped = clock::now();
            } else if (clock::now() - *stopped >= kKillAfter) {
                terminate_spawned_process(pid, SIGKILL);
            }
        }
    }
    if (known) {
        kill(-pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0) {
            if (errno == EINTR) continue;
            status = -1;
            break;
        }
    }
    proc.pid.store(-1);
    proc.alive.store(false);
    // What was already written, but no longer than that: something outside the group may still hold it.
    for (OutputReader* reader : {&out, &err}) {
        if (reader->fd < 0) continue;
        fcntl(reader->fd, F_SETFL, fcntl(reader->fd, F_GETFL) | O_NONBLOCK);
        for (int i = 0; i < 64 && reader->read_some(); ++i) {}
        reader->finish();
    }
    return status;
}
#endif

}  // namespace

/// @brief Executes a foreground subprocess and captures bounded stdout/stderr.
/// @details Forks or spawns the requested command, writes optional stdin, drains output pipes,
/// applies backend capture limits, and returns exit status plus truncation metadata.
SubprocessResult run_subprocess(const std::vector<std::string>& args,
                                const std::string& cwd,
                                const std::string& stdin_text,
                                const BackendGuardLimits* limits_override) {
    SubprocessResult res;
    if (args.empty()) { res.exit_code = -1; return res; }
    const BackendGuardLimits limits = limits_override ? *limits_override : backend_guard_limits_from_env();

#ifdef _WIN32
    // Build a Windows command line with proper quoting.
    // Each argument must be double-quoted, and any backslashes preceding a
    // closing quote must be doubled (e.g. C:\path\ -> "C:\path\\").
    // See: https://learn.microsoft.com/en-us/archive/blogs/twistylittlepassagesallalike/everyone-quotes-command-line-arguments-the-wrong-way
    std::string cmd;
    for (auto& a : args) {
        cmd += '"';
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] == '"') {
                cmd += "\\\"";
            } else if (a[i] == '\\' && i + 1 == a.size()) {
                // Trailing backslash before closing quote: double it
                cmd += "\\\\";
            } else {
                cmd += a[i];
            }
        }
        cmd += "\" ";
    }

    std::cerr << "[subprocess] Windows command line: " << cmd << std::endl;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE hStdoutR, hStdoutW, hStderrR, hStderrW, hStdinR, hStdinW;
    CreatePipe(&hStdoutR, &hStdoutW, &sa, 0);
    CreatePipe(&hStderrR, &hStderrW, &sa, 0);
    CreatePipe(&hStdinR, &hStdinW, &sa, 0);
    SetHandleInformation(hStdoutR, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(hStderrR, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(hStdinW, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.hStdOutput = hStdoutW;
    si.hStdError  = hStderrW;
    si.hStdInput  = hStdinR;
    si.dwFlags |= STARTF_USESTDHANDLES;

    // CreateProcessA does not support UNC paths (\\server\share) as lpCurrentDirectory.
    // If cwd is a UNC path, pass nullptr so the child inherits the parent's CWD.
    const char* cwd_ptr = nullptr;
    if (!cwd.empty()) {
        if (cwd.size() >= 2 && cwd[0] == '\\' && cwd[1] == '\\') {
            // UNC path — cannot be used as lpCurrentDirectory
            cwd_ptr = nullptr;
        } else {
            cwd_ptr = cwd.c_str();
        }
    }

    PROCESS_INFORMATION pi{};
    // CreateProcessA may modify the command-line buffer, so provide a mutable copy.
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');
    bool ok = CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr,
                             TRUE, 0, nullptr,
                             cwd_ptr,
                             &si, &pi);
    CloseHandle(hStdoutW);
    CloseHandle(hStderrW);
    CloseHandle(hStdinR);

    if (!ok) {
        DWORD err = GetLastError();
        CloseHandle(hStdinW);
        res.exit_code = -1;
        res.stderr_str = "CreateProcessA failed (error " + std::to_string(err) + "): " + cmd;
        return res;
    }

    if (!stdin_text.empty()) {
        DWORD written = 0;
        WriteFile(hStdinW, stdin_text.data(), static_cast<DWORD>(stdin_text.size()), &written, nullptr);
        // Ignore partial write; child will receive what was written before pipe closes.
    }
    CloseHandle(hStdinW);

    auto read_pipe = [capture_limit = limits.subprocess_capture_bytes](HANDLE h) {
        CapturedText out;
        char buf[4096];
        DWORD n;
        while (ReadFile(h, buf, sizeof(buf), &n, nullptr) && n > 0) {
            out.total_bytes += static_cast<size_t>(n);
            const size_t remaining = out.text.size() < capture_limit
                ? (capture_limit - out.text.size())
                : 0;
            const size_t to_copy = std::min(static_cast<size_t>(n), remaining);
            if (to_copy > 0) out.text.append(buf, to_copy);
            if (to_copy < static_cast<size_t>(n) || out.total_bytes > capture_limit) out.truncated = true;
        }
        return out;
    };
    CapturedText stdout_capture = read_pipe(hStdoutR);
    CapturedText stderr_capture = read_pipe(hStderrR);
    res.stdout_str = std::move(stdout_capture.text);
    res.stderr_str = std::move(stderr_capture.text);
    res.stdout_bytes = stdout_capture.total_bytes;
    res.stderr_bytes = stderr_capture.total_bytes;
    res.stdout_truncated = stdout_capture.truncated;
    res.stderr_truncated = stderr_capture.truncated;
    CloseHandle(hStdoutR);
    CloseHandle(hStderrR);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD ec;
    GetExitCodeProcess(pi.hProcess, &ec);
    res.exit_code = (int)ec;
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

#else
    int pfd_out[2], pfd_err[2], pfd_in[2];
    if (!open_stdio_pipes(pfd_out, pfd_err, pfd_in)) { res.exit_code = -1; return res; }

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd_out[0]); close(pfd_out[1]);
        close(pfd_err[0]); close(pfd_err[1]);
        close(pfd_in[0]);  close(pfd_in[1]);
        res.exit_code = -1;
        return res;
    }

    if (pid == 0) {
        signal(SIGPIPE, SIG_DFL);  // the backend ignores it; an ignored signal survives exec
        close(pfd_out[0]); close(pfd_err[0]); close(pfd_in[1]);
        dup2(pfd_out[1], STDOUT_FILENO);
        dup2(pfd_err[1], STDERR_FILENO);
        dup2(pfd_in[0], STDIN_FILENO);
        close(pfd_out[1]); close(pfd_err[1]);
        close(pfd_in[0]);
        close_inherited_descriptors();

        if (!cwd.empty() && chdir(cwd.c_str()) != 0) _exit(126);

        std::vector<const char*> argv;
        for (auto& a : args) argv.push_back(a.c_str());
        argv.push_back(nullptr);
        execvp(argv[0], const_cast<char* const*>(argv.data()));
        _exit(127);
    }

    close(pfd_out[1]); close(pfd_err[1]); close(pfd_in[0]);

    if (!stdin_text.empty()) {
        ssize_t total = 0;
        while (total < static_cast<ssize_t>(stdin_text.size())) {
            ssize_t n = write(pfd_in[1], stdin_text.data() + total, stdin_text.size() - static_cast<size_t>(total));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;  // e.g. EPIPE: the child closed stdin early (SIGPIPE is ignored, see main.cpp)
            total += n;
        }
    }
    close(pfd_in[1]);

    // Read stdout and stderr concurrently to avoid deadlock when either pipe
    // buffer fills up while the parent is blocked reading the other pipe.
    CapturedText stdout_capture, stderr_capture;
    std::thread stdout_thread([&stdout_capture, fd = pfd_out[0], cap = limits.subprocess_capture_bytes]() {
        stdout_capture = drain_fd(fd, cap);
    });
    std::thread stderr_thread([&stderr_capture, fd = pfd_err[0], cap = limits.subprocess_capture_bytes]() {
        stderr_capture = drain_fd(fd, cap);
    });
    stdout_thread.join();
    stderr_thread.join();

    res.stdout_str = std::move(stdout_capture.text);
    res.stderr_str = std::move(stderr_capture.text);
    res.stdout_bytes = stdout_capture.total_bytes;
    res.stderr_bytes = stderr_capture.total_bytes;
    res.stdout_truncated = stdout_capture.truncated;
    res.stderr_truncated = stderr_capture.truncated;

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif

    return res;
}

/// @brief Starts a background subprocess as a tracked job.
/// @details Creates the job record, launches a worker thread, streams bounded diagnostics back
/// into job data, and records completion, cancellation, or error state for API clients.
std::string SubprocessManager::launch(const std::string& type,
                                      const std::vector<std::string>& args,
                                      const std::string& cwd,
                                      const std::string& run_id,
                                      const nlohmann::json& initial_data,
                                      const std::string& stdin_text,
                                      std::function<void(const std::string&, JobState)> on_complete) {
    std::string job_id = _store.create(type, run_id);
    _store.update_state(job_id, JobState::running, initial_data);

    auto proc = std::make_shared<BackgroundProcess>();
    proc->job_id = job_id;

    {
        std::lock_guard<std::mutex> lk(_procs_mutex);
        _procs[job_id] = proc;
    }

    auto work = [this, job_id, type, args, cwd, stdin_text, proc, on_complete]() {
        SubprocessResult res;
#ifdef _WIN32
        res = run_subprocess(args, cwd, stdin_text, &_limits);
#else
        SpawnedProcess spawned;
        // A run or a resume is not over because the backend is.
        if (!spawn_subprocess(args, cwd, stdin_text, argv_has_runner_run_subcommand(args), _output_dir, spawned)) {
            res.exit_code = -1;
            res.stderr_str = "failed to spawn subprocess";
        } else {
            proc->pid.store(static_cast<int>(spawned.pid));
            _store.set_pid(job_id, static_cast<int>(spawned.pid));

            const bool files = spawned.output_in_files;
            OutputReader out{files ? -1 : spawned.stdout_fd, _limits.subprocess_capture_bytes, {}};
            OutputReader err{files ? -1 : spawned.stderr_fd, _limits.subprocess_capture_bytes, {}};
            const int status = supervise_process(*proc, out, err);
            if (files) {
                out.text = read_output_file(spawned.stdout_fd, _limits.subprocess_capture_bytes);
                err.text = read_output_file(spawned.stderr_fd, _limits.subprocess_capture_bytes);
            }
            CapturedText stdout_capture = std::move(out.text);
            CapturedText stderr_capture = std::move(err.text);
            res.stdout_str = std::move(stdout_capture.text);
            res.stderr_str = std::move(stderr_capture.text);
            res.stdout_bytes = stdout_capture.total_bytes;
            res.stderr_bytes = stderr_capture.total_bytes;
            res.stdout_truncated = stdout_capture.truncated;
            res.stderr_truncated = stderr_capture.truncated;
            if (status >= 0 && WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
            else if (status >= 0 && WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
            else res.exit_code = -1;
        }
#endif
        proc->alive.store(false);
        nlohmann::json data = nlohmann::json::object();
        if (auto snapshot = _store.get(job_id); snapshot.has_value() && snapshot->data.is_object()) {
            data = snapshot->data;
        }
        store_process_output(data, "stdout", res.stdout_str, res.stdout_bytes, res.stdout_truncated, _limits);
        store_process_output(data, "stderr", res.stderr_str, res.stderr_bytes, res.stderr_truncated, _limits);
        data["exit_code"] = res.exit_code;
        auto parsed = nlohmann::json::parse(res.stdout_str, nullptr, false);
        if (!parsed.is_discarded()) {
            const json compact = (type == "scan")
                ? compact_scan_job_result(parsed, _limits)
                : ((type == "scan-metrics")
                    ? compact_scan_metrics_job_result(parsed, _limits)
                    : compact_json_for_job_storage(parsed, _limits));
            data["result"] = compact;
            if (compact.is_object()) {
                for (auto it = compact.begin(); it != compact.end(); ++it) {
                    if (!data.contains(it.key()) || data[it.key()].is_null()) {
                        data[it.key()] = it.value();
                    }
                }
            }
            if (type == "scan-metrics") {
                write_scan_metrics_cache(cwd, job_id, data, compact);
            }
        }
        JobState final_state;
        if (proc->cancelled.load()) {
            final_state = JobState::cancelled;
            _store.update_state(job_id, final_state, data);
        } else if (res.exit_code == 0) {
            final_state = JobState::ok;
            _store.update_state(job_id, final_state, data);
        } else {
            final_state = JobState::error;
            std::string why = res.stderr_str.empty() ? "exit " + std::to_string(res.exit_code)
                                                     : last_words(res.stderr_str, 256);
            // pcc-run logs its course to stderr; why it failed stands in its result.
            if (type == "pcc_run" && parsed.is_object() && parsed.contains("error") && parsed["error"].is_string()) {
                const std::string told = parsed["error"].get<std::string>();
                if (!told.empty()) why = told.substr(0, 256);
            }
            _store.update_state(job_id, final_state, data, why);
        }
        _store.set_pid(job_id, std::nullopt);
        if (on_complete) {
            try {
                on_complete(job_id, final_state);
            } catch (...) {
                // A follow-up hook must never take the worker thread down with it.
            }
        }
        std::lock_guard<std::mutex> lk(_procs_mutex);
        _procs.erase(job_id);
    };
    try {
        proc->thread = std::thread(std::move(work));
        proc->thread.detach();
    } catch (const std::exception& e) {
        // Nobody works on this job: it must not stay `running` and keep its run directory busy.
        {
            std::lock_guard<std::mutex> lk(_procs_mutex);
            _procs.erase(job_id);
        }
        _store.update_state(job_id, JobState::error, nullptr, std::string("cannot start the job's thread: ") + e.what());
        throw;
    }
    return job_id;
}

/// @brief Cancels cancel.
/// @details This implementation captures subprocess output and coordinates asynchronous cancellable jobs; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
/// @brief Cancels one tracked background process by job id.
/// @details Sets the cooperative cancellation flag, terminates the live process group when
/// possible, and lets the worker thread finalize the job state.
bool SubprocessManager::cancel(const std::string& job_id) {
    std::lock_guard<std::mutex> lk(_procs_mutex);
    auto it = _procs.find(job_id);
    if (it == _procs.end()) return _store.cancel(job_id);
    auto proc = it->second;
    _store.cancel(job_id);
#ifndef _WIN32
    // The worker thread that waits for the process sends SIGTERM (and later
    // SIGKILL) once the flag is set. It alone may signal: only it knows the
    // pid has not been reaped and reused yet.
    try {
        std::thread([proc]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            proc->cancelled.store(true);
        }).detach();
    } catch (const std::exception&) {
        proc->cancelled.store(true);
    }
#else
    proc->cancelled.store(true);
#endif
    return true;
}

bool SubprocessManager::has_live_process(const std::string& job_id) const {
    std::lock_guard<std::mutex> lk(_procs_mutex);
    const auto it = _procs.find(job_id);
    return it != _procs.end() && it->second->alive.load();
}
