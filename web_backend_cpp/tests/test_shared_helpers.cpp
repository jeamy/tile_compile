// Unit checks of the header-only helpers the routes and services share
// (base64url run ids, ISO timestamps, the run event file, /proc argv).
#include "base64url.hpp"
#include "mounts.hpp"
#include "proc_scan.hpp"
#include "run_event_file.hpp"
#include "runner_commands.hpp"
#include "time_utils.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/wait.h>

namespace fs = std::filesystem;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}
}  // namespace

/// Started once more in a mount namespace, where `argv[2]` is mounted: removes the tree `argv[1]`.
int remove_with_a_mount(const char* tree) {
    try {
        remove_tree_here(tree);
    } catch (const MountFound& e) {
        std::cout << e.mount_point.string();
        return 7;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--remove") return remove_with_a_mount(argv[2]);
    // base64url: "M31_F1/x?" with and without padding, '-'/'_' alphabet.
    check(decode_base64url("TTMxX0YxL3g_") == "M31_F1/x?", "base64url decodes '_' as '/'");
    check(decode_base64url("TTMxX0YxL3g_") == decode_base64url("TTMxX0YxL3g_===="), "padding is optional");
    check(decode_base64url("Pz4-") == "?>>", "base64url decodes '-' as '+'");
    check(decode_base64url("a!b") == "", "a character outside the alphabet gives empty");
    const std::string long_id(4000, 'A');
    check(decode_base64url(long_id).size() == 3000, "long input decodes without overflow");
    check(decode_b64_run_id("b64_TTMxX0YxL3g_") == "M31_F1/x?", "b64_ run id is decoded");
    check(decode_b64_run_id("b64_!!") == "b64_!!", "undecodable b64_ run id comes back unchanged");
    check(decode_b64_run_id("plain_run") == "plain_run", "plain run id comes back unchanged");

    // ISO timestamps.
    const auto base = parse_iso_utc_seconds("2026-03-10T10:00:00Z");
    check(base && *base == 1773136800.0, "whole seconds, Z");
    const auto frac = parse_iso_utc_seconds("2026-03-10T10:00:00.250Z");
    check(frac && std::fabs(*frac - (*base + 0.25)) < 1e-6, "fraction");
    check(parse_iso_utc_seconds("2026-03-10T10:00:00.xyZ") == base, "non-digit fraction is ignored");
    check(!parse_iso_utc_seconds("garbage"), "garbage does not parse");
    check(!parse_iso_utc_seconds("2026-03-10"), "date only does not parse");

    // Run event file: canonical first, legacy names as fallback.
    const fs::path root = fs::temp_directory_path() / ("tc_shared_helpers_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "logs");
    check(!find_run_event_file(root), "no event file");
    std::ofstream(root / "events.jsonl") << "{}\n";
    check(find_run_event_file(root) == root / "events.jsonl", "legacy events.jsonl");
    std::ofstream(root / "logs" / "run_events.jsonl") << "{}\n";
    check(find_run_event_file(root) == root / "logs" / "run_events.jsonl", "canonical file wins");
    fs::remove_all(root);

    // /proc argv.
    const auto self_argv = read_process_argv("/proc/self");
    check(!self_argv.empty(), "own argv readable");
    check(join_argv({"a", "b c", "d"}) == "a b c d", "join_argv");
    check(argv_is_runner_exe({"/opt/x/tile_compile_runner", "reconstruct"}, "other"), "runner by stem");
    check(argv_is_runner_exe({"/opt/x/my_runner"}, "my_runner"), "runner by configured name");
    check(!argv_is_runner_exe({"/usr/bin/bash"}, "my_runner"), "not a runner");
    check(!argv_is_runner_exe({}, "my_runner"), "empty argv");

    // The run of a runner command: whole values, never a part of the text.
    fs::create_directories(root / "proc");
    {
        std::ofstream raw(root / "proc" / "cmdline", std::ios::binary);
        const std::string text("/x/tile_compile_runner\0reconstruct\0--run-id\0\0--runs-dir\0/r\0", 59);
        raw.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    const auto with_empty = read_process_argv(root / "proc");
    check(with_empty.size() == 6 && with_empty[3].empty(), "an empty argument is kept");
    check(runner_target_from_argv(with_empty).run_id.empty() && runner_target_from_argv(with_empty).run_dir.empty(),
          "an empty --run-id names no run");
    const auto started = runner_target_from_argv({"r", "reconstruct", "--input-dir", "/in/M66", "--runs-dir", (root / "runs").string(), "--run-id", "M66-2"});
    check(started.run_id == "M66-2" && started.run_dir == canonical_run_dir(root / "runs" / "M66-2"), "run dir from --runs-dir and --run-id");
    check(!same_run_dir(started.run_dir, canonical_run_dir(root / "runs" / "M66")), "M66 is not M66-2");
    check(runner_target_from_argv({"r", "resume-reconstruction", "--run-dir", "runs/../runs/A/"}, root).run_dir == canonical_run_dir(root / "runs" / "A"),
          "relative --run-dir from the process's own folder");
    check(runner_target_from_argv({"r", "resume-reconstruction", "--run-dir=" + (root / "A").string()}).run_dir == canonical_run_dir(root / "A"), "--run-dir=value");
    fs::create_directories(root / "real");
    fs::create_directory_symlink(root / "real", root / "link");
    check(same_run_dir(canonical_run_dir(root / "link"), canonical_run_dir(root / "real")), "a link names the same directory");
    check(!same_run_dir({}, {}), "no directory equals none");
    const fs::path custom = canonical_run_dir(root / "custom");
    check(runs_dir_of(custom / "M66", "M66") == custom, "runs dir of a run");
    check(runs_dir_of(custom / "night" / "L", "night/L") == custom, "runs dir of a queue's run");
    check(runs_dir_of(custom / "night" / "L", "day/L") == custom / "night", "another id: the parent");
    check(runs_dir_of(custom / "M66", "") == custom, "no id: the parent");
    fs::remove_all(root);

    // Mounts below a directory, by whole path components.
    check(decode_mount_point("/a\\040b\\134c") == "/a b\\c", "escapes of the mount table");
    fs::create_directories(root / "run" / "deep");
    {
        std::ofstream table(root / "mountinfo");
        table << "1 0 0:1 / / rw - ext4 x rw\n2 1 0:1 /src /runs/M66/own\\040lights rw shared:1 - ext4 x rw\n3 1 0:2 / /runs/M66-2 rw - tmpfs t rw\n";
    }
    check(mounts_below("/runs/M66", root / "mountinfo") == std::vector<fs::path>{"/runs/M66/own lights"}, "the mount inside, not the neighbour's");
    check(mounts_below("/runs/M66-2", root / "mountinfo") == std::vector<fs::path>{"/runs/M66-2"}, "the directory itself is a mount");
    check(mounts_below(root / "run", root / "mountinfo").empty(), "nothing mounted");
    if (fs::is_directory("/dev/shm"))
        check(mounts_below("/dev", root / "mountinfo").empty(), "another device that is no mount, as a btrfs subvolume");
    fs::create_directory_symlink("/proc", root / "run" / "deep" / "link");
    check(mounts_below(root / "run", root / "none").empty(), "a link to another device is not followed");
    if (fs::is_directory("/dev/shm")) {
        const auto devices = mounts_below("/dev", root / "none");
        check(std::find(devices.begin(), devices.end(), fs::path("/dev/shm")) != devices.end(), "another device counts without a mount table");
    }
    fs::remove_all(root);

    // The removal itself: links are removed, not followed, and a mount that came after the check is not entered.
    const fs::path tree = root / "tree", kept = root / "kept";
    fs::create_directories(tree / "a" / "b");
    fs::create_directories(kept);
    std::ofstream(kept / "light.fit") << "LIGHT";
    std::ofstream(tree / "a" / "b" / "file") << "x";
    fs::create_directory_symlink(kept, tree / "a" / "link");
    fs::create_symlink(kept / "gone", tree / "dangling");
    remove_tree_here(tree);
    check(!fs::exists(tree) && fs::exists(kept / "light.fit"), "a tree with links");
    fs::create_directory_symlink(kept, root / "linked");
    remove_tree_here(root / "linked");
    check(!fs::exists(fs::symlink_status(root / "linked")) && fs::exists(kept / "light.fit"), "a tree that is a link itself");
    if (std::system("unshare -Urm true 2>/dev/null") == 0) {
        fs::create_directories(tree / "mounted");
        const std::string self = fs::read_symlink("/proc/self/exe").string();
        const std::string line = "unshare -Urm sh -c 'mount --bind \"$1\" \"$2/mounted\" && exec \"$0\" --remove \"$2\"' '" + self + "' '" +
                                 kept.string() + "' '" + tree.string() + "' > '" + (root / "said").string() + "'";
        const int status = std::system(line.c_str());
        std::ifstream said(root / "said");
        const std::string where((std::istreambuf_iterator<char>(said)), std::istreambuf_iterator<char>());
        check(WIFEXITED(status) && WEXITSTATUS(status) == 7 && where == (tree / "mounted").string(), "names the mount: " + where);
        check(fs::exists(kept / "light.fit"), "a bind mount of the same device is not emptied");
    }
    fs::remove_all(root);

    // A process may end between the opening and the reading of its files: the read fails, and that is no error.
    fs::create_directories(root / "ending");
    for (const char* name : {"stat", "cmdline"}) fs::create_symlink("/proc/self/mem", root / "ending" / name);  // opens, then EIO
    try {
        check(read_process_argv(root / "ending").empty(), "no arguments of a process that is gone");
        check(read_process_stat(root / "ending").start_time == 0, "no start time of a process that is gone");
    } catch (const std::exception& e) {
        check(false, std::string("a process that ends while it is read: ") + e.what());
    }
    fs::remove_all(root);

    // A signal goes to the process that was found, not to whatever has its pid now.
    const auto sleeper = [](const char* script) {
        const pid_t pid = fork();
        if (pid == 0) {
            setpgid(0, 0);
            execl("/bin/sh", "sh", "-c", script, static_cast<char*>(nullptr));
            _exit(127);
        }
        setpgid(pid, pid);
        for (int i = 0; i < 100 && read_process_identity(pid).argv.size() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        return pid;
    };
    const pid_t child = sleeper("sleep 60 & wait");
    const ProcessIdentity found = read_process_identity(child);
    check(found.start_time > 0 && is_same_process(found), "a process is recognised");
    ProcessIdentity earlier = found;
    earlier.start_time -= 1;
    check(!terminate_process_group(earlier) && is_same_process(found), "another start time: not signalled");
    ProcessIdentity other = found;
    other.argv.back() += " ";
    check(!terminate_process_group(other) && is_same_process(found), "other arguments: not signalled");
    std::vector<pid_t> group;
    for_each_process([&](int pid, const fs::path& dir, const std::vector<std::string>&) {
        if (read_process_stat(dir).group == child) group.push_back(pid);
        return true;
    });
    check(group.size() == 2, "the shell and its sleep");
    check(terminate_process_group(found), "the process itself is ended");
    for (const pid_t pid : group) check(read_process_argv(fs::path("/proc") / std::to_string(pid)).empty(), "the whole group is ended");
    waitpid(child, nullptr, 0);
    check(!terminate_process_group(found), "a process that is gone");
    const pid_t stubborn = sleeper("trap '' TERM; while :; do sleep 1; done");
    check(terminate_process_group(read_process_identity(stubborn)), "SIGKILL after an ignored SIGTERM");
    int status = 0;
    waitpid(stubborn, &status, 0);
    check(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL, "killed");

    if (failures == 0) std::cout << "shared helpers: all checks passed\n";
    return failures == 0 ? 0 : 1;
}
