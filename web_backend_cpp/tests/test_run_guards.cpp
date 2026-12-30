// One run directory, one runner: resume, start and delete refuse a directory something works in, and
// stop ends exactly the run it names. The runner is the harmless fake of the fixtures; it only sleeps.
#include "backend_test_harness.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <functional>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::string g_runner;

/// A runner that no backend started (or whose backend is gone).
class Runner {
public:
    explicit Runner(std::vector<std::string> args, const std::string& cwd = "/") {
        args.insert(args.begin(), g_runner);
        _pid = fork();
        if (_pid < 0) throw TestFailure("fork failed");
        if (_pid == 0) {
            setpgid(0, 0);
            const int null_fd = ::open("/dev/null", O_RDWR);
            dup2(null_fd, STDOUT_FILENO);
            dup2(null_fd, STDERR_FILENO);
            if (chdir(cwd.c_str()) != 0) _exit(126);
            std::vector<char*> argv;
            for (auto& arg : args) argv.push_back(arg.data());
            argv.push_back(nullptr);
            execv(argv[0], argv.data());
            _exit(127);
        }
        setpgid(_pid, _pid);
        // Seen by the backend only once the fake runner has replaced this process.
        for (int i = 0; i < 200 && slurp_file("/proc/" + std::to_string(_pid) + "/cmdline").rfind(g_runner, 0) != 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;
    ~Runner() {
        if (!alive()) return;
        kill(_pid, SIGKILL);
        waitpid(_pid, nullptr, 0);
    }
    bool alive() {
        if (_pid <= 0) return false;
        if (waitpid(_pid, nullptr, WNOHANG) == 0) return true;
        _pid = -1;
        return false;
    }
    bool ends() {
        for (int i = 0; i < 40; ++i) {
            if (!alive()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return false;
    }

private:
    pid_t _pid{-1};
};

const std::string kConfig = "data:\n  color_mode: OSC\n";
const std::string kNewConfig = "data:\n  color_mode: OSC\nhypermetric_stretch:\n  sensor_profile: rec709\n";

/// A finished run that can be resumed from BGE on, in any runs directory of the fixture.
fs::path resumable(BackendHarness& harness, const std::string& relative) {
    harness.make_file(relative + "/config.yaml", kConfig);
    harness.make_file(relative + "/logs/run_events.jsonl", json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}).dump() + "\n");
    harness.make_file(relative + "/artifacts/run_provenance.json", "{\"execution_scope\":\"forward_drizzle_m1_m3\"}\n");
    return harness.fixture_root() / relative;
}

long http(const json& answer) { return answer["_http_status"].get<long>(); }
std::string error_code(const json& answer) {
    return answer.contains("error") && answer["error"].is_object() ? answer["error"].value("code", std::string()) : std::string();
}
json active_jobs(const BackendHarness& harness) {
    json active = json::array();
    const json answer = harness.get_json("/api/jobs?limit=500");
    for (const auto& job : answer["items"])
        if (job["state"] == "running" || job["state"] == "pending") active.push_back(job);
    return active;
}
void wait_until(const std::function<bool()>& reached, const std::string& what) {
    for (int i = 0; i < 100; ++i) {
        if (reached()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    throw TestFailure("not reached: " + what);
}
/// Runners that work below the fixture. A stopped job is over at once, its process a little later.
std::vector<pid_t> runners_of(const BackendHarness& harness) {
    std::vector<pid_t> found;
    for (const auto& entry : fs::directory_iterator("/proc")) {
        const std::string name = entry.path().filename().string();
        if (name.find_first_not_of("0123456789") != std::string::npos) continue;
        const std::string cmdline = slurp_file(entry.path() / "cmdline");
        if (cmdline.rfind(g_runner, 0) == 0 && cmdline.find(harness.fixture_root().string() + "/") != std::string::npos)
            found.push_back(static_cast<pid_t>(std::stoi(name)));
    }
    return found;
}
void wait_until_free(const BackendHarness& harness) {
    wait_until([&] { return active_jobs(harness).empty() && runners_of(harness).empty(); }, "no active job or runner");
}

json resume(const BackendHarness& harness, const std::string& id, json more = json::object()) {
    json body = {{"from_phase", "BGE"}, {"config_yaml", kNewConfig}};
    body.update(more);
    return harness.post_json("/api/runs/" + id + "/resume", body);
}
json stop(const BackendHarness& harness, const std::string& id, const json& body = json::object(), const std::string& query = "") {
    return harness.post_json("/api/runs/" + id + "/stop" + query, body);
}
void expect_nothing_stopped(const json& answer, long status, const std::string& reason, const std::string& what) {
    expect_equal(http(answer), status, what + ": status, " + answer.dump());
    expect_true(!answer["ok"].get<bool>(), what + ": ok");
    expect_equal(answer["reason"].get<std::string>(), reason, what + ": reason");
    expect_true(answer["cancelled_jobs"].empty() && answer["killed_pids"].empty(), what + ": nothing named");
}

void resume_while_running(BackendHarness& harness, const std::string& input) {
    const auto dir = resumable(harness, "runs/busy");
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", "busy"}, {"color_mode", "OSC"}});
    expect_equal(http(started), 202L, "start: " + started.dump());
    const std::string config = slurp_file(dir / "config.yaml");

    const auto refused = resume(harness, "busy");
    expect_equal(http(refused), 409L, "resume of a running run: " + refused.dump());
    expect_equal(error_code(refused), "RUN_ACTIVE", "resume of a running run");
    expect_equal(refused["error"]["details"]["reason"].get<std::string>(), "job_active", "reason");
    expect_equal(refused["error"]["details"]["job_id"].get<std::string>(), started["job_id"].get<std::string>(), "names the job");
    const auto probe = resume(harness, "busy", {{"dry_run", true}});
    expect_equal(http(probe), 409L, "dry_run of a running run");
    expect_equal(error_code(probe), "RUN_ACTIVE", "dry_run says the same");
    expect_equal(slurp_file(dir / "config.yaml"), config, "the running run's config is untouched");
    const auto linked = harness.fixture_root() / "runs_link";
    fs::create_directory_symlink(harness.fixture_root() / "runs", linked);
    expect_equal(error_code(resume(harness, "busy", {{"run_dir", (linked / "busy").string()}})), "RUN_ACTIVE", "the same directory under another name");
    const auto again = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", "busy"}, {"color_mode", "OSC"}});
    expect_equal(error_code(again), "RUN_ACTIVE", "second start into the directory: " + again.dump());
    expect_equal(error_code(harness.post_json("/api/runs/busy/delete", json::object())), "RUN_ACTIVE", "delete of a running run");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 1L, "still one job");

    // Stopped, the job is over at once, its process is not.
    expect_true(stop(harness, "busy")["ok"].get<bool>(), "stop");
    expect_equal(error_code(resume(harness, "busy")), "RUN_ACTIVE", "resume while the stopped process still lives");
    json later;
    wait_until([&] { later = resume(harness, "busy"); return http(later) == 202; }, "resume after the process ended");
    expect_equal(error_code(resume(harness, "busy")), "RUN_ACTIVE", "resume during a resume");
    expect_true(stop(harness, "busy")["ok"].get<bool>(), "stop the resume");
    wait_until_free(harness);
}

void two_resumes_at_once(BackendHarness& harness) {
    const auto dir = resumable(harness, "runs/twice");
    constexpr int kRequests = 6;
    std::vector<json> answers(kRequests);
    std::vector<std::thread> threads;
    for (int i = 0; i < kRequests; ++i) threads.emplace_back([&, i] {
        try { answers[i] = resume(harness, "twice", {{"config_yaml", kNewConfig + "# request " + std::to_string(i) + "\n"}}); }
        catch (const std::exception& e) { answers[i] = {{"_http_status", 0}, {"what", e.what()}}; }
    });
    for (auto& thread : threads) thread.join();
    int accepted = -1;
    for (int i = 0; i < kRequests; ++i) {
        if (http(answers[i]) == 202) {
            expect_equal(static_cast<long>(accepted), -1L, "only one resume is accepted");
            accepted = i;
        } else {
            expect_equal(error_code(answers[i]), "RUN_ACTIVE", "the others are refused: " + answers[i].dump());
        }
    }
    expect_true(accepted >= 0, "one resume is accepted");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 1L, "exactly one job");
    expect_equal(slurp_file(dir / "config.yaml"), kNewConfig + "# request " + std::to_string(accepted) + "\n", "config of the accepted request");
    const json revisions = harness.get_json("/api/runs/twice/config-revisions")["items"];
    long selected = 0;
    for (const auto& revision : revisions) selected += revision.dump().find("resume_selected_config") != std::string::npos;
    expect_equal(selected, 1L, "config.yaml replaced once: " + revisions.dump());
    expect_true(stop(harness, "twice")["ok"].get<bool>(), "stop");
    wait_until_free(harness);
}

void same_id_in_two_directories(BackendHarness& harness) {
    const auto a = resumable(harness, "runs_a/same");
    const auto b = resumable(harness, "runs_b/same");
    Runner in_a({"reconstruct", "--runs-dir", a.parent_path().string(), "--run-id", "same"});
    Runner in_b({"reconstruct", "--runs-dir", b.parent_path().string(), "--run-id", "same"});
    const auto ambiguous = stop(harness, "same");
    expect_nothing_stopped(ambiguous, 409, "RUN_STOP_AMBIGUOUS", "one id, two running directories");
    expect_equal(static_cast<long>(ambiguous["error"]["details"]["run_dirs"].size()), 2L, "names both");
    expect_true(in_a.alive() && in_b.alive(), "both go on");
    const auto one = stop(harness, "same", {{"run_dir", a.string()}});
    expect_true(one["ok"].get<bool>(), "stop by run_dir: " + one.dump());
    expect_true(in_a.ends(), "the named one ended");
    expect_true(in_b.alive(), "the other one goes on");
    // The directory decides, not the id: a is free, b is not.
    expect_equal(error_code(resume(harness, "same_b", {{"run_dir", b.string()}})), "RUN_ACTIVE", "resume of the busy directory");
    expect_equal(http(resume(harness, "same", {{"run_dir", a.string()}, {"dry_run", true}})), 200L, "resume of the free directory");
    expect_nothing_stopped(stop(harness, "same", json::object(), "?runs_dir=" + a.parent_path().string()), 200, "RUN_NOT_ACTIVE", "stop by runs_dir");
    expect_true(in_b.alive(), "the other one still goes on");
    expect_true(stop(harness, "same", json::object(), "?runs_dir=" + b.parent_path().string())["ok"].get<bool>(), "stop by the right runs_dir");
    expect_true(in_b.ends(), "ended");
}

void stop_is_exact(BackendHarness& harness) {
    const auto dir = resumable(harness, "runs/M66-2");
    const std::string runs = dir.parent_path().string();
    Runner longer({"reconstruct", "--input-dir", "/lights/M66", "--runs-dir", runs, "--run-id", "M66-2"});
    Runner resumed({"resume-reconstruction", "--run-dir", (dir.parent_path() / "M66-3").string(), "--from-phase", "BGE"});

    // Only M66-2 begins with "M66": the lookup by prefix must not stand for it here.
    expect_nothing_stopped(stop(harness, "M66"), 404, "NOT_FOUND", "a part of an id, no directory");
    resumable(harness, "runs/M66");
    expect_nothing_stopped(stop(harness, "M66"), 200, "RUN_NOT_ACTIVE", "a part of an id, idle directory");
    expect_nothing_stopped(stop(harness, "no_such_run"), 404, "NOT_FOUND", "unknown run");
    expect_nothing_stopped(stop(harness, "%20"), 400, "BAD_REQUEST", "empty id");
    expect_nothing_stopped(stop(harness, "%2F"), 400, "BAD_REQUEST", "root");
    expect_nothing_stopped(stop(harness, "reconstruct"), 404, "NOT_FOUND", "another argument of the runner");
    expect_nothing_stopped(stop(harness, "pending"), 200, "RUN_NOT_ACTIVE", "pending without a job");
    expect_true(longer.alive() && resumed.alive(), "no runner was ended");

    // The same search decides about status, resume and delete.
    harness.make_file("runs/M66/logs/run_events.jsonl", json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}}).dump() + "\n");
    harness.make_file("runs/M66-2/logs/run_events.jsonl", json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}}).dump() + "\n");
    expect_equal(harness.get_json("/api/runs/M66/status")["status"].get<std::string>(), "aborted", "M66 is not alive because M66-2 is");
    expect_equal(harness.get_json("/api/runs/M66-2/status")["status"].get<std::string>(), "running", "M66-2 is alive");
    expect_equal(http(resume(harness, "M66", {{"dry_run", true}})), 200L, "M66 can be resumed");
    const auto refused = resume(harness, "M66-2");
    expect_equal(error_code(refused), "RUN_ACTIVE", "a runner without a job counts");
    expect_equal(refused["error"]["details"]["reason"].get<std::string>(), "process_running", "reason");
    expect_equal(slurp_file(dir / "config.yaml"), kConfig, "config untouched");
    expect_equal(error_code(harness.post_json("/api/runs/M66-2/delete", json::object())), "RUN_ACTIVE", "delete is refused too");
    expect_true(fs::exists(dir / "config.yaml"), "files kept");

    expect_true(stop(harness, "M66-2")["ok"].get<bool>(), "the exact id");
    expect_true(longer.ends(), "ended");
    expect_true(resumed.alive(), "M66-3 goes on");
    expect_equal(http(harness.post_json("/api/runs/M66/delete", {{"allow_incomplete_snapshot", true}})), 200L, "the idle one can be deleted");
}

void orphan_after_restart(BackendHarness& harness) {
    const auto dir = resumable(harness, "runs/orphan");
    const std::string runs = dir.parent_path().string();
    // Started here and not by the backend: a runner inherits its backend's listening socket, and the
    // next backend could not take the port while it lives.
    Runner orphan({"reconstruct", "--runs-dir", runs, "--run-id", "orphan"});
    Runner other({"resume-reconstruction", "--run-dir", runs + "/orphan-2"});
    harness.restart();
    expect_true(active_jobs(harness).empty(), "the new backend knows no job");
    expect_equal(error_code(resume(harness, "orphan")), "RUN_ACTIVE", "the orphan is seen");
    const auto stopped = stop(harness, "orphan");
    expect_true(stopped["ok"].get<bool>(), "the orphan is ended: " + stopped.dump());
    expect_equal(static_cast<long>(stopped["killed_pids"].size()), 1L, "exactly one process");
    expect_true(orphan.ends() && other.alive(), "only the named one");
    expect_nothing_stopped(stop(harness, "orphan"), 200, "RUN_NOT_ACTIVE", "it is gone");
    const auto second = stop(harness, "orphan-2", {{"run_dir", runs + "/orphan-2"}});
    expect_true(second["ok"].get<bool>() && other.ends(), "a resume by its directory: " + second.dump());
}

void pending_and_queue(BackendHarness& harness, const std::string& input) {
    auto start = [&](const std::string& id) {
        const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"}});
        expect_equal(http(started), 202L, "start: " + started.dump());
    };
    start("one");
    start("two");
    expect_nothing_stopped(stop(harness, "pending"), 409, "RUN_STOP_AMBIGUOUS", "pending with two runs");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 2L, "both go on");
    expect_true(stop(harness, "one")["ok"].get<bool>(), "stop one");
    const auto pending = stop(harness, "pending");
    expect_true(pending["ok"].get<bool>(), "pending with one run: " + pending.dump());
    wait_until_free(harness);

    // A queue: its items count from the start on, and it is one run for "pending".
    const auto queued = harness.post_json("/api/runs/start", {{"run_id", "night"}, {"color_mode", "OSC"}, {"queue", json::array({
        {{"input_dir", input}, {"filter", "L"}}, {{"input_dir", input}, {"filter", "R"}}})}});
    expect_equal(http(queued), 202L, "queue: " + queued.dump());
    const auto waiting = resumable(harness, "runs/night/R");
    const auto refused = resume(harness, "night%2FR", {{"run_dir", waiting.string()}});
    expect_equal(http(harness.post_json("/api/runs/start", {{"run_id", "night"}, {"color_mode", "OSC"}, {"queue", json::array({
        {{"input_dir", input}, {"filter", "R"}}})}})), 409L, "second queue over a waiting item");
    expect_equal(error_code(harness.post_json("/api/runs/night/delete", json::object())), "RUN_ACTIVE", "delete of the queue's root");
    wait_until([&] { return active_jobs(harness).size() == 2; }, "the queue's first run");
    const auto stopped = stop(harness, "pending");
    expect_true(stopped["ok"].get<bool>(), "a queue and its run are one: " + stopped.dump());
    wait_until_free(harness);
    expect_true(refused["_http_status"].get<long>() == 409 || refused["_http_status"].get<long>() == 404, "waiting item: " + refused.dump());
    expect_equal(slurp_file(waiting / "config.yaml"), kConfig, "the waiting item was neither resumed nor begun");
    expect_equal(harness.get_json("/api/jobs/" + queued["job_id"].get<std::string>())["state"].get<std::string>(), "cancelled", "queue stopped");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
#ifndef __linux__
    return 0;  // runner processes are found over /proc
#endif
    // Longer than any case: a runner here ends only by a stop.
    ::setenv("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS", "60000", 1);
    g_runner = argv[3];
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();
        harness.make_file("inputs/lights/frame_0001.fit");
        const std::string input = (harness.fixture_root() / "inputs" / "lights").string();
        resume_while_running(harness, input);
        two_resumes_at_once(harness);
        same_id_in_two_directories(harness);
        stop_is_exact(harness);
        pending_and_queue(harness, input);
        orphan_after_restart(harness);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        for (const pid_t pid : runners_of(harness)) kill(pid, SIGKILL);  // still asleep
        harness.stop();
        return 1;
    }
    return 0;
}
