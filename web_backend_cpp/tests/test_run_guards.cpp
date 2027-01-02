// One run directory, one runner: resume, start and delete refuse a directory something works in, and
// stop ends exactly the run it names. The runner is the harmless fake of the fixtures; it only sleeps.
#include "backend_test_harness.hpp"
#include "ki_test_support.hpp"
#include "services/pi/pi_database.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <random>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::string g_runner;

/// Run ids that no run of this machine has: a stop here must never mean a real one.
std::string own_id(const std::string& name) {
    static const std::string suffix = [] {
        std::random_device random;
        char text[24];
        std::snprintf(text, sizeof(text), "%08x%08x", random(), random());
        return std::string(text);
    }();
    return "guardtest_" + name + "_" + suffix;
}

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
    harness.make_file(relative + "/outputs/stacked_rgb_solve.fits");  // what a resume from BGE starts from
    return harness.fixture_root() / relative;
}

/// As `resumable`, for a directory a start has already claimed: no run begins into one that holds a run.
void leave_a_run_in(BackendHarness& harness, const std::string& relative) {
    const auto config = slurp_file(harness.fixture_root() / relative / "config.yaml");
    resumable(harness, relative);
    harness.make_file(relative + "/config.yaml", config);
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
long process_in(const fs::path& file) {
    const std::string text = slurp_file(file);
    return text.empty() ? 0 : std::stol(text);
}
bool lives(long pid) {
    const std::string stat = slurp_file("/proc/" + std::to_string(pid) + "/stat");
    const auto close = stat.rfind(')');
    return pid > 0 && close != std::string::npos && stat.compare(close, 3, ") Z") != 0;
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
    const auto dir = harness.fixture_root() / "runs" / own_id("busy");
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", own_id("busy")}, {"color_mode", "OSC"}});
    expect_equal(http(started), 202L, "start: " + started.dump());
    leave_a_run_in(harness, "runs/" + own_id("busy"));
    const std::string config = slurp_file(dir / "config.yaml");

    const auto refused = resume(harness, own_id("busy"));
    expect_equal(http(refused), 409L, "resume of a running run: " + refused.dump());
    expect_equal(error_code(refused), "RUN_ACTIVE", "resume of a running run");
    expect_equal(refused["error"]["details"]["reason"].get<std::string>(), "job_active", "reason");
    expect_equal(refused["error"]["details"]["job_id"].get<std::string>(), started["job_id"].get<std::string>(), "names the job");
    const auto probe = resume(harness, own_id("busy"), {{"dry_run", true}});
    expect_equal(http(probe), 409L, "dry_run of a running run");
    expect_equal(error_code(probe), "RUN_ACTIVE", "dry_run says the same");
    expect_equal(slurp_file(dir / "config.yaml"), config, "the running run's config is untouched");
    const auto linked = harness.fixture_root() / "runs_link";
    fs::create_directory_symlink(harness.fixture_root() / "runs", linked);
    expect_equal(error_code(resume(harness, own_id("busy"), {{"run_dir", (linked / own_id("busy")).string()}})), "RUN_ACTIVE", "the same directory under another name");
    const auto again = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", own_id("busy")}, {"color_mode", "OSC"}});
    expect_equal(error_code(again), "RUN_ACTIVE", "second start into the directory: " + again.dump());
    expect_equal(error_code(harness.post_json("/api/runs/" + own_id("busy") + "/delete", json::object())), "RUN_ACTIVE", "delete of a running run");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 1L, "still one job");

    // Stopped, the job is over at once, its process is not.
    expect_true(stop(harness, own_id("busy"))["ok"].get<bool>(), "stop");
    expect_equal(error_code(resume(harness, own_id("busy"))), "RUN_ACTIVE", "resume while the stopped process still lives");
    json later;
    wait_until([&] { later = resume(harness, own_id("busy")); return http(later) == 202; }, "resume after the process ended");
    expect_equal(error_code(resume(harness, own_id("busy"))), "RUN_ACTIVE", "resume during a resume");
    expect_true(stop(harness, own_id("busy"))["ok"].get<bool>(), "stop the resume");
    wait_until_free(harness);
}

void two_resumes_at_once(BackendHarness& harness) {
    const auto dir = resumable(harness, "runs/" + own_id("twice"));
    constexpr int kRequests = 6;
    std::vector<json> answers(kRequests);
    std::vector<std::thread> threads;
    for (int i = 0; i < kRequests; ++i) threads.emplace_back([&, i] {
        try { answers[i] = resume(harness, own_id("twice"), {{"config_yaml", kNewConfig + "# request " + std::to_string(i) + "\n"}}); }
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
    const json revisions = harness.get_json("/api/runs/" + own_id("twice") + "/config-revisions")["items"];
    long selected = 0;
    for (const auto& revision : revisions) selected += revision.dump().find("resume_selected_config") != std::string::npos;
    expect_equal(selected, 1L, "config.yaml replaced once: " + revisions.dump());
    expect_true(stop(harness, own_id("twice"))["ok"].get<bool>(), "stop");
    wait_until_free(harness);
}

void same_id_in_two_directories(BackendHarness& harness, const std::string& input) {
    const std::string id = own_id("same");
    // Two jobs of this backend: the id alone is not enough.
    std::vector<std::string> dirs;
    for (const char* runs : {"runs_a", "runs_b"}) {
        const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"},
            {"runs_dir", (harness.fixture_root() / runs).string()}});
        expect_equal(http(started), 202L, "start: " + started.dump());
        expect_equal(started["run_dir"].get<std::string>(), fs::weakly_canonical(harness.fixture_root() / runs / id).string(), "start names the directory");
        dirs.push_back(started["run_dir"].get<std::string>());
    }
    const auto ambiguous = stop(harness, id);
    expect_nothing_stopped(ambiguous, 409, "RUN_STOP_AMBIGUOUS", "one id, two running directories");
    expect_equal(static_cast<long>(ambiguous["error"]["details"]["run_dirs"].size()), 2L, "names both");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 2L, "both go on");
    expect_true(stop(harness, id, {{"run_dir", dirs[0]}})["ok"].get<bool>(), "stop by run_dir");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 1L, "only the named one was stopped");
    expect_true(stop(harness, id)["ok"].get<bool>(), "the id is enough for the only job");
    wait_until_free(harness);

    // Runners without a job: the directory decides, not the id. a gets free, b does not.
    const auto a = resumable(harness, "ext_a/" + id);
    const auto b = resumable(harness, "ext_b/" + id);
    Runner in_a({"reconstruct", "--runs-dir", a.parent_path().string(), "--run-id", id});
    Runner in_b({"reconstruct", "--runs-dir", b.parent_path().string(), "--run-id", id});
    expect_true(stop(harness, id, {{"run_dir", a.string()}})["ok"].get<bool>(), "stop by run_dir");
    expect_true(in_a.ends(), "the named one ended");
    expect_true(in_b.alive(), "the other one goes on");
    expect_equal(error_code(resume(harness, own_id("same_b"), {{"run_dir", b.string()}})), "RUN_ACTIVE", "resume of the busy directory");
    expect_equal(http(resume(harness, own_id("same_a"), {{"run_dir", a.string()}, {"dry_run", true}})), 200L, "resume of the free directory");
    expect_nothing_stopped(stop(harness, id, json::object(), "?runs_dir=" + a.parent_path().string()), 200, "RUN_NOT_ACTIVE", "stop by runs_dir");
    expect_true(in_b.alive(), "the other one still goes on");
    expect_true(stop(harness, id, json::object(), "?runs_dir=" + b.parent_path().string())["ok"].get<bool>(), "stop by the right runs_dir");
    expect_true(in_b.ends(), "ended");
}

/// Another backend, a container or a person computes a run of the same id somewhere else.
void foreign_run_of_the_same_id(BackendHarness& harness) {
    const std::string id = own_id("foreign");
    const std::string elsewhere = (harness.fixture_root() / "elsewhere").string();
    fs::create_directories(fs::path(elsewhere) / id);
    Runner foreign({"reconstruct", "--runs-dir", elsewhere, "--run-id", id});
    expect_nothing_stopped(stop(harness, id), 404, "NOT_FOUND", "no directory of our own");
    resumable(harness, "runs/" + id);
    expect_nothing_stopped(stop(harness, id), 200, "RUN_NOT_ACTIVE", "our own directory is idle");
    expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, "our own directory is free");
    expect_true(foreign.alive(), "the foreign run goes on");
    const auto outside = stop(harness, id, {{"run_dir", "/usr/share/" + id}});
    expect_nothing_stopped(outside, 403, "PATH_NOT_ALLOWED", "a directory outside the allowed roots");
    expect_equal(error_code(outside), "PATH_NOT_ALLOWED", "as the other routes say it");
    expect_nothing_stopped(stop(harness, id, json::object(), "?runs_dir=/usr/share"), 403, "PATH_NOT_ALLOWED", "a runs directory outside");
    expect_true(foreign.alive(), "the foreign run still goes on");
}

void stop_is_exact(BackendHarness& harness) {
    const std::string id = own_id("M66"), longer_id = id + "-2", third_id = id + "-3";
    const auto dir = resumable(harness, "runs/" + longer_id);
    const std::string runs = dir.parent_path().string();
    Runner longer({"reconstruct", "--input-dir", "/lights/" + id, "--runs-dir", runs, "--run-id", longer_id});
    Runner resumed({"resume-reconstruction", "--run-dir", runs + "/" + third_id, "--from-phase", "BGE"});

    // Only the longer id begins with this one: the lookup by prefix must not stand for it here.
    expect_nothing_stopped(stop(harness, id), 404, "NOT_FOUND", "a part of an id, no directory");
    resumable(harness, "runs/" + id);
    expect_nothing_stopped(stop(harness, id), 200, "RUN_NOT_ACTIVE", "a part of an id, idle directory");
    expect_nothing_stopped(stop(harness, own_id("none")), 404, "NOT_FOUND", "unknown run");
    expect_nothing_stopped(stop(harness, "%20"), 400, "BAD_REQUEST", "empty id");
    expect_nothing_stopped(stop(harness, "%2F"), 400, "BAD_REQUEST", "root");
    expect_nothing_stopped(stop(harness, "pending"), 200, "RUN_NOT_ACTIVE", "pending without a job");
    expect_true(longer.alive() && resumed.alive(), "no runner was ended");

    // The same search decides about status, resume and delete.
    const std::string began = json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}}).dump() + "\n";
    harness.make_file("runs/" + id + "/logs/run_events.jsonl", began);
    harness.make_file("runs/" + longer_id + "/logs/run_events.jsonl", began);
    expect_equal(harness.get_json("/api/runs/" + id + "/status")["status"].get<std::string>(), "aborted", "not alive because the longer one is");
    expect_equal(harness.get_json("/api/runs/" + longer_id + "/status")["status"].get<std::string>(), "running", "the longer one is alive");
    expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, "the idle one can be resumed");
    const auto refused = resume(harness, longer_id);
    expect_equal(error_code(refused), "RUN_ACTIVE", "a runner without a job counts");
    expect_equal(refused["error"]["details"]["reason"].get<std::string>(), "process_running", "reason");
    expect_equal(slurp_file(dir / "config.yaml"), kConfig, "config untouched");
    expect_equal(error_code(harness.post_json("/api/runs/" + longer_id + "/delete", json::object())), "RUN_ACTIVE", "delete is refused too");
    expect_true(fs::exists(dir / "config.yaml"), "files kept");

    expect_true(stop(harness, longer_id)["ok"].get<bool>(), "the exact id");
    expect_true(longer.ends(), "ended");
    expect_true(resumed.alive(), "the third one goes on");
    expect_equal(http(harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}})), 200L, "the idle one can be deleted");
}

void orphan_after_restart(BackendHarness& harness) {
    const auto dir = resumable(harness, "runs/" + own_id("orphan"));
    const std::string runs = dir.parent_path().string();
    Runner orphan({"reconstruct", "--runs-dir", runs, "--run-id", own_id("orphan")});
    Runner other({"resume-reconstruction", "--run-dir", runs + "/" + own_id("orphan2")});
    harness.restart();
    expect_true(active_jobs(harness).empty(), "the new backend knows no job");
    expect_equal(error_code(resume(harness, own_id("orphan"))), "RUN_ACTIVE", "the orphan is seen");
    const auto stopped = stop(harness, own_id("orphan"));
    expect_true(stopped["ok"].get<bool>(), "the orphan is ended: " + stopped.dump());
    expect_equal(static_cast<long>(stopped["killed_pids"].size()), 1L, "exactly one process");
    expect_true(orphan.ends() && other.alive(), "only the named one");
    expect_nothing_stopped(stop(harness, own_id("orphan")), 200, "RUN_NOT_ACTIVE", "it is gone");
    const auto second = stop(harness, own_id("orphan2"), {{"run_dir", runs + "/" + own_id("orphan2")}});
    expect_true(second["ok"].get<bool>() && other.ends(), "a resume by its directory: " + second.dump());
}

/// The preprocessing begins in no directory something works in.
void preprocessing_of_an_active_run(BackendHarness& harness, const std::string& input) {
    const std::string id = own_id("raw");
    const auto preprocess = [&] {
        return harness.post_json("/api/tools/preprocessing/run", {{"lights_dir", input}, {"run_id", id}, {"config", json::object()}});
    };
    expect_equal(http(harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"}})), 202L, "start");
    const auto refused = preprocess();
    expect_equal(http(refused), 409L, "preprocessing: " + refused.dump());
    expect_equal(error_code(refused), "RUN_ACTIVE", "code");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 1L, "no second job");
    expect_true(!fs::exists(harness.fixture_root() / "runs" / id / "artifacts" / "preprocess"), "nothing was written");
    expect_true(stop(harness, id)["ok"].get<bool>(), "stop");
    json later;
    wait_until([&] { later = preprocess(); return http(later) != 409; }, "the directory is free");
    expect_equal(http(later), 200L, "preprocessing afterwards: " + later.dump());
    expect_equal(harness.wait_for_job(later["job_id"].get<std::string>())["state"].get<std::string>(), "ok", "done");
}

/// A config that is refused is the caller's mistake, not the server's.
void refused_config(BackendHarness& harness, const std::string& input) {
    const auto answer = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", own_id("invalid")}, {"color_mode", "OSC"}, {"config_yaml", "invalid: true\n"}});
    expect_equal(http(answer), 400L, "status: " + answer.dump());
    expect_equal(error_code(answer), "CONFIG_INVALID", "code");
    const std::string id = own_id("picture");
    const auto dir = resumable(harness, "runs/" + id);
    std::ofstream(dir / "broken.fits") << "no picture";
    const auto preview = harness.get("/api/runs/" + id + "/image-preview?path=broken.fits");
    expect_equal(preview.status_code, 400L, "preview: " + preview.body);
    expect_true(preview.body.find("PREVIEW_RENDER_FAILED") != std::string::npos, "code of the preview: " + preview.body);
}

/// The PCC of the tools page writes into no run that is computed, and none begins while it writes there.
void pcc_and_an_active_run(BackendHarness& harness, const std::string& input) {
    const std::string id = own_id("pcc");
    const auto dir = harness.fixture_root() / "runs" / id;
    const auto image = harness.make_file("images/in.fit", "IMAGE"), wcs = harness.make_file("images/in.wcs", "WCS");
    const std::string output = (dir / "outputs" / "stacked_slow.fits").string();
    const auto pcc = [&](const std::string& to) {
        return harness.post_json("/api/tools/pcc/run", {{"input_rgb", image.string()}, {"output_rgb", to}, {"wcs_file", wcs.string()}});
    };
    const auto save = [&](const std::string& to) {
        return harness.post_json("/api/tools/pcc/save-corrected", {{"source_output_rgb", image.string()}, {"output_rgb", to}});
    };
    expect_equal(http(harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"}})), 202L, "start");
    leave_a_run_in(harness, "runs/" + id);
    for (const auto& [what, answer] : {std::pair<std::string, json>{"pcc/run", pcc(output)}, {"save-corrected", save(output)}}) {
        expect_equal(http(answer), 409L, what + ": " + answer.dump());
        expect_equal(error_code(answer), "RUN_ACTIVE", what);
    }
    expect_equal(static_cast<long>(std::distance(fs::directory_iterator(dir / "outputs"), fs::directory_iterator())), 1L, "nothing was written");
    expect_equal(http(save((harness.fixture_root() / "images" / "copy.fit").string())), 200L, "elsewhere");
    expect_true(stop(harness, id)["ok"].get<bool>(), "stop");
    wait_until([&] { return error_code(resume(harness, id, {{"dry_run", true}})) != "RUN_ACTIVE"; }, "the directory is free");

    const auto started = pcc(output);
    expect_equal(http(started), 202L, "PCC of the finished run: " + started.dump());
    const auto refused = resume(harness, id);
    expect_equal(error_code(refused), "RUN_ACTIVE", "resume while a PCC writes: " + refused.dump());
    expect_equal(refused["error"]["details"]["job_type"].get<std::string>(), "pcc_run", "names it");
    expect_equal(error_code(harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}})), "RUN_ACTIVE", "delete while a PCC writes");
    harness.wait_for_job(started["job_id"].get<std::string>(), 20.0);
    expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, "free afterwards");
}

/// A finished run is not told by the job of another run of the same id.
void status_of_two_directories(BackendHarness& harness, const std::string& input) {
    const std::string id = own_id("mixed");
    const auto done = resumable(harness, "done_runs/" + id);
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"},
        {"runs_dir", (harness.fixture_root() / "own_runs").string()}});
    expect_equal(http(started), 202L, "start: " + started.dump());
    const auto status_of = [&](const std::string& dir) {
        return harness.get_json("/api/runs/" + id + "/status?run_dir=" + dir)["status"].get<std::string>();
    };
    const auto live_state = [&](const std::string& dir) {
        ki_test::WsClient live(harness.port(), "", "/api/ws/runs/" + id + "?run_dir=" + dir);
        while (const auto message = live.lies(8000))
            if (message->value("type", std::string()) == "run_status") return message->value("state", std::string());
        return std::string("none");
    };
    const std::string running = started["run_dir"].get<std::string>();
    expect_equal(status_of(running), "running", "the one that is computed");
    expect_equal(status_of(done.string()), "completed", "the finished one");
    expect_equal(live_state(done.string()), "completed", "the finished one, live");
    expect_equal(live_state(running), "running", "the one that is computed, live");
    expect_equal(http(harness.post_json("/api/runs/" + id + "/set-current", {{"run_dir", done.string()}})), 200L, "set current");
    expect_equal(harness.get_json("/api/app/state")["run"]["current"]["status"].get<std::string>(), "completed", "the finished one as the current run");
    expect_true(stop(harness, id, {{"run_dir", running}})["ok"].get<bool>(), "stop");
    expect_equal(status_of(done.string()), "completed", "after the other one was stopped");
    expect_equal(status_of(running), "cancelled", "the stopped one");
    wait_until_free(harness);
}

/// A start in a runs directory of its own is enough for the id to mean two runs; and a run that is a link.
void id_known_from_a_start(BackendHarness& harness, const std::string& input) {
    const std::string id = own_id("twin");
    const auto standard = resumable(harness, "runs/" + id);
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"},
        {"runs_dir", (harness.fixture_root() / "own_runs").string()}});
    expect_equal(http(started), 202L, "start: " + started.dump());
    const fs::path outside = started["run_dir"].get<std::string>();
    expect_true(stop(harness, id, {{"run_dir", outside.string()}})["ok"].get<bool>(), "stop");
    wait_until([&] { return error_code(resume(harness, id, {{"run_dir", outside.string()}, {"dry_run", true}})) != "RUN_ACTIVE"; }, "free");
    const auto refused = harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}});
    expect_true(fs::exists(standard / "config.yaml"), "the one in the runs directory is not deleted: " + refused.dump());
    expect_equal(error_code(refused), "RUN_ID_AMBIGUOUS", "delete by the id alone");
    expect_equal(error_code(resume(harness, id)), "RUN_ID_AMBIGUOUS", "resume by the id alone");

    // A third one, and each is reached by its directory.
    const auto third = resumable(harness, "third_runs/" + id);
    for (const auto& dir : {standard, third})
        expect_equal(http(resume(harness, id, {{"run_dir", dir.string()}, {"dry_run", true}})), 200L, "named: " + dir.string());
    expect_equal(http(harness.post_json("/api/runs/" + id + "/delete", {{"run_dir", third.string()}, {"allow_incomplete_snapshot", true}})), 200L, "delete the third");
    expect_true(!fs::exists(third) && fs::exists(standard) && fs::exists(outside), "only the named one");

    const std::string linked = own_id("link");
    const auto target = resumable(harness, "elsewhere/" + linked);
    const auto link = harness.fixture_root() / "runs" / linked;
    fs::create_directory_symlink(target, link);
    for (const json& body : {json{{"allow_incomplete_snapshot", true}}, json{{"allow_incomplete_snapshot", true}, {"run_dir", link.string()}},
                             json{{"allow_incomplete_snapshot", true}, {"run_dir", link.string() + "/"}}}) {
        const auto answer = harness.post_json("/api/runs/" + linked + "/delete", body);
        expect_true(fs::is_symlink(link) && fs::exists(target / "config.yaml"), "link and run are still there: " + answer.dump());
        expect_equal(http(answer), 409L, "delete of a link");
        expect_equal(error_code(answer), "RUN_DIR_IS_LINK", "code");
        expect_equal(answer["error"]["details"]["target"].get<std::string>(), fs::weakly_canonical(target).string(), "names where it leads");
    }
}

/// Two directories of one id, the second one remembered from an earlier request: the id alone changes neither.
void id_of_two_directories(BackendHarness& harness) {
    const std::string id = own_id("double");
    const auto outside = resumable(harness, "own_runs/" + id);
    expect_equal(http(resume(harness, id, {{"run_dir", outside.string()}, {"dry_run", true}})), 200L, "opened by its directory");
    expect_equal(harness.get_json("/api/runs/" + id + "/status")["run_dir"].get<std::string>(), fs::weakly_canonical(outside).string(), "remembered while it is the only one");
    const auto standard = resumable(harness, "runs/" + id);
    const auto expect_ambiguous = [&](const json& answer, const std::string& what) {
        expect_equal(http(answer), 409L, what + ": " + answer.dump());
        expect_equal(error_code(answer), "RUN_ID_AMBIGUOUS", what);
        expect_equal(static_cast<long>(answer["error"]["details"]["run_dirs"].size()), 2L, what + ": names both");
    };
    const auto deleted = harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}});
    expect_true(fs::exists(outside / "config.yaml") && fs::exists(standard / "config.yaml"), "neither was deleted: " + deleted.dump());
    expect_ambiguous(deleted, "delete");
    expect_ambiguous(resume(harness, id), "resume");
    expect_ambiguous(stop(harness, id), "stop");
    expect_ambiguous(harness.post_json("/api/runs/" + id + "/config-revisions/any/restore", json::object()), "restore");
    expect_ambiguous(harness.post_json("/api/runs/" + id + "/stats", json::object()), "stats");
    expect_ambiguous(harness.get_json("/api/runs/" + id + "/status"), "status");
    expect_true(active_jobs(harness).empty(), "nothing was started");

    // Named by its directory each of them can be reached.
    expect_equal(http(resume(harness, id, {{"run_dir", standard.string()}, {"dry_run", true}})), 200L, "the one in the runs directory");
    expect_equal(http(harness.post_json("/api/runs/" + id + "/delete", {{"run_dir", standard.string()}, {"allow_incomplete_snapshot", true}})), 200L, "delete by run_dir");
    expect_true(!fs::exists(standard) && fs::exists(outside / "config.yaml"), "exactly this one");
    expect_equal(http(harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}})), 200L, "the id is clear again");
    expect_true(!fs::exists(outside), "the other one");
}

/// Name, size and time of everything below a directory.
std::string contents_of(const fs::path& dir) {
    std::vector<std::string> entries;
    for (const auto& entry : fs::recursive_directory_iterator(dir))
        entries.push_back(entry.path().string() + " " + std::to_string(entry.is_regular_file() ? entry.file_size() : 0) + " " +
                          std::to_string(entry.last_write_time().time_since_epoch().count()));
    std::sort(entries.begin(), entries.end());
    std::string all;
    for (const auto& entry : entries) all += entry + "\n";
    return all;
}

/// A run is computed only while something computes it. Without an end it is broken off, on every route alike,
/// and an earlier result stays known.
void run_without_an_end(char** argv) {
    ::setenv("FAKE_TILE_COMPILE_RUNNER_EVENTS", "1", 1);
    struct Reset { ~Reset() { ::unsetenv("FAKE_TILE_COMPILE_RUNNER_EVENTS"); } } reset;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    const auto phase = [](const char* type, const char* name) {
        json event = {{"ts", "2026-03-10T10:00:00Z"}, {"type", type}, {"phase_name", name}};
        if (std::string(type) == "phase_end") event["status"] = "ok";
        return event;
    };
    const json start = {{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_start"}}, end = {{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}};
    const auto log = [&](const std::string& id, const std::vector<json>& events) {
        const auto dir = resumable(harness, "runs/" + id);
        std::string text;
        for (auto event : events) { event["run_id"] = id; text += event.dump() + "\n"; }
        harness.make_file("runs/" + id + "/logs/run_events.jsonl", text);
        fs::remove(dir / "outputs" / "stacked_rgb_solve.fits");  // a picture is what this is about
        return dir;
    };
    const auto expect_told = [&](const std::string& id, const std::string& status, bool picture, const std::string& what) {
        const json listed = harness.get_json("/api/runs");
        json in_list, recent;
        for (const auto& run : listed["items"]) if (run["run_id"] == id) in_list = run;
        expect_true(in_list.is_object(), what + ": listed");
        expect_equal(in_list["status"].get<std::string>(), status, what + ": list");
        expect_true(in_list["has_result_image"].get<bool>() == picture, what + ": picture in the list");
        const json told = harness.get_json("/api/runs/" + id + "/status");
        expect_equal(told["status"].get<std::string>(), status, what + ": status");
        expect_true(told["has_result_image"].get<bool>() == picture, what + ": picture in the status");
        harness.post_json("/api/runs/" + id + "/set-current", json::object());
        const json app = harness.get_json("/api/app/state");
        expect_equal(app["run"]["current"]["status"].get<std::string>(), status, what + ": current run");
        for (const auto& run : app["history"]["recent"]) if (run["run_id"] == id) recent = run;
        if (recent.is_object()) expect_equal(recent["status"].get<std::string>(), status, what + ": recent runs");
        return told;
    };
    const auto phase_status = [](const json& status, const std::string& name) {
        for (const auto& item : status["phases"]) if (item["phase"] == name) return item["status"].get<std::string>();
        return std::string("none");
    };

    // The resume that was stopped: after the end of the run its log goes on with a phase.
    const std::string stopped = own_id("stopped");
    const auto dir = log(stopped, {start, phase("phase_start", "PCC"), phase("phase_end", "PCC"), phase("phase_start", "HYPERMETRIC_STRETCH"),
                                   phase("phase_end", "HYPERMETRIC_STRETCH"), end, phase("phase_start", "PCC")});
    harness.make_file("runs/" + stopped + "/outputs/stacked_rgb_pcc.fits", "PICTURE");
    const std::string before = contents_of(dir);
    const json told = expect_told(stopped, "aborted", true, "a stopped resume");
    expect_equal(phase_status(told, "PCC"), "aborted", "the phase it was in");
    expect_equal(phase_status(told, "HYPERMETRIC_STRETCH"), "pending", "what it would have made anew");
    const std::string between = own_id("between");
    log(between, {start, phase("phase_start", "PCC"), phase("phase_end", "PCC"), end, phase("phase_start", "PCC"), phase("phase_end", "PCC")});
    expect_told(between, "aborted", false, "a resume stopped between two phases");
    const std::string late = own_id("late");
    log(late, {start, phase("phase_start", "PCC"), phase("phase_end", "PCC")});
    expect_told(late, "aborted", false, "a run stopped after its PCC, before its end");
    const std::string first = own_id("first");
    const auto first_dir = log(first, {start, phase("phase_start", "SCAN_INPUT"), phase("phase_end", "SCAN_INPUT"), phase("phase_start", "CHANNEL_SPLIT")});
    expect_told(first, "aborted", false, "a run stopped in a phase");
    const std::string done = own_id("done");
    const auto done_dir = log(done, {start, phase("phase_start", "PCC"), phase("phase_end", "PCC"), end, phase("phase_start", "PCC"), phase("phase_end", "PCC"), end});
    const std::string done_before = contents_of(done_dir);
    expect_told(done, "completed", false, "a resume that ended");
    harness.restart();
    expect_told(stopped, "aborted", true, "after a restart");
    expect_told(done, "completed", false, "after a restart, ended");
    expect_equal(contents_of(dir), before, "reading writes nothing into a run");
    expect_equal(contents_of(done_dir), done_before, "nor into a completed one");

    // Somebody computes it: a process without a job, though its log is between two phases.
    log(first, {start, phase("phase_start", "SCAN_INPUT"), phase("phase_end", "SCAN_INPUT")});
    expect_told(first, "aborted", false, "between two phases and nobody there");
    {
        Runner orphan({"resume-reconstruction", "--run-dir", first_dir.string(), "--from-phase", "PCC"});
        expect_told(first, "running", false, "a process without a job");
    }
    expect_told(first, "aborted", false, "its process is gone");

    // The whole way over the backend.
    const std::string whole = own_id("whole");
    const auto whole_dir = log(whole, {start, phase("phase_start", "BGE"), phase("phase_end", "BGE"), end});
    expect_told(whole, "completed", false, "before the resume");
    harness.make_file("runs/" + whole + "/outputs/stacked_rgb_solve.fits");
    const auto resumed = resume(harness, whole);
    fs::remove(whole_dir / "outputs" / "stacked_rgb_solve.fits");
    expect_equal(http(resumed), 202L, "resume: " + resumed.dump());
    wait_until([&] { return slurp_file(whole_dir / "logs" / "run_events.jsonl").find("phase_progress") != std::string::npos; }, "the resume writes");
    expect_told(whole, "running", false, "while it is resumed");
    expect_true(stop(harness, whole)["ok"].get<bool>(), "stop");
    wait_until_free(harness);
    const json cancelled = expect_told(whole, "cancelled", false, "stopped by this backend");
    expect_equal(phase_status(cancelled, "BGE"), "aborted", "its phase");
    harness.restart();
    expect_told(whole, "aborted", false, "stopped, and the backend no longer knows by whom");
}

/// What was learned from a run is noted for that run, not for whatever comes into its directory later.
void outcome_belongs_to_one_run(BackendHarness& harness) {
    const std::string id = own_id("learned");
    const auto note = [&]() -> json {
        harness.get_json("/api/runs/" + id + "/status");
        for (const auto& entry : fs::directory_iterator(harness.fixture_root() / "runs" / ".pi_memory" / "run_outcomes")) return json::parse(slurp_file(entry.path()));
        return nullptr;
    };
    const auto dir = resumable(harness, "runs/" + id);
    expect_equal(note()["reason"].get<std::string>(), "no_provenance", "a run without provenance is noted for good");
    fs::remove_all(dir);
    resumable(harness, "runs/" + id);
    harness.make_file("runs/" + id + "/artifacts/pi_run_provenance.json", json({{"run_uid", "run_00000000000000000000000000000002"}}).dump());
    const json second = note();
    expect_equal(second["reason"].get<std::string>(), "no_quality", "the next run in this directory is looked at anew: " + second.dump());
    expect_equal(second["run_uid"].get<std::string>(), "run_00000000000000000000000000000002", "noted for this run");
    expect_true(!fs::exists(dir / "artifacts" / "pi_outcome_recorded.json"), "nothing in the run");
}

/// A runner somebody started without --run-id: found by the log it holds open, else everything without an end
/// in its runs directory is left alone.
void runner_that_names_its_run(BackendHarness& harness) {
    const auto status_of = [&](const std::string& id) { return harness.get_json("/api/runs/" + id + "/status"); };
    const std::string began = json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}}).dump() + "\n";
    const std::string open = own_id("open"), done = own_id("done"), named = "named_by_the_runner";
    const auto open_dir = resumable(harness, "runs/" + open);
    harness.make_file("runs/" + open + "/logs/run_events.jsonl", began);
    resumable(harness, "runs/" + done);
    resumable(harness, "runs/" + named);
    const std::string runs = open_dir.parent_path().string();
    {
        ::setenv("FAKE_TILE_COMPILE_RUNNER_EVENTS", "1", 1);
        Runner runner({"reconstruct", "--runs-dir", runs});
        ::unsetenv("FAKE_TILE_COMPILE_RUNNER_EVENTS");
        wait_until([&] { return slurp_file(fs::path(runs) / named / "logs" / "run_events.jsonl").find("phase_progress") != std::string::npos; }, "it writes its log");
        expect_equal(status_of(named)["status"].get<std::string>(), "running", "found by its open log");
        const auto refused = harness.post_json("/api/runs/" + named + "/delete", {{"allow_incomplete_snapshot", true}});
        expect_equal(error_code(refused), "RUN_ACTIVE", "delete: " + refused.dump());
        expect_equal(refused["error"]["details"]["reason"].get<std::string>(), "process_running", "reason");
        expect_equal(error_code(resume(harness, named)), "RUN_ACTIVE", "resume");
        expect_equal(status_of(open)["status"].get<std::string>(), "aborted", "the others are not its run");
        expect_true(stop(harness, named)["ok"].get<bool>() && runner.ends(), "stop reaches it by its directory");
    }
    {
        Runner runner({"reconstruct", "--runs-dir", runs});  // opens no log
        expect_equal(status_of(open)["status"].get<std::string>(), "running", "it may be this one");
        const auto refused = harness.post_json("/api/runs/" + open + "/delete", {{"allow_incomplete_snapshot", true}});
        expect_true(fs::exists(open_dir / "config.yaml"), "not deleted: " + refused.dump());
        expect_equal(refused["error"]["details"]["reason"].get<std::string>(), "process_unknown_run", "reason");
        expect_equal(http(resume(harness, done, {{"dry_run", true}})), 200L, "a run with an end is none of its");
        expect_nothing_stopped(stop(harness, open), 200, "RUN_NOT_ACTIVE", "a stop doesn't guess");
        expect_true(runner.alive(), "it goes on");
    }
    expect_equal(status_of(open)["status"].get<std::string>(), "aborted", "without a runner");
}

/// Computed where this backend sees no process: a container, another machine. A log just written counts.
void run_computed_elsewhere(char** argv) {
    ::setenv("FAKE_TILE_COMPILE_RUNNER_EVENTS", "1", 1);
    struct Reset { ~Reset() { ::unsetenv("FAKE_TILE_COMPILE_RUNNER_EVENTS"); } } reset;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.set_env("TILE_COMPILE_RUN_LOG_RECENT_S", "600");
    harness.start();
    const std::string id = own_id("elsewhere");
    const auto dir = resumable(harness, "runs/" + id);
    const auto log = harness.make_file("runs/" + id + "/logs/run_events.jsonl", json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}}).dump() + "\n");
    const auto status = [&] { return harness.get_json("/api/runs/" + id + "/status"); };
    expect_equal(status()["status"].get<std::string>(), "running", "not taken for broken off");
    expect_equal(status()["activity"].get<std::string>(), "log_recent", "and why");
    for (const auto& answer : {harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}}), resume(harness, id), resume(harness, id, {{"dry_run", true}})}) {
        expect_equal(error_code(answer), "RUN_ACTIVE", "protected: " + answer.dump());
        expect_equal(answer["error"]["details"]["reason"].get<std::string>(), "log_recent", "reason");
    }
    expect_true(fs::exists(dir / "config.yaml"), "still there");
    fs::last_write_time(log, fs::file_time_type::clock::now() - std::chrono::minutes(11));
    expect_equal(status()["status"].get<std::string>(), "aborted", "nothing written for a while");

    // A stop of this backend is the end: the resume begins at once, also after a restart.
    const auto resumed = resume(harness, id);
    expect_equal(http(resumed), 202L, "resume: " + resumed.dump());
    wait_until([&] { return slurp_file(log).find("phase_progress") != std::string::npos; }, "it writes");
    expect_true(stop(harness, id)["ok"].get<bool>(), "stop");
    wait_until_free(harness);
    expect_equal(status()["status"].get<std::string>(), "cancelled", "stopped here");
    wait_until([&] { return http(resume(harness, id, {{"dry_run", true}})) == 200; }, "resume right after the stop");
    harness.restart();
    expect_equal(status()["status"].get<std::string>(), "aborted", "the stop is known after a restart");
    expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, "resume after stop and restart");
}

/// The beginning of an id stands for no run on any route, and nothing is changed by it.
void beginning_of_an_id(BackendHarness& harness) {
    const std::string part = own_id("short"), whole = part + "-2";
    const auto dir = resumable(harness, "runs/" + whole);
    auto expect_unknown = [&](const json& answer, const std::string& what) {
        expect_equal(http(answer), 404L, what + ": " + answer.dump());
        expect_equal(error_code(answer), "NOT_FOUND", what);
    };
    const auto deleted = harness.post_json("/api/runs/" + part + "/delete", {{"allow_incomplete_snapshot", true}});
    expect_true(fs::exists(dir / "config.yaml"), "the other run's files are still there");
    expect_unknown(deleted, "delete");
    expect_unknown(resume(harness, part), "resume");
    expect_unknown(resume(harness, part, {{"dry_run", true}}), "resume, dry_run");
    expect_true(active_jobs(harness).empty(), "nothing was started");
    for (const char* read : {"status", "config", "config-revisions", "logs", "artifacts"})
        expect_unknown(harness.get_json("/api/runs/" + part + "/" + read), read);
    expect_unknown(harness.post_json("/api/runs/" + part + "/config-revisions/any/restore", json::object()), "restore");
    expect_unknown(harness.post_json("/api/runs/" + part + "/stats", json::object()), "stats");
    expect_equal(slurp_file(dir / "config.yaml"), kConfig, "config untouched");
    expect_equal(http(harness.get_json("/api/runs/" + whole + "/status")), 200L, "the whole id");
    expect_equal(http(harness.post_json("/api/runs/" + whole + "/delete", {{"allow_incomplete_snapshot", true}})), 200L, "delete by the whole id");
    expect_true(!fs::exists(dir), "deleted");
}

/// The backend ends in the middle of a run, by a signal it handles or a crash: the run goes on, the next
/// backend gets the port and knows the run as active.
void run_outlives_the_backend(char** argv) {
    ::setenv("FAKE_TILE_COMPILE_RUNNER_EVENTS", "1", 1);
    struct Reset { ~Reset() { ::unsetenv("FAKE_TILE_COMPILE_RUNNER_EVENTS"); } } reset;
    for (const bool crash : {false, true}) {
        const std::string how = crash ? "crash: " : "end: ";
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.start();
        harness.make_file("inputs/lights/frame_0001.fit");
        const std::string id = own_id(crash ? "crash" : "outlives");
        // Outside the default runs directory: only run_dir tells the new backend where it is.
        const auto started = harness.post_json("/api/runs/start", {{"input_dir", (harness.fixture_root() / "inputs" / "lights").string()},
            {"run_id", id}, {"color_mode", "OSC"}, {"runs_dir", (harness.fixture_root() / "own_runs").string()}});
        expect_equal(http(started), 202L, how + "start: " + started.dump());
        const fs::path dir = started["run_dir"].get<std::string>();
        const fs::path log = dir / "logs" / "run_events.jsonl";
        wait_until([&] { return slurp_file(log).size() > 300; }, how + "the run writes events");
        const auto runners = runners_of(harness);
        expect_equal(static_cast<long>(runners.size()), 1L, how + "one runner");
        const long pid = runners.front();
        struct End { long pid; ~End() { if (lives(pid)) kill(static_cast<pid_t>(pid), SIGKILL); } } end{pid};

        const std::string state_dir = fs::weakly_canonical(harness.runtime_dir()).string() + "/";
        for (const char* number : {"1", "2"}) {
            const std::string file = fs::read_symlink("/proc/" + std::to_string(pid) + "/fd/" + number).string();
            expect_true(file.rfind(state_dir, 0) == 0, how + "its output is kept in the backend's state folder: " + file);
        }
        if (crash) kill(harness.pid(), SIGKILL);
        harness.halt();
        const auto at_end = slurp_file(log).size();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        expect_true(lives(pid), how + "the runner lives without a backend");
        expect_true(slurp_file(log).size() > at_end + 200, how + "and goes on writing its events");
        harness.restart();  // the same port

        const std::string status = "/api/runs/" + id + "/status";
        expect_equal(http(harness.get_json(status)), 404L, how + "the id alone doesn't tell the directory");
        const auto seen = harness.get_json(status + "?run_dir=" + dir.string());
        expect_equal(http(seen), 200L, how + "status by run_dir: " + seen.dump());
        expect_equal(seen["status"].get<std::string>(), "running", how + "it is running");
        expect_equal(seen["current_phase"].get<std::string>(), "SCAN_INPUT", how + "in its phase");
        expect_equal(http(harness.get_json(status + "?run_dir=/usr/share")), 403L, how + "a directory outside the allowed roots");
        const auto refused = resume(harness, id, {{"run_dir", dir.string()}});
        expect_equal(error_code(refused), "RUN_ACTIVE", how + "resume: " + refused.dump());
        expect_equal(refused["error"]["details"]["pid"].get<long>(), pid, how + "names the process");
        const auto stopped = stop(harness, id, {{"run_dir", dir.string()}});
        expect_true(stopped["ok"].get<bool>(), how + "stop: " + stopped.dump());
        expect_equal(stopped["killed_pids"][0].get<long>(), pid, how + "exactly this process");
        // Its arguments go first, and with them it counts as ended; the entry in /proc goes a moment later.
        wait_until([&] { return !lives(pid); }, how + "it has ended");
        expect_equal(harness.get_json(status + "?run_dir=" + dir.string())["status"].get<std::string>(), "aborted", how + "and is no longer running");
    }
}

/// What a runner says is still kept with its job.
void output_is_kept(char** argv) {
    ::setenv("FAKE_TILE_COMPILE_RUNNER_EVENTS", "1", 1);
    ::setenv("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS", "100", 1);
    struct Reset { ~Reset() {
        ::unsetenv("FAKE_TILE_COMPILE_RUNNER_EVENTS");
        ::setenv("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS", "60000", 1);
    } } reset;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    harness.make_file("inputs/lights/frame_0001.fit");
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", (harness.fixture_root() / "inputs" / "lights").string()},
        {"run_id", own_id("output")}, {"color_mode", "OSC"}});
    const auto job = harness.wait_for_job(started["job_id"].get<std::string>());
    expect_equal(job["state"].get<std::string>(), "ok", "state: " + job.dump());
    const std::string out = job["data"]["stdout"].get<std::string>();
    expect_true(out.rfind("{\"type\":\"run_start\"", 0) == 0 && out.find("run_end") != std::string::npos, "stdout: " + out);
    expect_equal(job["data"]["stderr"].get<std::string>().substr(0, 5), "note\n", "stderr");
    expect_equal(job["data"]["stdout_bytes"].get<long>(), static_cast<long>(out.size()), "size");
}

/// The config in the directory of a run that is computed can't be changed by any route, the shared one can.
void config_of_an_active_run(BackendHarness& harness, const std::string& input) {
    const std::string id = own_id("config");
    const auto dir = harness.fixture_root() / "runs" / id;
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"}, {"config_yaml", kConfig}});
    expect_equal(http(started), 202L, "start: " + started.dump());
    leave_a_run_in(harness, "runs/" + id);
    const std::string own = (dir / "config.yaml").string();
    const std::string running = slurp_file(own);
    const std::string of_run = harness.get_json("/api/runs/" + id + "/config-revisions")["items"][0]["revision_id"].get<std::string>();
    std::string of_start;
    const json revisions = harness.get_json("/api/config/revisions");
    for (const auto& revision : revisions["items"])
        if (revision["path"].get<std::string>() == own) of_start = revision["revision_id"].get<std::string>();
    expect_true(!of_start.empty(), "the start left a revision: " + revisions.dump());

    const auto writes = [&] {
        return std::vector<std::pair<std::string, json>>{
            {"a revision of the run", harness.post_json("/api/runs/" + id + "/config-revisions/" + of_run + "/restore", json::object())},
            {"a revision of the parameter editor", harness.post_json("/api/config/revisions/" + of_start + "/restore", json::object())},
            {"save", harness.post_json("/api/config/save", {{"path", own}, {"yaml", kNewConfig}})},
            {"patch", harness.post_json("/api/config/patch", {{"path", own}, {"yaml", kNewConfig}, {"persist", true}})},
            {"another file of the run", harness.post_json("/api/config/save", {{"path", (dir / "artifacts" / "other.yaml").string()}, {"yaml", kNewConfig}})},
        };
    };
    const auto expect_refused = [&](const std::string& reason) {
        for (const auto& [what, answer] : writes()) {
            expect_equal(http(answer), 409L, what + ": " + answer.dump());
            expect_equal(error_code(answer), "RUN_ACTIVE", what);
            expect_equal(answer["error"]["details"]["reason"].get<std::string>(), reason, what);
            expect_equal(answer["error"]["details"]["run_dir"].get<std::string>(), fs::weakly_canonical(dir).string(), what + ": names the run");
        }
        expect_equal(slurp_file(own), running, "the run's config is untouched");
        expect_true(!fs::exists(dir / "artifacts" / "other.yaml"), "nothing was written");
    };
    expect_refused("job_active");
    expect_equal(http(harness.post_json("/api/config/patch", {{"path", own}, {"yaml", kNewConfig}, {"persist", false}})), 200L, "a patch that saves nothing");
    const auto shared = harness.post_json("/api/config/save", {{"yaml", kNewConfig}});
    expect_equal(http(shared), 200L, "the shared config: " + shared.dump());
    const auto patched = harness.post_json("/api/config/patch", {{"yaml", kConfig}, {"persist", true}});
    expect_equal(http(patched), 200L, "the shared config, patched: " + patched.dump());
    resumable(harness, "runs/" + id + "-2");
    expect_equal(http(harness.post_json("/api/config/save", {{"path", own.substr(0, own.size() - 12) + "-2/config.yaml"}, {"yaml", kNewConfig}})), 200L, "a run that only begins with the same name");
    expect_true(stop(harness, id)["ok"].get<bool>(), "stop");
    // The process is gone a moment before the backend has taken note of it.
    wait_until([&] { return error_code(resume(harness, id, {{"dry_run", true}})) != "RUN_ACTIVE"; }, "the directory is free");
    {
        Runner orphan({"resume-reconstruction", "--run-dir", dir.string()});
        expect_refused("process_running");
    }
    for (const auto& [what, answer] : writes()) expect_equal(http(answer), 200L, what + " after the run: " + answer.dump());
    expect_equal(slurp_file(own).find("rec709") != std::string::npos ? 1L : 0L, 1L, "written now");
}

/// A folder mounted in the run directory is not emptied, and a link is removed without being entered.
void delete_keeps_what_is_mounted(char** argv) {
    BackendHarness plain(argv[1], argv[2], argv[3], argv[4]);
    plain.start();
    const std::string linked = own_id("linked");
    const auto run = resumable(plain, "runs/" + linked);
    const auto kept = plain.make_file("precious/light.fit", "LIGHT");
    fs::create_directory_symlink(kept.parent_path(), run / "lights");
    fs::create_symlink(kept, run / "light.fit");
    const auto removed = plain.post_json("/api/runs/" + linked + "/delete", {{"allow_incomplete_snapshot", true}});
    expect_equal(http(removed), 200L, "a run with links: " + removed.dump());
    expect_true(!fs::exists(run), "run removed");
    expect_equal(slurp_file(kept), "LIGHT", "what the links lead to is kept");
    plain.stop();

    // A backend in a mount namespace of its own, where a user may mount.
    if (std::system("unshare -Urm true 2>/dev/null") != 0) {
        std::fprintf(stderr, "     (no user namespaces here: the mount itself is not tried)\n");
        return;
    }
    char scratch[] = "/tmp/guard_mount_XXXXXX";
    if (!mkdtemp(scratch)) throw TestFailure("mkdtemp");
    struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); } } cleanup{scratch};
    const fs::path wrapper = fs::path(scratch) / "backend.sh";
    std::ofstream(wrapper) << "#!/bin/sh\n[ -n \"$GUARD_MOUNT_TO\" ] || exec '" << argv[1] << "'\n"
        << "exec unshare -Urm sh -c 'mount --bind \"$GUARD_MOUNT_FROM\" \"$GUARD_MOUNT_TO\" && exec \"$0\"' '" << argv[1] << "'\n";
    fs::permissions(wrapper, fs::perms::owner_all);
    BackendHarness harness(wrapper.string(), argv[2], argv[3], argv[4]);
    harness.start();
    const std::string id = own_id("mounted");
    const auto dir = resumable(harness, "runs/" + id);
    const auto light = harness.make_file("drive/light.fit", "LIGHT");
    fs::create_directories(dir / "my lights");
    harness.set_env("GUARD_MOUNT_FROM", light.parent_path().string());
    harness.set_env("GUARD_MOUNT_TO", (dir / "my lights").string());
    harness.restart();
    const auto refused = harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}});
    expect_equal(slurp_file(light), "LIGHT", "the mounted folder is not emptied");
    expect_equal(http(refused), 409L, "delete: " + refused.dump());
    expect_equal(error_code(refused), "MOUNT_INSIDE_RUN", "code");
    expect_equal(refused["error"]["details"]["mount_points"].dump(), json::array({fs::weakly_canonical(dir / "my lights").string()}).dump(), "names it");
    expect_true(fs::exists(dir / "config.yaml"), "the run is complete");
    expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, "and not marked as being deleted");
    harness.set_env("GUARD_MOUNT_TO", "");
    harness.restart();
    expect_equal(http(harness.post_json("/api/runs/" + id + "/delete", {{"allow_incomplete_snapshot", true}})), 200L, "deleted once it is unmounted");
}

void pending_and_queue(BackendHarness& harness, const std::string& input) {
    auto start = [&](const std::string& id) {
        const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", id}, {"color_mode", "OSC"}});
        expect_equal(http(started), 202L, "start: " + started.dump());
    };
    start(own_id("one"));
    start(own_id("two"));
    expect_nothing_stopped(stop(harness, "pending"), 409, "RUN_STOP_AMBIGUOUS", "pending with two runs");
    expect_equal(static_cast<long>(active_jobs(harness).size()), 2L, "both go on");
    expect_true(stop(harness, own_id("one"))["ok"].get<bool>(), "stop one");
    const auto pending = stop(harness, "pending");
    expect_true(pending["ok"].get<bool>(), "pending with one run: " + pending.dump());
    wait_until_free(harness);

    const std::string night = own_id("night");
    // A queue: its items count from the start on, and it is one run for "pending".
    const auto queued = harness.post_json("/api/runs/start", {{"run_id", night}, {"color_mode", "OSC"}, {"queue", json::array({
        {{"input_dir", input}, {"filter", "L"}}, {{"input_dir", input}, {"filter", "R"}}})}});
    expect_equal(http(queued), 202L, "queue: " + queued.dump());
    const auto waiting = resumable(harness, "runs/" + night + "/R");
    const auto refused = resume(harness, night + "%2FR", {{"run_dir", waiting.string()}});
    expect_equal(http(harness.post_json("/api/runs/start", {{"run_id", night}, {"color_mode", "OSC"}, {"queue", json::array({
        {{"input_dir", input}, {"filter", "R"}}})}})), 409L, "second queue over a waiting item");
    expect_equal(error_code(harness.post_json("/api/runs/" + night + "/delete", json::object())), "RUN_ACTIVE", "delete of the queue's root");
    wait_until([&] { return active_jobs(harness).size() == 2; }, "the queue's first run");
    const auto stopped = stop(harness, "pending");
    expect_true(stopped["ok"].get<bool>(), "a queue and its run are one: " + stopped.dump());
    wait_until_free(harness);
    expect_equal(http(refused), 409L, "resume of a waiting item: " + refused.dump());
    expect_equal(error_code(refused), "RUN_ACTIVE", "resume of a waiting item");
    expect_equal(refused["error"]["details"]["job_id"].get<std::string>(), queued["job_id"].get<std::string>(), "the queue holds it");
    expect_equal(slurp_file(waiting / "config.yaml"), kConfig, "the waiting item was neither resumed nor begun");
    expect_equal(harness.get_json("/api/jobs/" + queued["job_id"].get<std::string>())["state"].get<std::string>(), "cancelled", "queue stopped");
}

/// A program the runner started outlives it and holds its output open.
void program_left_behind(BackendHarness& harness) {
    for (const std::string kind : {"same_group", "own_session"}) {
        const std::string id = own_id(kind);
        const auto dir = resumable(harness, "runs/" + id);
        harness.make_file("runs/" + id + "/LEAVE_CHILD_MARKER", kind + "\n");
        const auto started = resume(harness, id);
        expect_equal(http(started), 202L, "resume: " + started.dump());
        long child = 0;
        wait_until([&] { return (child = process_in(dir / "child.pid")) > 0; }, "the program is started");
        json job;
        try {
            job = harness.wait_for_job(started["job_id"].get<std::string>(), 8.0);
        } catch (const std::exception&) {
            kill(static_cast<pid_t>(child), SIGKILL);
            throw TestFailure(kind + ": the job waits for a program that is not the runner");
        }
        const bool left = lives(child);
        if (left) kill(static_cast<pid_t>(child), SIGKILL);
        expect_equal(job["state"].get<std::string>(), "error", kind + ": state");
        expect_equal(job["data"]["exit_code"].get<long>(), 3L, kind + ": the runner's own exit code");
        expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, kind + ": the directory is free");
        // What left the group is not ours to end; it only must not hold the job.
        expect_equal(left ? 1L : 0L, kind == "own_session" ? 1L : 0L, kind + ": what is left of the group is ended");
    }
}

/// A runner gets stdin, stdout and stderr, and nothing else the backend has open: no socket, no database,
/// no pipe of another job.
void descriptors_are_private(BackendHarness& harness, const std::string& input) {
    std::vector<long> pids;
    for (const char* name : {"pipes1", "pipes2"}) {
        const auto started = harness.post_json("/api/runs/start", {{"input_dir", input}, {"run_id", own_id(name)}, {"color_mode", "OSC"}});
        expect_equal(http(started), 202L, "start: " + started.dump());
        json job;
        wait_until([&] { job = harness.get_json("/api/jobs/" + started["job_id"].get<std::string>()); return !job["pid"].is_null(); }, "pid known");
        pids.push_back(job["pid"].get<long>());
        wait_until([&] { return slurp_file("/proc/" + std::to_string(pids.back()) + "/cmdline").rfind(g_runner, 0) == 0; }, "runner began");
    }
    for (const auto& entry : fs::directory_iterator("/proc/" + std::to_string(pids[1]) + "/fd")) {
        std::error_code ec;
        const std::string target = fs::read_symlink(entry.path(), ec).string();
        const std::string number = entry.path().filename().string();
        if (number != "0" && number != "1" && number != "2")
            expect_true(target.empty(), "descriptor " + number + " of the second runner is " + target);
    }
    for (const char* name : {"pipes1", "pipes2"}) expect_true(stop(harness, own_id(name))["ok"].get<bool>(), "stop");
    wait_until_free(harness);
}

/// The backend can start no thread: the job ends as an error and keeps nothing busy.
void job_without_a_thread(BackendHarness& harness) {
    if (geteuid() == 0) return;  // the limit doesn't hold for root
    const std::string id = own_id("nothread");
    resumable(harness, "runs/" + id);
    rlimit before{};
    expect_equal(static_cast<long>(prlimit(harness.pid(), RLIMIT_NPROC, nullptr, &before)), 0L, "limit read");
    rlimit none = before;
    none.rlim_cur = 1;
    prlimit(harness.pid(), RLIMIT_NPROC, &none, nullptr);
    HttpResponse resumed, counted;
    try {
        resumed = harness.post("/api/runs/" + id + "/resume", {{"from_phase", "BGE"}, {"config_yaml", kConfig}});
        counted = harness.post("/api/runs/" + id + "/stats", json::object());
    } catch (...) {
        prlimit(harness.pid(), RLIMIT_NPROC, &before, nullptr);
        throw;
    }
    prlimit(harness.pid(), RLIMIT_NPROC, &before, nullptr);
    expect_equal(resumed.status_code, 500L, "resume without a thread: " + resumed.body);
    expect_equal(counted.status_code, 500L, "statistics without a thread");
    expect_true(active_jobs(harness).empty(), "no job is left as running: " + active_jobs(harness).dump());
    expect_true(resumed.body.find("RUN_LAUNCH_FAILED") != std::string::npos, "the reason: " + resumed.body);
    const auto later = resume(harness, id);
    expect_equal(http(later), 202L, "the directory is free: " + later.dump());
    expect_true(stop(harness, id)["ok"].get<bool>(), "stop");
    wait_until_free(harness);
}

/// While files are removed only their directory is closed, and it is open again when the removal fails.
void delete_closes_one_directory(BackendHarness& harness) {
    const std::string id = own_id("gone"), other = own_id("stays");
    const auto dir = resumable(harness, "runs/" + id);
    resumable(harness, "runs/" + other);
    const auto db = tile_compile::pi::PiDatabase::open(harness.fixture_root() / "runs" / ".pi_memory");
    const std::string path = "/api/runs/" + id + "/delete";

    // The removal waits for the archive, which this transaction holds.
    db->execute("BEGIN IMMEDIATE");
    json deleted;
    std::thread removal([&] {
        try { deleted = harness.post_json(path, {{"allow_incomplete_snapshot", true}}); }
        catch (const std::exception& e) { deleted = {{"_http_status", 0}, {"what", e.what()}}; }
    });
    std::string failed;
    try {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const auto closed = resume(harness, id, {{"dry_run", true}});
        expect_equal(error_code(closed), "RUN_ACTIVE", "resume of the directory being removed: " + closed.dump());
        expect_equal(closed["error"]["details"]["reason"].get<std::string>(), "being_deleted", "reason");
        const auto begun = std::chrono::steady_clock::now();
        expect_equal(error_code(resume(harness, other, {{"from_phase", "MULTIBAND"}})), "RESUME_PHASE_NOT_FEASIBLE", "another directory is answered");
        expect_true(std::chrono::steady_clock::now() - begun < std::chrono::seconds(1), "and does not wait for the removal");
    } catch (const std::exception& e) {
        failed = e.what();
    }
    db->execute("ROLLBACK");
    removal.join();
    if (!failed.empty()) throw TestFailure(failed);
    expect_equal(http(deleted), 200L, "deleted: " + deleted.dump());
    expect_true(!fs::exists(dir), "files removed");

    resumable(harness, "runs/" + id);
    db->execute("CREATE TRIGGER guard_fail BEFORE INSERT ON run_learning_snapshots BEGIN SELECT RAISE(ABORT, 'fixture storage failure'); END");
    const auto refused = harness.post_json(path, {{"allow_incomplete_snapshot", true}});
    db->execute("DROP TRIGGER guard_fail");
    expect_true(http(refused) >= 400, "removal refused: " + refused.dump());
    expect_equal(http(resume(harness, id, {{"dry_run", true}})), 200L, "the directory is open again");
}

/// The live channel of a queue in a runs directory of its own, opened as the run monitor does.
void live_channel_of_a_queue(BackendHarness& harness, const std::string& input) {
    const std::string night = own_id("live");
    const auto queued = harness.post_json("/api/runs/start", {{"run_id", night}, {"color_mode", "OSC"},
        {"runs_dir", (harness.fixture_root() / "own_runs").string()},
        {"queue", json::array({{{"input_dir", input}, {"filter", "L"}}, {{"input_dir", input}, {"filter", "R"}}})}});
    expect_equal(http(queued), 202L, "queue: " + queued.dump());
    const fs::path dir = queued["run_dir"].get<std::string>();
    wait_until([&] { return fs::exists(dir / "config.yaml") && active_jobs(harness).size() == 2; }, "the queue's first run");
    ki_test::WsClient live(harness.port(), "", "/api/ws/runs/" + night + "%2FL?run_dir=" + dir.string());
    expect_true(live.offen(), "live channel: " + live.status_zeile());
    fs::create_directories(dir / "logs");
    std::ofstream(dir / "logs" / "run_events.jsonl") << json({{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}}).dump() << "\n";
    std::string seen;
    bool found = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (!found && std::chrono::steady_clock::now() < deadline) {
        const auto message = live.lies(8000);  // a shorter wait could end inside a message
        if (!message) break;
        seen += message->value("type", std::string()) + " ";
        found = message->value("type", std::string()) == "phase_start";
    }
    live.schliesse();
    expect_true(found, "the run's event arrives; seen: " + seen);
    expect_true(stop(harness, night + "%2FL", {{"run_dir", dir.string()}})["ok"].get<bool>(), "stop");
    wait_until_free(harness);
}

/// A relative runs_dir means the project root, where the runner starts, not where the backend was started.
void relative_runs_dir(char** argv) {
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    const fs::path root = fs::weakly_canonical(harness.fixture_root());
    harness.set_env("TILE_COMPILE_PROJECT_ROOT", root.string());  // the backend itself starts in the checkout
    harness.restart();
    harness.make_file("inputs/lights/frame_0001.fit");
    const std::string id = own_id("relative");
    const auto started = harness.post_json("/api/runs/start", {{"input_dir", (root / "inputs" / "lights").string()},
        {"run_id", id}, {"color_mode", "OSC"}, {"runs_dir", "rel_runs"}});
    expect_equal(http(started), 202L, "start: " + started.dump());
    long runner = 0;
    wait_until([&] {
        const json job = harness.get_json("/api/jobs/" + started["job_id"].get<std::string>());
        if (job["pid"].is_number()) runner = job["pid"].get<long>();
        return runner > 0;
    }, "runner started");
    const auto stopped = stop(harness, id, {{"run_dir", started["run_dir"]}});
    for (int i = 0; i < 50 && lives(runner); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (lives(runner)) kill(static_cast<pid_t>(runner), SIGKILL);
    expect_equal(started["run_dir"].get<std::string>(), (root / "rel_runs" / id).string(), "the answer names the runner's directory");
    expect_true(fs::exists(root / "rel_runs" / id / "config.yaml"), "the config lies there too");
    expect_true(stopped["ok"].get<bool>(), "a stop with this directory works: " + stopped.dump());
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
    int failures = 0;
    std::string input;
    const std::vector<std::pair<const char*, std::function<void()>>> cases = {
        {"resume_while_running", [&] { resume_while_running(harness, input); }},
        {"two_resumes_at_once", [&] { two_resumes_at_once(harness); }},
        {"same_id_in_two_directories", [&] { same_id_in_two_directories(harness, input); }},
        {"foreign_run_of_the_same_id", [&] { foreign_run_of_the_same_id(harness); }},
        {"stop_is_exact", [&] { stop_is_exact(harness); }},
        {"config_of_an_active_run", [&] { config_of_an_active_run(harness, input); }},
        {"delete_keeps_what_is_mounted", [&] { delete_keeps_what_is_mounted(argv); }},
        {"preprocessing_of_an_active_run", [&] { preprocessing_of_an_active_run(harness, input); }},
        {"refused_config", [&] { refused_config(harness, input); }},
        {"pcc_and_an_active_run", [&] { pcc_and_an_active_run(harness, input); }},
        {"status_of_two_directories", [&] { status_of_two_directories(harness, input); }},
        {"id_known_from_a_start", [&] { id_known_from_a_start(harness, input); }},
        {"id_of_two_directories", [&] { id_of_two_directories(harness); }},
        {"run_without_an_end", [&] { run_without_an_end(argv); }},
        {"outcome_belongs_to_one_run", [&] { outcome_belongs_to_one_run(harness); }},
        {"runner_that_names_its_run", [&] { runner_that_names_its_run(harness); }},
        {"run_computed_elsewhere", [&] { run_computed_elsewhere(argv); }},
        {"beginning_of_an_id", [&] { beginning_of_an_id(harness); }},
        {"pending_and_queue", [&] { pending_and_queue(harness, input); }},
        {"program_left_behind", [&] { program_left_behind(harness); }},
        {"descriptors_are_private", [&] { descriptors_are_private(harness, input); }},
        {"job_without_a_thread", [&] { job_without_a_thread(harness); }},
        {"delete_closes_one_directory", [&] { delete_closes_one_directory(harness); }},
        {"live_channel_of_a_queue", [&] { live_channel_of_a_queue(harness, input); }},
        {"relative_runs_dir", [&] { relative_runs_dir(argv); }},
        {"run_outlives_the_backend", [&] { run_outlives_the_backend(argv); }},
        {"output_is_kept", [&] { output_is_kept(argv); }},
        {"orphan_after_restart", [&] { orphan_after_restart(harness); }},
    };
    for (const auto& [name, run] : cases) {
        try {
            harness.start();
            harness.make_file("inputs/lights/frame_0001.fit");
            input = (harness.fixture_root() / "inputs" / "lights").string();
            run();
            std::fprintf(stderr, "ok   %s\n", name);
        } catch (const std::exception& e) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", name, e.what());
        }
        for (const pid_t pid : runners_of(harness)) kill(pid, SIGKILL);  // still asleep after a failure
        harness.stop();
    }
    return failures == 0 ? 0 : 1;
}
