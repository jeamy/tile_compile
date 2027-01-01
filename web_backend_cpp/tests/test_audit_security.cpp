// Regression tests for the backend fixes of the 2026-11-21 code audit:
// the cross-site origin guard, /api/fs/open without a shell, the run
// directory resolution, "." and ".." as run ids and the runner subcommands
// the live-run detection looks for. The desktop opener is a fixture script;
// nothing is opened on the desktop.
#include "backend_test_harness.hpp"
#include "ki_test_support.hpp"
#include "backend_runtime.hpp"
#include "job_store.hpp"
#include "origin_guard.hpp"
#include "runner_commands.hpp"

#include <chrono>
#include <cstdlib>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;

namespace {

void check_origin_rules() {
    using namespace origin_guard;
    const Config plain = make_config("127.0.0.1", "", "");
    for (const char* host : {"127.0.0.1:8080", "localhost:18123", "LOCALHOST", "[::1]:8080", "192.168.1.5:8080", "[fd00::1]:80", ""})
        expect_true(host_allowed(host, plain), std::string("host allowed: ") + host);
    for (const char* host : {"evil.example:8080", "nas.local:8080", "127.0.0.1.evil.example", "localhost.evil.example:8080", "x.localhost", "localhost@evil.example",
                             "1.2.3", "127.0.0.1:8080:1", "[evil.example]:8080"})
        expect_true(!host_allowed(host, plain), std::string("host refused: ") + host);
    const Config own = make_config("0.0.0.0", "", "", "luxpc");
    for (const char* host : {"luxpc:8080", "luxpc.local", "LUXPC.fritz.box:8080", "luxpc.tail12ab.ts.net", "luxpc.netbird.cloud:8080"})
        expect_true(host_allowed(host, own), std::string("the name of this computer: ") + host);
    for (const char* host : {"luxpc.evil.example", "luxpc2", "evil-luxpc.local", "luxpc.ts.net.evil.example", "other.tail12ab.ts.net"})
        expect_true(!host_allowed(host, own), std::string("not its name: ") + host);
    for (const char* peer : {"", "127.0.0.1", "192.168.1.9", "100.92.1.2", "::ffff:10.0.0.3", "fe80::1", "fd00::1"})
        expect_true(judge({"GET", "/api/runs", "192.168.1.5:8080", "", "", "", peer}, own) == Verdict::allowed, std::string("at home or in the VPN: ") + peer);
    for (const char* peer : {"8.8.8.8", "::ffff:8.8.8.8", "100.128.0.1", "172.32.0.1", "2001:db8::1"})
        expect_true(judge({"GET", "/ui/", "192.168.1.5:8080", "", "", "", peer}, own) == Verdict::peer_not_allowed, std::string("the internet: ") + peer);
    const Config named = make_config("nas", "Tile.example.org, http://proxy.local:443", "https://desk.example");
    for (const char* host : {"nas:8080", "tile.example.org", "TILE.example.org.:8080", "proxy.local", "desk.example"})
        expect_true(host_allowed(host, named), std::string("configured host: ") + host);
    expect_true(!host_allowed("other.example.org", named), "a name that isn't configured");

    const auto allowed = [&](const char* origin, const char* host, const Config& cfg) { return origin_allowed(origin, host, cfg); };
    expect_true(allowed("http://127.0.0.1:8080", "127.0.0.1:8080", plain), "same origin");
    expect_true(allowed("http://localhost:8080", "127.0.0.1:8080", plain) && allowed("http://127.0.0.1:8080", "localhost:8080", plain) &&
                allowed("http://[::1]:8080", "localhost:8080", plain), "localhost and 127.0.0.1 are one");
    expect_true(allowed("http://192.168.1.5:8080", "192.168.1.5:8080", plain), "the LAN by address");
    expect_true(allowed("https://tile.example.org", "tile.example.org", named) && allowed("https://tile.example.org", "tile.example.org:443", named), "behind a TLS proxy");
    expect_true(!allowed("http://localhost:5173", "127.0.0.1:8080", plain), "another program's page on this machine");
    expect_true(!allowed("http://192.168.1.5:9999", "192.168.1.5:8080", plain), "same host, other port");
    for (const char* origin : {"https://evil.example", "http://127.0.0.1.evil.example:8080", "http://localhost@evil.example:8080", "null", "file://", "http://"})
        expect_true(!allowed(origin, "127.0.0.1:8080", plain), std::string("foreign origin: ") + origin);
    const Config dev = make_config("127.0.0.1", "", "http://localhost:5173/, https://desk.example");
    expect_true(allowed("http://localhost:5173", "127.0.0.1:8080", dev) && allowed("https://desk.example:443", "127.0.0.1:8080", dev), "configured origins");
    expect_true(!allowed("http://desk.example", "127.0.0.1:8080", dev), "the scheme counts too");

    const auto judged = [&](Request request) { return judge(request, plain) == Verdict::allowed; };
    expect_true(judged({"GET", "/api/runs", "127.0.0.1:8080", "", "", ""}), "a program");
    expect_true(judged({"GET", "/api/runs", "127.0.0.1:8080", "", "", "same-origin"}) && judged({"GET", "/api/runs", "127.0.0.1:8080", "", "", "none"}), "the page itself, and the address bar");
    expect_true(!judged({"GET", "/api/runs", "127.0.0.1:8080", "", "https://evil.example/", "cross-site"}), "a picture or link in a foreign page");
    expect_true(!judged({"GET", "/api/runs", "127.0.0.1:8080", "", "", "cross-site"}), "which may hide who it is");
    expect_true(!judged({"GET", "/api/runs?x=1", "127.0.0.1:8080", "", "http://127.0.0.1:3000/", "same-site"}), "another port of this machine");
    expect_true(judged({"GET", "/ui/", "127.0.0.1:8080", "", "https://evil.example/", "cross-site"}), "a link to the user interface");
    expect_true(!judged({"POST", "/ui/", "127.0.0.1:8080", "", "", "cross-site"}), "but nothing is sent to it");
    expect_true(judged({"GET", "/api/runs", "127.0.0.1:8080", "", "http://localhost:8080/ui/", "cross-site"}), "localhost to 127.0.0.1");
}

/// What a foreign page can do in the browser of the person, sent here as the browser sends it.
void check_foreign_pages(char** argv) {
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    const std::string port = std::to_string(harness.port()), body = nlohmann::json({{"allow_incomplete_snapshot", true}}).dump();
    const auto run = harness.create_run("precious", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});
    const auto refused = [&](const HttpResponse& answer, const std::string& code, const std::string& what) {
        expect_true(fs::exists(run / "config.yaml"), what + ": the run is still there");
        expect_equal(answer.status_code, 403L, what + ": " + answer.body.substr(0, 200));
        expect_true(answer.body.find(code) != std::string::npos, what + ": code");
        expect_true(answer.headers.find("Access-Control-Allow-Origin") == std::string::npos, what + ": no CORS grant");
    };
    // DNS rebinding: evil.example was pointed to 127.0.0.1, so for the browser it is the page's own origin.
    const std::string evil = "evil.example:" + port;
    refused(harness.post_raw("/api/runs/precious/delete", body, {"Host: " + evil, "Origin: http://" + evil, "Content-Type: application/json", "Sec-Fetch-Site: same-origin"}),
            "HOST_NOT_ALLOWED", "rebinding, delete");
    refused(harness.get_with_headers("/api/fs/list?path=/tmp", {"Host: " + evil, "Sec-Fetch-Site: same-origin"}), "HOST_NOT_ALLOWED", "rebinding, read");
    refused(harness.get_with_headers("/ui/", {"Host: " + evil}), "HOST_NOT_ALLOWED", "rebinding, the page");
    for (const char* path : {"/api/ws/system", "/api/ws/jobs/job_1", "/api/ws/runs/precious"}) {
        expect_true(!ki_test::WsClient(harness.port(), "http://" + evil, std::string(path), evil).offen(), std::string("rebinding, ") + path);
        expect_true(!ki_test::WsClient(harness.port(), "https://evil.example", path).offen(), std::string("foreign page, ") + path);
        expect_true(!ki_test::WsClient(harness.port(), "http://localhost:3000", path).offen(), std::string("another local page, ") + path);
    }
    // No preflight: a form, a text/plain POST; and another program's page on this machine.
    refused(harness.post_raw("/api/runs/precious/delete", body, {"Origin: https://evil.example", "Content-Type: text/plain"}), "ORIGIN_NOT_ALLOWED", "text/plain");
    refused(harness.post_raw("/api/runs/precious/delete", body, {"Origin: null", "Content-Type: application/x-www-form-urlencoded"}), "ORIGIN_NOT_ALLOWED", "form of a sandbox");
    refused(harness.post_raw("/api/runs/precious/delete", body, {"Origin: http://localhost:3000", "Content-Type: text/plain"}), "ORIGIN_NOT_ALLOWED", "another local page");
    refused(harness.get_with_headers("/api/runs", {"Sec-Fetch-Site: cross-site", "Sec-Fetch-Mode: no-cors", "Sec-Fetch-Dest: image"}), "ORIGIN_NOT_ALLOWED", "GET as a picture");
    expect_true(harness.request("OPTIONS", "/api/runs", std::nullopt, {"Origin: https://evil.example", "Access-Control-Request-Method: POST"})
                    .headers.find("Access-Control-Allow-Origin") == std::string::npos, "a preflight is granted to nobody");
    const std::string log = slurp_file(harness.log_path());
    expect_true(log.find("TILE_COMPILE_ALLOWED_HOSTS=evil.example") != std::string::npos, "the log names the setting for a host");
    expect_true(log.find("TILE_COMPILE_ALLOWED_ORIGINS=http://localhost:3000") != std::string::npos, "and for an origin");

    // v3 as the browser opens it, by either name; then the live channel.
    for (const std::string host : {"127.0.0.1:" + port, "localhost:" + port, "[::1]:" + port}) {
        const std::string origin = "http://" + host;
        expect_equal(harness.get_with_headers("/v3/", {"Host: " + host, "Sec-Fetch-Site: none"}).status_code, 200L, "v3 page: " + host);
        expect_equal(harness.get_with_headers("/api/runs", {"Host: " + host, "Sec-Fetch-Site: same-origin"}).status_code, 200L, "v3 reads: " + host);
        expect_equal(harness.post_raw("/api/runs/precious/set-current", "{}", {"Host: " + host, "Origin: " + origin, "Content-Type: application/json"}).status_code, 200L, "v3 writes: " + host);
        expect_true(ki_test::WsClient(harness.port(), origin, "/api/ws/system", host).offen(), "v3 live channel: " + host);
    }
    // The server of the Pi plugin: fetch of Node and a WebSocket client, no Origin.
    expect_equal(harness.get_with_headers("/api/runs", {"accept: */*", "accept-language: *", "sec-fetch-mode: cors", "user-agent: node"}).status_code, 200L, "plugin reads");
    expect_equal(harness.post_raw("/api/runs/precious/set-current", "{}", {"content-type: application/json", "sec-fetch-mode: cors", "user-agent: node"}).status_code, 200L, "plugin writes");
    expect_true(ki_test::WsClient(harness.port(), "", "/api/ws/runs/precious").offen(), "plugin live channel");
    expect_equal(harness.post_raw("/mcp", R"({"jsonrpc":"2.0","id":1,"method":"ping"})", {"Content-Type: application/json"}).status_code, 200L, "MCP client");

    // In a container, published under another port; and under names and for a page that are set.
    harness.set_env("TILE_COMPILE_HOST", "0.0.0.0");
    harness.set_env("TILE_COMPILE_CONTAINER", "1");
    harness.set_env("TILE_COMPILE_DOCKER_BIND", "127.0.0.1");
    harness.set_env("TILE_COMPILE_ALLOWED_HOSTS", "nas.local,tile.example.org");
    harness.set_env("TILE_COMPILE_ALLOWED_ORIGINS", "http://localhost:5173");
    harness.restart();
    for (const std::string host : {"localhost:18123", "127.0.0.1:18123", "192.168.1.5:18123", "nas.local:18123", "tile.example.org"})
        expect_equal(harness.post_raw("/api/runs/precious/set-current", "{}", {"Host: " + host, "Origin: http://" + host, "Content-Type: application/json"}).status_code, 200L, "container: " + host);
    refused(harness.get_with_headers("/api/runs", {"Host: " + evil}), "HOST_NOT_ALLOWED", "rebinding of a container");
    const auto dev = harness.get_with_headers("/api/runs", {"Origin: http://localhost:5173"});
    expect_equal(dev.status_code, 200L, "a page that is set");
    expect_true(dev.headers.find("Access-Control-Allow-Origin: http://localhost:5173") != std::string::npos, "may read the answer");
    const auto preflight = harness.request("OPTIONS", "/api/runs/precious/delete", std::nullopt, {"Origin: http://localhost:5173", "Access-Control-Request-Method: POST"});
    expect_true(preflight.status_code == 204 && preflight.headers.find("Access-Control-Allow-Origin: *") != std::string::npos &&
                    preflight.headers.find("Access-Control-Allow-Headers: Content-Type") != std::string::npos && preflight.headers.find("Access-Control-Allow-Methods: GET, POST") != std::string::npos, "preflight of a page that is set: " + preflight.headers);
    refused(harness.post_raw("/api/runs/precious/delete", body, {"Origin: https://evil.example", "Content-Type: application/json"}), "ORIGIN_NOT_ALLOWED", "a page that isn't set, after its preflight");
    expect_true(harness.get_with_headers("/api/runs", {"Origin: http://localhost:18123", "Host: localhost:18123"}).headers.find("Access-Control-Allow-Origin") == std::string::npos, "the own page needs no grant");
}

void check_runner_subcommands() {
    for (const char* cmd : {"reconstruct", "resume-reconstruction", "preprocess"})
        expect_true(is_runner_run_subcommand(cmd), std::string("run subcommand ") + cmd);
    for (const char* cmd : {"run", "resume", "--run-dir", ""})
        expect_true(!is_runner_run_subcommand(cmd), std::string("not a run subcommand: ") + cmd);
    expect_true(argv_has_runner_run_subcommand({"/x/tile_compile_runner", "reconstruct", "--config", "c"}),
                "argv with reconstruct");
    expect_true(!argv_has_runner_run_subcommand({"reconstruct"}), "the executable itself is not a subcommand");
}

void check_job_store() {
    InMemoryJobStore store;
    const std::string id = store.create("pcc_run");
    store.update_state(id, JobState::running);
    store.cancel(id);
    // A worker that reports progress after the cancel must not revive the job.
    store.update_state(id, JobState::running, {{"step", 2}});
    expect_true(store.get(id)->state == JobState::cancelled, "cancelled job stays cancelled");
    expect_true(store.get(id)->data.value("step", 0) == 2, "its payload is still updated");
    const std::string fast = store.create("scan");
    store.update_state(fast, JobState::ok);
    store.update_state(fast, JobState::running);
    expect_true(store.get(fast)->state == JobState::ok, "a finished job is not set back to running");
    store.update_state(id, JobState::error, {}, "late failure");
    expect_true(store.get(id)->state == JobState::error, "terminal to terminal is still allowed");
    expect_true(store.list(-5).empty(), "negative limit lists nothing");
    expect_true(store.list(0).empty(), "zero limit lists nothing");

    expect_true(job_id_newer("job_10_123", "job_9_99999"), "job 10 is newer than job 9");
    expect_true(!job_id_newer("job_9_99999", "job_10_1"), "job 9 is older than job 10");
    expect_true(job_id_newer("job_1_5", ""), "any job is newer than none");
}

template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

void check_resolve_run_dir(const fs::path& scratch) {
    const fs::path project = scratch / "project";
    const fs::path runs = scratch / "runs";
    const fs::path alt = scratch / "alt_runs";
    for (const auto& d : {project, runs / "M31_a", runs / "M31_b", runs / "M42_only", alt / "alt_run",
                          runs / "queue_root" / "L", alt / "alt_queue" / "R"})
        fs::create_directories(d);
    setenv("TILE_COMPILE_PROJECT_ROOT", project.c_str(), 1);
    setenv("TILE_COMPILE_RUNS_DIR", runs.c_str(), 1);
    setenv("TILE_COMPILE_ALLOWED_ROOTS", scratch.c_str(), 1);
    const BackendRuntime rt = BackendRuntime::from_env();

    expect_equal(rt.resolve_run_dir("M31_a").filename().string(), "M31_a", "exact run id");
    expect_true(!error_of([&] { rt.resolve_run_dir("M42"); }).empty(), "the beginning of the only such name is no run");
    expect_true(!error_of([&] { rt.resolve_run_dir("M31"); }).empty(), "the beginning of two names is no run");
    expect_true(!error_of([&] { rt.resolve_run_dir("alt_r", alt.string()); }).empty(), "nor in alt_runs_dir");
    expect_true(!error_of([&] { rt.resolve_run_dir(".."); }).empty(), "'..' is refused");
    expect_true(!error_of([&] { rt.resolve_run_dir("."); }).empty(), "'.' is refused");
    expect_equal(rt.resolve_run_dir("queue_root/L").string(), (runs / "queue_root" / "L").string(),
                 "a queue sub-run id");
    expect_equal(rt.resolve_run_dir("alt_queue/R", alt.string()).string(), (alt / "alt_queue" / "R").string(),
                 "a queue sub-run id in alt_runs_dir");
    for (const char* bad : {"queue_root/../M31_a", "queue_root/./L", "queue_root//L", "queue_root/",
                            "../runs/M31_a", "queue_root\\..\\M31_a"})
        expect_true(!error_of([&] { rt.resolve_run_dir(bad); }).empty(), std::string("refused: ") + bad);
    expect_true(!error_of([&] { rt.resolve_run_dir("queue_root/L_"); }).empty(),
                "no prefix matching below a queue root");
    expect_equal(rt.resolve_run_dir((runs / "M31_b").string()).string(), (runs / "M31_b").string(),
                 "an absolute run dir inside an allowed root");
    const fs::path outside = "/usr/share";
    if (fs::is_directory(outside) && !rt.is_path_allowed(outside)) {
        expect_true(!error_of([&] { rt.resolve_run_dir(outside.string()); }).empty(),
                    "an absolute run dir outside the allowed roots is refused");
        expect_true(!error_of([&] { rt.resolve_run_dir("share", "/usr"); }).empty(),
                    "an alt_runs_dir outside the allowed roots is ignored");
    }
    expect_equal(rt.resolve_run_dir("alt_run", alt.string()).filename().string(), "alt_run",
                 "alt_runs_dir inside an allowed root");
}

/// What may be granted as an allowed root, and what is left in force from before.
void check_grant_root(char** argv, const fs::path& scratch) {
    for (const char* broad : {"/", "/home", "/mnt", "/media", "/Volumes", "/etc", "/etc/ssl", "/usr", "/usr/bin", "/proc/self", "/dev", "/home/", "/home/../etc"})
        expect_true(BackendRuntime::is_too_broad_root(broad), std::string("too broad: ") + broad);
    for (const char* fine : {"/home/someone", "/media/drive", "/mnt/nas/astro", "/Volumes/Astro", "/run/media/someone/Drive", "/opt/astap", "/homestead", "/data"})
        expect_true(!BackendRuntime::is_too_broad_root(fine), std::string("may be granted: ") + fine);

    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    const fs::path roots = scratch / "granted_roots";
    std::ofstream(roots) << "/usr/share/zoneinfo\n";
    harness.set_env("TILE_COMPILE_ALLOWED_ROOTS_FILE", roots.string());
    harness.start();
    expect_true(slurp_file(harness.log_path()).find("Warning: the allowed root") == std::string::npos, "no warning about a narrow root");
    const std::string before = slurp_file(roots);
    fs::create_directory_symlink("/etc", harness.fixture_root() / "to_etc");
    fs::create_directory_symlink("/", harness.fixture_root() / "to_root");
    const auto refused = [&](const std::string& path, const std::string& resolved) {
        const auto answer = harness.post_json("/api/fs/grant-root", {{"path", path}});
        expect_equal(answer["_http_status"].get<long>(), 403L, "grant " + path + ": " + answer.dump());
        expect_equal(answer["code"].get<std::string>(), std::string("ROOT_NOT_GRANTABLE"), path);
        expect_equal(answer["details"]["path"].get<std::string>(), resolved, path + ": the resolved path");
    };
    refused("/", "/");
    refused("/home", fs::weakly_canonical("/home").string());
    refused((harness.fixture_root() / "to_etc").string(), "/etc");
    refused((harness.fixture_root() / "to_root").string(), "/");
    refused((harness.fixture_root() / "to_root" / "etc").string(), "/etc");
    expect_equal(slurp_file(roots), before, "nothing was written down");
    fs::create_directories(harness.fixture_root() / "real");
    fs::create_directory_symlink(harness.fixture_root() / "real", harness.fixture_root() / "link");
    const auto granted = harness.post_json("/api/fs/grant-root", {{"path", (harness.fixture_root() / "link").string()}});
    expect_equal(granted["_http_status"].get<long>(), 200L, "a folder of one's own: " + granted.dump());
    expect_equal(granted["path"].get<std::string>(), fs::weakly_canonical(harness.fixture_root() / "real").string(), "the answer names where it leads");

    // A name with a line break would write a second line, a folder nobody granted.
    const fs::path hidden = harness.fixture_root() / "a\n" / "usr" / "share";
    fs::create_directories(hidden);
    fs::create_directory_symlink(hidden, harness.fixture_root() / "harmless");
    const std::string lines = slurp_file(roots);
    for (const fs::path& path : {hidden, harness.fixture_root() / "harmless"}) {
        const auto answer = harness.post_json("/api/fs/grant-root", {{"path", path.string()}});
        expect_equal(slurp_file(roots), lines, "nothing written for " + path.filename().string());
        expect_equal(answer["_http_status"].get<long>(), 400L, "a line break in the path: " + answer.dump());
        expect_equal(answer["code"].get<std::string>(), std::string("PATH_INVALID"), "line break");
    }
    std::ofstream(roots, std::ios::app) << "/usr/share/tab\there\nusr/share\n";
    {
        setenv("TILE_COMPILE_ALLOWED_ROOTS_FILE", roots.c_str(), 1);
        const auto known = BackendRuntime::from_env().allowed_roots();
        unsetenv("TILE_COMPILE_ALLOWED_ROOTS_FILE");
        for (const auto& root : known) expect_true(root.string().find('\t') == std::string::npos && root.filename() != "share", "not taken from the file: " + root.string());
    }

    // Granted before this rule: kept as it is, but told.
    std::ofstream(roots, std::ios::app) << "/\n";
    const std::string with_root = slurp_file(roots);
    harness.restart();
    expect_true(slurp_file(harness.log_path()).find("Warning: the allowed root / opens") != std::string::npos, "warned at the start: " + slurp_file(harness.log_path()));
    expect_equal(slurp_file(roots), with_root, "the entry is not removed");
    expect_equal(harness.get_json("/api/fs/list?path=/usr")["_http_status"].get<long>(), 200L, "and still in force");
}

fs::path write_open_fixture(const fs::path& dir, const fs::path& out) {
    const fs::path script = dir / "fake_open.sh";
    std::ofstream f(script);
    // One line per argument: a shell-parsed path would split or expand.
    f << "#!/bin/sh\nfor d in /proc/$$/fd/*; do readlink \"$d\"; done > '" << out.string() << ".descriptors'\n"
      << "for a in \"$@\"; do printf '%s\\n' \"$a\"; done > '" << out.string() << ".tmp'\n"
      << "mv '" << out.string() << ".tmp' '" << out.string() << "'\n";
    f.close();
    fs::permissions(script, fs::perms::owner_all);
    return script;
}

std::string wait_for_file(const fs::path& path, double timeout_s = 5.0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    while (std::chrono::steady_clock::now() < deadline) {
        if (fs::exists(path)) return slurp_file(path);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    try {
        check_origin_rules();
        check_runner_subcommands();
        check_job_store();
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

    char tmpl[] = "/tmp/web_backend_cpp_audit_XXXXXX";
    if (!mkdtemp(tmpl)) return 2;
    const fs::path scratch(tmpl);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{scratch};

    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        check_resolve_run_dir(scratch);
        check_grant_root(argv, scratch);
        check_foreign_pages(argv);

        const fs::path open_out = scratch / "opened.txt";
        const fs::path opener = write_open_fixture(scratch, open_out);
        harness.set_env("TILE_COMPILE_OPEN_COMMAND", opener.string());
        const fs::path cli_log = scratch / "cli_calls.txt";
        harness.set_env("FAKE_CLI_CALL_LOG", cli_log.string());
        // A UI directory of its own, with a sibling whose name starts with
        // "ui": a string-prefix check would take ui_evil/ for a part of ui/.
        fs::create_directories(scratch / "ui");
        fs::create_directories(scratch / "ui_evil");
        std::ofstream(scratch / "ui" / "index.html") << "UI_INDEX\n";
        std::ofstream(scratch / "ui_evil" / "outside_ui_marker.txt") << "OUTSIDE_UI_MARKER\n";
        harness.set_env("TILE_COMPILE_UI_DIR", (scratch / "ui").string());
        harness.start();

        // The schema depends only on the CLI binary: asked twice, the CLI runs once.
        for (int i = 0; i < 2; ++i) {
            const auto schema = harness.get_json("/api/config/schema");
            expect_equal(schema["_http_status"].get<long>(), 200L, "config schema");
            expect_equal(schema["type"].get<std::string>(), std::string("object"), "schema body");
        }
        {
            std::ifstream in(cli_log);
            std::string line;
            int schema_calls = 0;
            while (std::getline(in, line)) schema_calls += line == "get-schema";
            expect_equal(static_cast<long>(schema_calls), 1L, "get-schema is cached");
        }

        // A path that breaks out of the old `xdg-open '<path>'` shell line.
        const fs::path tricky = harness.fixture_root() / "it's $(echo injected) a dir; ls";
        fs::create_directories(tricky);
        const auto opened = harness.post_json("/api/fs/open", {{"path", tricky.string()}});
        expect_equal(opened["_http_status"].get<long>(), 200L, "fs/open starts the opener");
        expect_equal(wait_for_file(open_out), fs::weakly_canonical(tricky).string() + "\n",
                     "the opener gets the path as one literal argument");
        expect_true(slurp_file(open_out.string() + ".descriptors").find("socket:") == std::string::npos,
                    "the opened program gets no socket of the backend: " + slurp_file(open_out.string() + ".descriptors"));

        // Cross-site requests are refused before any route runs, also the
        // ones a browser sends without preflight.
        fs::remove(open_out);
        const std::string body = nlohmann::json({{"path", tricky.string()}}).dump();
        const auto foreign = harness.post_raw("/api/fs/open", body,
            {"Origin: https://evil.example", "Content-Type: text/plain"});
        expect_equal(foreign.status_code, 403L, "foreign origin is rejected");
        expect_true(foreign.body.find("ORIGIN_NOT_ALLOWED") != std::string::npos, "rejection code");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        expect_true(!fs::exists(open_out), "a rejected request opens nothing");

        const std::string self = "http://127.0.0.1:" + std::to_string(harness.port());
        expect_equal(harness.get_with_headers("/api/health", {"Origin: " + self}).status_code, 200L,
                     "same-origin GET");
        expect_equal(harness.get_with_headers("/api/health", {"Origin: http://192.168.1.5:8080", "Host: 192.168.1.5:8080"}).status_code,
                     200L, "same host over the LAN");
        expect_equal(harness.get_with_headers("/api/health", {"Origin: https://evil.example"}).status_code, 403L,
                     "foreign GET is rejected");

        // The static UI serves only files below its directory: neither the
        // sibling ui_evil/, nor a ".." path, nor an absolute one.
        expect_true(harness.get_with_headers("/v3/index.html", {}).body.find("UI_INDEX") != std::string::npos,
                    "static UI serves its own files");
        const fs::path marker = scratch / "ui_evil" / "outside_ui_marker.txt";
        for (const std::string& probe : {std::string("/v3/../ui_evil/outside_ui_marker.txt"),
                                         std::string("/v3/%2e%2e/ui_evil/outside_ui_marker.txt"),
                                         std::string("/ui/i18n/../../ui_evil/outside_ui_marker.txt"), "/ui/i18n/" + marker.generic_string(),
                                         "/v3/" + marker.generic_string()}) {
            const auto leaked = harness.get_with_headers(probe, {});
            expect_true(leaked.body.find("OUTSIDE_UI_MARKER") == std::string::npos,
                        "static UI does not serve " + probe);
        }

        // /api/scan/metrics hands input_path to the CLI only inside an allowed root.
        const auto metrics = harness.post_json("/api/scan/metrics", {{"input_path", "/etc"}});
        const long metrics_status = metrics["_http_status"].get<long>();
        expect_true(metrics_status >= 400 && metrics_status < 500,
                    "scan metrics outside the allowed roots is refused: " + metrics.dump());

        // "." and ".." never name the runs directory or its parent.
        harness.make_file("inputs/dots/frame_0001.fit", "fixture\n");
        const std::string input_dir = (harness.fixture_root() / "inputs" / "dots").string();
        const nlohmann::json dots_start = {
            {"input_dir", input_dir}, {"color_mode", "OSC"}, {"config_yaml", "data:\n  color_mode: OSC\n"}};
        auto with_id = [&](const char* id) { auto b = dots_start; b["run_id"] = id; return b; };
        const auto parent = harness.post_json("/api/runs/start", with_id(".."));
        expect_equal(parent["_http_status"].get<long>(), 202L, "run start with run_id ..");
        expect_equal(parent["run_id"].get<std::string>(), "run", "run_id .. becomes run");
        harness.wait_for_job(parent["job_id"].get<std::string>());
        // "." maps to the same name; the existing run is not overwritten.
        const auto self_dir = harness.post_json("/api/runs/start", with_id("."));
        expect_equal(self_dir["_http_status"].get<long>(), 409L, "run_id . collides with run: " + self_dir.dump());
        expect_equal(self_dir["error"]["details"]["run_id"].get<std::string>(), "run", "run_id . is checked as run");
        expect_equal(self_dir["error"]["code"].get<std::string>(), "RUN_CONFIG_SNAPSHOT_CONFLICT", "collision code");
        std::cout << "audit security tests passed" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
