#include "backend_test_harness.hpp"

#include <algorithm>

#include <curl/curl.h>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <cstdio>
#include <thread>

#ifdef _WIN32
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <io.h>
#  pragma comment(lib, "ws2_32.lib")
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

size_t curl_write(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* out = static_cast<std::string*>(userdata);
    out->append(ptr, size * nmemb);
    return size * nmemb;
}

int reserve_port() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw TestFailure("failed to create socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        throw TestFailure("failed to bind ephemeral port");
    }
    socklen_t len = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
        close(fd);
        throw TestFailure("failed to read ephemeral port");
    }
    const int port = ntohs(addr.sin_port);
    close(fd);
    return port;
}

HttpResponse http_request(const std::string& method,
                          const std::string& url,
                          const std::optional<std::string>& body = std::nullopt,
                          const std::vector<std::string>& extra_headers = {}) {
    CURL* curl = curl_easy_init();
    if (!curl) throw TestFailure("curl_easy_init failed");

    std::string response_body;
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_body);
    std::string response_headers;
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, curl_write);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &response_headers);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    // Send dot segments as written, so traversal tests reach the server.
    curl_easy_setopt(curl, CURLOPT_PATH_AS_IS, 1L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 20L);

    struct curl_slist* headers = nullptr;
    const bool custom_content_type = std::any_of(extra_headers.begin(), extra_headers.end(),
        [](const std::string& h) { return h.rfind("Content-Type:", 0) == 0; });
    for (const auto& header : extra_headers) headers = curl_slist_append(headers, header.c_str());
    if (headers) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    if (method == "POST") {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        if (body.has_value()) {
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body->c_str());
            if (!custom_content_type)
                headers = curl_slist_append(headers, "Content-Type: application/json");
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        }
    } else if (method != "GET" && method != "PATCH") {
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method.c_str());
        if (body.has_value()) curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body->c_str());
    } else if (method == "PATCH") {
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, "PATCH");
        if (body.has_value()) {
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body->c_str());
            headers = curl_slist_append(headers, "Content-Type: application/json");
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        }
    }

    CURLcode rc = curl_easy_perform(curl);
    long status_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status_code);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK) {
        throw TestFailure("HTTP request failed: " + method + " " + url + ": " + curl_easy_strerror(rc));
    }
    return {status_code, response_body, response_headers};
}

fs::path make_temp_dir() {
    char tmpl[] = "/tmp/web_backend_cpp_tests_XXXXXX";
    char* path = mkdtemp(tmpl);
    if (!path) throw TestFailure("mkdtemp failed");
    return fs::path(path);
}

}  // namespace

BackendHarness::BackendHarness(std::string backend_path,
                               std::string cli_path,
                               std::string runner_path,
                               std::string repo_root)
    : _backend_path(std::move(backend_path)),
      _cli_path(std::move(cli_path)),
      _runner_path(std::move(runner_path)),
      _repo_root(fs::path(std::move(repo_root))) {}

BackendHarness::~BackendHarness() {
    stop();
}

std::string BackendHarness::base_url() const {
    return "http://127.0.0.1:" + std::to_string(_port);
}

void BackendHarness::start() {
    stop();

    _temp_dir = make_temp_dir();
    _fixture_root = _temp_dir / "fixture";
    _runs_dir = _fixture_root / "runs";
    _presets_dir = _fixture_root / "presets";
    _runtime_dir = _fixture_root / "runtime";
    _config_path = _fixture_root / "config.yaml";
    _log_path = _temp_dir / "backend.log";
    _port = reserve_port();

    fs::create_directories(_runs_dir);
    fs::create_directories(_presets_dir);
    fs::create_directories(_runtime_dir);
    make_file("config.yaml", "data:\n  color_mode: OSC\n");
    make_file("presets/tile_compile.test.example.yaml", "data:\n  color_mode: MONO\n");

    launch();
}

void BackendHarness::restart() {
    stop_process();
    launch();
}

void BackendHarness::launch() {
    _pid = fork();
    if (_pid < 0) throw TestFailure("fork failed");

    if (_pid == 0) {
        int log_fd = ::open(_log_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (log_fd >= 0) {
            dup2(log_fd, STDOUT_FILENO);
            dup2(log_fd, STDERR_FILENO);
            close(log_fd);
        }

        setenv("TILE_COMPILE_PROJECT_ROOT", _repo_root.c_str(), 1);
        // The start cleanup of old KI data has fixed places below the project root. The project
        // root of the tests is the real checkout, so those places are moved into the fixture.
        setenv("TILE_COMPILE_KI_ALTBESTAND_PROJEKT", (_fixture_root / "altbestand_projekt").c_str(), 1);
        setenv("TILE_COMPILE_RUNS_DIR", _runs_dir.c_str(), 1);
        setenv("TILE_COMPILE_CONFIG", _config_path.c_str(), 1);
        setenv("TILE_COMPILE_PRESETS_DIR", _presets_dir.c_str(), 1);
        setenv("TILE_COMPILE_RUNTIME_DIR", _runtime_dir.c_str(), 1);
        setenv("TILE_COMPILE_PI_MODELS_DIR", (_fixture_root / "pi_models").c_str(), 1);
        setenv("TILE_COMPILE_UI_DIR", (_repo_root / "web_frontend_v3").c_str(), 1);
        setenv("TILE_COMPILE_UI_V4_DIR", (_fixture_root / "web_frontend_v4").c_str(), 1);
        setenv("TILE_COMPILE_CLI", _cli_path.c_str(), 1);
        setenv("TILE_COMPILE_RUNNER", _runner_path.c_str(), 1);
        setenv("TILE_COMPILE_HOST", "127.0.0.1", 1);
        setenv("TILE_COMPILE_PORT", std::to_string(_port).c_str(), 1);
        setenv("TILE_COMPILE_ALLOWED_ROOTS", (_fixture_root.string() + ":" + _repo_root.string()).c_str(), 1);
        setenv("TILE_COMPILE_INPUT_SEARCH_ROOTS", _fixture_root.c_str(), 1);
        // Not the checkout's .allowed_roots: its grants (possibly "/") would
        // widen every path check, and grant-root calls would append to it.
        setenv("TILE_COMPILE_ALLOWED_ROOTS_FILE", (_runtime_dir / "allowed_roots").c_str(), 1);
        // Not the user's own KI settings (mode, later keys): a test must not depend on them.
        setenv("TILE_COMPILE_KI_CONFIG_DIR", (_runtime_dir / "ki_config").c_str(), 1);
        unsetenv("TILE_COMPILE_KI_MODUS");
        unsetenv("TILE_COMPILE_ALLOWED_HOSTS");
        unsetenv("TILE_COMPILE_ALLOWED_ORIGINS");
        unsetenv("TILE_COMPILE_MCP_TOKEN");
        unsetenv("TILE_COMPILE_CONTAINER");
        unsetenv("TILE_COMPILE_KI_CONTAINER");
        unsetenv("TILE_COMPILE_PUBLIC_PORT");
        unsetenv("TILE_COMPILE_DOCKER_BIND");
        unsetenv("TILE_COMPILE_KI_DATA_DIR");
        unsetenv("TILE_COMPILE_PI_STORAGE_DIR");
        unsetenv("TILE_COMPILE_KI_ZEITLIMIT_S");
        unsetenv("TILE_COMPILE_KI_ANTHROPIC_KEY");
        unsetenv("ANTHROPIC_API_KEY");
        // The logs of the fixtures are new and often have no end; no other machine computes them.
        setenv("TILE_COMPILE_RUN_LOG_RECENT_S", "0", 1);
        for (const auto& [k, v] : _env_overrides) {
            setenv(k.c_str(), v.c_str(), 1);
        }
        chdir(_repo_root.c_str());
        execl(_backend_path.c_str(), _backend_path.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }

    wait_until_ready();
}

void BackendHarness::stop() {
    stop_process();
    if (!_temp_dir.empty()) {
        std::error_code ec;
        fs::remove_all(_temp_dir, ec);
        _temp_dir.clear();
    }
}

void BackendHarness::stop_process() {
    if (_pid > 0) {
        kill(_pid, SIGTERM);
        int status = 0;
        for (int i = 0; i < 50; ++i) {
            pid_t rc = waitpid(_pid, &status, WNOHANG);
            if (rc == _pid) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (waitpid(_pid, &status, WNOHANG) == 0) {
            kill(_pid, SIGKILL);
            waitpid(_pid, &status, 0);
        }
        _pid = -1;
    }
}

void BackendHarness::wait_until_ready() const {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::chrono::steady_clock::now() < deadline) {
        int status = 0;
        pid_t rc = waitpid(_pid, &status, WNOHANG);
        if (rc == _pid) {
            throw TestFailure("backend exited early:\n" + slurp_file(_log_path));
        }
        try {
            HttpResponse response = get("/api/health");
            if (response.status_code == 200) return;
        } catch (...) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    throw TestFailure("backend did not become ready:\n" + slurp_file(_log_path));
}

HttpResponse BackendHarness::get(const std::string& path) const {
    return http_request("GET", base_url() + path);
}

HttpResponse BackendHarness::post(const std::string& path, const nlohmann::json& payload) const {
    return http_request("POST", base_url() + path, payload.dump());
}

HttpResponse BackendHarness::post_raw(const std::string& path, const std::string& body,
                                      const std::vector<std::string>& headers) const {
    return http_request("POST", base_url() + path, body, headers);
}

HttpResponse BackendHarness::request(const std::string& method, const std::string& path,
                                     const std::optional<std::string>& body,
                                     const std::vector<std::string>& headers) const {
    return http_request(method, base_url() + path, body, headers);
}

HttpResponse BackendHarness::get_with_headers(const std::string& path,
                                              const std::vector<std::string>& headers) const {
    return http_request("GET", base_url() + path, std::nullopt, headers);
}

nlohmann::json BackendHarness::get_json(const std::string& path) const {
    HttpResponse response = get(path);
    auto parsed = nlohmann::json::parse(response.body, nullptr, false);
    if (parsed.is_discarded()) throw TestFailure("invalid JSON response for " + path + ": " + response.body);
    parsed["_http_status"] = response.status_code;
    return parsed;
}

nlohmann::json BackendHarness::post_json(const std::string& path, const nlohmann::json& payload) const {
    HttpResponse response = post(path, payload);
    auto parsed = nlohmann::json::parse(response.body, nullptr, false);
    if (parsed.is_discarded()) throw TestFailure("invalid JSON response for " + path + ": " + response.body);
    parsed["_http_status"] = response.status_code;
    return parsed;
}

nlohmann::json BackendHarness::patch_json(const std::string& path, const nlohmann::json& payload) const {
    HttpResponse response = http_request("PATCH", base_url() + path, payload.dump());
    auto parsed = nlohmann::json::parse(response.body, nullptr, false);
    if (parsed.is_discarded()) throw TestFailure("invalid JSON response for " + path + ": " + response.body);
    parsed["_http_status"] = response.status_code;
    return parsed;
}

nlohmann::json BackendHarness::wait_for_job(const std::string& job_id, double timeout_s) const {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int>(timeout_s * 1000.0));
    nlohmann::json last_payload = nlohmann::json::object();
    std::string last_invalid_body;
    std::string last_request_error;
    while (std::chrono::steady_clock::now() < deadline) {
        const std::string path = "/api/jobs/" + job_id;
        HttpResponse response;
        try {
            response = get(path);
        } catch (const TestFailure& e) {
            last_request_error = e.what();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        auto parsed = nlohmann::json::parse(response.body, nullptr, false);
        if (parsed.is_discarded()) {
            last_invalid_body = response.body;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        parsed["_http_status"] = response.status_code;
        last_payload = parsed;
        const std::string state = last_payload.value("state", "");
        if (state == "ok" || state == "error" || state == "cancelled") return last_payload;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!last_invalid_body.empty()) {
        throw TestFailure("job did not return valid JSON in time: " + last_invalid_body);
    }
    if (!last_request_error.empty()) {
        throw TestFailure("job polling failed: " + last_request_error + "\nbackend log:\n" + slurp_file(_log_path));
    }
    throw TestFailure("job did not finish in time: " + last_payload.dump(2));
}

fs::path BackendHarness::create_run(const std::string& run_id,
                                    const std::vector<nlohmann::json>& events,
                                    const std::string& color_mode,
                                    const std::string& log_name) {
    const fs::path run_dir = _runs_dir / run_id;
    const fs::path logs_dir = run_dir / "logs";
    fs::create_directories(logs_dir);
    std::ofstream config(run_dir / "config.yaml");
    config << "data:\n  color_mode: " << color_mode << "\n";
    std::ofstream out(logs_dir / log_name);
    for (const auto& event : events) out << event.dump() << "\n";
    return run_dir;
}

fs::path BackendHarness::make_file(const std::string& relative_path, const std::string& content) {
    const fs::path path = _fixture_root / relative_path;
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << content;
    return path;
}

void BackendHarness::make_resumable(const std::string& run) {
    const std::string mask = "mask";
    make_file(run + "/outputs/calibrated/cal_00001.fit", "1234");
    make_file(run + "/artifacts/global_metrics.json", "{}\n");
    make_file(run + "/cache/normalized_frames/unscaled.json", nlohmann::json{{"frames", 1u}, {"bytes", 4u}}.dump());
    make_file(run + "/artifacts/registration_sampling.json", "{}\n");
    make_file(run + "/artifacts/global_registration.json", "{}\n");
    make_file(run + "/artifacts/normalization.json", "{}\n");
    make_file(run + "/cache/normalized_frames/0.raw", "1234");
    make_file(run + "/cache/normalized_frames/normalized_source_manifest.json",
              nlohmann::json{{"files", {{{"source_index", 0u}, {"bytes", 4u}}}}}.dump());
    make_file(run + "/artifacts/sampling_geometry.json", mask);
    make_file(run + "/cache/source_quality_maps/metadata.json", "{}\n");
    make_file(run + "/artifacts/source_quality_plan.json", "{}\n");
    make_file(run + "/artifacts/forward_drizzle_checkpoint.json",
              nlohmann::json{{"artifacts", {{"sampling_geometry.json", mask.size()}}},
                             {"source_quality_cache_hash", "a"}, {"quality_plan_hash", "b"}}.dump());
    make_file(run + "/outputs/stacked_rgb.fits");
    make_file(run + "/outputs/stacked_rgb_pcc.fits");
}

fs::path BackendHarness::make_binary_file(const std::string& relative_path, const std::string& content) {
    const fs::path path = _fixture_root / relative_path;
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    return path;
}

std::string slurp_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

void expect_true(bool condition, const std::string& message) {
    if (!condition) throw TestFailure(message);
}

void expect_equal(const std::string& actual, const std::string& expected, const std::string& message) {
    if (actual != expected) {
        throw TestFailure(message + " (actual='" + actual + "', expected='" + expected + "')");
    }
}

void expect_equal(long actual, long expected, const std::string& message) {
    if (actual != expected) {
        throw TestFailure(message + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
    }
}

void expect_equal(double actual, double expected, const std::string& message, double epsilon) {
    if (std::abs(actual - expected) > epsilon) {
        throw TestFailure(message);
    }
}

void expect_json_field(const nlohmann::json& payload, const std::string& key, const std::string& message) {
    if (!payload.contains(key)) throw TestFailure(message + " (missing key '" + key + "')");
}
