// What a phone at home may, and what is done at the computer only.
#include "backend_test_harness.hpp"
#include "ki_test_support.hpp"
#include "network_addresses.hpp"
#include "own_machine.hpp"

#include <filesystem>
#include <functional>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct Answer {
    long status;
    std::string body;
    std::string code() const {
        const auto parsed = json::parse(body, nullptr, false);
        return parsed.is_object() && parsed.contains("error") && parsed["error"].is_object() ? parsed["error"].value("code", std::string()) : std::string();
    }
};

/// A request as a browser at this address sends it.
Answer ask(const BackendHarness& backend, const std::string& host, const std::string& method, const std::string& path, const std::optional<json>& body = std::nullopt,
           const std::vector<std::string>& more = {}) {
    std::vector<std::string> headers = {"Host: " + host, "Content-Type: application/json"};
    if (method != "GET") headers.push_back("Origin: http://" + host);
    headers.insert(headers.end(), more.begin(), more.end());
    const auto answer = backend.request(method, path, body ? std::optional<std::string>(body->dump()) : std::nullopt, headers);
    return {answer.status_code, answer.body};
}

void check_rules() {
    using namespace own_machine;
    const Settings all{"0.0.0.0", false, ""}, one{"192.168.1.5", false, ""}, docker{"0.0.0.0", true, "127.0.0.1"}, open_docker{"0.0.0.0", true, "0.0.0.0"}, unknown{"0.0.0.0", true, ""};
    for (const char* host : {"localhost:8080", "127.0.0.1", "[::1]:8080", "LOCALHOST"}) expect_true(is_own({"127.0.0.1", host}, all), std::string("own: ") + host);
    for (const char* host : {"", "192.168.1.5:8080", "luxpc", "localhost.evil.example", "0.0.0.0:8080"}) expect_true(!is_own({"127.0.0.1", host}, all), std::string("another host: ") + host);
    for (const char* peer : {"192.168.1.7", "::ffff:192.168.1.7", "172.17.0.1"}) expect_true(!is_own({peer, "localhost:8080"}, all), std::string("another peer: ") + peer);
    expect_true(!is_own({"127.0.0.1", "localhost", true}, all) && !is_own({"127.0.0.1", "localhost", false, true}, all), "through a proxy");
    expect_true(is_own({"192.168.1.5", "192.168.1.5:8080"}, one) && !is_own({"192.168.1.6", "192.168.1.5:8080"}, one), "bound to one address");
    const auto has = [](const std::string& address) { return address == "192.168.1.5" || address == "100.92.1.2"; };
    const Settings wifi{"0.0.0.0", false, "", has}, box{"0.0.0.0", true, "127.0.0.1", has};
    expect_true(is_own({"192.168.1.5", "192.168.1.5:8080"}, wifi) && is_own({"::ffff:100.92.1.2", "100.92.1.2"}, wifi), "the computer by its own address, Wi-Fi and VPN");
    expect_true(!is_own({"192.168.1.7", "192.168.1.5:8080"}, wifi) && !is_own({"192.168.1.7", "192.168.1.7"}, wifi), "a phone isn't");
    expect_true(!is_own({"192.168.1.5", "192.168.1.5", true}, wifi) && !is_own({"192.168.1.5", "tile.example.org"}, wifi), "nor what a proxy there passes on");
    expect_true(!is_own({"192.168.1.5", "192.168.1.5"}, box), "nor anybody in a container");
    for (const auto& address : network_addresses()) expect_true(is_own({address.address, address.address + ":8080"}, all), "really: " + address.address);
    expect_true(is_own({"172.17.0.1", "localhost:18123"}, docker) && !is_own({"172.17.0.1", "localhost:18123"}, open_docker) && !is_own({"172.17.0.1", "localhost"}, unknown), "in Docker");

    expect_equal(interface_kind("tailscale0", "100.101.1.2"), "vpn", "Tailscale");
    expect_equal(interface_kind("wt0", "10.30.30.2"), "vpn", "Netbird");
    expect_equal(interface_kind("wlp3s0", "192.168.1.5"), "wifi", "Wi-Fi");
    expect_equal(interface_kind("enp5s0", "192.168.1.5"), "lan", "cable");
    for (const char* name : {"docker0", "br-0a1b2c3d4e5f", "virbr0", "veth12", "lo"}) expect_true(!is_reachable_address(name, "172.17.0.1"), std::string("not told: ") + name);
    expect_true(is_reachable_address("wt0", "100.92.1.2") && is_reachable_address("br0", "192.168.1.5") && !is_reachable_address("enp5s0", "84.1.2.3"), "told");
}

void check_routes(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.set_env("TILE_COMPILE_HOST", "0.0.0.0");
    backend.start();
    const std::string port = std::to_string(backend.port()), phone = "192.168.1.5:" + port, own = "127.0.0.1:" + port;
    const json nothing = json::object();
    const auto done = backend.create_run("m31", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});

    expect_true(json::parse(ask(backend, own, "GET", "/api/app/constants").body)["own_machine"] == true, "constants at the computer");
    expect_true(json::parse(ask(backend, phone, "GET", "/api/app/constants").body)["own_machine"] == false, "constants on the phone");
    expect_true(json::parse(ask(backend, own, "GET", "/api/app/constants", std::nullopt, {"X-Forwarded-For: 192.168.1.9"}).body)["own_machine"] == false, "constants through a proxy");

    // Only at the computer; there the route itself answers.
    for (const auto& [method, path] : std::vector<std::pair<std::string, std::string>>{
             {"POST", "/api/fs/grant-root"}, {"POST", "/api/fs/open"}, {"PUT", "/api/ki/einstellungen"}, {"PUT", "/api/ki/key/x"}, {"DELETE", "/api/ki/key/x"}, {"POST", "/api/ki/modelle"},
             {"POST", "/api/ki/pruefen"}, {"POST", "/api/ki/bezug/x/freigabe"}, {"POST", "/mcp"}, {"GET", "/mcp"}, {"POST", "/api/tools/astrometry/install-cli"},
             {"POST", "/api/tools/astrometry/install-cli/retry"}, {"POST", "/api/tools/astrometry/catalog/download"}, {"POST", "/api/tools/astrometry/catalog/download/retry"},
             {"POST", "/api/tools/pcc/siril/download-missing"}, {"POST", "/api/tools/pcc/siril/download-missing/retry"}}) {
        const auto answer = ask(backend, phone, method, path, method == "GET" ? std::nullopt : std::optional<json>(nothing));
        expect_true(answer.status == 403 && answer.code() == "OWN_MACHINE_ONLY", "phone: " + method + " " + path + " " + answer.body.substr(0, 200));
    }
    for (const char* path : {"/api/fs/grant-root", "/api/ki/modelle", "/api/ki/bezug/x/freigabe"})
        expect_true(ask(backend, own, "POST", path, nothing).code() != "OWN_MACHINE_ONLY", std::string("computer: ") + path);

    // All else goes from the phone, without any setting.
    backend.make_file("lights/a.fit");
    const std::string lights = (backend.fixture_root() / "lights").string();
    for (const std::string& path : std::vector<std::string>{"/v3/", "/api/runs", "/api/runs/m31/status", "/api/config/current", "/api/fs/roots", "/api/fs/list?path=" + lights, "/api/orders", "/api/ki/gespraeche", "/api/ki/einstellungen"})
        expect_equal(ask(backend, phone, "GET", path).status, 200L, "phone: " + path);
    expect_equal(ask(backend, phone, "POST", "/api/config/save", json{{"yaml", "a: 1\n"}}).status, 200L, "phone: saves the config");
    expect_equal(ask(backend, phone, "POST", "/api/runs/start", json{{"input_dir", lights}, {"run_name", "phone"}}).status, 202L, "phone: starts a run");
    expect_equal(ask(backend, phone, "POST", "/api/runs/m31/delete", json{{"allow_incomplete_snapshot", true}}).status, 200L, "phone: deletes a run");
    expect_true(!fs::exists(done), "deleted indeed");
    for (const char* path : {"/api/ws/system", "/api/ws/runs/x", "/ws/ki"}) expect_true(ki_test::WsClient(backend.port(), "http://" + phone, path, phone).offen(), std::string("phone: ") + path);
    expect_equal(json::parse(ask(backend, phone, "PUT", "/api/app/state/v4/plan", json{{"base_version", 0}, {"value", 1}, {"by", "Telefon"}}).body)["by"].get<std::string>(), "Telefon", "by is what the phone says");

    // Other pages stay out, of the KI as well.
    for (const std::string path : {"/api/ki/bezug", "/api/runs/start"})
        expect_equal(ask(backend, "evil.example:" + port, "POST", path, nothing).code(), "HOST_NOT_ALLOWED", "rebinding: " + path);
    expect_equal(backend.request("POST", "/api/ki/bezug", "{}", {"Host: " + phone, "Origin: http://192.168.1.5:3000"}).status_code, 403L, "another page at home");
    expect_true(!ki_test::WsClient(backend.port(), "http://evil.example", "/ws/ki", phone).offen() && !ki_test::WsClient(backend.port(), "http://evil.example", "/ws/ki", "evil.example").offen(), "nor by /ws/ki");

    const std::string log = slurp_file(backend.log_path());
    expect_true(log.find("  http://127.0.0.1:" + port + "/v3/  (this computer)") != std::string::npos, "the start tells the address");
    for (const auto& one : network_addresses()) expect_true(log.find("  http://" + one.address + ":" + port + "/v3/") != std::string::npos, "and each other: " + one.address);
}

void check_content(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    backend.make_file("secrets/id.txt", "SECRET");
    backend.make_file("lights/a.fit");
    backend.create_run("m31", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});
    const std::string phone = "192.168.1.5:" + std::to_string(backend.port()), secrets = (backend.fixture_root() / "secrets").string(), lights = (backend.fixture_root() / "lights").string(), evil = "/tmp/evil";
    const auto refused = [&](const Answer& answer, const std::string& what) { expect_true(answer.status == 403 && answer.code() == "OWN_MACHINE_ONLY", what + ": " + answer.body.substr(0, 200)); };

    // Files are read by way of runs and configs; a folder that is no run would do for any file.
    std::string escaped;
    for (const char c : secrets) escaped += c == '/' ? std::string("%2F") : std::string(1, c);
    for (const std::string path : {"/api/runs/x/artifacts/raw/id.txt?run_dir=" + secrets, "/api/runs/" + escaped + "/artifacts/raw/id.txt", "/api/config/current?path=" + secrets + "/id.txt"})
        refused(ask(backend, phone, "GET", path), path);
    expect_true(!ki_test::WsClient(backend.port(), "", "/api/ws/runs/x?run_dir=" + secrets, phone).offen(), "nor by the live channel");

    const std::vector<std::pair<std::string, json>> ways = {
        {"/api/runs/start", {{"input_dir", lights}, {"astap_bin", evil}}},
        {"/api/runs/start", {{"input_dir", lights}, {"config_yaml", "astrometry:\n  astap_bin: " + evil + "\n"}}},
        {"/api/runs/start", {{"input_dir", lights}, {"config_yaml", "{\"astrometry\": {\"astap\\x5fbin\": \"" + evil + "\"}}"}}},
        {"/api/runs/start", {{"input_dir", lights}, {"config_yaml", "x: &a {astap_data_dir: " + evil + "}\nastrometry: *a\n"}}},
        {"/api/runs/start", {{"queue", json::array({{{"input_dir", lights}, {"astap_data_dir", evil}}})}}},
        {"/api/runs/m31/resume", {{"from_phase", "BGE"}, {"config_yaml", "astrometry: {astap_bin: " + evil + "}"}}},
        {"/api/config/save", {{"config", {{"astrometry", {{"astap_bin", evil}}}}}}},
        {"/api/config/patch", {{"persist", true}, {"updates", json::array({{{"path", "astrometry.astap_bin"}, {"value", evil}}})}}},
        {"/api/config/patch", {{"persist", true}, {"updates", json::array({{{"path", "astrometry..astap_bin."}, {"value", evil}}})}}},
        {"/api/config/patch", {{"persist", true}, {"updates", json::array({{{"path", "astrometry"}, {"value", "{astap_bin: " + evil + "}"}}})}}},
        {"/api/tools/astrometry/detect", {{"astap_cli", evil}}},
        {"/api/tools/astrometry/solve", {{"astap_data_dir", evil}}},
    };
    const std::string config = slurp_file(backend.config_path());
    for (const auto& [path, body] : ways) {
        json order = body;
        order["order_id"] = "0123456789abcdef";
        refused(ask(backend, phone, "POST", path, body), path + " " + body.dump());
        refused(ask(backend, phone, "POST", path, order), "as an order: " + path);
    }
    std::string deep = "{\"yaml\":" + std::string(50000, '[') + std::string(50000, ']') + "}";
    expect_true(backend.request("POST", "/api/config/save", deep, {"Host: " + phone}).status_code >= 400, "nesting without end");
    expect_true(slurp_file(backend.config_path()) == config, "the config is as it was");
    expect_equal(backend.post_json("/api/config/save", {{"yaml", "astrometry:\n  astap_bin: /opt/astap\n"}})["_http_status"].get<long>(), 200L, "the computer itself may");
    expect_equal(ask(backend, phone, "POST", "/api/config/save", json{{"yaml", "a: 1\nastrometry:\n  astap_bin: /opt/astap\n"}}).status, 200L, "the same program is no change");
    expect_equal(ask(backend, phone, "POST", "/api/config/save", json{{"yaml", "a: 2\nastrometry:\n  astap_bin: \"\"\n"}}).status, 200L, "nor is none");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int failed = 0;
    for (const auto& [name, check] : std::vector<std::pair<std::string, std::function<void()>>>{
             {"rules", [] { check_rules(); }}, {"routes", [&] { check_routes(argv); }}, {"content", [&] { check_content(argv); }}}) {
        try {
            check();
        } catch (const std::exception& e) {
            std::cerr << "FAIL " << name << ": " << e.what() << "\n";
            ++failed;
        }
    }
    return failed == 0 ? 0 : 1;
}
