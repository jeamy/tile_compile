// Who may what over the network (docs/api/v4_access_de.md).
#include "access_control.hpp"
#include "backend_test_harness.hpp"
#include "ki_test_support.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <regex>
#include <set>
#include <thread>

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace access_control;

namespace {

/// What a browser or program at some place sends with each request.
struct Client {
    const BackendHarness& backend;
    std::string host;
    std::string secret;  ///< a whole header line
    std::vector<std::string> more;

    HttpResponse raw(const std::string& method, const std::string& path, const std::optional<json>& body = std::nullopt) const {
        std::vector<std::string> headers = {"Host: " + host, "Content-Type: application/json"};
        if (!secret.empty()) headers.push_back(secret);
        headers.insert(headers.end(), more.begin(), more.end());
        return backend.request(method, path, body ? std::optional<std::string>(body->dump()) : std::nullopt, headers);
    }
    json ask(const std::string& method, const std::string& path, const std::optional<json>& body = std::nullopt) const {
        const auto answer = raw(method, path, body);
        json out = json::parse(answer.body, nullptr, false);
        if (!out.is_object()) out = json::object();
        out["_status"] = answer.status_code;
        return out;
    }
    /// The line of the Host header with the secret after it, for the WebSocket client.
    std::string line() const { return host + (secret.empty() ? "" : "\r\n" + secret); }
};

std::string code_of(const json& answer) {
    if (!answer.contains("error")) return {};
    return (answer["error"].is_object() ? answer["error"] : answer).value("code", std::string());
}

void expect_refused(const json& answer, long status, const std::string& code, const std::string& what) {
    expect_equal(answer["_status"].get<long>(), status, what + ": " + answer.dump().substr(0, 300));
    expect_equal(code_of(answer), code, what);
}

std::string cookie_of(const HttpResponse& answer) {
    const auto at = answer.headers.find("Set-Cookie: ");
    if (at == std::string::npos) return {};
    return answer.headers.substr(at + 12, answer.headers.find("\r\n", at) - at - 12);
}

std::string phone_host(const BackendHarness& backend) { return "192.168.1.5:" + std::to_string(backend.port()); }

/// A paired device: its requests carry the cookie it was given.
Client paired(const BackendHarness& backend, const std::string& level, const std::string& name, bool ki = true) {
    const auto made = backend.post_json("/api/access/codes", {{"level", level}, {"ki", ki}});
    const Client stranger{backend, phone_host(backend), {}, {}};
    const auto answer = stranger.raw("POST", "/api/access/pair", json{{"code", made["code"]}, {"name", name}});
    expect_equal(answer.status_code, 200L, "paired: " + answer.body);
    const std::string cookie = cookie_of(answer);
    return {backend, phone_host(backend), "Cookie: a=b; " + cookie.substr(0, cookie.find(';')), {}};
}

std::string id_of(const BackendHarness& backend, const std::string& name) {
    const auto devices = backend.get_json("/api/access/devices");
    for (const auto& one : devices["items"])
        if (one["name"] == name) return one["id"];
    throw TestFailure("no device " + name);
}

void network_on(BackendHarness& backend) {
    backend.set_env("TILE_COMPILE_HOST", "0.0.0.0");
    backend.set_env("TILE_COMPILE_NETWORK", "1");
    backend.set_env("TILE_COMPILE_PUBLIC_ADDRESSES", "192.168.1.5");
}

/// Each route of the sources stands in the table as it is written there, with each of its methods.
void check_table(char** argv) {
    std::set<std::pair<std::string, std::string>> in_sources, in_table;
    const std::regex route(R"re(CROW_(WEBSOCKET_)?ROUTE\(\s*app\s*,\s*("?)([^")]*)"?\s*\)\s*(\.methods\(([^)]*)\))?)re"), method(R"re("([A-Z]+)"_method)re");
    for (const auto& entry : fs::recursive_directory_iterator(fs::path(argv[4]) / "web_backend_cpp" / "src")) {
        if (entry.path().extension() != ".cpp") continue;
        const std::string text = slurp_file(entry.path());
        for (std::sregex_iterator at(text.begin(), text.end(), route), end; at != end; ++at) {
            expect_equal((*at)[2].str(), "\"", "a route is written out, so that it can be compared: " + at->str());
            const std::string methods = (*at)[5].str();
            if (methods.empty()) in_sources.insert({"GET", (*at)[3].str()});
            for (std::sregex_iterator one(methods.begin(), methods.end(), method), none; one != none; ++one) in_sources.insert({(*one)[1].str(), (*at)[3].str()});
        }
    }
    expect_true(in_sources.size() > 150, "the routes are found: " + std::to_string(in_sources.size()));
    for (const auto& row : routes()) {
        std::stringstream methods(row.methods);
        for (std::string one; std::getline(methods, one, ' ');) {
            expect_true(in_table.insert({one, row.path}).second, std::string("twice in the table: ") + row.path);
            // Parts of the one route of the KI, and pages that the route for the rest serves.
            const std::string path = row.path;
            const bool part = path.rfind("/api/ki/", 0) == 0 || path == "/ui/" || path == "/v4/" || path == "/pair/";
            expect_true(part || in_sources.count({one, path}), "no such route: " + one + " " + path);
        }
    }
    for (const auto& [one, path] : in_sources) expect_true(in_table.count({one, path}), "access_table.hpp lacks " + one + " " + path);

    expect_true(needed("GET", "/api/new/route").level == Level::local && needed("POST", "/api/runs").level == Level::local && needed("GET", "/new").level == Level::local,
                "what isn't in the table is closed");
    expect_true(needed("HEAD", "/v4/").level == Level::view && needed("GET", "/api/runs/a/artifacts/raw/x/y.png").level == Level::view, "patterns");
    expect_true(needed("GET", "/api/runs//status").level == Level::local && needed("POST", "/api/runs/a/b/delete").level == Level::local, "no part is empty or two");
    expect_true(needed("GET", "/api/ki/einstellungen").level == Level::local && needed("GET", "/api/ki/gespraeche").ki, "parts of the KI");
}

void check_own_computer() {
    Settings settings;
    settings.bind_host = "127.0.0.1";
    settings.port = 8080;
    const auto level = [&](Request request) {
        Access access;
        access.configure(settings);
        return access.who(request).level;
    };
    Request own;
    own.peer = "127.0.0.1";
    own.host = "localhost:8080";
    expect_true(level(own) == Level::local, "the own computer");
    for (const char* host : {"127.0.0.1", "[::1]:8080", "LOCALHOST:1"}) {
        Request other = own;
        other.host = host;
        expect_true(level(other) == Level::local, host);
    }
    for (const char* host : {"", "192.168.1.5:8080", "nas.local", "localhost.evil.example", "127.0.0.1.evil.example", "0.0.0.0:8080"}) {
        Request other = own;
        other.host = host;
        expect_true(level(other) == Level::everyone, std::string("another host: ") + host);
    }
    for (const char* peer : {"192.168.1.7", "::ffff:192.168.1.7", "172.17.0.1", "8.8.8.8"}) {
        Request other = own;
        other.peer = peer;
        expect_true(level(other) == Level::everyone, std::string("another peer: ") + peer);
    }
    Request proxied = own;
    proxied.forwarded = true;
    expect_true(level(proxied) == Level::everyone, "a proxy tells of itself");
    proxied = own;
    proxied.http_1_0 = true;
    expect_true(level(proxied) == Level::everyone, "nginx as it comes");

    settings.bind_host = "192.168.1.5";
    settings.network = false;
    Request bound;
    bound.peer = bound.host = "192.168.1.5";
    expect_true(level(bound) == Level::local, "bound to one address, the computer comes from it");
    bound.peer = "192.168.1.6";
    expect_true(level(bound) == Level::everyone, "and nobody else");
    settings.bind_host = "0.0.0.0";
    bound.peer = bound.host = "0.0.0.0";
    expect_true(level(bound) == Level::everyone, "0.0.0.0 is no one's address");

    expect_true(!settings.refusal().empty(), "0.0.0.0 without access control");
    settings.network = true;
    expect_true(settings.refusal().empty(), "with it");
    settings.network = false;
    settings.container = true;
    expect_true(!settings.refusal().empty(), "a container that doesn't know where it is published");
    settings.docker_bind = "0.0.0.0";
    expect_true(!settings.refusal().empty(), "published to the network");
    settings.docker_bind = "127.0.0.1";
    expect_true(settings.refusal().empty(), "published here only");
    Request docker = own;
    docker.peer = "172.17.0.1";
    expect_true(level(docker) == Level::local, "the own computer as a container sees it");

    expect_true(is_public_address("8.8.8.8") && is_public_address("2001:db8::1") && is_public_address("100.128.0.1"), "public");
    for (const char* ip : {"192.168.1.1", "10.0.0.1", "172.31.0.1", "100.101.1.2", "169.254.1.1", "fe80::1", "fd00::1", "::1"}) expect_true(!is_public_address(ip), ip);
    expect_equal(interface_kind("tailscale0", "100.101.1.2"), "vpn", "Tailscale");
    expect_equal(interface_kind("wt0", "100.92.1.2"), "vpn", "Netbird");
    expect_equal(interface_kind("wlp3s0", "192.168.1.5"), "wifi", "Wi-Fi");
    expect_equal(interface_kind("enp5s0", "192.168.1.5"), "lan", "cable");
    for (const char* name : {"docker0", "br-0a1b2c3d4e5f", "virbr0", "veth12", "lo"}) expect_true(!is_offered(name, "172.17.0.1"), std::string("not offered: ") + name);
    expect_true(is_offered("wt0", "100.92.1.2") && is_offered("br0", "192.168.1.5") && !is_offered("enp5s0", "84.1.2.3"), "offered");
    settings.container = true;
    settings.public_port = 18123;
    settings.public_addresses = "192.168.1.5, 100.101.1.2,https://Tile.example.org/";
    Access access;
    access.configure(settings);
    const auto all = access.addresses();
    expect_true(all.size() == 3 && all[0].url == "https://tile.example.org" && all[1].url == "http://100.101.1.2:18123" && all[2].address == "192.168.1.5", "the best address first");
}

void check_code_time(char** argv) {
    BackendHarness folder(argv[1], argv[2], argv[3], argv[4]);
    folder.start();
    Settings settings;
    settings.bind_host = "0.0.0.0";
    settings.network = true;
    settings.public_addresses = "192.168.1.5";
    settings.dir = folder.fixture_root() / "access";
    settings.code_time = std::chrono::milliseconds(50);
    Access access;
    access.configure(settings);
    Request phone;
    phone.peer = "192.168.1.9";
    const auto made = access.make_code(Level::view, true, "");
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    expect_equal(static_cast<long>(access.pair(phone, made.body["code"], "phone", false).status), 403L, "too old");
}

void check_off(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    const std::string port = std::to_string(backend.port());
    const Client own{backend, "localhost:" + port, {}, {}}, proxy{backend, "localhost:" + port, {}, {"X-Forwarded-For: 192.168.1.9"}}, lan{backend, phone_host(backend), {}, {}};
    expect_true(own.ask("GET", "/api/app/constants")["access"] == json({{"level", "local"}, {"network", false}, {"ki", true}, {"device", nullptr}}), "as ever");
    for (const auto& path : {"/api/runs", "/ui/", "/pair/", "/api/access/me", "/v4/"}) {
        expect_refused(proxy.ask("GET", path), 401, "ACCESS_REQUIRED", std::string("through a proxy: ") + path);
        expect_refused(lan.ask("GET", path), 401, "ACCESS_REQUIRED", std::string("by another name: ") + path);
    }
    expect_true(!ki_test::WsClient(backend.port(), "", "/api/ws/system", proxy.host + "\r\nX-Real-IP: 192.168.1.9").offen(), "nor a live channel");
    expect_refused(own.ask("POST", "/api/access/codes", json{{"level", "view"}}), 409, "NETWORK_OFF", "no codes without the network");
    expect_true(slurp_file(backend.log_path()).find("TILE_COMPILE_NETWORK=1") != std::string::npos, "the log tells the setting");

    BackendHarness open(argv[1], argv[2], argv[3], argv[4]);
    open.set_env("TILE_COMPILE_HOST", "0.0.0.0");
    std::string said;
    try {
        open.start();
    } catch (const TestFailure& e) {
        said = e.what();
    }
    expect_true(said.find("Not started.") != std::string::npos && said.find("TILE_COMPILE_NETWORK=1") != std::string::npos, "0.0.0.0 alone doesn't start: " + said);
}

void check_pairing(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    network_on(backend);
    backend.start();
    const Client stranger{backend, phone_host(backend), {}, {}};
    expect_equal(stranger.ask("GET", "/api/access/me")["level"].get<std::string>(), "none", "a stranger");
    for (const char* path : {"/pair/pair.js", "/pair/pair.css", "/pair/"}) {
        const auto answer = stranger.raw("GET", path);
        expect_equal(answer.status_code, 200L, path);
        expect_true(answer.headers.find("Content-Security-Policy: default-src 'none'") != std::string::npos, "the page loads nothing from elsewhere");
    }
    const auto led_to = [&](const std::string& more) {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<uint16_t>(backend.port()));
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) throw TestFailure("connect failed");
        const std::string text = "GET /v4/ HTTP/1.1\r\nHost: " + stranger.host + "\r\n" + more + "Connection: close\r\n\r\n";
        send(fd, text.data(), text.size(), MSG_NOSIGNAL);
        std::string got;
        char buffer[4096];
        for (ssize_t n; (n = recv(fd, buffer, sizeof(buffer), 0)) > 0;) got.append(buffer, static_cast<std::size_t>(n));
        close(fd);
        const auto at = got.find("ocation: ");
        return at == std::string::npos ? got : got.substr(at + 9, got.find("\r\n", at) - at - 9);
    };
    expect_equal(led_to(""), "http://" + stranger.host + "/pair/", "a page leads to the pairing");
    expect_equal(led_to("X-Forwarded-Proto: https\r\n"), "https://" + stranger.host + "/pair/", "and stays on https");
    // Every route: a stranger learns nothing, and no other way of asking helps.
    for (const auto& row : routes()) {
        std::string path = row.path;
        for (auto at = path.find("<string>"); at != std::string::npos; at = path.find("<string>")) path.replace(at, 8, "x");
        if (const auto at = path.find("<path>"); at != std::string::npos) path.replace(at, 6, "x.js");
        std::stringstream methods(row.methods);
        for (std::string method; std::getline(methods, method, ' ');) {
            if (row.level == Level::everyone || method == "OPTIONS" || method == "HEAD" || path == "/ws/ki" || path.rfind("/api/ws/", 0) == 0) continue;
            const auto answer = backend.request(method, path, method == "GET" ? std::nullopt : std::optional<std::string>("{}"), {"X-Forwarded-For: 192.168.1.9"});
            const bool led = answer.body.find("id=\"main\"") != std::string::npos;  // redirected to the pairing page
            expect_true(led || (answer.status_code == 401 && answer.body == R"({"error":{"code":"ACCESS_REQUIRED","details":{},"message":"not allowed"}})"), "a stranger: " + method + " " + path + " " + answer.body.substr(0, 200));
        }
    }
    for (const char* path : {"/api/ws/system", "/api/ws/runs/x", "/api/ws/jobs/x", "/ws/ki"})
        expect_true(!ki_test::WsClient(backend.port(), "", path, stranger.host).offen(), std::string("a stranger: ") + path);

    // The code: once, and not by trying.
    const auto made = backend.post_json("/api/access/codes", {{"level", "operate"}, {"address", "192.168.1.5"}});
    const std::string code = made["code"];
    expect_equal(made["url"].get<std::string>(), "http://" + phone_host(backend) + "/pair/#code=" + code, "what the QR code holds");
    expect_refused(Client{backend, "localhost:" + std::to_string(backend.port()), {}, {}}.ask("POST", "/api/access/codes", json{{"level", "operate"}, {"address", "evil.example"}}), 400, "BAD_REQUEST", "no other address");
    std::vector<HttpResponse> answers(6);
    std::vector<std::thread> threads;
    for (std::size_t i = 0; i < answers.size(); ++i)
        threads.emplace_back([&, i] { answers[i] = stranger.raw("POST", "/api/access/pair", json{{"code", code}, {"name", "Telefon"}}); });
    for (auto& thread : threads) thread.join();
    std::string cookie;
    int in = 0;
    for (const auto& answer : answers)
        if (answer.status_code == 200) {
            ++in;
            cookie = cookie_of(answer);
        }
    expect_equal(static_cast<long>(in), 1L, "one device by one code");
    expect_true(cookie.find("; HttpOnly") != std::string::npos && cookie.find("; SameSite=Strict") != std::string::npos && cookie.find("Secure") == std::string::npos, "the cookie: " + cookie);
    const std::string secret = cookie.substr(cookie.find('.') + 1, 64);
    const fs::path file = backend.runtime_dir() / "access" / "devices.json";
    expect_true(slurp_file(file).find(secret) == std::string::npos && slurp_file(file).find("Telefon") != std::string::npos, "the secret isn't kept");
    expect_true((fs::status(file).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none, "nobody else reads the devices");
    backend.restart();  // also forgets the wrong attempts
    const Client phone{backend, phone_host(backend), "Cookie: " + cookie.substr(0, cookie.find(';')), {}};
    const auto me = phone.ask("GET", "/api/app/constants")["access"];
    expect_true(me["level"] == "operate" && me["device"]["name"] == "Telefon" && me["ki"] == true, "known after a restart: " + me.dump());
    expect_equal(phone.raw("GET", "/ui/").status_code, 200L, "and sees the pages");
    Client forged = phone;
    forged.secret.back() = forged.secret.back() == '0' ? '1' : '0';
    expect_refused(forged.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "a wrong secret");

    const auto next = backend.post_json("/api/access/codes", {{"level", "view"}});
    for (int i = 0; i < 5; ++i) expect_refused(stranger.ask("POST", "/api/access/pair", json{{"code", "AAAA-AAAA"}, {"name", "x"}}), 403, "CODE_INVALID", "a wrong code");
    expect_refused(stranger.ask("POST", "/api/access/pair", json{{"code", next["code"]}, {"name", "x"}}), 429, "TOO_MANY_ATTEMPTS", "then not even the right one");
    backend.restart();

    // Behind TLS, and a program with a key.
    auto tls = backend.post_json("/api/access/codes", {{"level", "view"}});
    const Client https{backend, phone_host(backend), {}, {"X-Forwarded-Proto: https"}};
    expect_true(cookie_of(https.raw("POST", "/api/access/pair", json{{"code", tls["code"]}, {"name", "tls"}})).find("; Secure") != std::string::npos, "Secure over TLS");
    tls = backend.post_json("/api/access/codes", {{"level", "view"}});
    const auto key_answer = stranger.raw("POST", "/api/access/pair", json{{"code", tls["code"]}, {"name", "Pi"}, {"as", "key"}});
    expect_true(cookie_of(key_answer).empty(), "a program gets no cookie");
    const Client program{backend, phone_host(backend), "Authorization: Bearer " + json::parse(key_answer.body)["key"].get<std::string>(), {}};
    expect_equal(program.raw("GET", "/api/runs").status_code, 200L, "a program from another computer");
    expect_true(ki_test::WsClient(backend.port(), "", "/api/ws/system", program.line()).offen(), "and its live channel");

    // Revoked: at once, also what is open.
    ki_test::WsClient live(backend.port(), "", "/api/ws/system", phone.line()), chat(backend.port(), "http://" + phone.host, "/ws/ki", phone.line());
    expect_true(live.offen() && chat.offen(), "open channels");
    const std::string id = id_of(backend, "Telefon");
    expect_equal(backend.request("DELETE", "/api/access/devices/" + id).status_code, 200L, "revoked");
    expect_refused(phone.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "locked out");
    const auto ends = [](ki_test::WsClient& channel) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < until && channel.lies(1000)) {}
        return std::chrono::steady_clock::now() < until;
    };
    expect_true(ends(live) && ends(chat), "the channels end");
    backend.restart();
    expect_refused(phone.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "also after a restart");

    // A full disk.
    const fs::path temp = backend.runtime_dir() / "access" / "devices.json.tmp";
    tls = backend.post_json("/api/access/codes", {{"level", "view"}});
    fs::create_symlink("/dev/full", temp);
    expect_refused(stranger.ask("POST", "/api/access/pair", json{{"code", tls["code"]}, {"name", "full"}}), 503, "ACCESS_NOT_SAVED", "not paired on a full disk");
    const Client tablet = paired(backend, "view", "Tablet");
    const std::string tablet_id = id_of(backend, "Tablet");
    fs::create_symlink("/dev/full", temp);
    expect_equal(backend.request("DELETE", "/api/access/devices/" + tablet_id).status_code, 503L, "revoked on a full disk");
    expect_refused(tablet.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "locked out all the same");
    expect_equal(backend.request("DELETE", "/api/access/devices/" + tablet_id).status_code, 200L, "and once more, when there is room");
    expect_true(slurp_file(file).find("Tablet") == std::string::npos, "now for good");
}

void check_levels(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    network_on(backend);
    backend.start();
    const auto run = backend.create_run("m31", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});
    backend.make_file("elsewhere/config.yaml", "secret: 1\n");
    const std::string elsewhere = (backend.fixture_root() / "elsewhere").string();
    const Client viewer = paired(backend, "view", "Tablet"), phone = paired(backend, "operate", "Telefon"), thrifty = paired(backend, "operate", "Gast", false);

    // By the table: what is above the level is refused, whatever else the request says.
    for (const auto& row : routes()) {
        std::string path = row.path;
        for (auto at = path.find("<string>"); at != std::string::npos; at = path.find("<string>")) path.replace(at, 8, "x");
        if (const auto at = path.find("<path>"); at != std::string::npos) path.replace(at, 6, "x.js");
        std::stringstream methods(row.methods);
        for (std::string method; std::getline(methods, method, ' ');) {
            if (method == "OPTIONS" || method == "HEAD" || path == "/ws/ki") continue;
            if (row.level > Level::view) expect_refused(viewer.ask(method, path, method == "GET" ? std::nullopt : std::optional<json>(json::object())), 403, "ACCESS_LEVEL", "view: " + method + " " + path);
            if (row.level > Level::operate) expect_refused(phone.ask(method, path, method == "GET" ? std::nullopt : std::optional<json>(json::object())), 403, "ACCESS_LEVEL", "operate: " + method + " " + path);
        }
    }
    expect_true(fs::exists(run / "config.yaml"), "nothing was deleted");

    // Looking: the runs, and no other folder.
    for (const std::string path : {"/api/runs", "/api/runs/m31/status", "/api/runs/m31/artifacts", "/api/config/current", "/api/orders", "/api/app/state/v4"})
        expect_equal(viewer.raw("GET", path).status_code, 200L, "view: " + path);
    expect_equal(viewer.raw("GET", "/api/runs/m31/status?run_dir=" + run.string()).status_code, 200L, "a run by its folder");
    const auto b64 = [](const std::string& text) {
        static const std::string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        std::string out = "b64_";
        int bits = 0, buffer = 0;
        for (const unsigned char c : text) {
            buffer = (buffer << 8) | c;
            for (bits += 8; bits >= 6; bits -= 6) out += letters[(buffer >> (bits - 6)) & 63];
            buffer &= 0xff;
        }
        if (bits) out += letters[(buffer << (6 - bits)) & 63];
        return out;
    };
    std::string escaped;
    for (const char c : elsewhere) escaped += c == '/' ? std::string("%2F") : std::string(1, c);
    for (const std::string path : {"/api/runs/x/status?run_dir=" + elsewhere, "/api/runs/" + b64(elsewhere) + "/config", "/api/runs/" + escaped + "/config", "/api/runs/" + escaped + "/artifacts",
                                   std::string("/api/runs/..%2F..%2Felsewhere/config"), "/api/config/current?path=" + elsewhere + "/config.yaml", "/api/config/presets?dir=" + elsewhere,
                                   "/api/pi/live-image-chat/old-copies?run_id=x&run_dir=" + elsewhere})
        expect_refused(viewer.ask("GET", path), 403, "ACCESS_LEVEL", "another folder: " + path);
    expect_true(!ki_test::WsClient(backend.port(), "", "/api/ws/runs/x?run_dir=" + elsewhere, viewer.line()).offen(), "nor by the live channel");
    expect_true(ki_test::WsClient(backend.port(), "", "/api/ws/runs/m31", viewer.line()).offen(), "the live channel of a run");

    // Files are read by way of runs and configs. A folder that is no run, and the backend's own secrets, are none.
    backend.make_file("secrets/id.txt", "SECRET");
    const std::string secrets = (backend.fixture_root() / "secrets").string(), own = (backend.runtime_dir() / "access").string();
    for (const std::string path : {"/api/runs/x/artifacts/raw/id.txt?run_dir=" + secrets, "/api/runs/" + b64(secrets) + "/artifacts/raw/id.txt", "/api/config/current?path=" + secrets + "/id.txt"})
        expect_refused(phone.ask("GET", path), 403, "ACCESS_LEVEL", "operate: " + path);
    for (const auto& who : {phone, Client{backend, "localhost:" + std::to_string(backend.port()), {}, {}}})
        for (const std::string path : {"/api/runs/x/artifacts/raw/devices.json?run_dir=" + own, "/api/config/current?path=" + own + "/devices.json", "/api/fs/list?include_files=1&path=" + own}) {
            const auto answer = who.raw("GET", path);
            expect_true(answer.status_code == 403 && answer.body.find("Telefon") == std::string::npos, "the devices are nobody's to read: " + path + " " + answer.body.substr(0, 200));
        }

    // Operating: no other programs, by whatever way.
    const std::string evil = "/tmp/evil";
    backend.make_file("lights/a.fit");
    const std::string lights = (backend.fixture_root() / "lights").string();
    const std::vector<std::pair<std::string, json>> ways = {
        {"/api/runs/start", {{"input_dir", lights}, {"astap_bin", evil}}},
        {"/api/runs/start", {{"input_dir", lights}, {"config_yaml", "astrometry:\n  astap_bin: " + evil + "\n"}}},
        {"/api/runs/start", {{"input_dir", lights}, {"config_yaml", "{\"astrometry\": {\"astap\\x5fbin\": \"" + evil + "\"}}"}}},
        {"/api/runs/start", {{"input_dir", lights}, {"config_yaml", "x: &a {astap_data_dir: " + evil + "}\nastrometry: *a\n"}}},
        {"/api/runs/start", {{"queue", json::array({{{"input_dir", lights}, {"astap_data_dir", evil}}})}}},
        {"/api/runs/m31/resume", {{"from_phase", "BGE"}, {"config_yaml", "astrometry: {astap_bin: " + evil + "}"}}},
        {"/api/config/save", {{"yaml", "astrometry:\n  astap_bin: " + evil + "\n"}}},
        {"/api/config/save", {{"config", {{"astrometry", {{"astap_bin", evil}}}}}}},
        {"/api/config/patch", {{"persist", true}, {"updates", json::array({{{"path", "astrometry.astap_bin"}, {"value", evil}}})}}},
        {"/api/config/patch", {{"persist", true}, {"updates", json::array({{{"path", "astrometry"}, {"value", "{astap_bin: " + evil + "}"}}})}}},
        {"/api/tools/astrometry/detect", {{"astap_cli", evil}}},
        {"/api/tools/astrometry/solve", {{"astap_data_dir", evil}}},
    };
    const std::string config = slurp_file(backend.config_path());
    for (const auto& [path, body] : ways) {
        expect_refused(phone.ask("POST", path, body), 403, "PROGRAM_PATH_LOCAL_ONLY", path + " " + body.dump());
        json order = body;
        order["order_id"] = "0123456789abcdef";
        expect_refused(phone.ask("POST", path, order), 403, "PROGRAM_PATH_LOCAL_ONLY", "as an order: " + path);
    }
    std::string deep = "{\"yaml\":" + std::string(50000, '[') + std::string(50000, ']') + "}";
    expect_equal(backend.request("POST", "/api/config/save", deep, {"Host: " + phone.host, phone.secret}).status_code, 403L, "nesting without end");
    expect_refused(phone.ask("POST", "/api/config/save", json{{"path", elsewhere + "/config.yaml"}, {"yaml", "a: 1\n"}}), 403, "ACCESS_LEVEL", "a config at another place");
    expect_true(slurp_file(backend.config_path()) == config, "the config is as it was");
    expect_equal(backend.post_json("/api/config/save", {{"yaml", "astrometry:\n  astap_bin: /opt/astap\n"}})["_http_status"].get<long>(), 200L, "the computer itself may");
    expect_equal(phone.raw("POST", "/api/config/save", json{{"yaml", "a: 1\nastrometry:\n  astap_bin: /opt/astap\n"}}).status_code, 200L, "the same program is no change");
    expect_equal(phone.raw("POST", "/api/config/save", json{{"yaml", "a: 2\nastrometry:\n  astap_bin: \"\"\n"}}).status_code, 200L, "nor is none");

    // Who did it is the device, whatever it says.
    const auto value = phone.ask("PUT", "/api/app/state/v4/plan", json{{"base_version", 0}, {"value", 1}, {"by", "Rechner"}});
    expect_equal(value["by"].get<std::string>(), "Telefon", "by");
    expect_equal(phone.raw("POST", "/api/app/ui-state", json{{"order_id", "fedcba9876543210"}, {"order_by", "Rechner"}, {"a", 1}}).status_code, 200L, "an order");
    expect_equal(backend.get_json("/api/orders/fedcba9876543210")["by"].get<std::string>(), "Telefon", "order_by");

    // The KI: for who may operate and may cost money, from the own page.
    const std::string page = "http://" + phone.host;
    expect_true(ki_test::WsClient(backend.port(), page, "/ws/ki", phone.line()).offen(), "asks the KI");
    expect_true(!ki_test::WsClient(backend.port(), "http://192.168.1.5:9", "/ws/ki", phone.line()).offen(), "from the own page only");
    expect_true(!ki_test::WsClient(backend.port(), page, "/ws/ki", viewer.line()).offen() && !ki_test::WsClient(backend.port(), page, "/ws/ki", thrifty.line()).offen(), "not every device");
    expect_equal(phone.raw("GET", "/api/ki/gespraeche").status_code, 200L, "its conversations");
    expect_refused(thrifty.ask("GET", "/api/ki/gespraeche"), 403, "ACCESS_KI", "without the KI");
    expect_equal(backend.request("PATCH", "/api/access/devices/" + id_of(backend, "Telefon"), json{{"ki", false}}.dump()).status_code, 200L, "switched off");
    expect_refused(phone.ask("GET", "/api/ki/gespraeche"), 403, "ACCESS_KI", "at once");
    expect_equal(backend.request("PATCH", "/api/access/devices/" + id_of(backend, "Telefon"), json{{"level", "view"}}.dump()).status_code, 200L, "another level");
    expect_refused(phone.ask("POST", "/api/scan", json{{"input_path", lights}}), 403, "ACCESS_LEVEL", "at once as well");
    expect_equal(phone.raw("POST", "/api/access/leave").status_code, 200L, "a device leaves");
    expect_refused(phone.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "and is a stranger again");

    // The own computer stays what it was.
    expect_equal(backend.get_json("/api/access/me")["level"].get<std::string>(), "local", "the own computer");
    expect_equal(backend.get("/api/ki/einstellungen").status_code, 200L, "with its KI");
}

void check_proxy(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.set_env("TILE_COMPILE_NETWORK", "1");
    backend.set_env("TILE_COMPILE_PROXY", "1");
    backend.set_env("TILE_COMPILE_ALLOWED_HOSTS", "tile.example.org");
    backend.set_env("TILE_COMPILE_PUBLIC_ADDRESSES", "https://tile.example.org");
    backend.start();
    const std::string port = std::to_string(backend.port());
    Client own{backend, "localhost:" + port, {}, {}};
    expect_refused(own.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "here a proxy can look like the own computer");
    const fs::path file = backend.runtime_dir() / "access" / "owner_key";
    std::string key = slurp_file(file);
    key.pop_back();
    expect_true(key.size() == 64 && slurp_file(backend.log_path()).find(key) == std::string::npos, "the key is in its file, and not in the log");
    expect_true((fs::status(file).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none, "for the owner only");
    expect_refused(own.ask("POST", "/api/access/owner", json{{"key", std::string(64, '0')}}), 403, "CODE_INVALID", "another key");
    const Client by_proxy{backend, "tile.example.org", {}, {"X-Forwarded-Proto: https", "X-Forwarded-For: 192.168.1.9"}};
    expect_refused(by_proxy.ask("POST", "/api/access/owner", json{{"key", key}}), 401, "ACCESS_REQUIRED", "the key is good at the computer only");
    const std::string cookie = cookie_of(own.raw("POST", "/api/access/owner", json{{"key", key}}));
    own.secret = "Cookie: " + cookie.substr(0, cookie.find(';'));
    expect_equal(own.ask("GET", "/api/access/me")["level"].get<std::string>(), "local", "known as the owner");
    Client taken = by_proxy;
    taken.secret = own.secret;
    expect_refused(taken.ask("GET", "/api/runs"), 401, "ACCESS_REQUIRED", "and so is its cookie");

    const auto made = own.ask("POST", "/api/access/codes", json{{"level", "view"}});
    expect_equal(made["url"].get<std::string>(), "https://tile.example.org/pair/#code=" + made["code"].get<std::string>(), "the address in front");
    const std::string device = cookie_of(by_proxy.raw("POST", "/api/access/pair", json{{"code", made["code"]}, {"name", "Telefon"}}));
    expect_true(device.find("; Secure") != std::string::npos, "only over TLS");
    Client phone = by_proxy;
    phone.secret = "Cookie: " + device.substr(0, device.find(';'));
    expect_equal(phone.raw("GET", "/api/runs").status_code, 200L, "a phone through the proxy");
    backend.restart();
    expect_equal(own.raw("GET", "/api/runs").status_code, 200L, "the owner's cookie stays");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int failed = 0;
    const auto run = [&](const char* name, const std::function<void()>& check) {
        try {
            check();
        } catch (const std::exception& e) {
            std::cerr << "FAIL " << name << ": " << e.what() << "\n";
            ++failed;
        }
    };
    run("table", [&] { check_table(argv); });
    run("own computer", [] { check_own_computer(); });
    run("code time", [&] { check_code_time(argv); });
    run("off", [&] { check_off(argv); });
    run("pairing", [&] { check_pairing(argv); });
    run("levels", [&] { check_levels(argv); });
    run("proxy", [&] { check_proxy(argv); });
    return failed == 0 ? 0 : 1;
}
