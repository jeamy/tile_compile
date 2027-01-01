#include "access_control.hpp"

#include "durable_file.hpp"
#include "services/ki/ki_grenze.hpp"
#include "sha256_hex.hpp"
#include "time_utils.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>

#ifndef _WIN32
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#endif

using json = nlohmann::json;
namespace stdfs = std::filesystem;
namespace ki = tile_compile::ki;

namespace access_control {

namespace {

constexpr auto kWrongTime = std::chrono::minutes(10);
constexpr int kWrongByPeer = 5;
constexpr int kWrongByCode = 30;
constexpr std::size_t kMaxDevices = 50;
constexpr std::time_t kSeenSaved = 3600;
const std::string kDeviceCookie = "tc_device", kOwnerCookie = "tc_owner", kKeyPrefix = "tcd_";

bool is_set(const char* name) {
    const std::string value = ki::grenze_klein(ki::grenze_trim(ki::grenze_env(name)));
    return !value.empty() && value != "0" && value != "false" && value != "no";
}

std::string random_hex(std::size_t bytes) {
    std::random_device random;
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    for (std::size_t i = 0; i < bytes * 2; ++i) out += digits[random() & 15];
    return out;
}

/// "127.0.0.1" of "::ffff:127.0.0.1"; other addresses lowercased.
std::string plain_address(const std::string& ip) {
    int v4[4];
    if (!ki::grenze_ipv4(ip, v4)) return ki::grenze_klein(ki::grenze_trim(ip));
    return std::to_string(v4[0]) + "." + std::to_string(v4[1]) + "." + std::to_string(v4[2]) + "." + std::to_string(v4[3]);
}

/// The host of a Host header, without port and brackets.
std::string host_name(const std::string& header) {
    const std::string value = ki::grenze_klein(ki::grenze_trim(header));
    if (!value.empty() && value.front() == '[') return value.substr(1, value.find(']') == std::string::npos ? 0 : value.find(']') - 1);
    return value.substr(0, value.find(':'));
}

std::string cookie_value(const std::string& header, const std::string& name) {
    std::stringstream parts(header);
    for (std::string part; std::getline(parts, part, ';');) {
        part = ki::grenze_trim(part);
        if (part.rfind(name + "=", 0) == 0) return part.substr(name.size() + 1);
    }
    return {};
}

std::string make_cookie(const std::string& name, const std::string& value, bool secure, bool gone = false) {
    return name + "=" + value + "; Path=/; HttpOnly; SameSite=Strict; Max-Age=" + (gone ? "0" : "34560000") + (secure ? "; Secure" : "");
}

Answer error(int status, const std::string& code, const std::string& message, json details = json::object()) {
    return {status, {{"error", {{"code", code}, {"message", message}, {"details", std::move(details)}}}}, {}};
}

Level level_of(const std::string& name) { return name == "operate" ? Level::operate : Level::view; }

/// K7QF-3MXA; without letters and digits that are taken for each other.
std::string new_code() {
    static const std::string letters = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    std::random_device random;
    std::string out;
    for (int i = 0; i < 8; ++i) out += letters[random() % letters.size()];
    return out;
}

std::string plain_code(const std::string& text) {
    std::string out;
    for (const unsigned char c : text)
        if (c < 0x80 && std::isalnum(c)) out += static_cast<char>(std::toupper(c));
    return out;
}

}  // namespace

bool is_public_address(const std::string& ip) {
    if (ki::ist_private_adresse(ip)) return false;
    int v4[4];
    if (ki::grenze_ipv4(ip, v4)) return !((v4[0] == 169 && v4[1] == 254) || (v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127));
    return ki::grenze_klein(ip).rfind("fe80:", 0) != 0;
}

std::string interface_kind(const std::string& name, const std::string& address) {
    // wt0: Netbird. 100.64/10 is what Tailscale and Netbird give out.
    for (const char* vpn : {"tailscale", "wt", "wg", "tun", "tap", "utun", "ppp", "zt", "nordlynx", "proton"})
        if (name.rfind(vpn, 0) == 0) return "vpn";
    int v4[4];
    if (ki::grenze_ipv4(address, v4) && v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127) return "vpn";
    std::error_code ec;
    if (name.rfind("wl", 0) == 0 || stdfs::exists("/sys/class/net/" + name + "/wireless", ec)) return "wifi";
    if (name.rfind("en", 0) == 0 || name.rfind("eth", 0) == 0 || name.rfind("br", 0) == 0 || name.rfind("bond", 0) == 0) return "lan";
    return "other";
}

bool is_offered(const std::string& name, const std::string& address) {
    // Networks inside this machine: containers and virtual machines. br-<number> is Docker's, br0 a real bridge.
    for (const char* inner : {"lo", "docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "lxc", "lxdbr", "podman", "cni"})
        if (name.rfind(inner, 0) == 0) return false;
    return !ki::ist_loopback_adresse(address) && !is_public_address(address) && address.rfind("169.254.", 0) != 0;
}

Settings Settings::from_env(const std::string& bind_host, int port, const stdfs::path& runtime_dir) {
    Settings out;
    out.bind_host = bind_host;
    out.port = port;
    out.network = is_set("TILE_COMPILE_NETWORK");
    out.proxy = is_set("TILE_COMPILE_PROXY");
    out.container = is_set("TILE_COMPILE_CONTAINER") || is_set("TILE_COMPILE_KI_CONTAINER");
    if (std::getenv("TILE_COMPILE_DOCKER_BIND")) {
        const std::string bind = ki::grenze_trim(ki::grenze_env("TILE_COMPILE_DOCKER_BIND"));
        if (!bind.empty()) out.docker_bind = bind;
    }
    try { out.public_port = std::stoi(ki::grenze_env("TILE_COMPILE_PUBLIC_PORT")); } catch (...) {}
    out.public_addresses = ki::grenze_env("TILE_COMPILE_PUBLIC_ADDRESSES");
    const std::string dir = ki::grenze_env("TILE_COMPILE_ACCESS_DIR");
    out.dir = dir.empty() ? runtime_dir / "access" : stdfs::path(dir);
    return out;
}

std::string Settings::refusal() const {
    if (network) return {};
    const std::string how = " Anyone in the network could start and delete runs. For phones and tablets, paired one by one, set TILE_COMPILE_NETWORK=1 "
                            "(start_backend.sh --network, start_gui3_docker.sh --network); else ";
    if (container) {
        if (docker_bind && ki::lauscht_auf_loopback(*docker_bind)) return {};
        return docker_bind ? "Docker publishes the port on " + *docker_bind + " and the access control is off." + how + "publish it on 127.0.0.1 only."
                           : "It isn't known on which address Docker publishes the port, and the access control is off." + how +
                                 "publish it with -p 127.0.0.1:8080:8080 and say so with -e TILE_COMPILE_DOCKER_BIND=127.0.0.1.";
    }
    if (ki::lauscht_auf_loopback(bind_host)) return {};
    return "The backend would listen on " + bind_host + " and the access control is off." + how + "use TILE_COMPILE_HOST=127.0.0.1.";
}

std::optional<std::string> Access::clean_name(const std::string& name) {
    const std::string value = ki::grenze_trim(name);
    if (value.empty() || value.size() > V4Store::max_by) return std::nullopt;
    for (const unsigned char c : value)
        if (c < 0x20 || c == 0x7f) return std::nullopt;
    return value;
}

void Access::configure(const Settings& settings) {
    std::lock_guard<std::mutex> lock(_mutex);
    _settings = settings;
    _mcp_token = ki::grenze_env("TILE_COMPILE_MCP_TOKEN");
    if (!_settings.network) return;
    std::error_code ec;
    stdfs::create_directories(_settings.dir, ec);
#ifndef _WIN32
    stdfs::permissions(_settings.dir, stdfs::perms::owner_all, ec);
#endif
    load_locked();
    if (!_settings.needs_owner_key()) return;
    const auto path = _settings.dir / "owner_key";
    std::ifstream in(path);
    std::getline(in, _owner_key);
    _owner_key = ki::grenze_trim(_owner_key);
    if (_owner_key.size() < 32) {
        _owner_key = random_hex(32);
        if (!replace_durably(path, _owner_key + "\n", true)) {
            _owner_key.clear();
            std::cerr << "[access] " << path.string() << " can't be written: nobody counts as the own computer until it can." << std::endl;
        }
    }
    std::cout << "[access] This computer identifies itself with the key in " << path.string() << ": open http://127.0.0.1:"
              << (_settings.public_port > 0 ? _settings.public_port : _settings.port) << "/pair/#owner=<key> once." << std::endl;
}

void Access::load_locked() {
    _devices.clear();
    const auto path = _settings.dir / "devices.json";
    std::error_code ec;
    if (!stdfs::exists(path, ec)) return;
    std::ifstream in(path, std::ios::binary);
    const json saved = json::parse(in, nullptr, false);
    if (!saved.is_object() || !saved.contains("devices") || !saved["devices"].is_array()) {
        stdfs::path aside = path;
        aside += ".damaged-" + std::to_string(std::time(nullptr));
        stdfs::rename(path, aside, ec);
        std::cerr << "[access] " << path.string() << " can't be read; kept as " << aside.string() << ". All devices have to be paired again." << std::endl;
        return;
    }
    for (const auto& item : saved["devices"]) {
        if (!item.is_object()) continue;
        try {
            Device device;
            device.id = item.at("id").get<std::string>();
            device.name = item.at("name").get<std::string>();
            device.check = item.at("check").get<std::string>();
            device.level = level_of(item.at("level").get<std::string>());
            device.ki = item.value("ki", false);
            device.kind = item.value("kind", std::string("browser"));
            device.created_at = item.value("created_at", std::string());
            device.last_seen_at = item.value("last_seen_at", std::string());
            device.last_address = item.value("last_address", std::string());
            if (device.id.empty() || device.check.size() != 64) continue;
            _devices[device.id] = device;
        } catch (const json::exception&) {
        }
    }
}

bool Access::save_locked() {
    json list = json::array();
    for (const auto& [id, device] : _devices)
        list.push_back({{"id", id}, {"name", device.name}, {"level", level_name(device.level)}, {"ki", device.ki}, {"kind", device.kind}, {"check", device.check},
                        {"created_at", device.created_at}, {"last_seen_at", device.last_seen_at}, {"last_address", device.last_address}});
    return replace_durably(_settings.dir / "devices.json", json({{"schema", "access.devices.v1"}, {"devices", list}}).dump(2, ' ', false, json::error_handler_t::replace), true);
}

bool Access::seems_local(const Request& request) const {
    if (request.forwarded || request.http_1_0) return false;
    const std::string host = host_name(request.host), peer = plain_address(request.peer);
    if (host == "localhost" || ki::ist_loopback_adresse(host)) {
        if (ki::ist_loopback_adresse(peer)) return true;
        // In a container the own computer comes from the address of Docker's network.
        return _settings.container && ki::ist_private_adresse(peer);
    }
    // Bound to one address, the own computer comes from that very address. 0.0.0.0 is no one's.
    return !_settings.container && peer == plain_address(_settings.bind_host) && plain_address(host) == peer;
}

bool Access::knows_owner(const Request& request) const {
    return !_owner_key.empty() && ki::gleich_konstant(cookie_value(request.cookie, kOwnerCookie), _owner_key);
}

Caller Access::caller_of(const Device& device) const {
    return {device.level, device.id, device.name, device.ki && device.level >= Level::operate};
}

Caller Access::who(const Request& request) {
    const Caller own{Level::local, {}, {}, true};
    if (request.peer.empty()) return own;  // a tool of the KI calls a route in this process
    if (is_public_address(request.peer)) return {};
    std::lock_guard<std::mutex> lock(_mutex);
    if (seems_local(request)) {
        if (!_settings.needs_owner_key() || knows_owner(request)) return own;
        // An MCP client has no cookies. Its token is checked there once more.
        ki::GrenzKonfig mcp;
        mcp.token = _mcp_token;
        if (request.mcp && !_mcp_token.empty() && ki::token_erlaubt(mcp, request.authorization)) return own;
    }
    if (!_settings.network) return {};
    std::string secret = cookie_value(request.cookie, kDeviceCookie);
    const std::string authorization = ki::grenze_trim(request.authorization);
    if (authorization.size() > 7 && ki::grenze_klein(authorization.substr(0, 7)) == "bearer ") {
        const std::string key = ki::grenze_trim(authorization.substr(7));
        if (key.rfind(kKeyPrefix, 0) == 0) secret = key.substr(kKeyPrefix.size());
    }
    const auto dot = secret.find('.');
    if (dot == std::string::npos) return {};
    const auto it = _devices.find(secret.substr(0, dot));
    if (it == _devices.end() || !ki::gleich_konstant(sha256_hex(secret.substr(dot + 1)), it->second.check)) return {};
    Device& device = it->second;
    const std::time_t now = std::time(nullptr);
    if (now != device.seen) {
        device.seen = now;
        device.last_seen_at = utc_now_iso();
        device.last_address = plain_address(request.peer);
        if (now - device.saved >= kSeenSaved) {
            device.saved = now;
            (void)save_locked();
        }
    }
    return caller_of(device);
}

std::optional<Caller> Access::device(const std::string& id) const {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto it = _devices.find(id);
    if (it == _devices.end()) return std::nullopt;
    return caller_of(it->second);
}

void Access::on_change(std::function<void()> listener) {
    std::lock_guard<std::mutex> lock(_listener_mutex);
    _listeners.push_back(std::move(listener));
}

void Access::changed() {
    std::lock_guard<std::mutex> lock(_listener_mutex);
    for (const auto& listener : _listeners) listener();
}

json Access::me(const Caller& caller) const {
    return {{"level", level_name(caller.level)}, {"network", _settings.network}, {"ki", caller.ki},
            {"device", caller.is_device() ? json({{"id", caller.device_id}, {"name", caller.device_name}}) : json(nullptr)}};
}

std::vector<Address> Access::addresses() const {
    std::vector<Address> out;
    const auto add = [&](const std::string& address, const std::string& interface, const std::string& kind, const std::string& url) {
        if (std::none_of(out.begin(), out.end(), [&](const Address& other) { return other.address == address; })) out.push_back({address, interface, kind, url});
    };
    const std::string port = ":" + std::to_string(_settings.public_port > 0 ? _settings.public_port : _settings.port);
    std::stringstream told(_settings.public_addresses);
    for (std::string item; std::getline(told, item, ',');) {
        item = ki::grenze_klein(ki::grenze_trim(item));
        while (!item.empty() && item.back() == '/') item.pop_back();
        if (item.empty()) continue;
        const auto scheme = item.find("://");
        if (scheme == std::string::npos) add(item, "", interface_kind("", item), "http://" + item + port);
        else add(host_name(item.substr(scheme + 3)), "", item.rfind("https://", 0) == 0 ? "tls" : interface_kind("", host_name(item.substr(scheme + 3))), item);
    }
#ifndef _WIN32
    // Behind a proxy or in a container the addresses of this process lead nowhere.
    if (!_settings.container && !ki::lauscht_auf_loopback(_settings.bind_host)) {
        const std::string bound = plain_address(_settings.bind_host);
        ifaddrs* list = nullptr;
        if (getifaddrs(&list) == 0) {
            for (const ifaddrs* at = list; at; at = at->ifa_next) {
                if (!at->ifa_addr || at->ifa_addr->sa_family != AF_INET || !(at->ifa_flags & IFF_UP)) continue;
                char text[INET_ADDRSTRLEN] = {};
                inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(at->ifa_addr)->sin_addr, text, sizeof(text));
                const std::string address = text, name = at->ifa_name;
                if (bound != "0.0.0.0" && bound != "::" && bound != address) continue;
                if (is_offered(name, address)) add(address, name, interface_kind(name, address), "http://" + address + port);
            }
            freeifaddrs(list);
        }
    }
#endif
    // The best first: encrypted, and the same at home and away.
    const auto rank = [](const Address& one) { return one.kind == "tls" ? 0 : one.kind == "vpn" ? 1 : one.kind == "wifi" ? 2 : one.kind == "lan" ? 3 : 4; };
    std::stable_sort(out.begin(), out.end(), [&](const Address& a, const Address& b) { return rank(a) < rank(b); });
    return out;
}

Answer Access::make_code(Level level, bool may_ki, const std::string& address) {
    if (!_settings.network)
        return error(409, "NETWORK_OFF", "The access from the network is off. Start the backend with TILE_COMPILE_NETWORK=1 (start_backend.sh --network).");
    const auto all = addresses();
    const auto at = std::find_if(all.begin(), all.end(), [&](const Address& one) { return address.empty() || one.address == address; });
    if (at == all.end()) return error(400, "BAD_REQUEST", "address is none of /api/access/addresses; TILE_COMPILE_PUBLIC_ADDRESSES adds one");
    std::lock_guard<std::mutex> lock(_mutex);
    _code = Code{new_code(), level, may_ki && level >= Level::operate, std::chrono::steady_clock::now() + _settings.code_time};
    _code_wrong = 0;
    const std::string shown = _code->code.substr(0, 4) + "-" + _code->code.substr(4);
    const auto expires = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now() + _settings.code_time);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &expires);
#else
    gmtime_r(&expires, &tm);
#endif
    char iso[32];
    std::strftime(iso, sizeof(iso), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return {200, {{"code", shown}, {"level", level_name(level)}, {"ki", _code->ki}, {"address", at->address}, {"url", at->url + "/pair/#code=" + shown}, {"expires_at", iso}}, {}};
}

void Access::drop_code() {
    std::lock_guard<std::mutex> lock(_mutex);
    _code.reset();
}

std::optional<Answer> Access::too_many_locked(const std::string& peer) {
    const auto now = std::chrono::steady_clock::now();
    std::erase_if(_attempts, [&](const auto& item) { return now - item.second.since >= kWrongTime; });
    const auto it = _attempts.find(peer);
    if (it == _attempts.end() || it->second.wrong < kWrongByPeer) return std::nullopt;
    const auto left = std::chrono::duration_cast<std::chrono::seconds>(kWrongTime - (now - it->second.since)).count() + 1;
    return error(429, "TOO_MANY_ATTEMPTS", "too many wrong attempts", {{"retry_after_s", left}});
}

Answer Access::wrong_locked(const std::string& peer) {
    auto& attempts = _attempts[peer];
    ++attempts.wrong;
    attempts.since = std::chrono::steady_clock::now();
    if (_code && ++_code_wrong >= kWrongByCode) _code.reset();
    return error(403, "CODE_INVALID", "the code is wrong, used or too old");
}

Answer Access::pair(const Request& request, const std::string& code, const std::string& name, bool as_key) {
    const auto clean = clean_name(name);
    if (!clean) return error(400, "BAD_REQUEST", "name must be one line of up to 80 characters");
    const std::string peer = plain_address(request.peer);
    std::lock_guard<std::mutex> lock(_mutex);
    if (!_settings.network) return error(401, "ACCESS_REQUIRED", "not allowed");
    if (auto refused = too_many_locked(peer)) return *refused;
    if (_code && std::chrono::steady_clock::now() >= _code->until) _code.reset();
    if (!_code || !ki::gleich_konstant(plain_code(code), _code->code)) return wrong_locked(peer);
    if (_devices.size() >= kMaxDevices) return error(409, "TOO_MANY_DEVICES", "too many devices; revoke one first");
    Device device;
    device.id = random_hex(8);
    device.name = *clean;
    device.kind = as_key ? "key" : "browser";
    device.level = _code->level;
    device.ki = _code->ki;
    device.created_at = device.last_seen_at = utc_now_iso();
    device.last_address = peer;
    device.saved = device.seen = std::time(nullptr);
    const std::string secret = random_hex(32);
    device.check = sha256_hex(secret);
    _devices[device.id] = device;
    if (!save_locked()) {
        _devices.erase(device.id);
        return error(503, "ACCESS_NOT_SAVED", "the device could not be written to the disk; it is not paired");
    }
    _code.reset();
    _attempts.erase(peer);
    Answer out{200, me(caller_of(device)), {}};
    if (as_key) out.body["key"] = kKeyPrefix + device.id + "." + secret;
    else out.cookie = make_cookie(kDeviceCookie, device.id + "." + secret, request.https);
    return out;
}

Answer Access::owner(const Request& request, const std::string& key) {
    const std::string peer = plain_address(request.peer);
    std::lock_guard<std::mutex> lock(_mutex);
    if (!_settings.needs_owner_key() || !seems_local(request)) return error(401, "ACCESS_REQUIRED", "not allowed");
    if (auto refused = too_many_locked(peer)) return *refused;
    if (_owner_key.empty() || !ki::gleich_konstant(ki::grenze_trim(key), _owner_key)) return wrong_locked(peer);
    _attempts.erase(peer);
    return {200, me({Level::local, {}, {}, true}), make_cookie(kOwnerCookie, _owner_key, request.https)};
}

json Access::devices() const {
    std::lock_guard<std::mutex> lock(_mutex);
    json items = json::array();
    for (const auto& [id, device] : _devices)
        items.push_back({{"id", id}, {"name", device.name}, {"level", level_name(device.level)}, {"ki", device.ki}, {"kind", device.kind},
                         {"created_at", device.created_at}, {"last_seen_at", device.last_seen_at}, {"last_address", device.last_address}});
    return {{"items", items}};
}

Answer Access::change(const std::string& id, const std::optional<std::string>& name, std::optional<Level> level, std::optional<bool> may_ki) {
    json now;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _devices.find(id);
        if (it == _devices.end()) return error(404, "DEVICE_NOT_FOUND", "no device has this id");
        const Device before = it->second;
        if (name) it->second.name = *name;
        if (level) {
            // As when pairing: who may operate may ask the KI, unless it is said otherwise.
            if (*level != it->second.level) it->second.ki = *level >= Level::operate;
            it->second.level = *level;
        }
        if (may_ki) it->second.ki = *may_ki;
        it->second.ki = it->second.ki && it->second.level >= Level::operate;
        if (!save_locked()) {
            it->second = before;
            return error(503, "ACCESS_NOT_SAVED", "the change could not be written to the disk; all stays as it was");
        }
        const Device& device = it->second;
        now = {{"id", id}, {"name", device.name}, {"level", level_name(device.level)}, {"ki", device.ki}};
    }
    changed();
    return {200, now, {}};
}

Answer Access::revoke(const std::string& id) {
    bool saved = false;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        // Tried again after a full disk: the file may still name it.
        if (_devices.erase(id) == 0) {
            std::ifstream in(_settings.dir / "devices.json");
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (id.empty() || text.find("\"" + id + "\"") == std::string::npos) return error(404, "DEVICE_NOT_FOUND", "no device has this id");
        }
        saved = save_locked();
    }
    changed();
    if (!saved) return error(503, "ACCESS_NOT_SAVED", "the device is locked out until the backend starts again; the disk didn't take it, please repeat");
    return {200, {{"ok", true}}, make_cookie(kDeviceCookie, "", false, true)};
}

}  // namespace access_control
