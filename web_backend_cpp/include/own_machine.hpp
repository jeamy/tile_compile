#pragma once
// What only the computer itself may do, and when a request comes from it.
//
// Every device at home or in the VPN may use the backend, without a login. A few things decide what this computer runs,
// shows to others or pays for: those are done at the computer itself. In doubt a request doesn't come from it.
#include "network_addresses.hpp"
#include "services/ki/ki_grenze.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>

namespace own_machine {

/// What counts of a request. Missing headers are empty.
struct Request {
    std::string peer;  ///< the address at the other end; empty only for calls from inside the backend
    std::string host;
    bool forwarded{false};  ///< any header that proxies add
    bool http_1_0{false};   ///< how nginx passes requests on as it comes
};

struct Settings {
    std::string bind_host;
    bool container{false};
    std::string docker_bind;  ///< where Docker publishes the port; empty if that isn't told
    bool (*has_address)(const std::string&){is_own_address};  ///< asked anew each time: networks come and go
};

inline Settings settings_from_env(const std::string& bind_host) {
    namespace ki = tile_compile::ki;
    return {bind_host, !ki::grenze_env("TILE_COMPILE_CONTAINER").empty() || !ki::grenze_env("TILE_COMPILE_KI_CONTAINER").empty(),
            ki::grenze_trim(ki::grenze_env("TILE_COMPILE_DOCKER_BIND"))};
}

inline bool is_own(const Request& request, const Settings& settings) {
    namespace ki = tile_compile::ki;
    if (request.peer.empty()) return true;  // a tool of the KI calls a route in this process
    if (request.forwarded || request.http_1_0) return false;
    std::string host = ki::grenze_klein(ki::grenze_trim(request.host));
    if (!host.empty() && host.front() == '[') host = host.substr(1, host.find(']') == std::string::npos ? 0 : host.find(']') - 1);
    else host = host.substr(0, host.find(':'));
    if (host == "localhost" || ki::ist_loopback_adresse(host)) {
        if (ki::ist_loopback_adresse(request.peer)) return true;
        // A container sees the computer at an address of Docker's network, as it sees everybody where the port is open to all.
        return settings.container && ki::lauscht_auf_loopback(settings.docker_bind) && ki::ist_private_adresse(request.peer);
    }
    // Opened by one of its own addresses, in the Wi-Fi or the VPN, the computer also comes from that very address.
    int peer[4], asked[4];
    if (settings.container || !ki::grenze_ipv4(request.peer, peer) || !ki::grenze_ipv4(host, asked) || !std::equal(peer, peer + 4, asked)) return false;
    return host == settings.bind_host || settings.has_address(host);
}

/// The routes only the computer itself may use: what others get to see, which programs are installed, who pays.
inline bool is_reserved(const std::string& method, const std::string& url) {
    const auto below = [&](const char* prefix) { return url.rfind(prefix, 0) == 0; };
    const auto ends = [&](const std::string& end) { return url.size() >= end.size() && url.compare(url.size() - end.size(), end.size(), end) == 0; };
    if (url == "/mcp") return true;
    if (method == "GET" || method == "HEAD") return false;
    return url == "/api/fs/grant-root" || url == "/api/fs/open" || url == "/api/ki/einstellungen" || url == "/api/ki/modelle" || url == "/api/ki/pruefen" ||
           below("/api/ki/key/") || below("/api/ki/konto/") || (below("/api/ki/bezug/") && ends("/freigabe")) || below("/api/tools/astrometry/install-cli") ||
           below("/api/tools/astrometry/catalog/download") || below("/api/tools/pcc/siril/download-missing");
}

/// The body of the refusal. `field` names what in the request is meant, if not the route as a whole.
inline std::string refusal(const std::string& field = "") {
    nlohmann::json details = nlohmann::json::object();
    if (!field.empty()) details["field"] = field;
    return nlohmann::json({{"error", {{"code", "OWN_MACHINE_ONLY"}, {"message", "Only at the computer itself, under http://127.0.0.1."}, {"details", details}}}}).dump();
}

}  // namespace own_machine
