#pragma once
// Who may ask the backend: the boundary against other web sites, for every route.
//
// The backend has no login: whoever can reach the port may start and delete runs, read and write files.
// A page of any site the person opens in a browser reaches the port on their own machine too. CORS
// headers alone don't stop it: a text/plain POST or a form needs no preflight, a WebSocket knows no CORS,
// and with a name that is pointed to 127.0.0.1 after the page has loaded (DNS rebinding) the browser even
// takes the backend for the page's own origin. So each request is judged here by what the browser says of it:
//   - Host must be an address (127.0.0.1, [::1], the one in the LAN), localhost, the name of this computer or
//     the one the backend is bound to, or one of TILE_COMPILE_ALLOWED_HOSTS. A rebound name is none of them; an address can't be one.
//   - Origin, where there is one, must be the page this backend serves, also as localhost beside 127.0.0.1,
//     or one of TILE_COMPILE_ALLOWED_ORIGINS. Programs (curl, the MCP bridge, a plugin's server) send none.
//   - Without an Origin (an image, a script, a link) Sec-Fetch-Site tells whether another site asks.
// /mcp, /api/ki and /ws/ki have narrower rules on top (services/ki/ki_grenze.hpp, whose address helpers are
// used here as well).

#include "services/ki/ki_grenze.hpp"

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace origin_guard {

using tile_compile::ki::grenze_klein;
using tile_compile::ki::grenze_trim;

struct Config {
    std::string bound_host;            ///< the address or name the backend listens on
    std::string own_name;              ///< of this computer, without a domain
    std::vector<std::string> hosts;    ///< TILE_COMPILE_ALLOWED_HOSTS, names without port
    std::vector<std::string> origins;  ///< TILE_COMPILE_ALLOWED_ORIGINS, as scheme://host[:port]
};

/// What is known of a request. Missing headers are empty.
struct Request {
    std::string method;
    std::string path;
    std::string host;
    std::string origin;
    std::string referer;
    std::string fetch_site;
    std::string peer;  ///< the address at the other end
};

enum class Verdict { allowed, host_not_allowed, origin_not_allowed, peer_not_allowed };

struct Authority {
    std::string host;  ///< lowercased, a v6 address without brackets, no final dot
    std::string port;  ///< empty if none is given
};

/// "host[:port]" or "[v6][:port]"; an empty host if it is neither.
inline Authority parse_authority(const std::string& text) {
    const std::string value = grenze_klein(grenze_trim(text));
    Authority out;
    if (value.find_first_of("@/\\ \t") != std::string::npos) return out;
    std::string rest;
    if (!value.empty() && value.front() == '[') {
        const auto close = value.find(']');
        if (close == std::string::npos) return out;
        out.host = value.substr(1, close - 1);
        if (out.host.find(':') == std::string::npos) return {};
        rest = value.substr(close + 1);
    } else {
        const auto colon = value.find(':');
        out.host = value.substr(0, colon);
        rest = colon == std::string::npos ? "" : value.substr(colon);
    }
    if (!rest.empty()) {
        if (rest.front() != ':' || rest.find_first_not_of("0123456789", 1) != std::string::npos) return {};
        out.port = rest.substr(1);
    }
    if (out.host.size() > 1 && out.host.back() == '.') out.host.pop_back();
    return out;
}

struct Origin {
    std::string scheme;  ///< http or https; empty for anything else, as "null"
    Authority at;
    std::string port() const { return !at.port.empty() ? at.port : scheme == "https" ? "443" : "80"; }
};

/// The origin in an Origin header, a Referer or a setting.
inline Origin parse_origin(const std::string& text) {
    const std::string value = grenze_klein(grenze_trim(text));
    Origin out;
    for (const char* scheme : {"http", "https"}) {
        const std::string prefix = std::string(scheme) + "://";
        if (value.rfind(prefix, 0) != 0) continue;
        const std::string rest = value.substr(prefix.size());
        out.at = parse_authority(rest.substr(0, rest.find_first_of("/?#")));
        if (!out.at.host.empty()) out.scheme = scheme;
    }
    return out;
}

inline bool is_loopback(const std::string& host) {
    return host == "localhost" || tile_compile::ki::ist_loopback_adresse(host);
}

inline bool is_address(const std::string& host) {
    int v4[4];
    return host.find(':') != std::string::npos || tile_compile::ki::grenze_ipv4(host, v4);
}

/// True for an address on the internet: not private, not link-local, not of a VPN (100.64/10).
inline bool is_public_address(const std::string& ip) {
    if (grenze_trim(ip).empty() || tile_compile::ki::ist_private_adresse(ip)) return false;
    int v4[4];
    if (tile_compile::ki::grenze_ipv4(ip, v4)) return !((v4[0] == 169 && v4[1] == 254) || (v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127));
    return grenze_klein(ip).rfind("fe80:", 0) != 0;
}

/// True if `host` is the name of this computer, alone or as the home network, mDNS or a VPN write it. Nobody else can
/// point such a name here: these endings are not given out on the internet, or only by the VPN itself.
inline bool is_own_name(const std::string& host, const std::string& own_name) {
    if (own_name.empty() || host.rfind(own_name, 0) != 0) return false;
    const std::string rest = host.substr(own_name.size());
    for (const char* ending : {"", ".local", ".lan", ".home", ".home.arpa", ".internal", ".fritz.box", ".netbird.cloud", ".netbird.selfhosted"})
        if (rest == ending) return true;
    const std::string tailscale = ".ts.net";
    return rest.size() > tailscale.size() + 1 && rest.front() == '.' && rest.compare(rest.size() - tailscale.size(), tailscale.size(), tailscale) == 0;
}

/// The name of this computer, lowercased and without a domain.
inline std::string computer_name() {
#ifdef _WIN32
    std::string name = tile_compile::ki::grenze_env("COMPUTERNAME");
#else
    char text[256] = {};
    std::string name = gethostname(text, sizeof(text) - 1) == 0 ? text : "";
#endif
    name = grenze_klein(name);
    return name.substr(0, name.find('.'));
}

inline std::vector<std::string> split_list(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream list(text);
    for (std::string item; std::getline(list, item, ',');)
        if (!grenze_trim(item).empty()) out.push_back(grenze_klein(grenze_trim(item)));
    return out;
}

inline Config make_config(const std::string& bound_host, const std::string& hosts, const std::string& origins, const std::string& own_name = "") {
    Config out{parse_authority(bound_host).host, own_name, {}, split_list(origins)};
    for (const auto& item : split_list(hosts)) {
        // Written with a port or as an address of a page it is meant all the same.
        const Origin page = parse_origin(item);
        const std::string host = page.scheme.empty() ? parse_authority(item).host : page.at.host;
        if (!host.empty()) out.hosts.push_back(host);
    }
    return out;
}

/// The settings of this process. The environment doesn't change while it runs.
inline const Config& config() {
    static const Config value = [] {
        const auto text = [](const char* name) { return tile_compile::ki::grenze_env(name); };
        const std::string bound = std::getenv("TILE_COMPILE_HOST") ? text("TILE_COMPILE_HOST") : text("HOST");
        return make_config(bound, text("TILE_COMPILE_ALLOWED_HOSTS"), text("TILE_COMPILE_ALLOWED_ORIGINS"), computer_name());
    }();
    return value;
}

/// No Host at all: only from inside the backend or an old program, no browser leaves it out.
inline bool host_allowed(const std::string& host_header, const Config& cfg) {
    if (grenze_trim(host_header).empty()) return true;
    const std::string host = parse_authority(host_header).host;
    if (host.empty()) return false;
    if (host == "localhost" || is_address(host) || host == cfg.bound_host || is_own_name(host, cfg.own_name)) return true;
    for (const auto& allowed : cfg.hosts) if (host == allowed) return true;
    for (const auto& allowed : cfg.origins) if (host == parse_origin(allowed).at.host) return true;
    return false;
}

inline bool origin_is_listed(const Origin& origin, const Config& cfg) {
    for (const auto& item : cfg.origins) {
        const Origin allowed = parse_origin(item);
        if (!allowed.scheme.empty() && allowed.scheme == origin.scheme && allowed.at.host == origin.at.host && allowed.port() == origin.port()) return true;
    }
    return false;
}

/// True if `origin` is the page that the backend itself serves under `host_header`.
inline bool is_own_page(const Origin& origin, const std::string& host_header) {
    const Authority host = parse_authority(host_header);
    if (origin.scheme.empty() || host.host.empty()) return false;
    const std::string port = host.port.empty() ? Origin{origin.scheme, host}.port() : host.port;
    if (port != origin.port()) return false;
    return host.host == origin.at.host || (is_loopback(host.host) && is_loopback(origin.at.host));
}

inline bool origin_allowed(const std::string& origin_header, const std::string& host_header, const Config& cfg) {
    const Origin origin = parse_origin(origin_header);  // "null", file:// and others have no scheme here
    return !origin.scheme.empty() && (is_own_page(origin, host_header) || origin_is_listed(origin, cfg));
}

inline bool is_below(const std::string& path, const std::string& prefix) {
    return path.rfind(prefix, 0) == 0 && (path.size() == prefix.size() || path[prefix.size()] == '/' || path[prefix.size()] == '?');
}

/// Routes with a narrower boundary and answers of their own (contract 8).
inline bool has_own_boundary(const std::string& path) {
    return is_below(path, "/mcp") || is_below(path, "/api/ki") || is_below(path, "/ws/ki");
}

inline Verdict judge(const Request& request, const Config& cfg) {
    if (is_public_address(request.peer)) return Verdict::peer_not_allowed;
    if (!host_allowed(request.host, cfg)) return Verdict::host_not_allowed;
    if (!grenze_trim(request.origin).empty())
        return origin_allowed(request.origin, request.host, cfg) ? Verdict::allowed : Verdict::origin_not_allowed;
    const std::string site = grenze_klein(grenze_trim(request.fetch_site));
    if (site != "cross-site" && site != "same-site") return Verdict::allowed;
    // Another page asks: a link may lead to the user interface, and to nothing else.
    const bool data = is_below(request.path, "/api") || is_below(request.path, "/mcp") || is_below(request.path, "/ws");
    if (!data && (request.method == "GET" || request.method == "HEAD")) return Verdict::allowed;
    // localhost and 127.0.0.1 are two sites for the browser, and a page that is let in has pictures as well.
    return origin_allowed(request.referer, request.host, cfg) ? Verdict::allowed : Verdict::origin_not_allowed;
}

/// Tells in the log, once for each name, what was refused and which setting lets it in.
inline void report(Verdict verdict, const Request& request) {
    if (verdict == Verdict::allowed) return;
    const auto clean = [](std::string text) {
        for (char& ch : text) if (static_cast<unsigned char>(ch) < 0x20 || static_cast<unsigned char>(ch) >= 0x7f) ch = '?';
        return text.size() > 120 ? text.substr(0, 120) + "..." : text;
    };
    std::string line;
    if (verdict == Verdict::peer_not_allowed) {
        line = "Refused a request from the public address " + clean(request.peer) + ". Is the port forwarded on the router? Use a VPN instead.";
    } else if (verdict == Verdict::host_not_allowed) {
        const std::string host = clean(request.host);
        line = "Refused a request for the host \"" + host + "\" (HOST_NOT_ALLOWED). If the backend is meant to be reached under this name, "
               "through a reverse proxy or in the LAN, start it with TILE_COMPILE_ALLOWED_HOSTS=" + clean(parse_authority(request.host).host);
    } else {
        const std::string origin = clean(!request.origin.empty() ? request.origin : request.referer);
        line = "Refused a request of another web page, \"" + origin + "\" (ORIGIN_NOT_ALLOWED). If this page is yours, "
               "start the backend with TILE_COMPILE_ALLOWED_ORIGINS=" + clean(parse_origin(origin).scheme.empty() ? "http://host:port" : origin);
    }
    static std::mutex mutex;
    static std::set<std::string> told;
    std::lock_guard<std::mutex> lock(mutex);
    if (told.size() >= 50 || !told.insert(line).second) return;
    std::cerr << "[tile_compile_web_backend] " << line << std::endl;
}

}  // namespace origin_guard
