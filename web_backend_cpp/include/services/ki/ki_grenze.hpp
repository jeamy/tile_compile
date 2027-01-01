#pragma once
// Lokale Grenze fuer /mcp, /api/ki/* und /ws/ki (docs/api/ki_mcp_contract_de.md, Abschnitt 8).
//
// Reine Funktionen ohne Crow, damit die Regeln ohne laufenden Server pruefbar sind. Fuer alle Routen gilt
// zuerst origin_guard.hpp. Hier ist es enger: nur die eigene Seite, keine eingestellten Urspruenge
// (TILE_COMPILE_ALLOWED_ORIGINS). Was nur der eigene Rechner darf, steht in own_machine.hpp.

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace tile_compile::ki {

struct GrenzKonfig {
    std::string bind_host;   // Adresse, auf der das Backend lauscht
    int port{0};             // Port des Listeners
    bool container{false};   // TILE_COMPILE_KI_CONTAINER=1 und Token gesetzt
    bool im_container{false};  // laeuft in Docker, mit oder ohne KI
    int public_port{0};      // TILE_COMPILE_PUBLIC_PORT (nur Container-Modus)
    std::string token;       // TILE_COMPILE_MCP_TOKEN ("" = keins)
};

inline std::string grenze_klein(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

inline std::string grenze_trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t");
    if (first == std::string::npos) return "";
    const auto last = value.find_last_not_of(" \t");
    return value.substr(first, last - first + 1);
}

/// IPv4 aus "a.b.c.d" oder "::ffff:a.b.c.d"; false, wenn es keine ist.
inline bool grenze_ipv4(const std::string& ip, int out[4]) {
    std::string text = grenze_klein(ip);
    if (text.rfind("::ffff:", 0) == 0) text = text.substr(7);
    int part = 0, value = 0, digits = 0;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        const char ch = i < text.size() ? text[i] : '.';
        if (ch == '.') {
            if (digits == 0 || value > 255 || part > 3) return false;
            out[part++] = value;
            value = 0;
            digits = 0;
        } else if (std::isdigit(static_cast<unsigned char>(ch))) {
            value = value * 10 + (ch - '0');
            if (++digits > 3) return false;
        } else {
            return false;
        }
    }
    return part == 4;
}

inline bool ist_loopback_adresse(const std::string& ip) {
    const std::string text = grenze_klein(grenze_trim(ip));
    if (text == "::1") return true;
    int v4[4];
    return grenze_ipv4(text, v4) && v4[0] == 127;
}

/// Loopback oder privates Netz (10/8, 172.16/12, 192.168/16, fc00::/7).
inline bool ist_private_adresse(const std::string& ip) {
    if (ist_loopback_adresse(ip)) return true;
    const std::string text = grenze_klein(grenze_trim(ip));
    int v4[4];
    if (grenze_ipv4(text, v4)) {
        return v4[0] == 10 || (v4[0] == 172 && v4[1] >= 16 && v4[1] <= 31) || (v4[0] == 192 && v4[1] == 168);
    }
    return text.rfind("fc", 0) == 0 || text.rfind("fd", 0) == 0;
}

inline bool lauscht_auf_loopback(const std::string& bind_host) {
    const std::string host = grenze_klein(grenze_trim(bind_host));
    return host == "localhost" || ist_loopback_adresse(host);
}

/// Schritt 0: Sind die Routen in diesem Betrieb ueberhaupt da?
inline bool betrieb_erlaubt(const GrenzKonfig& cfg, const std::string& peer_ip) {
    if (cfg.container) return ist_private_adresse(peer_ip);
    return !cfg.im_container;
}

inline int grenze_port(const GrenzKonfig& cfg) {
    return cfg.container && cfg.public_port > 0 ? cfg.public_port : cfg.port;
}

/// Schritt 2: Ein lokaler Host hat genau den eigenen Port. Andere Namen hat origin_guard.hpp schon geprueft; im
/// Container gibt es nur die lokalen.
inline bool host_erlaubt(const GrenzKonfig& cfg, const std::string& host_header) {
    const std::string host = grenze_klein(grenze_trim(host_header));
    const std::string name = host.rfind("[::1]", 0) == 0 ? "::1" : host.substr(0, host.find(':'));
    if (!cfg.container && name != "localhost" && !ist_loopback_adresse(name)) return true;
    const std::string port = ":" + std::to_string(grenze_port(cfg));
    return host == "127.0.0.1" + port || host == "localhost" + port || host == "[::1]" + port;
}

/// Schritt 3: Origin fehlt oder ist genau die eigene GUI, also die Seite unter diesem Host.
inline bool origin_erlaubt(const GrenzKonfig& cfg, const std::string& origin_header, const std::string& host_header) {
    const std::string origin = grenze_klein(grenze_trim(origin_header));
    if (origin.empty()) return true;
    const std::string host = grenze_klein(grenze_trim(host_header));
    if (!cfg.container && !host.empty() && (origin == "http://" + host || origin == "https://" + host)) return true;
    const std::string port = ":" + std::to_string(grenze_port(cfg));
    return origin == "http://127.0.0.1" + port || origin == "http://localhost" + port ||
           origin == "http://[::1]" + port;
}

/// Vergleich in konstanter Zeit bezogen auf die Laenge des erwarteten Werts.
inline bool gleich_konstant(const std::string& a, const std::string& b) {
    unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
        const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
        diff |= static_cast<unsigned char>(ca ^ static_cast<unsigned char>(b[i]));
    }
    return diff == 0;
}

/// Schritt 4: Bearer-Token, falls eines gesetzt ist.
inline bool token_erlaubt(const GrenzKonfig& cfg, const std::string& authorization) {
    if (cfg.token.empty()) return true;
    const std::string value = grenze_trim(authorization);
    if (value.size() < 7 || grenze_klein(value.substr(0, 7)) != "bearer ") return false;
    return gleich_konstant(grenze_trim(value.substr(7)), cfg.token);
}

/// Schritte 0, 2, 3 und 4 in dieser Reihenfolge. 0 = erlaubt, sonst der HTTP-Status.
/// Die Methode (Schritt 1, 405) prueft die Route selbst, zwischen Schritt 0 und 2.
inline int pruefe_grenze(const GrenzKonfig& cfg, const std::string& peer_ip, const std::string& host,
                         const std::string& origin, const std::string& authorization, bool mit_token) {
    if (!betrieb_erlaubt(cfg, peer_ip)) return 404;
    if (!host_erlaubt(cfg, host)) return 400;
    if (!origin_erlaubt(cfg, origin, host)) return 403;
    if (mit_token && !token_erlaubt(cfg, authorization)) return 401;
    return 0;
}

inline std::string grenze_env(const char* name) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

/// Liest Token und Container-Modus aus der Umgebung. Der Container-Modus gilt nur mit Token.
inline GrenzKonfig grenze_aus_umgebung(const std::string& bind_host, int port) {
    GrenzKonfig cfg;
    cfg.bind_host = bind_host;
    cfg.port = port;
    cfg.token = grenze_env("TILE_COMPILE_MCP_TOKEN");
    const std::string container = grenze_env("TILE_COMPILE_KI_CONTAINER");
    // Die Start-Skripte reichen die Adresse durch, auf der Docker den Port veroeffentlicht.
    // Ist sie nicht Loopback, bleibt der Container-Modus aus, auch wenn er verlangt wurde.
    const std::string docker_bind = grenze_env("TILE_COMPILE_DOCKER_BIND");
    const bool bind_lokal = docker_bind.empty() || lauscht_auf_loopback(docker_bind);
    cfg.im_container = !container.empty() || !grenze_env("TILE_COMPILE_CONTAINER").empty();
    cfg.container = (container == "1" || grenze_klein(container) == "true") && !cfg.token.empty() && bind_lokal;
    try {
        const std::string public_port = grenze_env("TILE_COMPILE_PUBLIC_PORT");
        if (!public_port.empty()) cfg.public_port = std::stoi(public_port);
    } catch (...) {
        cfg.public_port = 0;
    }
    return cfg;
}

}  // namespace tile_compile::ki
