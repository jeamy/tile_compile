#include "routes/mcp_routes.hpp"

#include "routes/access_routes.hpp"
#include "routes/ki_routes.hpp"
#include "routes/route_utils.hpp"
#include "services/ki/ki_ereignis_speicher.hpp"
#include "services/ki/ki_grenze.hpp"
#include "services/ki/ki_modus.hpp"
#include "services/mcp/mcp_server.hpp"
#include "services/pi/pi_storage_paths.hpp"

#include <iostream>

namespace tile_compile::routes {

namespace {

constexpr std::size_t kMaxMcpRumpf = 1024 * 1024;

crow::response status_antwort(int status, const std::string& code, const std::string& meldung) {
    crow::response res(status);
    res.set_header("Content-Type", "application/json");
    res.body = nlohmann::json({{"error", {{"code", code}, {"message", meldung}}}}).dump();
    return res;
}

crow::response grenz_antwort(int status) {
    switch (status) {
        case 400: return status_antwort(400, "HOST_NOT_ALLOWED", "Host header rejected");
        case 401: {
            auto res = status_antwort(401, "UNAUTHORIZED", "Bearer token required");
            res.set_header("WWW-Authenticate", "Bearer");
            return res;
        }
        case 403: return status_antwort(403, "ORIGIN_NOT_ALLOWED", "cross-site request rejected");
        case 405: return status_antwort(405, "METHOD_NOT_ALLOWED", "Method Not Allowed");
        default:  return status_antwort(404, "NOT_FOUND", "Not Found");
    }
}

/// Name des MCP-Clients fuer das Protokoll: aus User-Agent, gekuerzt und ohne Steuerzeichen.
std::string client_name(const crow::request& req) {
    std::string name = req.get_header_value("User-Agent");
    std::string out;
    for (char ch : name) {
        if (out.size() >= 80) break;
        if (static_cast<unsigned char>(ch) >= 0x20 && static_cast<unsigned char>(ch) < 0x7F) out.push_back(ch);
    }
    return out.empty() ? "mcp" : "mcp:" + out;
}

}  // namespace

int ki_grenze_status(const std::shared_ptr<AppState>& state, const tile_compile::ki::GrenzKonfig& grenze, const crow::request& req, bool mit_token) {
    namespace ki = tile_compile::ki;
    if (!grenze.netz)
        return ki::pruefe_grenze(grenze, req.remote_ip_address, req.get_header_value("Host"), req.get_header_value("Origin"),
                                 req.get_header_value("Authorization"), mit_token);
    // Mit Netzzugang: der eigene Rechner und gekoppelte Geraete, und nur von der Seite dieses Backends aus.
    const auto caller = state->access.who(access_request(req));
    if (access_by_route(caller, crow::method_name(req.method), req.url)) return 404;
    const std::string origin = req.get_header_value("Origin");
    if (!ki::grenze_trim(origin).empty() && !origin_guard::is_own_page(origin_guard::parse_origin(origin), req.get_header_value("Host"))) return 403;
    if (mit_token && !ki::token_erlaubt(grenze, req.get_header_value("Authorization"))) return 401;
    return 0;
}

void register_mcp_routes(CrowApp& app, std::shared_ptr<AppState> state) {
    const tile_compile::ki::GrenzKonfig grenze =
        tile_compile::ki::grenze_aus_umgebung(state->runtime.host, state->runtime.port);
    {
        const std::string container = tile_compile::ki::grenze_env("TILE_COMPILE_KI_CONTAINER");
        if (!container.empty() && container != "0" && !grenze.container)
            std::cerr << "[ki] TILE_COMPILE_KI_CONTAINER ist gesetzt, aber TILE_COMPILE_MCP_TOKEN fehlt: "
                         "Container-Modus bleibt aus, /mcp und /api/ki sind nicht erreichbar." << std::endl;
        if (grenze.container || grenze.netz || tile_compile::ki::lauscht_auf_loopback(grenze.bind_host))
            std::cout << "[ki] /mcp aktiv (" << (grenze.container ? "Container-Modus" : grenze.netz ? "nur eigener Rechner" : "Loopback")
                      << (grenze.token.empty() ? ", ohne Token" : ", mit Token") << ")" << std::endl;
        else
            std::cout << "[ki] /mcp und /api/ki aus: Das Backend lauscht nicht auf Loopback." << std::endl;
    }

    // Alle Methoden auf einer Route, damit die Reihenfolge 404 (aus/Betrieb) vor 405 vor
    // Host/Origin/Token gilt und die statische Fallback-Route nie antwortet.
    CROW_ROUTE(app, "/mcp").methods("GET"_method, "POST"_method, "DELETE"_method, "PUT"_method, "PATCH"_method,
                                    "OPTIONS"_method, "HEAD"_method)
    ([state, grenze, &app](const crow::request& req) {
        if (tile_compile::ki::aktueller_modus() == tile_compile::ki::KiModus::aus) return grenz_antwort(404);
        if (!grenze.netz && !tile_compile::ki::betrieb_erlaubt(grenze, req.remote_ip_address)) return grenz_antwort(404);
        if (req.method != crow::HTTPMethod::Post) {
            auto res = grenz_antwort(405);
            res.set_header("Allow", "POST");
            return res;
        }
        const int status = ki_grenze_status(state, grenze, req, true);
        if (status != 0) return grenz_antwort(status);
        if (req.body.size() > kMaxMcpRumpf) return status_antwort(413, "PAYLOAD_TOO_LARGE", "request body too large");

        const auto antwort = tile_compile::mcp::verarbeite(state, app, req.body,
                                                           req.get_header_value("MCP-Protocol-Version"), client_name(req));
        crow::response res(antwort.status);
        if (!antwort.body.empty()) {
            res.set_header("Content-Type", "application/json");
            res.body = antwort.body;
        }
        return res;
    });

    // Werkzeug-Protokoll (Vertrag 9.2). Auch im Modus "aus" lesbar.
    CROW_ROUTE(app, "/api/ki/ereignisse").methods("GET"_method)
    ([state, grenze](const crow::request& req) {
        const int status = ki_grenze_status(state, grenze, req, false);
        if (status != 0) return grenz_antwort(status);
        const char* lauf = req.url_params.get("lauf");
        const char* weg = req.url_params.get("weg");
        std::int64_t ab = 0;
        int anzahl = 100;
        try { if (req.url_params.get("ab")) ab = std::stoll(req.url_params.get("ab")); } catch (...) {}
        try { if (req.url_params.get("anzahl")) anzahl = std::stoi(req.url_params.get("anzahl")); } catch (...) {}
        try {
            tile_compile::ki::KiEreignisSpeicher speicher(tile_compile::pi::pi_storage_dir(state));
            return json_resp(speicher.liste(lauf ? lauf : "", weg ? weg : "", ab, anzahl));
        } catch (const std::exception& e) {
            std::cerr << "[ki] Protokoll nicht lesbar: " << e.what() << std::endl;
            return status_antwort(500, "STORE_FAILED", "Das Protokoll ist nicht lesbar.");
        }
    });

    // Alles andere unter /api/ki: erst die Grenze, dann die Route (routes/ki_routes.cpp).
    CROW_ROUTE(app, "/api/ki/<path>").methods("GET"_method, "POST"_method, "PUT"_method, "DELETE"_method)
    ([state, grenze, &app](const crow::request& req, const std::string& pfad) {
        const int status = ki_grenze_status(state, grenze, req, false);
        if (status != 0) return grenz_antwort(status);
        return ki_api(state, app, grenze, req, pfad);
    });

    register_ki_ws(app, state, grenze);
}

}  // namespace tile_compile::routes
