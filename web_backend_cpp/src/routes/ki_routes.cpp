#include "routes/ki_routes.hpp"

#include "routes/route_utils.hpp"
#include "services/ki/ki_einstellungen.hpp"
#include "services/ki/ki_gespraech.hpp"
#include "services/ki/ki_modus.hpp"
#include "services/ki/ki_verbrauch.hpp"
#include "services/pi/pi_storage_paths.hpp"

#include <atomic>
#include <iostream>
#include <mutex>
#include <thread>

using nlohmann::json;

namespace tile_compile::routes {

namespace {

crow::response fehler(int status, const std::string& code, const std::string& meldung) {
    crow::response res(status);
    res.set_header("Content-Type", "application/json");
    res.body = json({{"error", {{"code", code}, {"message", meldung}}}}).dump();
    return res;
}

crow::response methode_falsch(const std::string& erlaubt) {
    auto res = fehler(405, "METHOD_NOT_ALLOWED", "Method Not Allowed");
    res.set_header("Allow", erlaubt);
    return res;
}

/// Die Einstellungen fuer die GUI: ohne Keys, mit deren Zustand und dem MCP-Zugang.
json einstellungen_antwort(const tile_compile::ki::GrenzKonfig& grenze, const json& einstellungen) {
    json out = einstellungen;
    out["modus_wirksam"] = tile_compile::ki::modus_name(tile_compile::ki::aktueller_modus());
    out["obergrenze"] = tile_compile::ki::modus_name(tile_compile::ki::modus_obergrenze());
    json keys = json::object();
    for (const auto& a : einstellungen.value("angebote", json::array())) {
        const auto angebot = tile_compile::ki::angebot_aus(einstellungen, a.value("kennung", std::string()));
        if (!angebot) continue;
        keys[angebot->kennung] = {{"zustand", tile_compile::ki::key_zustand(*angebot)},
                                  {"variable", tile_compile::ki::key_variable(angebot->kennung)}};
    }
    out["keys"] = std::move(keys);
    out["mcp"] = {{"adresse", "http://127.0.0.1:" + std::to_string(tile_compile::ki::grenze_port(grenze)) + "/mcp"},
                  {"token_noetig", !grenze.token.empty()}, {"container", grenze.container}};
    return out;
}

// --- /ws/ki ---------------------------------------------------------------------------------

struct KiWsContext {
    std::mutex mutex;                   // schuetzt `conn` und `offen`
    crow::websocket::connection* conn{nullptr};
    bool offen{false};
    std::atomic<bool> abbruch{false};
    std::atomic<bool> laeuft{false};
    std::thread worker;

    void sende(const json& nachricht) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!offen || !conn) return;
        conn->send_text(nachricht.dump(-1, ' ', false, json::error_handler_t::replace));
    }
};

std::shared_ptr<KiWsContext> ki_ctx(crow::websocket::connection& conn) {
    auto* holder = static_cast<std::shared_ptr<KiWsContext>*>(conn.userdata());
    return holder ? *holder : nullptr;
}

}  // namespace

crow::response ki_api(const std::shared_ptr<AppState>& state, const tile_compile::ki::GrenzKonfig& grenze,
                      const crow::request& req, const std::string& pfad) {
    namespace ki = tile_compile::ki;
    const bool get = req.method == crow::HTTPMethod::Get;
    const bool put = req.method == crow::HTTPMethod::Put;
    const bool post = req.method == crow::HTTPMethod::Post;
    const bool del = req.method == crow::HTTPMethod::Delete;

    if (pfad == "einstellungen") {
        if (get) return json_resp(einstellungen_antwort(grenze, ki::lade_einstellungen()));
        if (!put) return methode_falsch("GET, PUT");
        const json eingabe = json::parse(req.body, nullptr, false);
        if (!eingabe.is_object()) return fehler(400, "INVALID_ARGUMENTS", "Der Rumpf ist kein JSON-Objekt.");
        json gespeichert;
        const std::string verletzung = ki::speichere_einstellungen(eingabe, gespeichert);
        if (!verletzung.empty()) return fehler(400, "INVALID_ARGUMENTS", verletzung);
        return json_resp(einstellungen_antwort(grenze, gespeichert));
    }

    if (pfad.rfind("key/", 0) == 0) {
        const std::string kennung = pfad.substr(4);
        const json einstellungen = ki::lade_einstellungen();
        const auto angebot = ki::angebot_aus(einstellungen, kennung);
        if (!angebot) return fehler(404, "KEIN_ANGEBOT", "Dieses Angebot gibt es nicht.");
        if (put) {
            const json eingabe = json::parse(req.body, nullptr, false);
            if (!eingabe.is_object() || !eingabe.contains("key") || !eingabe["key"].is_string())
                return fehler(400, "INVALID_ARGUMENTS", "Erwartet wird {\"key\": \"…\"}.");
            const std::string verletzung = ki::setze_key(*angebot, eingabe["key"].get<std::string>());
            if (!verletzung.empty()) return fehler(400, "INVALID_ARGUMENTS", verletzung);
        } else if (del) {
            ki::entferne_key(kennung);
        } else {
            // Kein GET: Kein Endpunkt gibt einen Key zurueck.
            return methode_falsch("PUT, DELETE");
        }
        return json_resp({{"zustand", ki::key_zustand(*angebot)}});
    }

    if (pfad == "pruefen") {
        if (!post) return methode_falsch("POST");
        if (ki::aktueller_modus() == ki::KiModus::aus) return fehler(409, "KI_AUS", "Die KI ist ausgeschaltet.");
        const json eingabe = json::parse(req.body, nullptr, false);
        if (!eingabe.is_object() || !eingabe.contains("angebot") || !eingabe["angebot"].is_string())
            return fehler(400, "INVALID_ARGUMENTS", "Erwartet wird {\"angebot\": \"…\", \"modell\": \"…\"}.");
        try {
            return json_resp(ki::pruefe_verbindung(state, eingabe["angebot"].get<std::string>(),
                                                   eingabe.value("modell", std::string())));
        } catch (const std::exception& e) {
            std::cerr << "[ki] Probe fehlgeschlagen: " << ki::entferne_keys(e.what()) << std::endl;
            return fehler(500, "INTERNAL", "Die Probe ist unerwartet fehlgeschlagen.");
        }
    }

    if (pfad == "verbrauch") {
        if (!get) return methode_falsch("GET");
        std::string monat = req.url_params.get("monat") ? req.url_params.get("monat") : "";
        if (!monat.empty() && (monat.size() != 7 || monat[4] != '-'))
            return fehler(400, "INVALID_ARGUMENTS", "monat hat die Form JJJJ-MM.");
        ki::KiVerbrauch verbrauch(ki::ki_daten_dir(tile_compile::pi::pi_storage_dir(state)));
        return json_resp(verbrauch.uebersicht(ki::lade_einstellungen(), monat));
    }

    return fehler(404, "NOT_FOUND", "Not Found");
}

void register_ki_ws(CrowApp& app, std::shared_ptr<AppState> state, const tile_compile::ki::GrenzKonfig& grenze) {
    CROW_WEBSOCKET_ROUTE(app, "/ws/ki")
    .onaccept([grenze](const crow::request& req, void** userdata) -> bool {
        // Reihenfolge nach Vertrag 3.1: Modus, lokale Grenze, Host, Origin. Ablehnen heisst: kein Upgrade.
        if (tile_compile::ki::aktueller_modus() == tile_compile::ki::KiModus::aus) return false;
        if (tile_compile::ki::pruefe_grenze(grenze, req.remote_ip_address, req.get_header_value("Host"),
                                            req.get_header_value("Origin"), "", false) != 0)
            return false;
        *userdata = new std::shared_ptr<KiWsContext>(std::make_shared<KiWsContext>());
        return true;
    })
    .onopen([](crow::websocket::connection& conn) {
        auto ctx = ki_ctx(conn);
        if (!ctx) return;
        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->conn = &conn;
            ctx->offen = true;
        }
        ctx->sende(tile_compile::ki::bereit_nachricht());
    })
    .onmessage([state, &app](crow::websocket::connection& conn, const std::string& data, bool is_binary) {
        auto ctx = ki_ctx(conn);
        if (!ctx || is_binary) return;
        const json nachricht = json::parse(data, nullptr, false);
        if (!nachricht.is_object()) return;
        const std::string typ = nachricht.value("typ", std::string());
        if (typ == "abbruch") {
            ctx->abbruch.store(true);
            return;
        }
        if (typ != "frage") return;
        if (ctx->laeuft.exchange(true)) {
            ctx->sende({{"typ", "fehler"}, {"code", "GESPRAECH_BESCHAEFTIGT"}, {"meldung", "Die vorige Antwort läuft noch."}});
            return;
        }
        if (ctx->worker.joinable()) ctx->worker.join();   // die vorige Antwort ist fertig
        tile_compile::ki::KiFrage frage;
        auto text = [&](const char* feld) {
            return nachricht.contains(feld) && nachricht[feld].is_string() ? nachricht[feld].get<std::string>() : std::string();
        };
        frage.gespraech_id = text("gespraech_id");
        frage.text = text("text");
        if (!text("bereich").empty()) frage.bereich = text("bereich");
        if (text("sprache") == "en") frage.sprache = "en";
        ctx->abbruch.store(false);
        ctx->worker = std::thread([state, &app, ctx, frage]() {
            try {
                tile_compile::ki::beantworte(state, app, frage, ctx->abbruch,
                                             [ctx](const json& e) { ctx->sende(e); });
            } catch (const std::exception& e) {
                std::cerr << "[ki] Gespraech fehlgeschlagen: " << tile_compile::ki::entferne_keys(e.what()) << std::endl;
                ctx->sende({{"typ", "fehler"}, {"code", "INTERNAL"}, {"meldung", "Die Antwort ist unerwartet fehlgeschlagen."}});
                ctx->sende({{"typ", "fertig"}, {"grund", "fehler"}});
            }
            ctx->laeuft.store(false);
        });
    })
    .onclose([](crow::websocket::connection& conn, const std::string&) {
        auto* holder = static_cast<std::shared_ptr<KiWsContext>*>(conn.userdata());
        if (!holder) return;
        auto ctx = *holder;
        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->offen = false;
            ctx->conn = nullptr;
        }
        // Schliessen wirkt wie `abbruch`. Die Antwort endet von selbst; sie haelt den Kontext,
        // und nach `offen = false` fasst sie die Verbindung nicht mehr an.
        ctx->abbruch.store(true);
        if (ctx->worker.joinable()) ctx->worker.detach();
        delete holder;
        conn.userdata(nullptr);
    });
}

}  // namespace tile_compile::routes
