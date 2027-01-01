#include "routes/ki_routes.hpp"

#include "routes/access_routes.hpp"
#include "routes/route_utils.hpp"
#include "services/ki/ki_altbestand.hpp"
#include "services/ki/ki_bezug.hpp"
#include "services/ki/ki_einstellungen.hpp"
#include "services/ki/ki_gespraech.hpp"
#include "services/ki/ki_modus.hpp"
#include "services/ki/ki_verbrauch.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include "services/werkzeuge/schreibwerkzeuge.hpp"

#include <algorithm>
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
    std::string geraet;                 // das gekoppelte Geraet am anderen Ende; leer = eigener Rechner

    /// Beendet die Verbindung, z. B. nach dem Widerruf des Geraets.
    void beende() {
        abbruch.store(true);
        std::lock_guard<std::mutex> lock(mutex);
        if (offen && conn) conn->close("access ended");
        offen = false;
    }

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

/// Darf das Geraet am anderen Ende die KI noch benutzen?
bool darf_noch(const AppState& state, const KiWsContext& ctx) {
    if (ctx.geraet.empty()) return true;
    const auto geraet = state.access.device(ctx.geraet);
    return geraet && geraet->ki;
}

/// Die offenen Verbindungen gekoppelter Geraete, damit ein Widerruf sie sofort beendet.
struct KiVerbindungen {
    std::mutex mutex;
    std::vector<std::weak_ptr<KiWsContext>> liste;
};
KiVerbindungen& ki_verbindungen() {
    static KiVerbindungen alle;
    return alle;
}

/// HTTP-Status zu einem Fehlercode des Bezugs.
int bezug_status(const std::string& code) {
    if (code == "INVALID_ARGUMENTS") return 400;
    if (code == "BEZUG_VERALTET") return 409;
    if (code == "BEZUG_ABGELAUFEN") return 410;
    if (code == "INTERNAL") return 500;
    return 404;
}

}  // namespace

crow::response ki_api(const std::shared_ptr<AppState>& state, CrowApp& app, const tile_compile::ki::GrenzKonfig& grenze,
                      const crow::request& req, const std::string& pfad) {
    namespace ki = tile_compile::ki;
    const bool get = req.method == crow::HTTPMethod::Get;
    const bool put = req.method == crow::HTTPMethod::Put;
    const bool post = req.method == crow::HTTPMethod::Post;
    const bool del = req.method == crow::HTTPMethod::Delete;

    if (pfad == "altbestand" && get) return json_resp(ki::altbestand_bericht());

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

    if (pfad == "modelle") {
        if (!post) return methode_falsch("POST");
        if (ki::aktueller_modus() == ki::KiModus::aus) return fehler(409, "KI_AUS", "Die KI ist ausgeschaltet.");
        const json eingabe = json::parse(req.body, nullptr, false);
        if (!eingabe.is_object() || !eingabe.contains("angebot") || !eingabe["angebot"].is_string())
            return fehler(400, "INVALID_ARGUMENTS", "Erwartet wird {\"angebot\": \"…\"}.");
        try {
            return json_resp(ki::liste_modelle(eingabe["angebot"].get<std::string>()));
        } catch (const std::exception& e) {
            std::cerr << "[ki] Modell-Liste fehlgeschlagen: " << ki::entferne_keys(e.what()) << std::endl;
            return fehler(500, "INTERNAL", "Die Modell-Liste ist unerwartet fehlgeschlagen.");
        }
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

    if (pfad == "gespraeche") {
        if (!get) return methode_falsch("GET");
        std::size_t ab = 0, anzahl = 50;
        try { if (req.url_params.get("ab")) ab = static_cast<std::size_t>(std::stoul(req.url_params.get("ab"))); } catch (...) {}
        try { if (req.url_params.get("anzahl")) anzahl = static_cast<std::size_t>(std::stoul(req.url_params.get("anzahl"))); } catch (...) {}
        anzahl = std::min<std::size_t>(std::max<std::size_t>(anzahl, 1), 200);
        return json_resp(ki::liste_gespraeche(state, req.url_params.get("suche") ? req.url_params.get("suche") : "", ab, anzahl));
    }

    if (pfad.rfind("gespraeche/", 0) == 0) {
        const std::string id = pfad.substr(11);
        if (get) {
            const json gespraech = ki::lade_gespraech(state, id);
            if (gespraech.is_null()) return fehler(404, "GESPRAECH_UNBEKANNT", "Dieses Gespräch gibt es nicht.");
            return json_resp(gespraech);
        }
        if (!del) return methode_falsch("GET, DELETE");
        const std::string code = ki::loesche_gespraech(state, id);
        if (code == "GESPRAECH_BESCHAEFTIGT") return fehler(409, code, "Dieses Gespräch antwortet gerade.");
        if (!code.empty()) return fehler(404, code, "Dieses Gespräch gibt es nicht.");
        return crow::response(204);
    }

    if (pfad == "bezug") {
        if (!post) return methode_falsch("POST");
        // Der Bezug braucht kein Modell, aber er gehoert zur KI: Im Modus `aus` gibt es ihn nicht.
        if (ki::aktueller_modus() == ki::KiModus::aus) return fehler(409, "KI_AUS", "Die KI ist ausgeschaltet.");
        const json eingabe = json::parse(req.body, nullptr, false);
        if (!eingabe.is_object() || !eingabe.contains("form") || !eingabe["form"].is_string())
            return fehler(400, "INVALID_ARGUMENTS", "Erwartet wird {\"form\": \"<art>:<ziel>\"}.");
        auto text = [&](const char* feld) {
            return eingabe.contains(feld) && eingabe[feld].is_string() ? eingabe[feld].get<std::string>() : std::string();
        };
        try {
            const auto ergebnis = ki::lege_bezug_an(state, app, text("gespraech_id"), text("form"),
                                                    eingabe.contains("entwurf") ? eingabe["entwurf"] : json(nullptr), text("auswahl"),
                                                    text("sprache") == "en" ? "en" : "de");
            if (!ergebnis.ok()) return fehler(bezug_status(ergebnis.code), ergebnis.code, ergebnis.meldung);
            return json_resp(ergebnis.daten);
        } catch (const std::exception& e) {
            std::cerr << "[ki] Bezug fehlgeschlagen: " << ki::entferne_keys(e.what()) << std::endl;
            return fehler(500, "INTERNAL", "Der Bezug lässt sich nicht auflösen.");
        }
    }

    if (pfad.rfind("bezug/", 0) == 0) {
        const std::string rest = pfad.substr(6);
        const std::string ende = "/freigabe";
        if (rest.size() <= ende.size() || rest.compare(rest.size() - ende.size(), ende.size(), ende) != 0)
            return fehler(404, "NOT_FOUND", "Not Found");
        if (!post) return methode_falsch("POST");
        if (ki::aktueller_modus() == ki::KiModus::aus) return fehler(409, "KI_AUS", "Die KI ist ausgeschaltet.");
        const auto ergebnis = ki::gib_bezug_frei(state, rest.substr(0, rest.size() - ende.size()));
        if (!ergebnis.ok()) return fehler(bezug_status(ergebnis.code), ergebnis.code, ergebnis.meldung);
        return json_resp(ergebnis.daten);
    }

    if (pfad.rfind("karten/", 0) == 0) {
        // Karten der eingebauten KI (Vertrag 6.2): Die Person bestaetigt oder verwirft; das Modell kann es nicht.
        namespace wz = tile_compile::werkzeuge;
        const std::string rest = pfad.substr(7);
        const auto strich = rest.find('/');
        const std::string karte_id = rest.substr(0, strich);
        const std::string aktion = strich == std::string::npos ? std::string() : rest.substr(strich + 1);
        auto antwort = [&](const wz::KartenAntwort& a) {
            if (a.status == 204) return crow::response(204);
            if (!a.code.empty()) {
                crow::response r = fehler(a.status, a.code, a.meldung);
                if (a.daten.is_object() && !a.daten.empty()) {
                    json body = json::parse(r.body, nullptr, false);
                    if (body.is_object() && body.contains("error") && body["error"].is_object()) {
                        body["error"]["details"] = a.daten;
                        r.body = body.dump(-1, ' ', false, json::error_handler_t::replace);
                    }
                }
                return r;
            }
            return json_resp(a.daten);
        };
        if (ki::aktueller_modus() == ki::KiModus::aus) return fehler(409, "KI_AUS", "Die KI ist ausgeschaltet.");
        if (aktion.empty()) {
            if (!get) return methode_falsch("GET");
            return antwort(wz::karte_lesen(state, karte_id));
        }
        if (aktion != "anwenden" && aktion != "verwerfen") return fehler(404, "NOT_FOUND", "Not Found");
        if (!post) return methode_falsch("POST");
        if (aktion == "verwerfen") return antwort(wz::karte_verwerfen(state, app, karte_id));
        const json eingabe = json::parse(req.body, nullptr, false);
        const std::string einmal_id = eingabe.is_object() && eingabe.contains("einmal_id") && eingabe["einmal_id"].is_string()
                                          ? eingabe["einmal_id"].get<std::string>() : std::string();
        return antwort(wz::karte_anwenden(state, app, karte_id, einmal_id));
    }

    return fehler(404, "NOT_FOUND", "Not Found");
}

void register_ki_ws(CrowApp& app, std::shared_ptr<AppState> state, const tile_compile::ki::GrenzKonfig& grenze) {
    state->access.on_change([state = std::weak_ptr<AppState>(state)]() {
        const auto lebt = state.lock();
        if (!lebt) return;
        std::vector<std::shared_ptr<KiWsContext>> beenden;
        {
            auto& alle = ki_verbindungen();
            std::lock_guard<std::mutex> lock(alle.mutex);
            for (const auto& eintrag : alle.liste)
                if (auto ctx = eintrag.lock(); ctx && !darf_noch(*lebt, *ctx)) beenden.push_back(std::move(ctx));
        }
        for (const auto& ctx : beenden) ctx->beende();
    });

    CROW_WEBSOCKET_ROUTE(app, "/ws/ki")
    .onaccept([state, grenze](const crow::request& req, void** userdata) -> bool {
        // Reihenfolge nach Vertrag 3.1: Modus, lokale Grenze, Host, Origin. Ablehnen heisst: kein Upgrade.
        if (tile_compile::ki::aktueller_modus() == tile_compile::ki::KiModus::aus) return false;
        const auto caller = channel_caller(state, req);
        if (!caller || ki_grenze_status(state, grenze, req, false) != 0) return false;
        auto ctx = std::make_shared<KiWsContext>();
        ctx->geraet = caller->device_id;
        if (!ctx->geraet.empty()) {
            auto& alle = ki_verbindungen();
            std::lock_guard<std::mutex> lock(alle.mutex);
            std::erase_if(alle.liste, [](const auto& eintrag) { return eintrag.expired(); });
            alle.liste.push_back(ctx);
        }
        *userdata = new std::shared_ptr<KiWsContext>(ctx);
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
        if (!darf_noch(*state, *ctx)) return ctx->beende();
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
        frage.bezug_id = text("bezug_id");
        if (!text("bereich").empty()) frage.bereich = text("bereich");
        frage.sitzung = text("sitzung");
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
