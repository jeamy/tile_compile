#include "services/werkzeuge/werkzeug_register.hpp"

#include "services/ki/ki_ereignis_speicher.hpp"
#include "services/pi/pi_storage_paths.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>

namespace tile_compile::werkzeuge {

using nlohmann::json;
using tile_compile::ki::KiModus;

WerkzeugErgebnis WerkzeugErgebnis::fehler(std::string code, std::string meldung, json details) {
    WerkzeugErgebnis out;
    out.ok = false;
    out.code = std::move(code);
    out.meldung = std::move(meldung);
    out.details = std::move(details);
    return out;
}

std::string url_kodiert(const std::string& text) {
    std::string out;
    out.reserve(text.size() * 3);
    for (unsigned char ch : text) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '~') {
            out.push_back(static_cast<char>(ch));
        } else {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%%%02X", ch);
            out += buf;
        }
    }
    return out;
}

InterneAntwort rufe_route(CrowApp& app, const std::string& methode, const std::string& pfad,
                          const std::vector<std::pair<std::string, std::string>>& query, const std::string& body) {
    std::string raw_url = pfad;
    for (std::size_t i = 0; i < query.size(); ++i) {
        raw_url += (i == 0 ? "?" : "&") + url_kodiert(query[i].first) + "=" + url_kodiert(query[i].second);
    }
    crow::request req;
    req.method = methode == "POST" ? crow::HTTPMethod::Post : crow::HTTPMethod::Get;
    req.url = pfad;
    req.raw_url = raw_url;
    req.url_params = crow::query_string(raw_url);
    req.body = body;
    // Ohne Origin: Der Aufruf kommt aus dem Backend selbst, nicht von einer Seite.
    req.remote_ip_address = "127.0.0.1";
    if (!body.empty()) req.add_header("Content-Type", "application/json");

    crow::response res;
    app.handle_full(req, res);
    InterneAntwort out;
    out.status = res.code;
    out.body = res.body;
    out.content_type = res.get_header_value("Content-Type");
    out.diagnose = res.get_header_value("X-HMS-Diagnostics");
    return out;
}

namespace {

bool typ_passt(const std::string& typ, const json& wert) {
    if (typ == "object") return wert.is_object();
    if (typ == "array") return wert.is_array();
    if (typ == "string") return wert.is_string();
    if (typ == "boolean") return wert.is_boolean();
    if (typ == "integer") return wert.is_number_integer();
    if (typ == "number") return wert.is_number();
    if (typ == "null") return wert.is_null();
    return true;
}

}  // namespace

std::string pruefe_schema(const json& schema, const json& wert, const std::string& pfad) {
    const std::string hier = pfad.empty() ? "Eingabe" : pfad;
    if (!schema.is_object()) return "";
    if (schema.contains("type") && schema["type"].is_string() && !typ_passt(schema["type"].get<std::string>(), wert))
        return hier + ": erwartet " + schema["type"].get<std::string>();
    if (schema.contains("enum") && schema["enum"].is_array()) {
        bool found = false;
        for (const auto& option : schema["enum"]) found = found || option == wert;
        if (!found) return hier + ": Wert nicht erlaubt";
    }
    if (wert.is_number()) {
        if (schema.contains("minimum") && wert.get<double>() < schema["minimum"].get<double>())
            return hier + ": kleiner als " + schema["minimum"].dump();
        if (schema.contains("maximum") && wert.get<double>() > schema["maximum"].get<double>())
            return hier + ": groesser als " + schema["maximum"].dump();
    }
    if (wert.is_string() && schema.contains("maxLength") &&
        wert.get<std::string>().size() > schema["maxLength"].get<std::size_t>())
        return hier + ": zu lang";
    if (wert.is_object()) {
        const json props = schema.value("properties", json::object());
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto& key : schema["required"])
                if (!wert.contains(key.get<std::string>())) return hier + ": Feld '" + key.get<std::string>() + "' fehlt";
        }
        const bool strict = schema.contains("additionalProperties") && schema["additionalProperties"] == false;
        for (auto it = wert.begin(); it != wert.end(); ++it) {
            if (props.contains(it.key())) {
                const std::string sub = pruefe_schema(props[it.key()], it.value(), (pfad.empty() ? "" : pfad + ".") + it.key());
                if (!sub.empty()) return sub;
            } else if (strict) {
                return hier + ": unbekanntes Feld '" + it.key() + "'";
            }
        }
    }
    if (wert.is_array() && schema.contains("items")) {
        std::size_t index = 0;
        for (const auto& item : wert) {
            const std::string sub = pruefe_schema(schema["items"], item, hier + "[" + std::to_string(index++) + "]");
            if (!sub.empty()) return sub;
        }
    }
    return "";
}

json ergebnis_json(const std::string& werkzeug, WerkzeugErgebnis& ergebnis) {
    if (!ergebnis.ok) {
        return {{"ok", false}, {"werkzeug", werkzeug}, {"code", ergebnis.code}, {"meldung", ergebnis.meldung},
                {"details", ergebnis.details}};
    }
    json out = {{"ok", true}, {"werkzeug", werkzeug}, {"ergebnis", ergebnis.ergebnis},
                {"gekuerzt", ergebnis.gekuerzt}, {"weiter", ergebnis.weiter}};
    const std::string text = out.dump(-1, ' ', false, json::error_handler_t::replace);
    if (text.size() <= kMaxAntwortZeichen) return out;
    // Das Werkzeug hat selbst nicht genug geblaettert: Der Inhalt wird als Text abgeschnitten.
    // Kein gueltiges JSON mehr im Feld, aber die Antwort bleibt eines und sagt, dass etwas fehlt.
    const std::string inhalt = ergebnis.ergebnis.dump(-1, ' ', false, json::error_handler_t::replace);
    ergebnis.gekuerzt = true;
    // Als JSON-Text waechst der Ausschnitt durch das Escapen wieder; deshalb wird verkleinert,
    // bis die ganze Antwort passt.
    std::size_t cut = std::min(inhalt.size(), kMaxAntwortZeichen - 512);
    for (;;) {
        while (cut > 0 && (static_cast<unsigned char>(inhalt[cut]) & 0xC0) == 0x80) --cut;
        json gekuerzt = {{"ok", true}, {"werkzeug", werkzeug},
                         {"ergebnis", {{"abgeschnitten", inhalt.substr(0, cut)}, {"zeichen_gesamt", inhalt.size()}}},
                         {"gekuerzt", true}, {"weiter", ergebnis.weiter}};
        if (cut == 0 || gekuerzt.dump(-1, ' ', false, json::error_handler_t::replace).size() <= kMaxAntwortZeichen)
            return gekuerzt;
        cut = cut * 9 / 10;
    }
}

const std::vector<Werkzeug>& WerkzeugRegister::alle() {
    static const std::vector<Werkzeug> werkzeuge = [] {
        std::vector<Werkzeug> alle = lesewerkzeuge();
        for (auto& w : schreibwerkzeuge()) alle.push_back(std::move(w));
        return alle;
    }();
    return werkzeuge;
}

const Werkzeug* WerkzeugRegister::finde(const std::string& name) {
    for (const auto& werkzeug : alle())
        if (werkzeug.name == name) return &werkzeug;
    return nullptr;
}

std::vector<const Werkzeug*> WerkzeugRegister::sichtbar(KiModus modus, const std::string& weg) {
    std::vector<const Werkzeug*> out;
    if (modus == KiModus::aus) return out;
    for (const auto& werkzeug : alle()) {
        if (werkzeug.art == "schreiben" && modus != KiModus::schreiben) continue;
        if (std::find(werkzeug.wege.begin(), werkzeug.wege.end(), weg) == werkzeug.wege.end()) continue;
        out.push_back(&werkzeug);
    }
    return out;
}

WerkzeugErgebnis WerkzeugRegister::rufe(const WerkzeugKontext& kontext, const std::string& name, const json& eingabe) {
    const auto start = std::chrono::steady_clock::now();
    const Werkzeug* werkzeug = finde(name);
    WerkzeugErgebnis ergebnis;
    const KiModus modus = tile_compile::ki::aktueller_modus();
    if (modus == KiModus::aus) {
        ergebnis = WerkzeugErgebnis::fehler("KI_AUS", "Die KI ist ausgeschaltet.");
    } else if (!werkzeug ||
               std::find(werkzeug->wege.begin(), werkzeug->wege.end(), kontext.weg) == werkzeug->wege.end()) {
        ergebnis = WerkzeugErgebnis::fehler("UNKNOWN_TOOL", "Unbekanntes Werkzeug: " + name);
    } else if (werkzeug->art == "schreiben" && modus != KiModus::schreiben) {
        ergebnis = WerkzeugErgebnis::fehler("READ_ONLY", "Der Modus erlaubt nur Lesen.");
    } else {
        const std::string verletzung = pruefe_schema(werkzeug->eingabe_schema, eingabe);
        if (!verletzung.empty()) {
            ergebnis = WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", verletzung);
        } else {
            try {
                ergebnis = werkzeug->ausfuehren(kontext, eingabe);
            } catch (const std::exception& e) {
                // Die Meldung der Ausnahme geht nicht an den Aufrufer: Sie kann Pfade enthalten.
                std::cerr << "[werkzeuge] " << name << " fehlgeschlagen: " << e.what() << std::endl;
                ergebnis = WerkzeugErgebnis::fehler("INTERNAL", "Das Werkzeug ist unerwartet fehlgeschlagen.");
            }
        }
    }

    tile_compile::ki::WerkzeugEreignis ereignis;
    ereignis.weg = kontext.weg == "ki" ? "ki" : "mcp";
    ereignis.werkzeug = name.substr(0, 128);
    ereignis.art = werkzeug ? werkzeug->art : "lesen";
    ereignis.run_uid = ergebnis.run_uid;
    ereignis.gespraech_id = kontext.gespraech_id;
    ereignis.aufruf_id = kontext.aufruf_id;
    ereignis.preview_id = ergebnis.preview_id;
    ereignis.eingabe = eingabe;
    ereignis.ergebnis_code = ergebnis.ok ? "OK" : ergebnis.code;
    ereignis.dauer_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    ereignis.akteur = kontext.akteur.empty() ? "unbekannt" : kontext.akteur.substr(0, 200);
    try {
        tile_compile::ki::KiEreignisSpeicher(tile_compile::pi::pi_storage_dir(kontext.state)).protokolliere(ereignis);
    } catch (const std::exception& e) {
        // Ohne Protokoll kein Ergebnis: Ein Aufruf, der nicht festgehalten werden kann, gilt als gescheitert.
        std::cerr << "[werkzeuge] Protokoll fehlgeschlagen: " << e.what() << std::endl;
        return WerkzeugErgebnis::fehler("INTERNAL", "Der Aufruf konnte nicht protokolliert werden.");
    }
    return ergebnis;
}

}  // namespace tile_compile::werkzeuge
