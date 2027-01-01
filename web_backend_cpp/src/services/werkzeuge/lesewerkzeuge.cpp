// Lesewerkzeuge (docs/api/ki_mcp_contract_de.md, Abschnitt 4.4).
//
// Jedes Werkzeug ruft die Route, die auch die GUI benutzt, und reicht deren Inhalt weiter.
// Eigene Logik gibt es nur fuer das, was eine Route nicht kann: nach Pfad auswaehlen, blaettern,
// kuerzen, ein Bild verkleinern.

#include "routes/route_utils.hpp"
#include "services/ki/ki_bezug.hpp"
#include "services/werkzeuge/werkzeug_bau.hpp"
#include "services/werkzeuge/werkzeug_register.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace tile_compile::werkzeuge {

using nlohmann::json;
using tile_compile::routes::parse_yaml_text;
using tile_compile::routes::yaml_dump;

namespace {

/// Ruft ein Werkzeug des bisherigen PI-Registers ueber dessen Route.
WerkzeugErgebnis pi_werkzeug(const WerkzeugKontext& k, const std::string& name, const json& input) {
    const auto antwort = rufe_route(*k.app, "POST", "/api/pi/tools/call", {}, json({{"name", name}, {"input", input}}).dump());
    const json body = antwort.json();
    if (body.is_object() && body.value("ok", false)) {
        WerkzeugErgebnis out;
        out.ergebnis = body.value("result", json::object());
        return out;
    }
    if (body.is_object() && body.contains("error") && body["error"].is_object()) {
        std::string code = body["error"].value("code", std::string("NOT_FOUND"));
        return WerkzeugErgebnis::fehler(code, body["error"].value("message", std::string("Werkzeug fehlgeschlagen")));
    }
    return aus_route(antwort);
}

std::size_t ab_wert(const json& eingabe) {
    if (!eingabe.contains("ab")) return 0;
    try {
        const long long value = std::stoll(eingabe["ab"].get<std::string>());
        return value < 0 ? 0 : static_cast<std::size_t>(value);
    } catch (...) {
        return 0;
    }
}

/// Schneidet ein Array auf [ab, ab+anzahl) zu und setzt `weiter`, wenn danach noch etwas kommt.
void blaettere(json& array, std::size_t ab, std::size_t anzahl, WerkzeugErgebnis& out) {
    if (!array.is_array()) return;
    const std::size_t total = array.size();
    json page = json::array();
    for (std::size_t i = ab; i < total && i < ab + anzahl; ++i) page.push_back(std::move(array[i]));
    array = std::move(page);
    if (ab + anzahl < total) {
        out.weiter = std::to_string(ab + anzahl);
        out.gekuerzt = true;
    }
}

/// Blaettert jedes Array der obersten Ebene, das laenger als eine Seite ist.
void blaettere_felder(json& objekt, std::size_t ab, std::size_t anzahl, WerkzeugErgebnis& out) {
    if (!objekt.is_object()) return;
    for (auto it = objekt.begin(); it != objekt.end(); ++it) {
        if (it.value().is_array() && (ab > 0 || it.value().size() > anzahl)) blaettere(it.value(), ab, anzahl, out);
    }
}

std::string lauf_pfad(const json& eingabe, const std::string& rest) {
    return "/api/runs/" + url_kodiert(eingabe.value("lauf", std::string())) + rest;
}

std::vector<std::string> pfad_teile(const std::string& pfad) {
    std::vector<std::string> parts;
    std::stringstream stream(pfad);
    std::string part;
    while (std::getline(stream, part, '.'))
        if (!part.empty()) parts.push_back(part);
    return parts;
}

const json* waehle(const json& wurzel, const std::vector<std::string>& teile) {
    const json* node = &wurzel;
    for (const auto& teil : teile) {
        if (!node->is_object() || !node->contains(teil)) return nullptr;
        node = &(*node)[teil];
    }
    return node;
}

std::string klein(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return text;
}

// ---- tc_status ---------------------------------------------------------------------------------

WerkzeugErgebnis tc_status(const WerkzeugKontext& k, const json&) {
    WerkzeugErgebnis out;
    const auto app_state = rufe_route(*k.app, "GET", "/api/app/state");
    const auto guardrails = rufe_route(*k.app, "GET", "/api/guardrails");
    if (app_state.status != 200) return aus_route(app_state);
    out.ergebnis = {{"modus", tile_compile::ki::modus_name(tile_compile::ki::aktueller_modus())},
                    {"app", app_state.json()},
                    {"guardrails", guardrails.status == 200 ? guardrails.json() : json(nullptr)}};
    return out;
}

// ---- tc_kontext --------------------------------------------------------------------------------

WerkzeugErgebnis tc_kontext(const WerkzeugKontext& k, const json& eingabe) {
    const std::string bezug_id = eingabe.value("bezug_id", std::string());
    // Weg `mcp`: nur ein ausdruecklich freigegebener Bezug. Weg `ki`: nur der des eigenen Gespraechs.
    if (k.weg == "mcp" && bezug_id.empty()) return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'bezug_id' fehlt");
    const auto bezug = k.weg == "mcp" ? tile_compile::ki::lies_freigegebenen_bezug(k.state, *k.app, bezug_id)
                                      : tile_compile::ki::lies_bezug(k.state, *k.app, k.gespraech_id, bezug_id);
    if (!bezug.ok()) return WerkzeugErgebnis::fehler(bezug.code, bezug.meldung);
    WerkzeugErgebnis out;
    out.ergebnis = bezug.daten;
    // Die Kennung des Gespraechs geht nicht an einen fremden Client.
    if (k.weg == "mcp") out.ergebnis.erase("gespraech_id");
    return out;
}

// ---- tc_scan -----------------------------------------------------------------------------------

/// Warum es keine Kennzahlen je Frame gibt. Ein Scan liest nur die Kopfdaten; die Kennzahlen brauchen jedes Bild ganz und
/// alle Kerne, daher stoesst sie niemand von selbst an.
WerkzeugErgebnis keine_metriken(const WerkzeugKontext& k) {
    const auto auftraege = rufe_route(*k.app, "GET", "/api/jobs").json();
    if (auftraege.is_object() && auftraege.contains("items") && auftraege["items"].is_array()) {
        for (const auto& auftrag : auftraege["items"]) {
            const std::string stand = auftrag.value("state", std::string());
            if (auftrag.value("type", std::string()) == "scan-metrics" && (stand == "running" || stand == "pending"))
                return WerkzeugErgebnis::fehler("NO_SCAN_METRICS", "Die Kennzahlen je Frame werden gerade berechnet, es gibt noch kein Ergebnis.");
        }
    }
    return WerkzeugErgebnis::fehler("NO_SCAN_METRICS",
        "Kennzahlen je Frame (FWHM, Sterne, Hintergrund, Rauschen) sind nicht berechnet. Ein Scan liest nur die Kopfdaten; "
        "die Berechnung liest jedes Bild ganz und lastet alle Kerne aus. Keine Oberflaeche bietet sie an: Die Person startet "
        "sie am Backend mit POST /api/scan/metrics, ohne Inhalt gilt der Ordner des letzten Scans. Danach liefert dieser Teil sie.");
}

WerkzeugErgebnis tc_scan(const WerkzeugKontext& k, const json& eingabe) {
    const std::string teil = eingabe.value("teil", std::string("uebersicht"));
    const std::string pfad = teil == "qualitaet" ? "/api/scan/quality"
                           : teil == "metriken" ? "/api/scan/metrics/latest" : "/api/scan/latest";
    auto out = aus_route(rufe_route(*k.app, "GET", pfad));
    if (!out.ok) return out;
    // Ohne Scan antworten die Routen mit 200 und einem leeren bzw. verneinenden Inhalt.
    const bool leer = out.ergebnis.is_null() || (out.ergebnis.is_object() && out.ergebnis.empty()) ||
                      (teil == "metriken" && out.ergebnis.is_object() && out.ergebnis.value("ok", true) == false) ||
                      (teil == "uebersicht" && out.ergebnis.is_object() && !out.ergebnis.value("has_scan", true));
    const json scan = teil == "metriken" ? rufe_route(*k.app, "GET", "/api/scan/latest").json() : json::object();
    if (leer) {
        if (teil == "metriken" && scan.is_object() && scan.value("has_scan", false)) return keine_metriken(k);
        return WerkzeugErgebnis::fehler("NO_SCAN", "Es liegt kein Scan vor.");
    }
    if (teil == "metriken" && scan.is_object() && scan.value("has_scan", false)) {
        const std::string gemessen = out.ergebnis.value("input_path", std::string());
        const std::string gescannt = scan.value("input_path", std::string());
        if (gemessen != gescannt)
            out.ergebnis["hinweis"] = "Diese Kennzahlen gehoeren zu " + gemessen + ", nicht zum letzten Scan von " + gescannt + ".";
    }
    blaettere_felder(out.ergebnis, ab_wert(eingabe), static_cast<std::size_t>(eingabe.value("anzahl", 50)), out);
    return out;
}

// ---- tc_config_lesen ---------------------------------------------------------------------------

/// Die Config als YAML-Text und als JSON-Baum, aus der aktuellen Datei oder aus den Vorgaben.
WerkzeugErgebnis lade_config(const WerkzeugKontext& k, const std::string& quelle, json& baum, std::string& yaml,
                             std::string& sha) {
    if (quelle == "vorgabe") {
        const auto antwort = rufe_route(*k.app, "GET", "/api/config/defaults");
        auto out = aus_route(antwort);
        if (!out.ok) return out;
        // dump-default-config liefert {"yaml": ...} oder direkt den Baum.
        if (out.ergebnis.contains("yaml") && out.ergebnis["yaml"].is_string()) {
            yaml = out.ergebnis["yaml"].get<std::string>();
            baum = parse_yaml_text(yaml).value_or(json::object());
        } else {
            baum = out.ergebnis.contains("config") && out.ergebnis["config"].is_object() ? out.ergebnis["config"] : out.ergebnis;
            yaml = yaml_dump(baum);
        }
        return out;
    }
    auto out = aus_route(rufe_route(*k.app, "GET", "/api/config/current"));
    if (!out.ok) return out;
    yaml = out.ergebnis.value("config", std::string());
    sha = out.ergebnis.value("source_sha256", std::string());
    baum = parse_yaml_text(yaml).value_or(json::object());
    return out;
}

WerkzeugErgebnis tc_config_lesen(const WerkzeugKontext& k, const json& eingabe) {
    const std::string quelle = eingabe.value("quelle", std::string("aktuell"));
    json baum;
    std::string yaml, sha;
    auto geladen = lade_config(k, quelle, baum, yaml, sha);
    if (!geladen.ok) return geladen;
    WerkzeugErgebnis out;
    out.ergebnis = {{"quelle", quelle}};
    if (!sha.empty()) out.ergebnis["config_sha256"] = sha;
    const std::string pfad = eingabe.value("pfad", std::string());
    if (pfad.empty()) {
        out.ergebnis["yaml"] = yaml;
        return out;
    }
    const json* node = waehle(baum, pfad_teile(pfad));
    if (!node) return WerkzeugErgebnis::fehler("CONFIG_PATH_UNKNOWN", "Diesen Pfad gibt es in der Config nicht: " + pfad);
    out.ergebnis["pfad"] = pfad;
    out.ergebnis["wert"] = *node;
    return out;
}

// ---- tc_config_pruefen -------------------------------------------------------------------------

WerkzeugErgebnis tc_config_pruefen(const WerkzeugKontext& k, const json& eingabe) {
    auto out = aus_route(rufe_route(*k.app, "POST", "/api/config/validate", {}, json({{"yaml", eingabe["yaml"]}}).dump()));
    if (!out.ok) return out;
    const json route = out.ergebnis;
    out.ergebnis = {{"gueltig", route.value("ok", false)},
                    {"fehler", route.value("errors", json::array())},
                    {"warnungen", route.value("warnings", json::array())},
                    {"pfad_hinweise", route.value("path_issues", json::array())}};
    return out;
}

// ---- tc_parameter_erklaeren --------------------------------------------------------------------

/// Ein Text der Oberflaeche zu einem Parameter (`param.<pfad>.<art>` aus i18n/<sprache>.json), "" wenn es keinen gibt.
/// Die Datei wird je Sprache einmal gelesen und bei geaenderter Zeit neu.
std::string parameter_text(const WerkzeugKontext& k, const std::string& sprache, const std::string& pfad, const char* art) {
    static std::mutex schloss;
    static std::map<std::string, std::pair<fs::file_time_type, json>> texte;
    if (!k.state) return "";
    const fs::path datei = k.state->runtime.ui_dir / "i18n" / ((sprache == "en" ? "en" : "de") + std::string(".json"));
    std::error_code ec;
    const auto zeit = fs::last_write_time(datei, ec);
    if (ec) return "";
    std::lock_guard<std::mutex> lock(schloss);
    auto& eintrag = texte[datei.string()];
    if (eintrag.second.is_null() || eintrag.first != zeit) {
        std::ifstream in(datei, std::ios::binary);
        json j = json::parse(in, nullptr, false);
        eintrag = {zeit, j.is_object() ? std::move(j) : json::object()};
    }
    const auto it = eintrag.second.find("param." + pfad + "." + art);
    return it != eintrag.second.end() && it->is_string() ? it->get<std::string>() : std::string();
}

WerkzeugErgebnis tc_parameter_erklaeren(const WerkzeugKontext& k, const json& eingabe) {
    const std::string pfad = eingabe["pfad"].get<std::string>();
    const std::string sprache = eingabe.value("sprache", std::string("de")) == "en" ? "en" : "de";
    const auto antwort = rufe_route(*k.app, "GET", "/api/config/schema");
    const json schema = antwort.json();
    if (antwort.status != 200 || !schema.is_object())
        return WerkzeugErgebnis::fehler("SCHEMA_UNAVAILABLE", "Das Config-Schema ist nicht verfuegbar.");
    const auto teile = pfad_teile(pfad);
    const json* node = &schema;
    for (const auto& teil : teile) {
        if (!node->is_object() || !node->contains("properties") || !(*node)["properties"].contains(teil))
            return WerkzeugErgebnis::fehler("CONFIG_PATH_UNKNOWN", "Diesen Parameter gibt es nicht: " + pfad);
        node = &(*node)["properties"][teil];
    }
    WerkzeugErgebnis out;
    json beschreibung = json::object();
    for (auto it = node->begin(); it != node->end(); ++it)
        if (it.key() != "properties") beschreibung[it.key()] = it.value();
    json unterpfade = json::array();
    if (node->contains("properties") && (*node)["properties"].is_object())
        for (auto it = (*node)["properties"].begin(); it != (*node)["properties"].end(); ++it) unterpfade.push_back(it.key());
    out.ergebnis = {{"pfad", pfad}, {"schema", beschreibung}, {"unterpfade", unterpfade},
                    {"hilfe", node->value("description", std::string())}};
    // Die Hilfetexte der Oberflaeche in der gewuenschten Sprache; ohne sie bleibt die Beschreibung des Schemas.
    const std::string kurz = parameter_text(k, sprache, pfad, "short_help");
    const std::string lang = parameter_text(k, sprache, pfad, "explain");
    const std::string name = parameter_text(k, sprache, pfad, "label");
    if (!kurz.empty()) out.ergebnis["hilfe"] = kurz;
    if (!lang.empty()) out.ergebnis["erklaerung"] = lang;
    if (!name.empty()) out.ergebnis["name"] = name;
    if (node->contains("default")) out.ergebnis["vorgabe"] = (*node)["default"];
    json baum;
    std::string yaml, sha;
    if (lade_config(k, "aktuell", baum, yaml, sha).ok) {
        const json* wert = waehle(baum, teile);
        // Ein Teilbaum wuerde die Antwort aufblaehen; dafuer gibt es tc_config_lesen.
        if (wert && !wert->is_object()) out.ergebnis["aktuell"] = *wert;
        out.ergebnis["in_config_gesetzt"] = wert != nullptr;
    }
    return out;
}

// ---- Laeufe ------------------------------------------------------------------------------------

WerkzeugErgebnis tc_laeufe(const WerkzeugKontext& k, const json& eingabe) {
    auto out = aus_route(rufe_route(*k.app, "GET", "/api/runs"));
    if (!out.ok) return out;
    const std::string status = eingabe.value("status", std::string());
    if (!status.empty() && out.ergebnis.contains("items") && out.ergebnis["items"].is_array()) {
        json filtered = json::array();
        for (auto& item : out.ergebnis["items"])
            if (item.value("status", std::string()) == status) filtered.push_back(std::move(item));
        out.ergebnis["items"] = std::move(filtered);
        out.ergebnis["total"] = out.ergebnis["items"].size();
    }
    if (out.ergebnis.contains("items"))
        blaettere(out.ergebnis["items"], ab_wert(eingabe), static_cast<std::size_t>(eingabe.value("anzahl", 20)), out);
    return out;
}

/// Die Ereignisliste eines Laufstatus gehoert ins Log-Werkzeug; hier bleiben die letzten 20.
void letzte_ereignisse(json& status, WerkzeugErgebnis& out) {
    if (!status.is_object() || !status.contains("events") || !status["events"].is_array() || status["events"].size() <= 20) return;
    json& events = status["events"];
    json letzte = json::array();
    for (std::size_t i = events.size() - 20; i < events.size(); ++i) letzte.push_back(std::move(events[i]));
    status["events_gesamt"] = events.size();
    events = std::move(letzte);
    out.gekuerzt = true;
}

WerkzeugErgebnis tc_lauf_status(const WerkzeugKontext& k, const json& eingabe) {
    auto out = aus_route(rufe_route(*k.app, "GET", lauf_pfad(eingabe, "/status")), "RUN_NOT_FOUND");
    if (!out.ok) return out;
    letzte_ereignisse(out.ergebnis, out);
    return out;
}

WerkzeugErgebnis tc_lauf_log(const WerkzeugKontext& k, const json& eingabe) {
    const std::string suche = klein(eingabe.value("suche", std::string()));
    const int anzahl = eingabe.value("anzahl", 100);
    const std::size_t ab = ab_wert(eingabe);
    std::vector<std::pair<std::string, std::string>> query;
    const bool vom_ende = eingabe.contains("ende") || (!eingabe.contains("ab") && suche.empty());
    if (vom_ende) query.emplace_back("tail", std::to_string(eingabe.value("ende", anzahl)));
    else if (!suche.empty()) query.emplace_back("tail", "5000");   // gesucht wird im Ende des Logs
    else query.emplace_back("head", std::to_string(ab + static_cast<std::size_t>(anzahl) + 1));
    auto out = aus_route(rufe_route(*k.app, "GET", lauf_pfad(eingabe, "/logs"), query), "RUN_NOT_FOUND");
    if (!out.ok) return out;
    json zeilen = json::array();
    for (const auto& line : out.ergebnis.value("lines", json::array())) {
        if (!line.is_string()) continue;
        std::string text = line.get<std::string>();
        if (!suche.empty() && klein(text).find(suche) == std::string::npos) continue;
        if (text.size() > 2000) text = text.substr(0, 2000) + " …";
        zeilen.push_back(std::move(text));
    }
    const std::string run_dir = out.ergebnis.value("run_dir", std::string());
    out.ergebnis = {{"run_dir", run_dir}, {"vom_ende", vom_ende}};
    if (vom_ende) {
        // Bei einer Suche vom Ende zaehlen die letzten Treffer.
        if (zeilen.size() > static_cast<std::size_t>(anzahl) && !suche.empty()) {
            json letzte = json::array();
            for (std::size_t i = zeilen.size() - static_cast<std::size_t>(anzahl); i < zeilen.size(); ++i) letzte.push_back(zeilen[i]);
            zeilen = std::move(letzte);
            out.gekuerzt = true;
        }
    } else {
        blaettere(zeilen, ab, static_cast<std::size_t>(anzahl), out);
    }
    out.ergebnis["zeilen"] = std::move(zeilen);
    return out;
}

WerkzeugErgebnis tc_lauf_artefakte(const WerkzeugKontext& k, const json& eingabe) {
    return pi_werkzeug(k, "run.artifacts.summary", {{"run_id", eingabe["lauf"]}});
}

WerkzeugErgebnis tc_lauf_report(const WerkzeugKontext& k, const json& eingabe) {
    auto out = pi_werkzeug(k, "run.report.summary", {{"run_id", eingabe["lauf"]}});
    if (out.ok && out.ergebnis.contains("status")) letzte_ereignisse(out.ergebnis["status"], out);
    return out;
}

WerkzeugErgebnis tc_lauf_config(const WerkzeugKontext& k, const json& eingabe) {
    const std::string revision = eingabe.value("revision", std::string());
    if (!revision.empty())
        return aus_route(rufe_route(*k.app, "GET", lauf_pfad(eingabe, "/config-revisions/" + url_kodiert(revision))), "RUN_NOT_FOUND");
    auto out = aus_route(rufe_route(*k.app, "GET", lauf_pfad(eingabe, "/config")), "RUN_NOT_FOUND");
    if (!out.ok) return out;
    const auto revisionen = rufe_route(*k.app, "GET", lauf_pfad(eingabe, "/config-revisions"));
    const json parsed = revisionen.json();
    out.ergebnis["revisionen"] = revisionen.status == 200 && parsed.is_object() ? parsed.value("items", json::array()) : json::array();
    return out;
}

// ---- tc_bild -----------------------------------------------------------------------------------

WerkzeugErgebnis tc_bild(const WerkzeugKontext& k, const json& eingabe) {
    const int kante = eingabe.value("kante", 1024);
    const auto antwort = rufe_route(*k.app, "GET", lauf_pfad(eingabe, "/image-preview"),
                                    {{"path", eingabe["pfad"].get<std::string>()}});
    if (antwort.status != 200) return aus_route(antwort, "RUN_NOT_FOUND");
    const std::vector<unsigned char> bytes(antwort.body.begin(), antwort.body.end());
    cv::Mat bild = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (bild.empty()) return WerkzeugErgebnis::fehler("RENDER_FAILED", "Die Vorschau liess sich nicht lesen.");
    const int quelle_breite = bild.cols, quelle_hoehe = bild.rows;
    const int lang = std::max(bild.cols, bild.rows);
    if (lang > kante) {
        const double faktor = static_cast<double>(kante) / lang;
        cv::resize(bild, bild, cv::Size(std::max(1, static_cast<int>(bild.cols * faktor)),
                                        std::max(1, static_cast<int>(bild.rows * faktor))), 0, 0, cv::INTER_AREA);
    }
    std::vector<unsigned char> jpeg;
    if (!cv::imencode(".jpg", bild, jpeg, {cv::IMWRITE_JPEG_QUALITY, 85}))
        return WerkzeugErgebnis::fehler("RENDER_FAILED", "Das Bild liess sich nicht als JPEG schreiben.");
    WerkzeugErgebnis out;
    out.ergebnis = {{"pfad", eingabe["pfad"]}, {"breite", bild.cols}, {"hoehe", bild.rows},
                    {"quelle_breite", quelle_breite}, {"quelle_hoehe", quelle_hoehe}, {"medientyp", "image/jpeg"}};
    out.bilder.push_back({std::string(jpeg.begin(), jpeg.end()), "image/jpeg"});
    return out;
}

// ---- tc_vorschau_plan --------------------------------------------------------------------------

WerkzeugErgebnis tc_vorschau_plan(const WerkzeugKontext& k, const json& eingabe) {
    const std::string art = eingabe["art"].get<std::string>();
    json input = {{"run_id", eingabe["lauf"]}};
    if (eingabe.contains("yaml")) input["yaml"] = eingabe["yaml"];
    if (art == "resume") {
        if (!eingabe.contains("ab_phase"))
            return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'ab_phase' fehlt");
        input["from_phase"] = eingabe["ab_phase"];
    }
    return pi_werkzeug(k, "preview." + art + ".plan", input);
}

// ---- tc_lernhistorie ---------------------------------------------------------------------------

WerkzeugErgebnis tc_lernhistorie(const WerkzeugKontext& k, const json& eingabe) {
    const std::size_t anzahl = static_cast<std::size_t>(eingabe.value("anzahl", 20));
    const std::size_t ab = ab_wert(eingabe);
    WerkzeugErgebnis out;
    const auto archiv = rufe_route(*k.app, "GET", "/api/pi/run-learning", {{"limit", "500"}});
    const auto memories = rufe_route(*k.app, "GET", "/api/pi/memories", {{"limit", "500"}});
    json laeufe = archiv.status == 200 ? archiv.json().value("items", json::array()) : json::array();
    json eintraege = memories.status == 200 ? memories.json().value("items", json::array()) : json::array();
    const std::string lauf = eingabe.value("lauf", std::string());
    if (!lauf.empty()) {
        auto passt = [&](const json& item) {
            return item.is_object() && (item.value("run_uid", std::string()) == lauf || item.value("run_id", std::string()) == lauf);
        };
        json a = json::array(), m = json::array();
        for (auto& item : laeufe) if (passt(item)) a.push_back(std::move(item));
        for (auto& item : eintraege) if (passt(item)) m.push_back(std::move(item));
        laeufe = std::move(a);
        eintraege = std::move(m);
    }
    blaettere(laeufe, ab, anzahl, out);
    blaettere(eintraege, ab, anzahl, out);
    out.ergebnis = {{"lernarchiv", std::move(laeufe)}, {"memories", std::move(eintraege)}};
    return out;
}

// ---- tc_doku -----------------------------------------------------------------------------------

struct DokuDatei {
    const char* kennung;
    const char* datei;
    const char* sprache;
};

const DokuDatei kDoku[] = {
    // web_v4 ist die Startseite, benutzer das Handbuch der alten Oberflaeche unter /ui/.
    {"web_v4", "web_v4_user_guide_de.md", "de"},          {"web_v4", "web_v4_user_guide_en.md", "en"},
    {"benutzer", "gui3_user_guide_de.md", "de"},          {"benutzer", "gui3_user_guide_en.md", "en"},
    {"parameter", "configuration_reference.md", "de"},     {"parameter", "configuration_reference_en.md", "en"},
    {"beispiele", "configuration_examples_practical_de.md", "de"},
    {"beispiele", "configuration_examples_practical_en.md", "en"},
    {"rohstapel", "raw_stack_gui_de.md", "de"},            {"rohstapel", "raw_stack_gui_en.md", "en"},
};

struct DokuAbschnitt {
    std::string kennung;
    std::string titel;
    std::string text;
};

/// Zerlegt eine Markdown-Datei an Ueberschriften der Ebenen 1 bis 3.
std::vector<DokuAbschnitt> doku_abschnitte(const fs::path& datei, const std::string& kennung) {
    std::vector<DokuAbschnitt> out;
    std::ifstream in(datei);
    if (!in) return out;
    std::string line;
    bool im_code = false;
    while (std::getline(in, line)) {
        if (line.rfind("```", 0) == 0) im_code = !im_code;
        const bool heading = !im_code && (line.rfind("# ", 0) == 0 || line.rfind("## ", 0) == 0 || line.rfind("### ", 0) == 0);
        if (heading || out.empty()) {
            DokuAbschnitt abschnitt;
            abschnitt.kennung = kennung + "#" + std::to_string(out.size());
            abschnitt.titel = heading ? line.substr(line.find(' ') + 1) : std::string("(Anfang)");
            out.push_back(std::move(abschnitt));
        }
        out.back().text += line + "\n";
    }
    return out;
}

WerkzeugErgebnis tc_doku(const WerkzeugKontext& k, const json& eingabe) {
    const std::string sprache = eingabe.value("sprache", std::string("de"));
    const std::string abschnitt = eingabe.value("abschnitt", std::string());
    const std::string thema = klein(eingabe.value("thema", std::string()));
    const fs::path docs = doku_verzeichnis(k.state);
    WerkzeugErgebnis out;
    json treffer = json::array();
    for (const auto& doku : kDoku) {
        if (sprache != doku.sprache) continue;
        for (const auto& teil : doku_abschnitte(docs / doku.datei, doku.kennung)) {
            if (!abschnitt.empty()) {
                if (teil.kennung != abschnitt) continue;
                out.ergebnis = {{"kennung", teil.kennung}, {"titel", teil.titel}, {"text", teil.text}};
                return out;
            }
            if (!thema.empty() && klein(teil.titel).find(thema) == std::string::npos &&
                klein(teil.text).find(thema) == std::string::npos) continue;
            treffer.push_back({{"kennung", teil.kennung}, {"titel", teil.titel}, {"zeichen", teil.text.size()}});
        }
    }
    if (!abschnitt.empty()) return WerkzeugErgebnis::fehler("NOT_FOUND", "Diesen Abschnitt gibt es nicht: " + abschnitt);
    blaettere(treffer, ab_wert(eingabe), 60, out);
    out.ergebnis = {{"abschnitte", std::move(treffer)}};
    return out;
}

}  // namespace

fs::path doku_verzeichnis(const std::shared_ptr<AppState>& state) {
    if (const char* dir = std::getenv("TILE_COMPILE_DOCS_DIR"); dir && *dir) return fs::path(dir);
    const fs::path& projekt = state->runtime.project_root;
    std::error_code ec;
    // Im Checkout und im Docker-Image liegt die Doku unter docs/, in den Paketen neben dem Backend.
    for (const auto& ordner : {projekt / "docs", projekt / "web_backend_cpp" / "docs"})
        if (fs::exists(ordner / kDoku[0].datei, ec)) return ordner;
    return projekt / "docs";
}

json doku_liste(const std::shared_ptr<AppState>& state) {
    const fs::path docs = doku_verzeichnis(state);
    json out = json::array();
    for (const auto& doku : kDoku) {
        const auto teile = doku_abschnitte(docs / doku.datei, doku.kennung);
        if (teile.empty()) continue;
        out.push_back({{"kennung", doku.kennung}, {"sprache", doku.sprache}, {"titel", teile.front().titel}});
    }
    return out;
}

std::optional<std::string> doku_text(const std::shared_ptr<AppState>& state, const std::string& kennung, const std::string& sprache) {
    const fs::path docs = doku_verzeichnis(state);
    const std::string dokument = kennung.substr(0, kennung.find('#'));
    for (const auto& doku : kDoku) {
        if (dokument != doku.kennung || sprache != doku.sprache) continue;
        const auto teile = doku_abschnitte(docs / doku.datei, doku.kennung);
        if (teile.empty()) return std::nullopt;
        if (kennung == dokument) {
            std::string ganz;
            for (const auto& teil : teile) ganz += teil.text;
            return ganz;
        }
        for (const auto& teil : teile)
            if (teil.kennung == kennung) return teil.text;
        return std::nullopt;
    }
    return std::nullopt;
}

std::vector<Werkzeug> lesewerkzeuge() {
    const json lauf = text_feld("Lauf-Kennung oder run_uid", 400);
    const json ab = text_feld("Blaetter-Marke aus 'weiter' der vorigen Antwort", 32);
    return {
        lesen("tc_status", "Zustand des Programms: Projekt, aktueller Lauf, Rechte-Modus der KI und die Guardrails.",
              objekt_schema(json::object()), tc_status),
        lesen("tc_kontext", "Der Bezug, den die Person ausdruecklich geteilt hat (eine Stelle der Oberflaeche).",
              objekt_schema({{"bezug_id", text_feld("Kennung des freigegebenen Bezugs", 128)}}), tc_kontext),
        lesen("tc_scan", "Ergebnis des letzten Scans der Eingabedaten: Uebersicht, Qualitaet oder Metriken je Frame (nur, wenn sie eigens berechnet wurden).",
              objekt_schema({{"teil", wahl_feld("Welcher Teil", {"uebersicht", "qualitaet", "metriken"})},
                             {"ab", ab}, {"anzahl", zahl_feld("Eintraege je Liste", 1, 200)}}), tc_scan),
        lesen("tc_config_lesen", "Die aktuelle Config oder die Vorgaben, ganz als YAML oder ein Wert nach Pfad.",
              objekt_schema({{"quelle", wahl_feld("aktuell oder vorgabe", {"aktuell", "vorgabe"})},
                             {"pfad", text_feld("Pfad mit Punkten, z. B. data.color_mode", 300)}}), tc_config_lesen),
        lesen("tc_config_pruefen", "Prueft einen YAML-Text gegen die Regeln der Config. Speichert nichts.",
              objekt_schema({{"yaml", text_feld("Die Config als YAML", 200000)}}, json::array({"yaml"})), tc_config_pruefen),
        lesen("tc_parameter_erklaeren", "Erklaert einen Config-Parameter: Typ, Vorgabe, erlaubte Werte, Hilfetext, aktueller Wert.",
              objekt_schema({{"pfad", text_feld("Pfad mit Punkten", 300)}, {"sprache", wahl_feld("Sprache der Hilfetexte (Vorgabe de)", {"de", "en"})}},
                            json::array({"pfad"})), tc_parameter_erklaeren),
        lesen("tc_laeufe", "Liste der Laeufe, neueste zuerst.",
              objekt_schema({{"ab", ab}, {"anzahl", zahl_feld("Eintraege", 1, 50)},
                             {"status", text_feld("nur Laeufe mit diesem Status", 40)}}), tc_laeufe),
        lesen("tc_lauf_status", "Status eines Laufs: Phase, Fortschritt, Phasenliste, letzte Ereignisse.",
              objekt_schema({{"lauf", lauf}}, json::array({"lauf"})), tc_lauf_status),
        lesen("tc_lauf_log", "Zeilen aus dem Log eines Laufs: vom Ende, ab einer Zeile oder gefiltert nach einem Suchtext.",
              objekt_schema({{"lauf", lauf}, {"ende", zahl_feld("Zeilen vom Ende", 1, 400)}, {"ab", ab},
                             {"anzahl", zahl_feld("Zeilen", 1, 400)},
                             {"suche", text_feld("nur Zeilen, die diesen Text enthalten", 200)}}, json::array({"lauf"})), tc_lauf_log),
        lesen("tc_lauf_artefakte", "Uebersicht der Dateien, die ein Lauf erzeugt hat.",
              objekt_schema({{"lauf", lauf}}, json::array({"lauf"})), tc_lauf_artefakte),
        lesen("tc_lauf_report", "Zusammenfassung des Reports eines Laufs.",
              objekt_schema({{"lauf", lauf}}, json::array({"lauf"})), tc_lauf_report),
        lesen("tc_lauf_config", "Die Config eines Laufs und ihre Revisionen, oder eine bestimmte Revision.",
              objekt_schema({{"lauf", lauf}, {"revision", text_feld("Kennung einer Revision", 200)}}, json::array({"lauf"})), tc_lauf_config),
        lesen("tc_bild", "Ein FITS-Bild eines Laufs als verkleinertes JPEG.",
              objekt_schema({{"lauf", lauf}, {"pfad", text_feld("Pfad relativ zum Lauf-Ordner", 1000)},
                             {"kante", zahl_feld("laengste Kante in Pixeln", 64, kMaxBildKante)}}, json::array({"lauf", "pfad"})), tc_bild),
        lesen("tc_vorschau_plan", "Plan einer BGE-, HMS- oder Resume-Vorschau fuer einen Lauf. Rechnet und speichert nichts.",
              objekt_schema({{"art", wahl_feld("Art der Vorschau", {"bge", "hms", "resume"})}, {"lauf", lauf},
                             {"yaml", text_feld("Config als YAML", 200000)},
                             {"ab_phase", text_feld("Phase, ab der fortgesetzt wuerde (bei resume)", 80)}},
                            json::array({"art", "lauf"})), tc_vorschau_plan),
        lesen("tc_lernhistorie", "Lern-Archiv frueherer Laeufe und gespeicherte Erfahrungen (memories).",
              objekt_schema({{"lauf", lauf}, {"ab", ab}, {"anzahl", zahl_feld("Eintraege je Liste", 1, 50)}}), tc_lernhistorie),
        lesen("tc_doku", "Benutzer- und Parameterdoku: Abschnitte suchen (thema) oder einen Abschnitt lesen (abschnitt). web_v4 ist die Startseite, benutzer die alte Oberflaeche.",
              objekt_schema({{"thema", text_feld("Suchtext", 200)}, {"abschnitt", text_feld("Kennung aus einer Suche", 80)},
                             {"sprache", wahl_feld("Sprache", {"de", "en"})}, {"ab", ab}}), tc_doku),
    };
}

}  // namespace tile_compile::werkzeuge
