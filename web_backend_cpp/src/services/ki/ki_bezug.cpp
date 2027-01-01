#include "services/ki/ki_bezug.hpp"

#include "run_event_file.hpp"
#include "services/ki/ki_bezug_klick.hpp"
#include "services/ki/ki_einstellungen.hpp"
#include "services/ki/ki_verbrauch.hpp"
#include "services/pi/pi_run_index.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include "services/werkzeuge/werkzeug_register.hpp"
#include "time_utils.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <mutex>
#include <random>

namespace fs = std::filesystem;
using nlohmann::json;
using tile_compile::werkzeuge::rufe_route;

namespace tile_compile::ki {

namespace {

constexpr std::size_t kMaxAuswahl = 4000;
constexpr std::size_t kMaxBezuegeJeGespraech = 200;
constexpr int kFreigabeSekunden = 900;
constexpr int kLogUmfeld = 20;

std::mutex& schloss() {
    static std::mutex m;
    return m;
}

bool ist_hex(const std::string& text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char ch) {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
    });
}

bool gespraech_gueltig(const std::string& id) {
    return id.size() == 34 && id.rfind("g_", 0) == 0 && ist_hex(id.substr(2));
}

std::string hex(int zeichen) {
    static std::mt19937_64 gen{std::random_device{}()};
    static const char* ziffern = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < zeichen; ++i) out.push_back(ziffern[gen() & 15]);
    return out;
}

fs::path ordner(const std::shared_ptr<AppState>& state, const std::string& gespraech_id) {
    return ki_daten_dir(tile_compile::pi::pi_storage_dir(state)) / "ki_gespraeche" / gespraech_id;
}

json lade(const std::shared_ptr<AppState>& state, const std::string& gespraech_id) {
    std::ifstream in(ordner(state, gespraech_id) / "bezuege.json");
    if (!in) return json::array();
    json liste = json::parse(in, nullptr, false);
    return liste.is_array() ? liste : json::array();
}

bool speichere(const std::shared_ptr<AppState>& state, const std::string& gespraech_id, const json& liste) {
    return schreibe_atomar((ordner(state, gespraech_id) / "bezuege.json").string(),
                           entferne_keys(liste.dump(-1, ' ', false, json::error_handler_t::replace)), false);
}

/// Aenderungszeit einer Datei als time_t. Die Uhr der Dateizeiten hat je nach Standardbibliothek
/// eine andere Aufloesung als system_clock (libc++: 128 Bit), daher die ausdrueckliche Umrechnung.
std::time_t aenderungszeit(const fs::path& pfad) {
    std::error_code ec;
    const auto zeit = fs::last_write_time(pfad, ec);
    if (ec) return 0;
    return std::chrono::system_clock::to_time_t(
        std::chrono::time_point_cast<std::chrono::system_clock::duration>(std::chrono::file_clock::to_sys(zeit)));
}

std::string iso_von(std::time_t t) {
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

/// Groesse und Aenderungszeit einer Datei, an denen ein veralteter Bezug erkannt wird.
json datei_stand(const fs::path& pfad) {
    std::error_code ec;
    const auto groesse = fs::file_size(pfad, ec);
    if (ec) return nullptr;
    const auto zeit = fs::last_write_time(pfad, ec);
    if (ec) return nullptr;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(zeit.time_since_epoch()).count();
    return {{"groesse", groesse}, {"geaendert_ns", ns}};
}

/// Lauf-Kennung oder run_uid -> Lauf-Ordner. Leer, wenn es den Lauf nicht gibt.
fs::path lauf_ordner(const std::shared_ptr<AppState>& state, const std::string& lauf) {
    try {
        const fs::path dir = state->runtime.resolve_run_dir(lauf);
        std::error_code ec;
        if (fs::is_directory(dir, ec)) return dir;
    } catch (const std::exception&) {
    }
    try {
        const auto identitaet = tile_compile::pi::PiRunIndex(tile_compile::pi::pi_storage_dir(state)).get(lauf);
        if (identitaet && identitaet->contains("run_keys") && (*identitaet)["run_keys"].is_array())
            for (const auto& key : (*identitaet)["run_keys"]) {
                std::error_code ec;
                if (key.is_string() && fs::is_directory(key.get<std::string>(), ec)) return key.get<std::string>();
            }
    } catch (const std::exception&) {
    }
    return {};
}

struct Aufloesung {
    std::string code;       // "" = ok
    std::string meldung;
    json inhalt = json::object();
    json datei = nullptr;   // Stand der Datei hinter log: und artefakt:
};

Aufloesung unbekannt(const std::string& meldung) { return {"BEZUG_UNBEKANNT", meldung, json::object(), nullptr}; }

json lauf_status(CrowApp& app, const std::string& lauf) {
    const auto antwort = rufe_route(app, "GET", "/api/runs/" + tile_compile::werkzeuge::url_kodiert(lauf) + "/status");
    const json status = antwort.json();
    return antwort.status == 200 && status.is_object() ? status : json(nullptr);
}

Aufloesung loese_config(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& pfad, const json& entwurf,
                        const std::string& sprache) {
    const auto* werkzeug = tile_compile::werkzeuge::WerkzeugRegister::finde("tc_parameter_erklaeren");
    if (!werkzeug || pfad.empty()) return unbekannt("Diesen Parameter gibt es nicht.");
    tile_compile::werkzeuge::WerkzeugKontext kontext;
    kontext.state = state;
    kontext.app = &app;
    kontext.weg = "ki";
    const auto ergebnis = werkzeug->ausfuehren(kontext, {{"pfad", pfad}, {"sprache", sprache == "en" ? "en" : "de"}});
    if (!ergebnis.ok) return unbekannt("Diesen Parameter gibt es nicht: " + pfad);
    Aufloesung out;
    out.inhalt = {{"art", "parameter"}, {"pfad", pfad},
                  {"gespeichert", ergebnis.ergebnis.contains("aktuell") ? ergebnis.ergebnis["aktuell"] : json(nullptr)},
                  {"in_config_gesetzt", ergebnis.ergebnis.value("in_config_gesetzt", false)},
                  {"vorgabe", ergebnis.ergebnis.contains("vorgabe") ? ergebnis.ergebnis["vorgabe"] : json(nullptr)},
                  {"schema", ergebnis.ergebnis.value("schema", json::object())},
                  {"hilfe", ergebnis.ergebnis.value("hilfe", std::string())}};
    for (const char* feld : {"name", "erklaerung"})
        if (ergebnis.ergebnis.contains(feld)) out.inhalt[feld] = ergebnis.ergebnis[feld];
    // Der ungespeicherte Wert der Oberflaeche steht getrennt daneben, nie anstelle des gespeicherten.
    if (!entwurf.is_null() && !entwurf.is_object() && !entwurf.is_array()) {
        out.inhalt["entwurf"] = entwurf;
        out.inhalt["entwurf_weicht_ab"] = entwurf != out.inhalt["gespeichert"];
    }
    return out;
}

Aufloesung loese_lauf(CrowApp& app, const std::string& lauf) {
    const json status = lauf_status(app, lauf);
    if (status.is_null()) return unbekannt("Diesen Lauf gibt es nicht: " + lauf);
    Aufloesung out;
    out.inhalt = {{"art", "lauf"}, {"lauf", status.value("run_id", lauf)}, {"status", status.value("status", std::string())},
                  {"aktuelle_phase", status.contains("current_phase") ? status["current_phase"] : json(nullptr)},
                  {"fortschritt", status.contains("progress") ? status["progress"] : json(nullptr)},
                  {"farbmodus", status.value("color_mode", std::string())}, {"phasen", status.value("phases", json::array())}};
    // Name und Aenderungszeit stehen nur in der Lauf-Liste.
    const json liste = rufe_route(app, "GET", "/api/runs").json();
    if (liste.is_object() && liste.contains("items") && liste["items"].is_array())
        for (const auto& eintrag : liste["items"])
            if (eintrag.value("run_id", std::string()) == out.inhalt["lauf"].get<std::string>()) {
                out.inhalt["name"] = eintrag.value("name", std::string());
                out.inhalt["geaendert"] = eintrag.value("modified", std::string());
                break;
            }
    return out;
}

Aufloesung loese_phase(CrowApp& app, const std::string& lauf, const std::string& phase) {
    const json status = lauf_status(app, lauf);
    if (status.is_null()) return unbekannt("Diesen Lauf gibt es nicht: " + lauf);
    for (const auto& eintrag : status.value("phases", json::array())) {
        if (eintrag.value("phase", std::string()) != phase) continue;
        Aufloesung out;
        out.inhalt = {{"art", "phase"}, {"lauf", status.value("run_id", lauf)}, {"lauf_status", status.value("status", std::string())},
                      {"phase", phase}, {"status", eintrag.value("status", std::string())},
                      {"fortschritt", eintrag.contains("pct") ? eintrag["pct"] : json(nullptr)},
                      {"dauer_s", eintrag.contains("duration_s") ? eintrag["duration_s"] : json(nullptr)}};
        return out;
    }
    return unbekannt("Diese Phase hat der Lauf nicht: " + phase);
}

Aufloesung loese_log(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& lauf, const std::string& zeile_text,
                     const std::string& auswahl) {
    const fs::path dir = lauf_ordner(state, lauf);
    if (dir.empty()) return unbekannt("Diesen Lauf gibt es nicht: " + lauf);
    const auto datei = find_run_event_file(dir);
    if (!datei) return unbekannt("Der Lauf hat kein Log.");
    long zeile = 0;
    try { zeile = std::stol(zeile_text); } catch (...) { zeile = 0; }
    // Mit Zeilennummer vom Anfang, sonst wird die Stelle ueber ihren Text im Ende des Logs gesucht.
    const auto antwort = zeile > 0
        ? rufe_route(app, "GET", "/api/runs/" + tile_compile::werkzeuge::url_kodiert(lauf) + "/logs", {{"head", std::to_string(zeile + kLogUmfeld)}})
        : rufe_route(app, "GET", "/api/runs/" + tile_compile::werkzeuge::url_kodiert(lauf) + "/logs", {{"tail", "5000"}});
    const json body = antwort.json();
    if (antwort.status != 200 || !body.is_object()) return unbekannt("Das Log ist nicht lesbar.");
    const json zeilen = body.value("lines", json::array());
    long index = -1;
    if (zeile > 0) {
        if (zeile <= static_cast<long>(zeilen.size())) index = zeile - 1;
    } else if (!auswahl.empty()) {
        const std::string suche = auswahl.substr(0, 300);
        for (long i = static_cast<long>(zeilen.size()) - 1; i >= 0; --i)
            if (zeilen[static_cast<std::size_t>(i)].is_string() &&
                zeilen[static_cast<std::size_t>(i)].get<std::string>().find(suche) != std::string::npos) { index = i; break; }
    }
    if (index < 0 && (zeile > 0 || auswahl.empty())) return unbekannt("Diese Stelle steht nicht im Log.");
    auto gekuerzt = [](const json& z) {
        std::string text = z.is_string() ? z.get<std::string>() : std::string();
        return text.size() > 2000 ? text.substr(0, 2000) + " …" : text;
    };
    if (index < 0) {
        // Die Oberflaeche zeigt Ereignisse aufbereitet: Ihr Text steht dann nicht woertlich im Log.
        // Der Bezug nennt die angezeigte Zeile und das Ende des Logs, statt eine Stelle zu erfinden.
        json log_ende = json::array();
        for (long i = std::max(0L, static_cast<long>(zeilen.size()) - kLogUmfeld); i < static_cast<long>(zeilen.size()); ++i)
            log_ende.push_back(gekuerzt(zeilen[static_cast<std::size_t>(i)]));
        Aufloesung out;
        out.datei = datei_stand(*datei);
        out.inhalt = {{"art", "logzeile"}, {"lauf", lauf}, {"im_log_gefunden", false}, {"angezeigt", auswahl},
                      {"log_ende", std::move(log_ende)}, {"datei", datei->filename().string()},
                      {"hinweis", "Die angezeigte Zeile steht nicht wörtlich im Log. tc_lauf_logs liest mehr."}};
        return out;
    }
    json davor = json::array(), danach = json::array();
    for (long i = std::max(0L, index - kLogUmfeld); i < index; ++i) davor.push_back(gekuerzt(zeilen[static_cast<std::size_t>(i)]));
    for (long i = index + 1; i < static_cast<long>(zeilen.size()) && i <= index + kLogUmfeld; ++i) danach.push_back(gekuerzt(zeilen[static_cast<std::size_t>(i)]));
    Aufloesung out;
    out.datei = datei_stand(*datei);
    std::error_code ec;
    out.inhalt = {{"art", "logzeile"}, {"lauf", lauf}, {"im_log_gefunden", true}, {"zeile", gekuerzt(zeilen[static_cast<std::size_t>(index)])},
                  {"davor", std::move(davor)}, {"danach", std::move(danach)}, {"datei", datei->filename().string()},
                  {"groesse", out.datei.is_object() ? out.datei["groesse"] : json(nullptr)},
                  {"geaendert", iso_von(aenderungszeit(*datei))}};
    if (zeile > 0) out.inhalt["zeilennummer"] = zeile;
    return out;
}

Aufloesung loese_artefakt(const std::shared_ptr<AppState>& state, const std::string& lauf, const std::string& pfad) {
    const fs::path dir = lauf_ordner(state, lauf);
    if (dir.empty()) return unbekannt("Diesen Lauf gibt es nicht: " + lauf);
    std::error_code ec;
    const fs::path wurzel = fs::weakly_canonical(dir, ec);
    // Die Oberflaeche nennt Artefakte relativ zum Lauf-Ordner, manche Listen mit vollem Pfad.
    const fs::path ziel = fs::weakly_canonical(fs::path(pfad).is_absolute() ? fs::path(pfad) : wurzel / pfad, ec);
    // Nach dem Aufloesen von Symlinks muss das Ziel im Lauf-Ordner liegen.
    const fs::path relativ = ziel.lexically_relative(wurzel);
    if (ec || pfad.empty() || relativ.empty() || *relativ.begin() == "..") return unbekannt("Der Pfad liegt nicht im Lauf-Ordner.");
    if (!fs::is_regular_file(ziel, ec)) return unbekannt("Dieses Artefakt gibt es nicht: " + pfad);
    std::string endung = ziel.extension().string();
    std::transform(endung.begin(), endung.end(), endung.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    const std::string art = (endung == ".fits" || endung == ".fit" || endung == ".fts") ? "fits"
                          : (endung == ".png" || endung == ".jpg" || endung == ".jpeg") ? "bild"
                          : (endung == ".json" || endung == ".jsonl") ? "json"
                          : (endung == ".yaml" || endung == ".yml") ? "yaml"
                          : (endung == ".html" || endung == ".md" || endung == ".txt" || endung == ".log" || endung == ".csv") ? "text" : "datei";
    Aufloesung out;
    out.datei = datei_stand(ziel);
    out.inhalt = {{"art", "artefakt"}, {"lauf", lauf}, {"pfad", relativ.generic_string()}, {"dateiart", art},
                  {"groesse", out.datei.is_object() ? out.datei["groesse"] : json(nullptr)},
                  {"geaendert", iso_von(aenderungszeit(ziel))}};
    if (art == "fits") out.inhalt["hinweis"] = "Das Bild selbst liefert tc_bild mit diesem Lauf und Pfad.";
    return out;
}

Aufloesung loese_scan(CrowApp& app, const std::string& metrik) {
    Aufloesung out;
    // Kennzahlen je Frame mit Verteilung stehen in den Scan-Metriken, die Stammdaten im Scan selbst.
    const json metriken = rufe_route(app, "GET", "/api/scan/metrics/latest").json();
    if (metriken.is_object() && metriken.contains("aggregate") && metriken["aggregate"].is_object() &&
        metriken["aggregate"].contains(metrik)) {
        out.inhalt = {{"art", "scan"}, {"metrik", metrik}, {"verteilung", metriken["aggregate"][metrik]},
                      {"frames_gesamt", metriken.value("frames_total", 0)}, {"stichprobe", metriken.value("sample_count", 0)}};
        return out;
    }
    const json scan = rufe_route(app, "GET", "/api/scan/latest").json();
    if (scan.is_object() && scan.value("has_scan", false) && scan.contains(metrik) && !scan[metrik].is_array() && !scan[metrik].is_object()) {
        out.inhalt = {{"art", "scan"}, {"metrik", metrik}, {"wert", scan[metrik]}, {"eingabe", scan.value("input_path", std::string())},
                      {"frames", scan.contains("frames_detected") ? scan["frames_detected"] : json(nullptr)}};
        return out;
    }
    return unbekannt("Zu dieser Scan-Kennzahl gibt es keinen Wert: " + metrik);
}

/// Ein Schritt einer Live-Editor-Sitzung: die Operation an der Stelle `index` (ab 0) der angewendeten Schritte.
Aufloesung loese_live(CrowApp& app, const std::string& sitzung, const std::string& index_text) {
    // live:<sitzung>:bild ist das Bild mit allen Schritten, live:<sitzung>:befehl ein Befehl des Editors
    // (sein Name und Hilfetext kommen als Auswahl von der Oberflaeche). Beide veralten nicht.
    if (index_text == "bild" || index_text == "befehl") {
        if (sitzung.empty()) return {"INVALID_ARGUMENTS", "Die Form ist live:<sitzung>:" + index_text + ".", json::object(), nullptr};
        const auto antwort = rufe_route(app, "GET", "/api/pi/live-image-chat/state", {{"session_id", sitzung}});
        const json zustand = antwort.json();
        if (antwort.status != 200 || !zustand.is_object()) return unbekannt("Diese Live-Editor-Sitzung gibt es nicht mehr.");
        const json schritte = zustand.value("operations", json::array());
        json operationen = json::array();
        if (schritte.is_array())
            for (const auto& schritt : schritte) operationen.push_back(schritt.is_object() ? schritt.value("type", std::string()) : std::string());
        Aufloesung out;
        out.inhalt = {{"art", index_text == "bild" ? "live_sitzung" : "live_befehl"}, {"sitzung", sitzung},
                      {"schritte", operationen.size()}, {"operationen", operationen},
                      {"bild", {{"breite", zustand.value("image_width", 0)}, {"hoehe", zustand.value("image_height", 0)}}},
                      {"hinweis", "tc_live_editor mit dieser Sitzung liest die Schritte (zustand) und ändert sie im Modus schreiben."}};
        return out;
    }
    std::size_t index = 0;
    try {
        std::size_t gelesen = 0;
        const long wert = std::stol(index_text, &gelesen);
        if (gelesen != index_text.size() || wert < 0) throw std::invalid_argument("index");
        index = static_cast<std::size_t>(wert);
    } catch (...) {
        return {"INVALID_ARGUMENTS", "Die Form ist live:<sitzung>:<index>, der Index eine Zahl ab 0.", json::object(), nullptr};
    }
    if (sitzung.empty()) return {"INVALID_ARGUMENTS", "Die Form ist live:<sitzung>:<index>.", json::object(), nullptr};
    const auto antwort = rufe_route(app, "GET", "/api/pi/live-image-chat/state", {{"session_id", sitzung}});
    const json zustand = antwort.json();
    if (antwort.status != 200 || !zustand.is_object()) return unbekannt("Diese Live-Editor-Sitzung gibt es nicht mehr.");
    const json schritte = zustand.value("operations", json::array());
    if (!schritte.is_array() || index >= schritte.size())
        return unbekannt("Diesen Schritt gibt es in der Sitzung nicht mehr (zurückgenommen oder zurückgesetzt).");
    Aufloesung out;
    const json& schritt = schritte[index];
    out.inhalt = {{"art", "live_schritt"}, {"sitzung", sitzung}, {"index", index}, {"schritt", index + 1},
                  {"schritte", schritte.size()}, {"ist_letzter", index + 1 == schritte.size()},
                  {"operation", schritt.is_object() ? schritt.value("type", std::string()) : std::string()},
                  {"werte", schritt},
                  {"bild", {{"breite", zustand.value("image_width", 0)}, {"hoehe", zustand.value("image_height", 0)}}},
                  {"hinweis", "tc_live_editor mit dieser Sitzung liest die Schritte (zustand) und ändert sie im Modus schreiben."}};
    // Steht an der Stelle inzwischen ein anderer Schritt, ist der Bezug veraltet.
    out.datei = {{"schritt", schritt}};
    return out;
}

/// Loest eine Form auf. Die Form ist `<art>:<rest>`.
Aufloesung loese(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& form, const json& entwurf, const std::string& auswahl,
                 const std::string& sprache, const std::string& lauf, const json& element) {
    const auto dp = form.find(':');
    if (dp == std::string::npos) return {"INVALID_ARGUMENTS", "Die Form des Bezugs ist <art>:<ziel>.", json::object(), nullptr};
    const std::string art = form.substr(0, dp), rest = form.substr(dp + 1);
    Aufloesung out;
    if (art == "config") out = loese_config(state, app, rest, entwurf, sprache);
    else if (art == "lauf") out = loese_lauf(app, rest);
    else if (art == "phase" || art == "log") {
        // Die Lauf-Kennung enthaelt keinen Doppelpunkt, Phase und Zeile stehen nach dem letzten.
        const auto letzter = rest.rfind(':');
        if (letzter == std::string::npos) return {"INVALID_ARGUMENTS", "Die Form ist " + art + ":<lauf>:<ziel>.", json::object(), nullptr};
        out = art == "phase" ? loese_phase(app, rest.substr(0, letzter), rest.substr(letzter + 1))
                             : loese_log(state, app, rest.substr(0, letzter), rest.substr(letzter + 1), auswahl);
    } else if (art == "artefakt") {
        const auto erster = rest.find(':');
        if (erster == std::string::npos) return {"INVALID_ARGUMENTS", "Die Form ist artefakt:<lauf>:<pfad>.", json::object(), nullptr};
        out = loese_artefakt(state, rest.substr(0, erster), rest.substr(erster + 1));
    } else if (art == "live") {
        const auto letzter = rest.rfind(':');
        if (letzter == std::string::npos) return {"INVALID_ARGUMENTS", "Die Form ist live:<sitzung>:<index>.", json::object(), nullptr};
        out = loese_live(app, rest.substr(0, letzter), rest.substr(letzter + 1));
    } else if (art == "scan" && rest != "lights") out = loese_scan(app, rest);
    else if (art == "scan" || ist_klick_art(art)) {
        const KlickAufloesung k = loese_klick(state, app, art, rest, element);
        out = {k.code, k.meldung, k.inhalt, k.datei};
    } else return {"INVALID_ARGUMENTS", "Diese Art von Bezug gibt es nicht: " + art, json::object(), nullptr};
    // Beigaben des Klickmodus: der gezeigte Lauf, und bei einem Parameter die Daten, nach denen sich ein
    // sinnvoller Wert richtet.
    if (out.code.empty() && !lauf.empty()) {
        const json kontext = lauf_kontext(state, app, lauf);
        if (!kontext.is_null()) out.inhalt["lauf_kontext"] = kontext;
    }
    if (out.code.empty() && art == "config") {
        const json daten = scan_daten(app);
        if (!daten.is_null()) out.inhalt["daten"] = daten;
    }
    if (out.code.empty() && !auswahl.empty() && (art == "log" || art == "artefakt" || art == "live")) out.inhalt["auswahl"] = auswahl;
    return out;
}

BezugErgebnis fehler(const std::string& code, const std::string& meldung) { return {code, meldung, json::object()}; }

/// Loest einen gespeicherten Bezug neu auf und prueft, ob seine Datei noch dieselbe ist.
BezugErgebnis frisch(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& gespraech_id, const json& eintrag) {
    const Aufloesung a = loese(state, app, eintrag.value("form", std::string()), eintrag.contains("entwurf") ? eintrag["entwurf"] : json(nullptr),
                               eintrag.value("auswahl", std::string()), eintrag.value("sprache", std::string("de")),
                               eintrag.value("lauf", std::string()), eintrag.contains("element") ? eintrag["element"] : json(nullptr));
    // Eine geaenderte Datei wird gemeldet, statt eine andere Stelle als dieselbe auszugeben.
    if (eintrag.contains("datei") && eintrag["datei"].is_object() && a.datei != eintrag["datei"])
        return fehler("BEZUG_VERALTET", eintrag.value("form", std::string()).rfind("ausschnitt:", 0) == 0
                                            ? "Das Bild hat sich seit dem Klick geändert. Zeige die Stelle neu."
                                            : eintrag.value("form", std::string()).rfind("live:", 0) == 0
                                            ? "An dieser Stelle der Sitzung steht inzwischen ein anderer Schritt. Zeige den Schritt neu."
                                            : "Die Datei hinter diesem Bezug hat sich geändert. Zeige die Stelle neu.");
    if (!a.code.empty()) return fehler(a.code == "INVALID_ARGUMENTS" ? "BEZUG_UNBEKANNT" : a.code, a.meldung);
    return {"", "", {{"bezug_id", eintrag["bezug_id"]}, {"gespraech_id", gespraech_id}, {"form", eintrag["form"]},
                     {"angelegt", eintrag.value("angelegt", std::string())}, {"aufgeloest", a.inhalt}}};
}

}  // namespace

std::string gespraech_von_bezug(const std::string& bezug_id) {
    // b_<32 hex des Gespraechs>_<16 hex>
    if (bezug_id.size() != 51 || bezug_id.rfind("b_", 0) != 0 || bezug_id[34] != '_') return "";
    if (!ist_hex(bezug_id.substr(2, 32)) || !ist_hex(bezug_id.substr(35))) return "";
    return "g_" + bezug_id.substr(2, 32);
}

bool hat_bezuege(const std::shared_ptr<AppState>& state, const std::string& gespraech_id) {
    if (!gespraech_gueltig(gespraech_id)) return false;
    std::lock_guard<std::mutex> lock(schloss());
    return !lade(state, gespraech_id).empty();
}

BezugErgebnis lege_bezug_an(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& gespraech_eingabe,
                            const std::string& form, const json& entwurf, const std::string& auswahl_eingabe,
                            const std::string& sprache, const std::string& lauf, const json& element) {
    if (form.empty() || form.size() > 2000) return fehler("INVALID_ARGUMENTS", "Die Form des Bezugs fehlt oder ist zu lang.");
    if (!gespraech_eingabe.empty() && !gespraech_gueltig(gespraech_eingabe)) return fehler("GESPRAECH_UNBEKANNT", "Dieses Gespräch gibt es nicht.");
    std::string auswahl = auswahl_eingabe;
    if (auswahl.size() > kMaxAuswahl) {
        std::size_t cut = kMaxAuswahl;
        while (cut > 0 && (static_cast<unsigned char>(auswahl[cut]) & 0xC0) == 0x80) --cut;
        auswahl = auswahl.substr(0, cut);
    }
    if (lauf.size() > 500 || (element.is_object() && element.dump().size() > 20000))
        return fehler("INVALID_ARGUMENTS", "lauf oder element ist zu lang.");
    const Aufloesung a = loese(state, app, form, entwurf, auswahl, sprache, lauf, element);
    if (!a.code.empty()) return fehler(a.code, a.meldung);

    std::lock_guard<std::mutex> lock(schloss());
    const std::string gespraech_id = gespraech_eingabe.empty() ? "g_" + hex(32) : gespraech_eingabe;
    json liste = lade(state, gespraech_id);
    while (liste.size() >= kMaxBezuegeJeGespraech) liste.erase(liste.begin());
    json eintrag = {{"bezug_id", "b_" + gespraech_id.substr(2) + "_" + hex(16)}, {"form", form}, {"angelegt", utc_now_iso()},
                    {"freigabe_bis", 0}};
    if (!entwurf.is_null()) eintrag["entwurf"] = entwurf;
    if (sprache == "en") eintrag["sprache"] = "en";
    if (!auswahl.empty()) eintrag["auswahl"] = auswahl;
    if (!lauf.empty()) eintrag["lauf"] = lauf;
    if (element.is_object() && form.rfind("element:", 0) == 0) eintrag["element"] = element;
    if (a.datei.is_object()) eintrag["datei"] = a.datei;
    liste.push_back(eintrag);
    if (!speichere(state, gespraech_id, liste)) return fehler("INTERNAL", "Der Bezug lässt sich nicht speichern.");
    return {"", "", {{"bezug_id", eintrag["bezug_id"]}, {"gespraech_id", gespraech_id}, {"form", form}, {"aufgeloest", a.inhalt}}};
}

BezugErgebnis lies_bezug(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& gespraech_id, const std::string& bezug_id) {
    if (!gespraech_gueltig(gespraech_id)) return fehler("BEZUG_UNBEKANNT", "Dieses Gespräch hat keinen Bezug.");
    // Ein Bezug gehoert zu genau einem Gespraech: Eine fremde Kennung ist hier unbekannt.
    if (!bezug_id.empty() && gespraech_von_bezug(bezug_id) != gespraech_id) return fehler("BEZUG_UNBEKANNT", "Diesen Bezug gibt es in diesem Gespräch nicht.");
    json eintrag;
    {
        std::lock_guard<std::mutex> lock(schloss());
        const json liste = lade(state, gespraech_id);
        for (auto it = liste.rbegin(); it != liste.rend(); ++it)
            if (bezug_id.empty() || it->value("bezug_id", std::string()) == bezug_id) { eintrag = *it; break; }
    }
    if (eintrag.is_null()) return fehler("BEZUG_UNBEKANNT", "Dieses Gespräch hat keinen solchen Bezug.");
    return frisch(state, app, gespraech_id, eintrag);
}

BezugErgebnis lies_freigegebenen_bezug(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& bezug_id) {
    const std::string gespraech_id = gespraech_von_bezug(bezug_id);
    const char* unbekannt_text = "Zu dieser Kennung gibt es keinen freigegebenen Bezug.";
    if (gespraech_id.empty()) return fehler("BEZUG_UNBEKANNT", unbekannt_text);
    json eintrag;
    {
        std::lock_guard<std::mutex> lock(schloss());
        for (const auto& e : lade(state, gespraech_id))
            if (e.value("bezug_id", std::string()) == bezug_id) { eintrag = e; break; }
    }
    // Nie freigegeben und nicht vorhanden sehen von aussen gleich aus.
    const std::int64_t bis = eintrag.is_object() ? eintrag.value("freigabe_bis", static_cast<std::int64_t>(0)) : 0;
    if (bis == 0) return fehler("BEZUG_UNBEKANNT", unbekannt_text);
    if (static_cast<std::int64_t>(std::time(nullptr)) >= bis) return fehler("BEZUG_ABGELAUFEN", "Die Freigabe dieses Bezugs ist abgelaufen.");
    return frisch(state, app, gespraech_id, eintrag);
}

BezugErgebnis gib_bezug_frei(const std::shared_ptr<AppState>& state, const std::string& bezug_id) {
    const std::string gespraech_id = gespraech_von_bezug(bezug_id);
    if (gespraech_id.empty()) return fehler("BEZUG_UNBEKANNT", "Diesen Bezug gibt es nicht.");
    std::lock_guard<std::mutex> lock(schloss());
    json liste = lade(state, gespraech_id);
    for (auto& eintrag : liste) {
        if (eintrag.value("bezug_id", std::string()) != bezug_id) continue;
        const std::time_t bis = std::time(nullptr) + kFreigabeSekunden;
        eintrag["freigabe_bis"] = static_cast<std::int64_t>(bis);
        if (!speichere(state, gespraech_id, liste)) return fehler("INTERNAL", "Die Freigabe lässt sich nicht speichern.");
        return {"", "", {{"bezug_id", bezug_id}, {"laeuft_ab", iso_von(bis)}}};
    }
    return fehler("BEZUG_UNBEKANNT", "Diesen Bezug gibt es nicht.");
}

std::string bezug_als_text(const json& bezug, const std::string& sprache) {
    const json a = bezug.value("aufgeloest", json::object());
    const std::string art = a.value("art", std::string());
    const bool en = sprache == "en";
    auto w = [en](const char* de, const char* englisch) { return std::string(en ? englisch : de); };
    auto wert = [](const json& v) { return v.is_null() ? std::string("–") : v.is_string() ? v.get<std::string>() : v.dump(); };
    std::string text;
    if (art == "parameter") {
        text = "Parameter " + a.value("pfad", std::string());
        if (!a.value("name", std::string()).empty()) text += " (" + a.value("name", std::string()) + ")";
        text += "\n";
        const std::string hilfe = a.value("erklaerung", a.value("hilfe", std::string()));
        if (!hilfe.empty()) text += hilfe + "\n";
        text += w("Gespeichert: ", "Saved: ") + wert(a.value("gespeichert", json(nullptr))) + w("\nVorgabe: ", "\nDefault: ") +
                wert(a.value("vorgabe", json(nullptr)));
        if (a.contains("entwurf")) text += w("\nUngespeichert im Formular: ", "\nUnsaved in the form: ") + wert(a["entwurf"]);
    } else if (art == "lauf") {
        text = w("Lauf ", "Run ") + a.value("lauf", std::string()) + "\nStatus: " + a.value("status", std::string());
        if (a.contains("aktuelle_phase") && a["aktuelle_phase"].is_string()) text += "\nPhase: " + a["aktuelle_phase"].get<std::string>();
    } else if (art == "phase") {
        text = "Phase " + a.value("phase", std::string()) + w(" im Lauf ", " of run ") + a.value("lauf", std::string()) + "\nStatus: " +
               a.value("status", std::string());
        if (a.contains("dauer_s") && a["dauer_s"].is_number()) text += w("\nDauer: ", "\nDuration: ") + wert(a["dauer_s"]) + " s";
    } else if (art == "logzeile") {
        text = w("Logzeile im Lauf ", "Log line of run ") + a.value("lauf", std::string()) + "\n" + a.value("zeile", a.value("angezeigt", std::string()));
    } else if (art == "artefakt") {
        text = w("Artefakt ", "Artifact ") + a.value("pfad", std::string()) + w(" im Lauf ", " of run ") + a.value("lauf", std::string()) +
               w("\nGröße: ", "\nSize: ") + wert(a.value("groesse", json(nullptr))) + w(" Bytes, geändert ", " bytes, changed ") +
               a.value("geaendert", std::string());
    } else if (art == "live_schritt") {
        text = w("Live Editor, Schritt ", "Live editor, step ") + wert(a.value("schritt", json(nullptr))) + w(" von ", " of ") +
               wert(a.value("schritte", json(nullptr))) + ": " + a.value("operation", std::string());
        const json werte = a.value("werte", json::object());
        if (werte.is_object() && werte.contains("params") && werte["params"].is_object())
            for (auto it = werte["params"].begin(); it != werte["params"].end(); ++it)
                if (!it.value().is_object() && !it.value().is_array()) text += "\n" + it.key() + ": " + wert(it.value());
    } else if (art == "live_sitzung" || art == "live_befehl") {
        text = art == "live_befehl" ? w("Live Editor, Befehl", "Live editor, command") : w("Live Editor, Bild", "Live editor, image");
        if (art == "live_befehl" && a.contains("auswahl")) text += ": " + a.value("auswahl", std::string());
        text += w("\nSitzung (für tc_live_editor): ", "\nSession (for tc_live_editor): ") + a.value("sitzung", std::string());
        text += w("\nAngewendete Schritte: ", "\nApplied steps: ") + wert(a.value("schritte", json(nullptr)));
        const json ops = a.value("operationen", json::array());
        for (std::size_t i = 0; i < ops.size(); ++i) text += (i ? ", " : " (") + ops[i].get<std::string>() + (i + 1 == ops.size() ? ")" : "");
    } else if (art == "scan") {
        text = w("Scan-Kennzahl ", "Scan metric ") + a.value("metrik", std::string());
        if (a.contains("wert")) text += w("\nWert: ", "\nValue: ") + wert(a["wert"]);
        if (a.contains("verteilung")) {
            const json& v = a["verteilung"];
            text += "\nMedian " + wert(v.value("median", json(nullptr))) + w(", Minimum ", ", minimum ") + wert(v.value("min", json(nullptr))) +
                    w(", Maximum ", ", maximum ") + wert(v.value("max", json(nullptr)));
        }
    } else if (art == "element") {
        text = a.value("titel", std::string());
        if (!a.value("angezeigt", std::string()).empty()) text += ": " + a.value("angezeigt", std::string());
        if (!a.value("hilfe", std::string()).empty()) text += "\n" + a.value("hilfe", std::string());
    } else if (a.contains("werte") && a["werte"].is_array()) {
        text = w("Kennwerte im Lauf ", "Measures of run ") + a.value("lauf", std::string());
        for (const auto& v : a["werte"])
            text += "\n" + v.value("name", std::string()) + ": " + wert(v.value("wert", json(nullptr))) +
                    (v.contains("grenzwert") ? w(" (Grenze ", " (limit ") + wert(v["grenzwert"]) + ")" : std::string());
    } else {
        // Die uebrigen Arten des Klickmodus: was das Programm weiss, als Werte.
        json kurz = a;
        kurz.erase("art");
        text = kurz.dump(2, ' ', false, json::error_handler_t::replace);
        if (text.size() > 2000) text.resize(2000);
    }
    return text;
}

}  // namespace tile_compile::ki
