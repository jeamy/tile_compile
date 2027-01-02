// Schreibwerkzeuge (docs/api/ki_mcp_contract_de.md, Abschnitte 4.5 und 6).
//
// Jedes Werkzeug ruft die Route, die auch die GUI benutzt. Davor steht der Schreibvertrag: Eine
// Aktion mit Wirkung legt eine Vorschau in `action_previews` an und wird erst eingeloest, wenn die
// Person die Karte bestaetigt (Weg `ki`) oder der Client die Vorschau mit Hash, `confirmed` und
// Einmal-Kennung zurueckschickt (Weg `mcp`). Die Routen selbst werden nie mit `reviewed` und nie
// ohne `preview_id` gerufen.

#include "services/werkzeuge/schreibwerkzeuge.hpp"
#include "services/pi/pi_yaml_json.hpp"

#include "routes/route_utils.hpp"
#include "services/ki/ki_einstellungen.hpp"
#include "services/ki/ki_ereignis_speicher.hpp"
#include "services/ki/ki_modus.hpp"
#include "services/ki/ki_verbrauch.hpp"
#include "services/pi/pi_image_ops.hpp"
#include "services/pi/pi_preview_store.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include "services/werkzeuge/werkzeug_bau.hpp"
#include "sha256_hex.hpp"
#include "time_utils.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>

namespace fs = std::filesystem;

namespace tile_compile::werkzeuge {

using nlohmann::json;
using tile_compile::pi::PiPreviewStore;

namespace {

const char* const kConfigWerkzeug = "tc_config_vorschlag";

/// Alle Einloesungen laufen nacheinander: Pruefen und Ausfuehren einer Vorschau sind ein Schritt.
std::mutex& einloese_mutex() {
    static std::mutex m;
    return m;
}

std::int64_t jetzt() { return static_cast<std::int64_t>(std::time(nullptr)); }

std::int64_t vorschau_ttl() {
    if (const char* wert = std::getenv("TILE_COMPILE_PI_PREVIEW_TTL_SECONDS")) {
        char* ende = nullptr;
        const long long zahl = std::strtoll(wert, &ende, 10);
        if (*wert != '\0' && *ende == '\0' && zahl >= 1 && zahl <= 86400) return zahl;
    }
    return 1800;
}

std::string iso_von(std::int64_t epoch) {
    const std::time_t t = static_cast<std::time_t>(epoch);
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

std::string hash_von(const json& wert) { return "sha256:" + sha256_hex(wert.dump()); }

PiPreviewStore speicher(const std::shared_ptr<AppState>& state) {
    return PiPreviewStore(tile_compile::pi::pi_storage_dir(state));
}

/// karte_id und preview_id sind dieselbe Kennung mit anderem Vorsatz.
std::string karte_von_vorschau(const std::string& preview_id) {
    return preview_id.rfind("preview_", 0) == 0 ? "k_" + preview_id.substr(8) : std::string();
}
std::string vorschau_von_karte(const std::string& karte_id) {
    if (karte_id.size() != 34 || karte_id.rfind("k_", 0) != 0) return "";
    for (std::size_t i = 2; i < karte_id.size(); ++i) {
        const char ch = karte_id[i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return "";
    }
    return "preview_" + karte_id.substr(2);
}

/// Die Eingabe ohne die Felder des zweiten Schritts (Vertrag 6.3).
json nur_argumente(const json& eingabe) {
    json out = eingabe.is_object() ? eingabe : json::object();
    for (const char* feld : {"preview_id", "ziel_sha256", "plan_sha256", "confirmed", "einmal_id"}) out.erase(feld);
    return out;
}

/// Zeilenweiser Unterschied zweier Texte: nur die geaenderten Zeilen, mit - und +.
std::string zeilen_diff(const std::string& alt, const std::string& neu) {
    auto zeilen = [](const std::string& text) {
        std::vector<std::string> out;
        std::size_t pos = 0;
        while (pos <= text.size()) {
            const auto ende = text.find('\n', pos);
            if (ende == std::string::npos) { if (pos < text.size()) out.push_back(text.substr(pos)); break; }
            out.push_back(text.substr(pos, ende - pos));
            pos = ende + 1;
        }
        return out;
    };
    const auto a = zeilen(alt), b = zeilen(neu);
    if (a.size() > 4000 || b.size() > 4000) return "(Die Config ist zu groß für einen Zeilenvergleich.)";
    // Laengste gemeinsame Teilfolge, von hinten gefuellt.
    std::vector<std::vector<int>> l(a.size() + 1, std::vector<int>(b.size() + 1, 0));
    for (std::size_t i = a.size(); i-- > 0;)
        for (std::size_t j = b.size(); j-- > 0;)
            l[i][j] = a[i] == b[j] ? l[i + 1][j + 1] + 1 : std::max(l[i + 1][j], l[i][j + 1]);
    std::string out;
    std::size_t i = 0, j = 0;
    while (i < a.size() || j < b.size()) {
        if (i < a.size() && j < b.size() && a[i] == b[j]) { ++i; ++j; }
        else if (j < b.size() && (i == a.size() || l[i][j + 1] > l[i + 1][j])) out += "+ " + b[j++] + "\n";   // bei Gleichstand erst die alte Zeile
        else out += "- " + a[i++] + "\n";
    }
    if (out.size() > 8000) out = out.substr(0, 8000) + "…\n";
    return out;
}

fs::path gespraech_ordner(const std::shared_ptr<AppState>& state, const std::string& gespraech_id) {
    return tile_compile::ki::ki_daten_dir(tile_compile::pi::pi_storage_dir(state)) / "ki_gespraeche" / gespraech_id;
}

bool gespraech_gueltig(const std::string& id) {
    if (id.size() != 34 || id.rfind("g_", 0) != 0) return false;
    return std::all_of(id.begin() + 2, id.end(), [](unsigned char ch) { return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'); });
}

std::mutex& notiz_mutex() {
    static std::mutex m;
    return m;
}

void merke_notiz(const std::shared_ptr<AppState>& state, const std::string& gespraech_id, const std::string& text) {
    if (!gespraech_gueltig(gespraech_id)) return;
    std::lock_guard<std::mutex> lock(notiz_mutex());
    const fs::path datei = gespraech_ordner(state, gespraech_id) / "notizen.json";
    json liste = json::array();
    {
        std::ifstream in(datei);
        if (in) liste = json::parse(in, nullptr, false);
        if (!liste.is_array()) liste = json::array();
    }
    liste.push_back(text);
    while (liste.size() > 20) liste.erase(liste.begin());
    tile_compile::ki::schreibe_atomar(datei.string(), tile_compile::ki::entferne_keys(liste.dump(-1, ' ', false, json::error_handler_t::replace)), false);
}

void protokolliere(const std::shared_ptr<AppState>& state, const std::string& weg, const std::string& werkzeug,
                   const std::string& gespraech_id, const std::string& preview_id, const json& eingabe,
                   const std::string& code, const std::string& akteur, std::int64_t dauer_ms) {
    tile_compile::ki::WerkzeugEreignis e;
    e.weg = weg == "ki" ? "ki" : "mcp";
    e.werkzeug = werkzeug;
    e.art = "schreiben";
    e.gespraech_id = gespraech_id;
    e.preview_id = preview_id;
    e.eingabe = eingabe;
    e.ergebnis_code = code;
    e.dauer_ms = dauer_ms;
    e.akteur = akteur;
    tile_compile::ki::KiEreignisSpeicher(tile_compile::pi::pi_storage_dir(state)).protokolliere(e);
}

// ---- Aktionen ----------------------------------------------------------------------------------

/// Was eine Aktion vor der Vorschau liefert: der Hash ihres Ziels und was die Person liest.
struct Beschreibung {
    WerkzeugErgebnis fehler;        // !ok = die Aktion ist so nicht moeglich
    std::string ziel_sha256;
    std::string titel;
    std::string ziel_art;           // "config" | "lauf" | "export" | "editor"
    std::string ziel_name;
    std::string diff;
    std::string zusammenfassung;
};

Beschreibung nicht_moeglich(WerkzeugErgebnis f) {
    Beschreibung b;
    b.fehler = std::move(f);
    return b;
}

struct Aktion {
    /// Prueft die Argumente und beschreibt das Ziel, ohne etwas zu aendern.
    std::function<Beschreibung(const std::shared_ptr<AppState>&, CrowApp&, const json&)> beschreibe;
    /// Fuehrt aus. `herkunft` = {source, preview_id, gespraech_id}.
    std::function<WerkzeugErgebnis(const std::shared_ptr<AppState>&, CrowApp&, const json&, const json&)> fuehre_aus;
};

std::string config_text(CrowApp& app) {
    const json aktuell = rufe_route(app, "GET", "/api/config/current").json();
    return aktuell.is_object() ? aktuell.value("config", std::string()) : std::string();
}

std::string config_quelle_sha(CrowApp& app) {
    const json aktuell = rufe_route(app, "GET", "/api/config/current").json();
    if (!aktuell.is_object()) return "";
    const std::string sha = aktuell.value("source_sha256", std::string());
    return sha.empty() ? "text:" + sha256_hex(aktuell.value("config", std::string())) : sha;
}

json lauf_status(CrowApp& app, const std::string& lauf) {
    const auto antwort = rufe_route(app, "GET", "/api/runs/" + url_kodiert(lauf) + "/status");
    const json body = antwort.json();
    return antwort.status == 200 && body.is_object() ? body : json(nullptr);
}

/// Der Ordner des Laufs, wie ihn der Status nennt: Die Route trifft damit genau diesen Lauf.
std::string lauf_ordner(CrowApp& app, const std::string& lauf) {
    const json status = lauf_status(app, lauf);
    return status.is_object() ? status.value("run_dir", std::string()) : std::string();
}

/// Warum `lauf_status` nichts hat: Es gibt den Lauf nicht, oder die Kennung passt auf zwei Ordner.
WerkzeugErgebnis lauf_fehlt(CrowApp& app, const std::string& lauf) {
    const auto antwort = rufe_route(app, "GET", "/api/runs/" + url_kodiert(lauf) + "/status");
    if (antwort.status == 409) return aus_route(antwort);
    return WerkzeugErgebnis::fehler("RUN_NOT_FOUND", "Diesen Lauf gibt es nicht: " + lauf);
}

/// Vermerkt die Herkunft einer Lauf-Aktion in der Provenienz des Laufs (Vertrag 6.4).
bool vermerke_im_lauf(const std::string& ordner, const std::string& aktion,
                      const json& herkunft, std::string* run_uid = nullptr) {
    try {
        if (ordner.empty()) return false;
        const fs::path artefakte = fs::path(ordner) / "artifacts";
        fs::path datei = artefakte / "pi_run_provenance.json";
        json provenienz;
        {
            std::ifstream in(datei);
            if (in) provenienz = json::parse(in, nullptr, false);
        }
        if (!provenienz.is_object()) {
            // Ein Lauf ohne Provenienz des Programms (aelter, oder nicht von hier gestartet): Die Aktion
            // steht in einer eigenen Datei, die Provenienz wird nicht erfunden.
            std::error_code ec;
            if (!fs::is_directory(artefakte, ec)) return false;
            datei = artefakte / "ki_aktionen.json";
            std::ifstream in(datei);
            if (in) provenienz = json::parse(in, nullptr, false);
            if (!provenienz.is_object()) provenienz = {{"schema_version", "tc.ki-aktionen.v1"}};
        }
        if (run_uid) *run_uid = provenienz.value("run_uid", std::string());
        json eintrag = herkunft;
        eintrag["aktion"] = aktion;
        eintrag["zeit"] = utc_now_iso();
        if (aktion == "start") {
            provenienz["source"] = herkunft.value("source", std::string());
            provenienz["preview_id"] = herkunft.value("preview_id", std::string());
            if (herkunft.contains("gespraech_id")) provenienz["gespraech_id"] = herkunft["gespraech_id"];
        }
        if (!provenienz.contains("ki_aktionen") || !provenienz["ki_aktionen"].is_array()) provenienz["ki_aktionen"] = json::array();
        provenienz["ki_aktionen"].push_back(std::move(eintrag));
        return tile_compile::ki::schreibe_atomar(datei.string(), provenienz.dump(2), false);
    } catch (const std::exception&) {
        return false;
    }
}

// tc_lauf_starten ---------------------------------------------------------------------------------

Beschreibung beschreibe_start(const std::shared_ptr<AppState>& state, CrowApp& app, const json& a) {
    if (!a.contains("eingabe_ordner") || !a["eingabe_ordner"].is_array() || a["eingabe_ordner"].empty())
        return nicht_moeglich(WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'eingabe_ordner' braucht mindestens einen Ordner"));
    json ordner = json::array();
    for (const auto& eintrag : a["eingabe_ordner"]) {
        fs::path pfad = eintrag.get<std::string>();
        // Wie die Start-Route: nur innerhalb der freigegebenen Wurzeln; hier muss der Ordner auch da sein.
        if (tile_compile::routes::validate_path(state, pfad, true))
            return nicht_moeglich(WerkzeugErgebnis::fehler("PATH_NOT_ALLOWED", "Der Eingabe-Ordner fehlt oder liegt außerhalb der freigegebenen Verzeichnisse: " + eintrag.get<std::string>()));
        std::error_code ec;
        if (!fs::is_directory(pfad, ec))
            return nicht_moeglich(WerkzeugErgebnis::fehler("PATH_NOT_FOUND", "Das ist kein Ordner: " + eintrag.get<std::string>()));
        ordner.push_back(pfad.string());
    }
    std::string yaml = a.value("yaml", std::string());
    if (!yaml.empty()) {
        const auto pruefung = aus_route(rufe_route(app, "POST", "/api/config/validate", {}, json({{"yaml", yaml}}).dump()));
        if (!pruefung.ok) return nicht_moeglich(pruefung);
        if (pruefung.ergebnis.is_object() && pruefung.ergebnis.contains("valid") && !pruefung.ergebnis.value("valid", true))
            return nicht_moeglich(WerkzeugErgebnis::fehler("CONFIG_INVALID", "Die Config ist ungültig.", {{"pruefung", pruefung.ergebnis}}));
    } else {
        yaml = config_text(app);
    }
    Beschreibung b;
    b.ziel_sha256 = hash_von({{"config", sha256_hex(yaml)}, {"eingabe_ordner", ordner}, {"muster", a.value("muster", std::string())},
                              {"farbmodus", a.value("farbmodus", std::string())}, {"name", a.value("name", std::string())}});
    b.ziel_art = "lauf";
    b.ziel_name = a.value("name", std::string()).empty() ? "neuer Lauf" : a.value("name", std::string());
    b.titel = "Lauf starten: " + b.ziel_name;
    b.zusammenfassung = "Startet einen Lauf über " + std::to_string(ordner.size()) + " Eingabe-Ordner (" + ordner[0].get<std::string>() +
                        (ordner.size() > 1 ? ", …" : "") + ") mit " + (a.value("yaml", std::string()).empty() ? "der aktuellen Config" : "der mitgegebenen Config") + ".";
    b.diff = b.zusammenfassung;
    return b;
}

WerkzeugErgebnis fuehre_start(const std::shared_ptr<AppState>&, CrowApp& app, const json& a, const json& herkunft) {
    json body = json::object();
    const json& ordner = a["eingabe_ordner"];
    const std::string muster = a.value("muster", std::string());
    if (ordner.size() == 1 && muster.empty()) {
        body["input_dir"] = ordner[0];
    } else {
        // Mehrere Ordner oder ein Muster: die Warteschlange der Start-Route.
        json queue = json::array();
        for (const auto& o : ordner) {
            json eintrag = {{"input_dir", o}};
            if (!muster.empty()) eintrag["pattern"] = muster;
            queue.push_back(std::move(eintrag));
        }
        body["queue"] = std::move(queue);
    }
    if (!a.value("name", std::string()).empty()) body["run_name"] = a["name"];
    if (!a.value("farbmodus", std::string()).empty()) body["color_mode"] = a["farbmodus"];
    if (!a.value("yaml", std::string()).empty()) body["config_yaml"] = a["yaml"];
    auto out = aus_route(rufe_route(app, "POST", "/api/runs/start", {}, body.dump()));
    if (!out.ok) return out;
    const std::string lauf = out.ergebnis.value("run_id", std::string());
    std::string run_uid;
    const bool vermerkt = vermerke_im_lauf(out.ergebnis.value("run_dir", std::string()), "start", herkunft, &run_uid);
    out.ergebnis = {{"lauf", lauf}, {"run_uid", run_uid}, {"job_id", out.ergebnis.value("job_id", std::string())},
                    {"herkunft_vermerkt", vermerkt}};
    out.run_uid = run_uid;
    return out;
}

// tc_lauf_fortsetzen ------------------------------------------------------------------------------

/// `ordner` ist der aus dem Status: Vorschau, Ausfuehrung und Vermerk meinen damit denselben Lauf, auch wenn
/// es seine Kennung in einem anderen runs_dir noch einmal gibt.
json resume_body(const json& a, const std::string& ordner) {
    json body = {{"from_phase", a.value("ab_phase", std::string())}};
    if (!ordner.empty()) body["run_dir"] = ordner;
    if (!a.value("config_revision", std::string()).empty()) body["config_revision_id"] = a["config_revision"];
    if (!a.value("yaml", std::string()).empty()) body["config_yaml"] = a["yaml"];
    return body;
}

Beschreibung beschreibe_resume(const std::shared_ptr<AppState>&, CrowApp& app, const json& a) {
    const std::string lauf = a.value("lauf", std::string());
    const json status = lauf_status(app, lauf);
    if (status.is_null()) return nicht_moeglich(lauf_fehlt(app, lauf));
    // Dieselbe Pruefung wie in der GUI: ein Probelauf der Resume-Route (Phase, Umfang, Config-Bereiche).
    const std::string ordner = status.value("run_dir", std::string());
    json probe = resume_body(a, ordner);
    probe["dry_run"] = true;
    const auto antwort = rufe_route(app, "POST", "/api/runs/" + url_kodiert(lauf) + "/resume", {}, probe.dump());
    const auto geprueft = aus_route(antwort, "RUN_NOT_FOUND");
    if (!geprueft.ok) {
        WerkzeugErgebnis f = geprueft;
        const json body = antwort.json();
        if (body.is_object()) f.details = body.contains("error") && body["error"].is_object() ? body["error"].value("details", json::object()) : body.value("details", json::object());
        return nicht_moeglich(f);
    }
    Beschreibung b;
    b.ziel_sha256 = hash_von({{"lauf", status.value("run_id", lauf)}, {"status", status.value("status", std::string())},
                              {"ab_phase", a.value("ab_phase", std::string())}, {"config_revision", a.value("config_revision", std::string())},
                              {"config", sha256_hex(a.value("yaml", std::string()))}, {"ordner", ordner}});
    b.ziel_art = "lauf";
    b.ziel_name = lauf;
    b.titel = "Lauf fortsetzen ab " + a.value("ab_phase", std::string()) + ": " + lauf;
    b.zusammenfassung = "Setzt den Lauf " + lauf + " (Status " + status.value("status", std::string()) + ") ab der Phase " +
                        a.value("ab_phase", std::string()) + " fort" + (a.value("yaml", std::string()).empty() ? "." : ", mit der mitgegebenen Config.") + " Ordner: " + ordner;
    b.diff = b.zusammenfassung;
    return b;
}

WerkzeugErgebnis fuehre_resume(const std::shared_ptr<AppState>&, CrowApp& app, const json& a, const json& herkunft) {
    const std::string lauf = a.value("lauf", std::string());
    const std::string ordner = lauf_ordner(app, lauf);
    auto out = aus_route(rufe_route(app, "POST", "/api/runs/" + url_kodiert(lauf) + "/resume", {}, resume_body(a, ordner).dump()), "RUN_NOT_FOUND");
    if (!out.ok) return out;
    std::string run_uid;
    const bool vermerkt = vermerke_im_lauf(ordner, "resume", herkunft, &run_uid);
    out.ergebnis = {{"lauf", out.ergebnis.value("run_id", lauf)}, {"ab_phase", a.value("ab_phase", std::string())},
                    {"job_id", out.ergebnis.value("job_id", std::string())}, {"herkunft_vermerkt", vermerkt}};
    out.run_uid = run_uid;
    return out;
}

// tc_lauf_stoppen ---------------------------------------------------------------------------------

Beschreibung beschreibe_stop(const std::shared_ptr<AppState>&, CrowApp& app, const json& a) {
    const std::string lauf = a.value("lauf", std::string());
    const json status = lauf_status(app, lauf);
    if (status.is_null()) return nicht_moeglich(lauf_fehlt(app, lauf));
    Beschreibung b;
    b.ziel_sha256 = hash_von({{"lauf", status.value("run_id", lauf)}, {"status", status.value("status", std::string())},
                              {"ordner", status.value("run_dir", std::string())}});
    b.ziel_art = "lauf";
    b.ziel_name = lauf;
    b.titel = "Lauf stoppen: " + lauf;
    b.zusammenfassung = "Stoppt den Lauf " + lauf + " (Status " + status.value("status", std::string()) + "). Das bricht die laufende Rechnung ab. Ordner: " + status.value("run_dir", std::string());
    b.diff = b.zusammenfassung;
    return b;
}

WerkzeugErgebnis fuehre_stop(const std::shared_ptr<AppState>&, CrowApp& app, const json& a, const json& herkunft) {
    const std::string lauf = a.value("lauf", std::string());
    const std::string ordner = lauf_ordner(app, lauf);
    json body = json::object();
    if (!ordner.empty()) body["run_dir"] = ordner;
    auto out = aus_route(rufe_route(app, "POST", "/api/runs/" + url_kodiert(lauf) + "/stop", {}, body.dump()), "RUN_NOT_FOUND");
    if (!out.ok) return out;
    std::string run_uid;
    const bool gestoppt = out.ergebnis.value("ok", false);
    const bool vermerkt = gestoppt && vermerke_im_lauf(ordner, "stop", herkunft, &run_uid);
    out.ergebnis = {{"lauf", lauf}, {"gestoppt", gestoppt},
                    {"beendete_jobs", out.ergebnis.value("cancelled_jobs", json::array())}, {"herkunft_vermerkt", vermerkt}};
    out.run_uid = run_uid;
    return out;
}

// tc_live_editor, Operation export ---------------------------------------------------------------

json live_zustand(CrowApp& app, const std::string& sitzung) {
    const auto antwort = rufe_route(app, "GET", "/api/pi/live-image-chat/state", {{"session_id", sitzung}});
    const json body = antwort.json();
    return antwort.status == 200 && body.is_object() ? body : json(nullptr);
}

Beschreibung beschreibe_export(const std::shared_ptr<AppState>&, CrowApp& app, const json& a) {
    const std::string sitzung = a.value("sitzung", std::string());
    const json zustand = live_zustand(app, sitzung);
    if (zustand.is_null()) return nicht_moeglich(WerkzeugErgebnis::fehler("SESSION_NOT_FOUND", "Diese Live-Editor-Sitzung gibt es nicht."));
    const std::string format = a.value("ziel", std::string("png"));
    Beschreibung b;
    b.ziel_sha256 = hash_von({{"sitzung", sitzung}, {"schritte", zustand.value("operation_count", 0)},
                              {"letzter", zustand.contains("next_undo") ? zustand["next_undo"] : json(nullptr)},
                              {"schritt_liste", sha256_hex(zustand.value("operations", json::array()).dump())}, {"format", format}});
    b.ziel_art = "export";
    b.ziel_name = "live_image_export_" + sitzung.substr(0, 8) + "." + format;
    b.titel = "Bild exportieren (" + format + ")";
    b.zusammenfassung = "Schreibt das Bild der Live-Editor-Sitzung nach " + std::to_string(zustand.value("operation_count", 0)) +
                        " Schritten als " + b.ziel_name + " in den Ordner outputs des Laufs. Eine vorhandene Datei dieses Namens wird ersetzt.";
    b.diff = b.zusammenfassung;
    return b;
}

WerkzeugErgebnis fuehre_export(const std::shared_ptr<AppState>&, CrowApp& app, const json& a, const json&) {
    auto out = aus_route(rufe_route(app, "POST", "/api/pi/live-image-chat/export", {},
                                    json({{"session_id", a.value("sitzung", std::string())}, {"format", a.value("ziel", std::string("png"))}}).dump()),
                         "SESSION_NOT_FOUND");
    if (!out.ok) return out;
    out.ergebnis = {{"pfad", out.ergebnis.value("path", std::string())}, {"format", out.ergebnis.value("format", std::string())}};
    return out;
}

// tc_live_editor, Operation vorschlagen ----------------------------------------------------------

constexpr std::size_t kMaxSchritte = 8;

Beschreibung beschreibe_schritte(const std::shared_ptr<AppState>&, CrowApp& app, const json& a) {
    const std::string sitzung = a.value("sitzung", std::string());
    const json zustand = live_zustand(app, sitzung);
    if (zustand.is_null()) return nicht_moeglich(WerkzeugErgebnis::fehler("SESSION_NOT_FOUND", "Diese Live-Editor-Sitzung gibt es nicht."));
    const json schritte = a.value("schritte", json::array());
    if (!schritte.is_array() || schritte.empty() || schritte.size() > kMaxSchritte)
        return nicht_moeglich(WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: 'schritte' braucht 1 bis 8 Operationen {type, params}"));
    Beschreibung b;
    for (const auto& s : schritte) {
        if (!s.is_object() || !s.contains("type"))
            return nicht_moeglich(WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Jeder Schritt braucht {type, params}"));
        const json pruefung = tile_compile::pi::validate_op({{"type", s["type"]}, {"params", s.value("params", json::object())}});
        if (!pruefung.empty())
            return nicht_moeglich(WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Ein Schritt passt nicht: " +
                                                                                    pruefung.value("error", std::string("ungültige Operation"))));
        b.diff += "+ " + s["type"].get<std::string>() + " " + s.value("params", json::object()).dump() + "\n";
    }
    b.ziel_sha256 = hash_von({{"sitzung", sitzung}, {"schritt_liste", sha256_hex(zustand.value("operations", json::array()).dump())},
                              {"schritte", schritte}});
    b.ziel_art = "editor";
    b.ziel_name = "Live Editor";
    b.titel = schritte.size() == 1 ? "Bild bearbeiten: " + schritte[0]["type"].get<std::string>()
                                   : "Bild bearbeiten: " + std::to_string(schritte.size()) + " Schritte";
    b.zusammenfassung = "Wendet diese Schritte im Live-Editor an; sie lassen sich zurücknehmen:\n" + b.diff;
    return b;
}

WerkzeugErgebnis fuehre_schritte(const std::shared_ptr<AppState>&, CrowApp& app, const json& a, const json&) {
    json operationen = json::array();
    for (const auto& s : a.value("schritte", json::array()))
        operationen.push_back({{"type", s["type"]}, {"params", s.value("params", json::object())}});
    auto out = aus_route(rufe_route(app, "POST", "/api/pi/live-image-chat/reapply", {},
                                    json({{"session_id", a.value("sitzung", std::string())}, {"operations", operationen},
                                          {"origin", "dialog"}, {"image", false}}).dump()),
                         "SESSION_NOT_FOUND");
    if (!out.ok) return out;
    out.ergebnis = {{"angewendet", operationen.size()}};
    return out;
}

const Aktion* aktion_von(const std::string& werkzeug, const json& argumente) {
    static const Aktion start{beschreibe_start, fuehre_start};
    static const Aktion resume{beschreibe_resume, fuehre_resume};
    static const Aktion stop{beschreibe_stop, fuehre_stop};
    static const Aktion exportieren{beschreibe_export, fuehre_export};
    if (werkzeug == "tc_lauf_starten") return &start;
    if (werkzeug == "tc_lauf_fortsetzen") return &resume;
    if (werkzeug == "tc_lauf_stoppen") return &stop;
    static const Aktion schritte{beschreibe_schritte, fuehre_schritte};
    if (werkzeug == "tc_live_editor" && argumente.value("operation", std::string()) == "export") return &exportieren;
    if (werkzeug == "tc_live_editor" && argumente.value("operation", std::string()) == "vorschlagen") return &schritte;
    return nullptr;
}

// ---- Vorschau anlegen ---------------------------------------------------------------------------

json ki_feld(const WerkzeugKontext& k, const std::string& werkzeug, const json& argumente, const Beschreibung& b) {
    json feld = {{"weg", k.weg == "ki" ? "ki" : "mcp"}, {"werkzeug", werkzeug}, {"argumente", argumente},
                 {"ziel_sha256", b.ziel_sha256}, {"titel", b.titel}, {"ziel", {{"art", b.ziel_art}, {"name", b.ziel_name}}},
                 {"diff", b.diff}, {"zusammenfassung", b.zusammenfassung}, {"akteur", k.akteur}};
    if (k.weg == "ki") {
        feld["gespraech_id"] = k.gespraech_id;
        feld["aufruf_id"] = k.aufruf_id;
    }
    return feld;
}

/// Die Karte fuer die Oberflaeche (Vertrag 6.2).
json karte_aus(const json& vorschau) {
    const json& ki = vorschau["ki"];
    const std::string preview_id = vorschau.value("preview_id", std::string());
    json karte = {{"typ", "karte"}, {"karte_id", karte_von_vorschau(preview_id)}, {"preview_id", preview_id},
            {"werkzeug", ki.value("werkzeug", std::string())}, {"titel", ki.value("titel", std::string())},
            {"ziel", ki.value("ziel", json::object())}, {"argumente", ki.value("argumente", json::object())},
            {"diff", ki.value("diff", std::string())}, {"ziel_sha256", ki.value("ziel_sha256", std::string())},
            {"laeuft_ab", iso_von(vorschau.value("expires_at_epoch", static_cast<std::int64_t>(0)))},
            {"aufruf_id", ki.value("aufruf_id", std::string())}};
    // Klickmodus: was die Oberflaeche zum Zeigen braucht, ohne den Unterschied zu lesen.
    if (ki.contains("aenderungen")) karte["aenderungen"] = ki["aenderungen"];
    if (karte["argumente"].value("operation", std::string()) == "vorschlagen") karte["schritte"] = karte["argumente"].value("schritte", json::array());
    return karte;
}

/// Antwort eines Vorschau-Werkzeugs, nachdem die Vorschau angelegt ist: Karte (ki) oder
/// REVIEW_REQUIRED (mcp).
WerkzeugErgebnis antwort_nach_anlage(const WerkzeugKontext& k, const json& vorschau) {
    const std::string preview_id = vorschau.value("preview_id", std::string());
    const json& ki = vorschau["ki"];
    if (k.weg == "ki") {
        WerkzeugErgebnis out;
        out.ergebnis = {{"karte_id", karte_von_vorschau(preview_id)}, {"zustand", "wartet_auf_person"},
                        {"hinweis", "Die Person sieht eine Karte und entscheidet. Bis dahin ist nichts geschehen."}};
        out.karte = karte_aus(vorschau);
        out.preview_id = preview_id;
        return out;
    }
    auto out = WerkzeugErgebnis::fehler(
        "REVIEW_REQUIRED", "Noch nichts ausgeführt. Zeige der Person die Zusammenfassung. Erst mit ihrer Zustimmung rufst du das Werkzeug "
                           "noch einmal mit denselben Argumenten auf, dazu preview_id, ziel_sha256, confirmed: true und einer einmal_id.",
        {{"preview_id", preview_id}, {"ziel_sha256", ki.value("ziel_sha256", std::string())},
         {"laeuft_ab", iso_von(vorschau.value("expires_at_epoch", static_cast<std::int64_t>(0)))},
         {"zusammenfassung", ki.value("zusammenfassung", std::string())}});
    out.preview_id = preview_id;
    return out;
}

WerkzeugErgebnis lege_aktion_an(const WerkzeugKontext& k, const std::string& werkzeug, const json& argumente) {
    const Aktion* aktion = aktion_von(werkzeug, argumente);
    if (!aktion) return WerkzeugErgebnis::fehler("INTERNAL", "Für dieses Werkzeug gibt es keine Vorschau.");
    const Beschreibung b = aktion->beschreibe(k.state, *k.app, argumente);
    if (!b.fehler.ok) return b.fehler;
    const json vorschau = speicher(k.state).create_action(werkzeug, {{"ki", ki_feld(k, werkzeug, argumente, b)}}, jetzt(), vorschau_ttl());
    return antwort_nach_anlage(k, vorschau);
}

// ---- Einloesen ----------------------------------------------------------------------------------

struct Einloesung {
    std::string preview_id;
    std::string hash;               // vom Aufrufer; "" = der gespeicherte gilt (Karte: die Person sah genau diese Vorschau)
    std::optional<json> argumente;  // Weg mcp: muessen denen der Vorschau gleichen
    std::string einmal_id;
    std::string weg;
    std::string werkzeug;           // erwartetes Werkzeug; "" = jedes (Karte)
};

/// Loest eine Vorschau ein. Reihenfolge nach Vertrag 6.1, ohne Teileffekt.
WerkzeugErgebnis loese_ein(const std::shared_ptr<AppState>& state, CrowApp& app, const Einloesung& e) {
    std::lock_guard<std::mutex> lock(einloese_mutex());
    // 1. Modus
    if (tile_compile::ki::aktueller_modus() != tile_compile::ki::KiModus::schreiben)
        return WerkzeugErgebnis::fehler("READ_ONLY", "Der Modus erlaubt nur Lesen.");
    // 2. Vorschau. Eine Vorschau eines anderen Wegs (oder der GUI selbst) gibt es hier nicht.
    PiPreviewStore store = speicher(state);
    const auto gefunden = store.get(e.preview_id, jetzt());
    if (!gefunden || !gefunden->contains("ki") || !(*gefunden)["ki"].is_object() || (*gefunden)["ki"].value("weg", std::string()) != e.weg)
        return WerkzeugErgebnis::fehler("NOT_FOUND", "Diese Vorschau gibt es nicht.");
    json vorschau = *gefunden;
    json ki = vorschau["ki"];
    const std::string werkzeug = ki.value("werkzeug", std::string());
    auto mit_id = [&](WerkzeugErgebnis r) { r.preview_id = e.preview_id; return r; };
    if (!e.werkzeug.empty() && e.werkzeug != werkzeug)
        return mit_id(WerkzeugErgebnis::fehler("PREVIEW_PLAN_MISMATCH", "Die Vorschau gehört zu einem anderen Werkzeug."));
    // 7 (vorgezogen, soweit es um die Wiederholung geht): Dieselbe Einmal-Kennung liefert das fruehere Ergebnis.
    std::string zustand = vorschau.value("state", std::string());
    if (ki.value("laeuft", false) && zustand == "pending") zustand = "applying";
    if (zustand == "applied" && ki.contains("ergebnis") && ki.value("einmal_id", std::string()) == e.einmal_id) {
        WerkzeugErgebnis wieder;
        wieder.ergebnis = ki["ergebnis"];
        wieder.ergebnis["wiederholt"] = true;
        return mit_id(wieder);
    }
    // 3. Zustand, 4. Ablauf
    if (zustand == "applied") return mit_id(WerkzeugErgebnis::fehler("PREVIEW_APPLIED", "Diese Vorschau ist schon angewendet."));
    if (zustand == "dismissed") return mit_id(WerkzeugErgebnis::fehler("PREVIEW_DISMISSED", "Diese Vorschau wurde verworfen."));
    if (zustand == "applying") return mit_id(WerkzeugErgebnis::fehler("PREVIEW_APPLYING", "Diese Vorschau wird gerade angewendet oder wurde dabei unterbrochen."));
    if (zustand == "expired") return mit_id(WerkzeugErgebnis::fehler("PREVIEW_EXPIRED", "Diese Vorschau ist abgelaufen. Lege eine neue an."));
    // 5. Hash und Argumente
    if (!e.hash.empty() && e.hash != ki.value("ziel_sha256", std::string()))
        return mit_id(WerkzeugErgebnis::fehler("PREVIEW_PLAN_MISMATCH", "Der Hash passt nicht zu dieser Vorschau."));
    const json argumente = ki.value("argumente", json::object());
    if (e.argumente && *e.argumente != argumente)
        return mit_id(WerkzeugErgebnis::fehler("PREVIEW_PLAN_MISMATCH", "Die Argumente weichen von der Vorschau ab."));

    json herkunft = {{"source", e.weg}, {"preview_id", e.preview_id}};
    if (e.weg == "ki") herkunft["gespraech_id"] = ki.value("gespraech_id", std::string());

    WerkzeugErgebnis ergebnis;
    if (werkzeug == kConfigWerkzeug) {
        // 6. Ziel unveraendert: die Config-Datei ist noch die, zu der die Vorschau gerechnet wurde.
        if (config_quelle_sha(app) != ki.value("quelle_sha256", std::string()))
            return mit_id(WerkzeugErgebnis::fehler("PREVIEW_STATE_CHANGED", "Die Config wurde seit der Vorschau geändert. Lege eine neue Vorschau an."));
        const auto antwort = rufe_route(app, "POST", "/api/pi/action-plans/apply", {},
                                        json({{"plan", vorschau.value("plan", json::object())}, {"preview_id", e.preview_id}, {"confirmed", true}}).dump());
        ergebnis = aus_route(antwort);
        if (!ergebnis.ok) return mit_id(ergebnis);
        const std::string revision = ergebnis.ergebnis.value("revision_id", std::string());
        // Herkunft an der Revision (Vertrag 6.4).
        if (!revision.empty()) state->revision_store.set_source(revision, e.weg, e.preview_id, herkunft.value("gespraech_id", std::string()));
        ergebnis.ergebnis = {{"revision_id", revision}, {"config_sha256", config_quelle_sha(app)},
                             {"gespeichert", ergebnis.ergebnis.value("saved", false)}, {"source", e.weg}};
        ki["revision_id"] = revision;
    } else {
        const Aktion* aktion = aktion_von(werkzeug, argumente);
        if (!aktion) return mit_id(WerkzeugErgebnis::fehler("INTERNAL", "Für dieses Werkzeug gibt es keine Ausführung."));
        // 6. Ziel unveraendert: der Hash wird neu gerechnet.
        const Beschreibung jetzt_b = aktion->beschreibe(state, app, argumente);
        if (!jetzt_b.fehler.ok || jetzt_b.ziel_sha256 != ki.value("ziel_sha256", std::string()))
            return mit_id(WerkzeugErgebnis::fehler("PREVIEW_STATE_CHANGED", "Das Ziel hat sich seit der Vorschau geändert. Lege eine neue Vorschau an."));
        // Die Marke steht vor der Wirkung: Bricht der Prozess dazwischen ab, wird nichts ein zweites Mal ausgefuehrt.
        ki["laeuft"] = true;
        store.annotate(e.preview_id, "ki", ki);
        ergebnis = aktion->fuehre_aus(state, app, argumente, herkunft);
        ki.erase("laeuft");
        if (!ergebnis.ok) {
            store.annotate(e.preview_id, "ki", ki);   // nichts geschehen: Die Vorschau bleibt einloesbar
            return mit_id(ergebnis);
        }
        store.complete(e.preview_id, ergebnis.ergebnis);
    }
    // 7. Einmal-Kennung und Ergebnis festhalten.
    ki["einmal_id"] = e.einmal_id;
    ki["ergebnis"] = ergebnis.ergebnis;
    ki["eingeloest"] = utc_now_iso();
    store.annotate(e.preview_id, "ki", ki);
    return mit_id(ergebnis);
}

/// Zweiter Schritt auf dem Weg mcp. Liefert nullopt, wenn der Aufruf der erste Schritt ist.
std::optional<WerkzeugErgebnis> zweiter_schritt(const WerkzeugKontext& k, const std::string& werkzeug, const json& eingabe,
                                                const char* hash_feld) {
    const std::string preview_id = eingabe.value("preview_id", std::string());
    if (preview_id.empty()) return std::nullopt;   // auch mit confirmed: true ist das der erste Schritt
    if (!eingabe.value("confirmed", false))
        return WerkzeugErgebnis::fehler("REVIEW_REQUIRED", "Ohne confirmed: true wird nichts ausgeführt.", {{"preview_id", preview_id}});
    const std::string einmal_id = eingabe.value("einmal_id", std::string());
    if (einmal_id.size() < 8 || einmal_id.size() > 128)
        return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'einmal_id' braucht 8 bis 128 Zeichen");
    const std::string hash = eingabe.value(hash_feld, std::string());
    if (hash.empty()) return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", std::string("Eingabe: Feld '") + hash_feld + "' fehlt");
    Einloesung e;
    e.preview_id = preview_id;
    e.hash = hash;
    e.einmal_id = einmal_id;
    e.weg = "mcp";
    e.werkzeug = werkzeug;
    if (werkzeug != kConfigWerkzeug) e.argumente = nur_argumente(eingabe);
    return loese_ein(k.state, *k.app, e);
}

/// Ein Werkzeug mit `bestaetigung: vorschau` fuer Laufsteuerung und Export.
WerkzeugErgebnis mit_vorschau(const WerkzeugKontext& k, const std::string& werkzeug, const json& eingabe) {
    // Weg ki: Was das Modell an Bestaetigung mitschickt, wird verworfen; es entsteht immer nur eine Karte.
    if (k.weg != "ki") {
        if (auto zweiter = zweiter_schritt(k, werkzeug, eingabe, "ziel_sha256")) return *zweiter;
    }
    return lege_aktion_an(k, werkzeug, nur_argumente(eingabe));
}

// ---- Werkzeuge ----------------------------------------------------------------------------------

WerkzeugErgebnis tc_config_vorschlag(const WerkzeugKontext& k, const json& eingabe) {
    json aktionen = json::array();
    int nummer = 0;
    for (const auto& a : eingabe["aenderungen"]) {
        if (!a.contains("wert")) return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Jede Änderung braucht 'pfad' und 'wert'");
        aktionen.push_back({{"id", "aenderung_" + std::to_string(++nummer)}, {"type", "config.set"}, {"path", a["pfad"]},
                            {"value", a["wert"]}, {"rationale", a.value("grund", std::string())}});
    }
    if (aktionen.empty()) return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'aenderungen' ist leer");
    const std::string quelle = config_quelle_sha(*k.app);
    const json plan = {{"schema_version", "pi.action-plan.v1"}, {"goal", "Config-Änderung über " + std::string(k.weg == "ki" ? "die eingebaute KI" : "MCP")},
                       {"actions", aktionen}, {"post_conditions", json::array()}};
    const auto antwort = rufe_route(*k.app, "POST", "/api/pi/action-plans/preview", {}, json({{"plan", plan}}).dump());
    const json body = antwort.json();
    if (antwort.status != 200 || !body.is_object() || !body.value("ok", false) || !body.contains("preview")) {
        auto f = aus_route(antwort);
        if (f.ok) f = WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Der Vorschlag ist kein gültiger Plan.");
        if (body.is_object() && body.contains("validation")) f.details = {{"pruefung", body["validation"]}};
        if (f.code == "BAD_REQUEST") f.code = "INVALID_ARGUMENTS";
        return f;
    }
    const json& preview = body["preview"];
    const std::string preview_id = preview.value("preview_id", std::string());
    PiPreviewStore store = speicher(k.state);
    if (!preview.value("config_valid", false)) {
        // Eine ungueltige Config wird nicht vorgeschlagen: Die Vorschau der Route wird gleich verworfen.
        store.transition(preview_id, "dismissed");
        auto f = WerkzeugErgebnis::fehler("CONFIG_INVALID", "Mit diesen Änderungen wäre die Config ungültig.",
                                          {{"pruefung", preview.value("validation", json::object())}});
        f.preview_id = preview_id;
        return f;
    }
    Beschreibung b;
    b.ziel_sha256 = preview.value("plan_sha256", std::string());
    b.ziel_art = "config";
    b.ziel_name = fs::path(k.state->runtime.default_config_path).filename().string();
    b.titel = aktionen.size() == 1 ? "Config ändern: " + aktionen[0]["path"].get<std::string>()
                                   : "Config ändern: " + std::to_string(aktionen.size()) + " Parameter";
    b.diff = zeilen_diff(preview.value("base_yaml", std::string()), preview.value("patched_yaml", std::string()));
    b.zusammenfassung = "Ändert " + std::to_string(aktionen.size()) + " Parameter in " + b.ziel_name + ":\n" + b.diff;
    json feld = ki_feld(k, kConfigWerkzeug, nur_argumente(eingabe), b);
    feld["quelle_sha256"] = quelle;
    json vorher = json::object();
    try {
        vorher = tile_compile::pi::yaml_text_to_json(preview.value("base_yaml", std::string()));
    } catch (const std::exception&) {
    }
    json aenderungen = json::array();
    for (const auto& aktion : aktionen) {
        const std::string pfad = aktion.value("path", std::string());
        const json* alt = &vorher;
        std::size_t ab = 0;
        while (alt && ab <= pfad.size()) {
            const std::size_t punkt = std::min(pfad.find('.', ab), pfad.size());
            const std::string name = pfad.substr(ab, punkt - ab);
            alt = alt->is_object() && alt->contains(name) ? &(*alt)[name] : nullptr;
            ab = punkt + 1;
        }
        aenderungen.push_back({{"pfad", pfad}, {"alt", alt ? *alt : json(nullptr)}, {"neu", aktion["value"]},
                               {"grund", aktion.value("rationale", std::string())}});
    }
    feld["aenderungen"] = aenderungen;
    store.annotate(preview_id, "ki", feld);
    const auto vorschau = store.get(preview_id, jetzt());
    if (!vorschau) return WerkzeugErgebnis::fehler("INTERNAL", "Die Vorschau lässt sich nicht lesen.");
    if (k.weg == "ki") return antwort_nach_anlage(k, *vorschau);
    WerkzeugErgebnis out;
    out.ergebnis = {{"preview_id", preview_id}, {"plan_sha256", b.ziel_sha256}, {"config_sha256", preview.value("config_sha256", std::string())},
                    {"diff", b.diff}, {"laeuft_ab", iso_von(vorschau->value("expires_at_epoch", static_cast<std::int64_t>(0)))},
                    {"hinweis", "Noch nichts geändert. Zeige der Person den Unterschied; erst mit ihrer Zustimmung löst tc_config_anwenden die Vorschau ein."}};
    out.preview_id = preview_id;
    return out;
}

WerkzeugErgebnis tc_config_anwenden(const WerkzeugKontext& k, const json& eingabe) {
    if (auto zweiter = zweiter_schritt(k, kConfigWerkzeug, eingabe, "plan_sha256")) return *zweiter;
    return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'preview_id' fehlt");
}

/// Eine Vorschau-Route, die ein Bild liefert: Das Bild geht als Bildteil mit, die Diagnose als Ergebnis.
WerkzeugErgebnis bild_vorschau(const WerkzeugKontext& k, const json& eingabe, const std::string& route, const json& body) {
    const std::string lauf = eingabe.value("lauf", std::string());
    const auto antwort = rufe_route(*k.app, "POST", "/api/runs/" + url_kodiert(lauf) + "/" + route, {}, body.dump());
    if (antwort.status != 200) return aus_route(antwort, "RUN_NOT_FOUND");
    WerkzeugErgebnis out;
    if (antwort.content_type.rfind("image/", 0) == 0) {
        const json diagnose = json::parse(antwort.diagnose, nullptr, false);
        // Wie tc_bild (Vertrag 12): JPEG, lange Kante hoechstens 1600 Pixel. Breite und Hoehe
        // stehen im Ergebnis, weil die Gespraechsschicht daraus die Bild-Tokens schaetzt.
        const std::vector<unsigned char> bytes(antwort.body.begin(), antwort.body.end());
        cv::Mat bild = cv::imdecode(bytes, cv::IMREAD_COLOR);
        if (bild.empty()) return WerkzeugErgebnis::fehler("RENDER_FAILED", "Die Vorschau liess sich nicht lesen.");
        const int quelle_breite = bild.cols, quelle_hoehe = bild.rows;
        const int kante = 1600;
        const int lang = std::max(bild.cols, bild.rows);
        if (lang > kante) {
            const double faktor = static_cast<double>(kante) / lang;
            cv::resize(bild, bild, cv::Size(std::max(1, static_cast<int>(bild.cols * faktor)),
                                            std::max(1, static_cast<int>(bild.rows * faktor))), 0, 0, cv::INTER_AREA);
        }
        std::vector<unsigned char> jpeg;
        if (!cv::imencode(".jpg", bild, jpeg, {cv::IMWRITE_JPEG_QUALITY, 85}))
            return WerkzeugErgebnis::fehler("RENDER_FAILED", "Das Bild liess sich nicht als JPEG schreiben.");
        out.ergebnis = {{"lauf", lauf}, {"diagnose", diagnose.is_discarded() ? json(nullptr) : diagnose}, {"bild", "liegt bei"},
                        {"breite", bild.cols}, {"hoehe", bild.rows}, {"quelle_breite", quelle_breite}, {"quelle_hoehe", quelle_hoehe},
                        {"medientyp", "image/jpeg"}};
        out.bilder.push_back({std::string(jpeg.begin(), jpeg.end()), "image/jpeg"});
    } else {
        const json diagnose = antwort.json();
        out.ergebnis = {{"lauf", lauf}, {"diagnose", diagnose.is_discarded() ? json(nullptr) : diagnose}};
    }
    return out;
}

WerkzeugErgebnis tc_hms_vorschau(const WerkzeugKontext& k, const json& eingabe) {
    return bild_vorschau(k, eingabe, "hme-preview", {{"params", eingabe.value("parameter", json::object())}});
}

WerkzeugErgebnis tc_bge_vorschau(const WerkzeugKontext& k, const json& eingabe) {
    return bild_vorschau(k, eingabe, "bge-preview",
                         {{"params", eingabe.value("parameter", json::object())}, {"view", eingabe.value("ansicht", std::string("diagnostics"))}});
}

/// Antwort einer Live-Editor-Route ohne das Bild: Das Modell bekommt den Zustand, nicht die Pixel.
WerkzeugErgebnis live_antwort(const InterneAntwort& antwort) {
    auto out = aus_route(antwort, "SESSION_NOT_FOUND");
    if (out.ok && out.ergebnis.is_object()) {
        for (const char* feld : {"image_base64", "image_mime", "chat_history", "operation_history"}) out.ergebnis.erase(feld);
        // Die Route antwortet auch dann mit 200, wenn sie die Operation abgelehnt hat; das Werkzeug sagt es als Fehler.
        if (out.ergebnis.contains("last_error") && out.ergebnis["last_error"].is_string() && !out.ergebnis["last_error"].get<std::string>().empty())
            return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Die Operation wurde nicht angewendet: " + out.ergebnis["last_error"].get<std::string>(),
                                            {{"warnungen", out.ergebnis.value("warnings", json::array())}});
    }
    return out;
}

/// Die Befehle der Befehlsliste des Live Editors (PRESET_COMMANDS in live-image-viewer.js; ein Test der Oberflaeche haelt beide gleich).
const char* const kLiveBefehle =
    "brightnessUp brightnessDown shadowsUp highlightsDown contrastUp contrastDown blackLevel saturationUp saturationDown rmgreen "
    "denoise bilateral sharpen invert reset vibrance temperatureWarm unpurple fixbanding starDesaturation dehaze levels "
    "shadowRecovery highlightRecovery colorBalance localContrast chromaDenoise curves crop";

WerkzeugErgebnis tc_live_editor(const WerkzeugKontext& k, const json& eingabe) {
    const std::string operation = eingabe.value("operation", std::string());
    const std::string sitzung = eingabe.value("sitzung", std::string());
    if (operation == "befehl") {
        // Die Oberflaeche fuehrt den Befehl aus wie ein Klick in ihrer Befehlsliste; Dialoge oeffnet nur sie.
        if (k.weg != "ki") return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "befehl gibt es nur in der eingebauten KI: Er braucht den offenen Live Editor.");
        const std::string befehl = eingabe.value("befehl", std::string());
        const std::string alle = std::string(" ") + kLiveBefehle + " ";
        if (befehl.empty() || befehl.find(' ') != std::string::npos || alle.find(" " + befehl + " ") == std::string::npos)
            return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", std::string("Eingabe: 'befehl' ist einer von: ") + kLiveBefehle);
        const auto zustand = rufe_route(*k.app, "GET", "/api/pi/live-image-chat/state", {{"session_id", sitzung}});
        if (zustand.status != 200) return WerkzeugErgebnis::fehler("SESSION_NOT_FOUND", "Diese Live-Editor-Sitzung gibt es nicht mehr.");
        WerkzeugErgebnis out;
        json auftrag = {{"aktion", "live_befehl"}, {"sitzung", sitzung}, {"befehl", befehl}};
        if (eingabe.contains("werte") && eingabe["werte"].is_object() && eingabe["werte"].contains("type")) {
            // Werte, mit denen der Dialog oeffnet: dieselbe Pruefung wie beim Anwenden.
            const json op = {{"type", eingabe["werte"]["type"]}, {"params", eingabe["werte"].value("params", json::object())}};
            const json pruefung = tile_compile::pi::validate_op(op);
            if (!pruefung.empty())
                return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: 'werte' passt nicht: " + pruefung.value("error", std::string("ungültige Operation")));
            auftrag["werte"] = op;
        }
        out.ergebnis = {{"oberflaeche", auftrag},
                        {"hinweis", "Der Live Editor führt den Befehl nach dieser Antwort aus, wie ein Klick in seiner Befehlsliste. Ein Befehl mit "
                                    "Dialog (etwa blackLevel, levels, colorBalance, curves, crop) öffnet seinen Dialog mit Live-Vorschau; die "
                                    "Person stellt ein und klickt Anwenden. Das Ergebnis siehst du erst mit zustand in einer späteren Runde."}};
        return out;
    }
    if (operation == "vorschlagen") {
        if (k.weg != "ki") return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "vorschlagen gibt es nur in der eingebauten KI.");
        return mit_vorschau(k, "tc_live_editor", eingabe);
    }
    if (operation == "export") {
        const std::string format = eingabe.value("ziel", std::string("png"));
        if (format != "png" && format != "fits") return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: Feld 'ziel' ist png oder fits");
        json mit_format = eingabe;
        mit_format["ziel"] = format;
        return mit_vorschau(k, "tc_live_editor", mit_format);
    }
    // Sitzungs-Operationen lassen sich zuruecknehmen und schreiben keine Datei ausserhalb der Sitzung: ohne Vorschau.
    const json body_sitzung = {{"session_id", sitzung}};
    if (operation == "undo") return live_antwort(rufe_route(*k.app, "POST", "/api/pi/live-image-chat/undo", {}, body_sitzung.dump()));
    if (operation == "redo") return live_antwort(rufe_route(*k.app, "POST", "/api/pi/live-image-chat/redo", {}, body_sitzung.dump()));
    if (operation == "zustand") return live_antwort(rufe_route(*k.app, "GET", "/api/pi/live-image-chat/state", {{"session_id", sitzung}}));
    // setzen
    if (!eingabe.contains("werte") || !eingabe["werte"].is_object() || !eingabe["werte"].contains("type"))
        return WerkzeugErgebnis::fehler("INVALID_ARGUMENTS", "Eingabe: 'werte' braucht die Operation als {type, params}");
    const json op = {{"type", eingabe["werte"]["type"]}, {"params", eingabe["werte"].value("params", json::object())}};
    const auto erste = rufe_route(*k.app, "POST", "/api/pi/live-image-chat", {}, json({{"session_id", sitzung}, {"operation", op}}).dump());
    const json body = erste.json();
    // Dialog-Operationen schlaegt die Route nur vor; angewendet werden sie wie aus dem Dialog der GUI.
    if (erste.status == 200 && body.is_object() && body.value("requires_confirmation", false))
        return live_antwort(rufe_route(*k.app, "POST", "/api/pi/live-image-chat/reapply", {},
                                       json({{"session_id", sitzung}, {"operations", json::array({op})}, {"origin", "dialog"}}).dump()));
    return live_antwort(erste);
}

Werkzeug schreiben(const std::string& name, const std::string& bestaetigung, std::vector<std::string> wege,
                   const std::string& beschreibung, json schema,
                   std::function<WerkzeugErgebnis(const WerkzeugKontext&, const json&)> fn) {
    Werkzeug w = lesen(name, beschreibung, std::move(schema), std::move(fn));
    w.art = "schreiben";
    w.bestaetigung = bestaetigung;
    w.wege = std::move(wege);
    return w;
}

/// Die Felder des zweiten Schritts (Vertrag 6.3).
json mit_bestaetigung(json felder) {
    felder["preview_id"] = text_feld("Zweiter Schritt (nur MCP): die Kennung aus REVIEW_REQUIRED", 128);
    felder["ziel_sha256"] = text_feld("Zweiter Schritt (nur MCP): der Hash aus REVIEW_REQUIRED", 128);
    felder["confirmed"] = {{"type", "boolean"}, {"description", "Zweiter Schritt (nur MCP): true, wenn die Person zugestimmt hat"}};
    felder["einmal_id"] = text_feld("Zweiter Schritt (nur MCP): eine selbst gewählte Kennung, 8 bis 128 Zeichen; dieselbe Kennung führt nichts doppelt aus", 128);
    return felder;
}

const char* const kVorschauSatz =
    " Wirkt nicht sofort: In der eingebauten KI entsteht eine Karte, die die Person bestätigt. Über MCP antwortet der erste Aufruf mit "
    "REVIEW_REQUIRED und einer Vorschau; erst der zweite Aufruf mit preview_id, ziel_sha256, confirmed und einmal_id führt aus.";

}  // namespace

std::vector<Werkzeug> schreibwerkzeuge() {
    const json aenderung = objekt_schema({{"pfad", text_feld("Config-Pfad mit Punkten, etwa stacking.sigma_clip.kappa", 300)},
                                          {"wert", {{"description", "Der neue Wert"}}},
                                          {"grund", text_feld("Warum diese Änderung", 1000)}},
                                         json::array({"pfad", "wert"}));
    return {
        schreiben("tc_config_vorschlag", "vorschau", {"ki", "mcp"},
                  "Schlägt Änderungen an der Config vor und legt dafür eine Vorschau an; geändert wird dabei nichts. In der eingebauten KI "
                  "sieht die Person eine Karte mit dem Unterschied. Über MCP liefert es preview_id, plan_sha256 und den Unterschied; "
                  "tc_config_anwenden löst die Vorschau ein.",
                  objekt_schema({{"aenderungen", {{"type", "array"}, {"description", "Die Änderungen als Paare aus Pfad und Wert"}, {"items", aenderung}}},
                                 {"lauf", text_feld("Lauf, auf den sich der Vorschlag bezieht (nur zur Einordnung)", 300)}},
                                json::array({"aenderungen"})),
                  tc_config_vorschlag),
        schreiben("tc_config_anwenden", "vorschau", {"mcp"},
                  "Löst eine Vorschau von tc_config_vorschlag ein und speichert die Config. Nur nach Zustimmung der Person.",
                  objekt_schema({{"preview_id", text_feld("Kennung aus tc_config_vorschlag", 128)},
                                 {"plan_sha256", text_feld("Hash aus tc_config_vorschlag", 128)},
                                 {"confirmed", {{"type", "boolean"}, {"description", "true, wenn die Person zugestimmt hat"}}},
                                 {"einmal_id", text_feld("Selbst gewählte Kennung, 8 bis 128 Zeichen; dieselbe Kennung führt nichts doppelt aus", 128)}},
                                json::array({"preview_id", "plan_sha256", "confirmed", "einmal_id"})),
                  tc_config_anwenden),
        schreiben("tc_hms_vorschau", "keine", {"ki", "mcp"},
                  "Rechnet die Vorschau des HyperMetric Stretch für einen Lauf mit den gegebenen Parametern. Ändert nichts am Lauf.",
                  objekt_schema({{"lauf", text_feld("Lauf-Kennung", 300)},
                                 {"parameter", {{"type", "object"}, {"description", "Parameter der HMS-Vorschau, wie sie die Oberfläche sendet"}}}},
                                json::array({"lauf"})),
                  tc_hms_vorschau),
        schreiben("tc_bge_vorschau", "keine", {"ki", "mcp"},
                  "Rechnet die Vorschau der Hintergrundextraktion für einen Lauf mit den gegebenen Parametern. Ändert nichts am Lauf.",
                  objekt_schema({{"lauf", text_feld("Lauf-Kennung", 300)},
                                 {"parameter", {{"type", "object"}, {"description", "Parameter der BGE-Vorschau, wie sie die Oberfläche sendet"}}},
                                 {"ansicht", wahl_feld("diagnostics liefert Kennzahlen, die anderen ein Bild", {"diagnostics", "corrected", "original", "background"})}},
                                json::array({"lauf"})),
                  tc_bge_vorschau),
        schreiben("tc_lauf_starten", "vorschau", {"ki", "mcp"},
                  std::string("Startet einen neuen Lauf über Eingabe-Ordner innerhalb der freigegebenen Verzeichnisse. Eine optionale yaml wird als Config für diesen neuen Lauf verwendet und dort als unveränderlicher Snapshot gespeichert; bestehende Lauf-Ordner werden nicht geändert.") + kVorschauSatz,
                  objekt_schema(mit_bestaetigung({{"name", text_feld("Name des Laufs", 200)},
                                                  {"eingabe_ordner", {{"type", "array"}, {"description", "Ordner mit den Frames"}, {"items", text_feld("Ordner", 2000)}}},
                                                  {"muster", text_feld("Dateimuster, etwa *.fits", 200)},
                                                  {"farbmodus", wahl_feld("Farbmodus der Frames", {"OSC", "MONO"})},
                                                  {"yaml", text_feld("Config als YAML; ohne sie gilt die aktuelle Config", 200000)}}),
                                json::array({"eingabe_ordner"})),
                  [](const WerkzeugKontext& k, const json& e) { return mit_vorschau(k, "tc_lauf_starten", e); }),
        schreiben("tc_lauf_fortsetzen", "vorschau", {"ki", "mcp"},
                  std::string("Setzt einen vorhandenen Lauf ab einer Phase fort. Geprüft wird wie in der Oberfläche, ob die Phase und die Config dazu passen.") + kVorschauSatz,
                  objekt_schema(mit_bestaetigung({{"lauf", text_feld("Lauf-Kennung", 300)},
                                                  {"ab_phase", text_feld("Phase, ab der neu gerechnet wird", 100)},
                                                  {"config_revision", text_feld("Kennung einer Config-Revision", 100)},
                                                  {"yaml", text_feld("Config als YAML", 200000)}}),
                                json::array({"lauf", "ab_phase"})),
                  [](const WerkzeugKontext& k, const json& e) { return mit_vorschau(k, "tc_lauf_fortsetzen", e); }),
        schreiben("tc_lauf_stoppen", "vorschau", {"ki", "mcp"},
                  std::string("Stoppt einen laufenden Lauf; die laufende Rechnung wird abgebrochen.") + kVorschauSatz,
                  objekt_schema(mit_bestaetigung({{"lauf", text_feld("Lauf-Kennung", 300)}}), json::array({"lauf"})),
                  [](const WerkzeugKontext& k, const json& e) { return mit_vorschau(k, "tc_lauf_stoppen", e); }),
        schreiben("tc_live_editor", "vorschau", {"ki", "mcp"},
                  "Bearbeitet das Bild einer offenen Live-Editor-Sitzung. setzen wendet eine Operation an ({type, params}, alle genannten "
                  "Parameter sind nötig): brightness {midtones, shadows, highlights je -1..1}; contrast, saturation, vibrance, "
                  "color_temperature {amount -1..1}; levels {black 0..1, white 0..1, gamma 0.1..5, black < white} für Schwarzpunkt/Schwarzwert, "
                  "Weißpunkt und Gamma (Gamma < 1 hellt die Mitteltöne auf, > 1 dunkelt sie ab); curves {points: 2 bis 32 Paare [x, y] in 0..1}; "
                  "shadow_recovery, highlight_recovery {strength 0..1}; color_balance {red, green, blue je -1..1}; local_contrast {strength 0..1, "
                  "radius 0.5..10}; sharpen {amount 0..1, radius 0.5..5}; denoise {strength 0..1, luminance true|false}; chroma_denoise "
                  "{strength 0..1, protect 0..1}; bilateral {d 3..15 ganzzahlig, sigma_color 10..150, sigma_space 10..150}; rmgreen {strength 0..1}; "
                  "unpurple, star_desaturation, dehaze {amount 0..1}; fixbanding {amount 0..1, sigma 0.5..5}; crop {x, y, w, h in Pixeln}; "
                  "invert {}. Nennt die Person einen Wert (etwa „Schwarzpunkt 0,03, Gamma 0,9“), ist das ein Auftrag: die passende Operation "
                  "wählen und setzen, nicht zurückfragen. undo und redo nehmen einen Schritt zurück oder wieder vor, zustand liest die "
                  "Schritte; das wirkt sofort und lässt sich zurücknehmen. "
                  "befehl (nur eingebaute KI) lässt den Editor einen Befehl seiner Befehlsliste ausführen wie ein Klick; so öffnest du auf "
                  "Wunsch („öffne den Dialog“, „zeig mir den Regler“) den Dialog mit Live-Vorschau, in dem die Person selbst einstellt und "
                  "Anwenden klickt: blackLevel und levels (Schwarzpunkt, Weißpunkt, Gamma), shadowRecovery, highlightRecovery, colorBalance, "
                  "localContrast, chromaDenoise, curves, crop. Mit werte ({type, params}) öffnet der Dialog mit diesen Werten statt mit seinen "
                  "Vorgaben. Die übrigen Befehle wirken sofort wie ihr Klick. "
                  "export schreibt eine Datei (ziel: png oder fits) in den Ordner outputs des Laufs und braucht die Bestätigung der Person "
                  "(Karte, über MCP REVIEW_REQUIRED und ein zweiter Aufruf).",
                  objekt_schema(mit_bestaetigung({{"sitzung", text_feld("Kennung der Live-Editor-Sitzung", 200)},
                                                  {"operation", wahl_feld("Was geschehen soll", {"setzen", "undo", "redo", "zustand", "befehl", "export", "vorschlagen"})},
                                                  {"schritte", {{"type", "array"}, {"description", "Bei vorschlagen: 1 bis 8 Operationen [{type, params}]; die Person sieht eine Karte mit Vorschau und wendet sie an"}, {"items", {{"type", "object"}}}}},
                                                  {"befehl", text_feld(std::string("Bei befehl: die Kennung, eine von: ") + kLiveBefehle, 40)},
                                                  {"werte", {{"type", "object"}, {"description", "Bei setzen: die Operation als {type, params}. Bei befehl (freiwillig): die Werte, mit denen der Dialog öffnet"}}},
                                                  {"ziel", wahl_feld("Bei export: das Dateiformat", {"png", "fits"})}}),
                                json::array({"sitzung", "operation"})),
                  tc_live_editor),
    };
}

// ---- Karten -------------------------------------------------------------------------------------

namespace {

int status_von(const std::string& code) {
    if (code.empty()) return 200;
    if (code == "NOT_FOUND") return 404;
    if (code == "INVALID_ARGUMENTS" || code == "BAD_REQUEST") return 400;
    if (code == "READ_ONLY") return 403;
    if (code == "INTERNAL") return 500;
    return 409;
}

std::string zustand_von(const json& vorschau) {
    const std::string state = vorschau.value("state", std::string());
    if (state == "applied") return "angewendet";
    if (state == "dismissed") return "verworfen";
    if (state == "expired") return "abgelaufen";
    if (state == "applying" || (vorschau.contains("ki") && vorschau["ki"].value("laeuft", false))) return "laeuft";
    return "wartet";
}

}  // namespace

KartenAntwort karte_lesen(const std::shared_ptr<AppState>& state, const std::string& karte_id) {
    const std::string preview_id = vorschau_von_karte(karte_id);
    const auto vorschau = preview_id.empty() ? std::nullopt : speicher(state).get(preview_id, jetzt());
    if (!vorschau || !vorschau->contains("ki") || (*vorschau)["ki"].value("weg", std::string()) != "ki")
        return {404, "NOT_FOUND", "Diese Karte gibt es nicht.", json::object()};
    json karte = karte_aus(*vorschau);
    karte["zustand"] = zustand_von(*vorschau);
    if ((*vorschau)["ki"].contains("ergebnis")) karte["ergebnis"] = (*vorschau)["ki"]["ergebnis"];
    return {200, "", "", karte};
}

KartenAntwort karte_anwenden(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& karte_id,
                             const std::string& einmal_id) {
    const auto start = std::chrono::steady_clock::now();
    const std::string preview_id = vorschau_von_karte(karte_id);
    if (preview_id.empty()) return {404, "NOT_FOUND", "Diese Karte gibt es nicht.", json::object()};
    if (einmal_id.size() < 8 || einmal_id.size() > 128)
        return {400, "INVALID_ARGUMENTS", "einmal_id braucht 8 bis 128 Zeichen.", json::object()};
    Einloesung e;
    e.preview_id = preview_id;
    e.einmal_id = einmal_id;
    e.weg = "ki";
    WerkzeugErgebnis ergebnis;
    try {
        ergebnis = loese_ein(state, app, e);
    } catch (const std::exception& ex) {
        std::cerr << "[ki] Karte fehlgeschlagen: " << tile_compile::ki::entferne_keys(ex.what()) << std::endl;
        ergebnis = WerkzeugErgebnis::fehler("INTERNAL", "Die Karte ist unerwartet fehlgeschlagen.");
    }
    // Die Karte kennt Werkzeug und Gespraech; fuer Protokoll und Notiz werden sie nachgelesen.
    const auto vorschau = speicher(state).get(preview_id, jetzt());
    const json ki = vorschau && vorschau->contains("ki") ? (*vorschau)["ki"] : json::object();
    const std::string werkzeug = ki.value("werkzeug", std::string("karte"));
    const std::string gespraech_id = ki.value("gespraech_id", std::string());
    try {
        protokolliere(state, "ki", werkzeug, gespraech_id, preview_id, {{"karte_id", karte_id}, {"aktion", "anwenden"}},
                      ergebnis.ok ? "OK" : ergebnis.code, "person",
                      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
    } catch (const std::exception& ex) {
        std::cerr << "[ki] Protokoll fehlgeschlagen: " << ex.what() << std::endl;
    }
    const std::string titel = ki.value("titel", std::string("Karte"));
    if (!ergebnis.ok) {
        if (ergebnis.code != "NOT_FOUND")
            merke_notiz(state, gespraech_id, "Die Person wollte die Karte „" + titel + "“ anwenden; das ist fehlgeschlagen: " + ergebnis.code + ", " + ergebnis.meldung);
        return {status_von(ergebnis.code), ergebnis.code, ergebnis.meldung, ergebnis.details};
    }
    const bool wiederholt = ergebnis.ergebnis.value("wiederholt", false);
    if (!wiederholt)
        merke_notiz(state, gespraech_id, "Die Person hat die Karte „" + titel + "“ angewendet. Ergebnis: " +
                                             ergebnis.ergebnis.dump(-1, ' ', false, json::error_handler_t::replace));
    std::string meldung = "Angewendet.";
    if (werkzeug == kConfigWerkzeug) meldung = "Config gespeichert (Revision " + ergebnis.ergebnis.value("revision_id", std::string()) + ").";
    else if (werkzeug == "tc_lauf_starten") meldung = "Lauf gestartet: " + ergebnis.ergebnis.value("lauf", std::string());
    else if (werkzeug == "tc_lauf_fortsetzen") meldung = "Lauf wird fortgesetzt ab " + ergebnis.ergebnis.value("ab_phase", std::string()) + ".";
    else if (werkzeug == "tc_lauf_stoppen") meldung = ergebnis.ergebnis.value("gestoppt", false) ? "Lauf gestoppt." : "Es lief nichts mehr, das zu stoppen war.";
    // Nur der Export nennt eine Datei; angewendete Schritte sind einfach angewendet.
    else if (werkzeug == "tc_live_editor" && !ergebnis.ergebnis.value("pfad", std::string()).empty())
        meldung = "Exportiert: " + ergebnis.ergebnis.value("pfad", std::string());
    return {200, "", "", {{"ok", true}, {"meldung", meldung}, {"ergebnis", ergebnis.ergebnis}, {"zustand", "angewendet"}}};
}

KartenAntwort karte_vorschau(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& karte_id, int edge) {
    const KartenAntwort karte = karte_lesen(state, karte_id);
    if (!karte.code.empty()) return karte;
    const json argumente = karte.daten.value("argumente", json::object());
    if (argumente.value("operation", std::string()) != "vorschlagen") return {404, "NOT_FOUND", "Diese Karte hat keine Vorschau.", {}};
    const Beschreibung jetzt_b = beschreibe_schritte(state, app, argumente);
    if (!jetzt_b.fehler.ok || jetzt_b.ziel_sha256 != karte.daten.value("ziel_sha256", std::string()))
        return {409, "PREVIEW_STATE_CHANGED", "Das Bild hat inzwischen andere Schritte.", {}};
    json body = {{"session_id", argumente.value("sitzung", std::string())}, {"operations", argumente.value("schritte", json::array())}};
    if (edge > 0) body["edge"] = edge;
    const auto antwort = rufe_route(app, "POST", "/api/pi/live-image-chat/preview-operation", {}, body.dump());
    const json bild = antwort.json();
    if (antwort.status != 200 || !bild.is_object() || !bild.contains("image_base64"))
        return {409, "PREVIEW_FAILED", "Die Vorschau lässt sich nicht rechnen.", {}};
    return {200, "", "", {{"image_base64", bild["image_base64"]}, {"image_mime", bild.value("image_mime", std::string("image/jpeg"))}}};
}

KartenAntwort karte_verwerfen(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& karte_id) {
    const std::string preview_id = vorschau_von_karte(karte_id);
    std::lock_guard<std::mutex> lock(einloese_mutex());
    PiPreviewStore store = speicher(state);
    const auto vorschau = preview_id.empty() ? std::nullopt : store.get(preview_id, jetzt());
    if (!vorschau || !vorschau->contains("ki") || (*vorschau)["ki"].value("weg", std::string()) != "ki")
        return {404, "NOT_FOUND", "Diese Karte gibt es nicht.", json::object()};
    const json& ki = (*vorschau)["ki"];
    const std::string zustand = zustand_von(*vorschau);
    if (zustand == "angewendet") return {409, "PREVIEW_APPLIED", "Diese Karte ist schon angewendet.", json::object()};
    if (zustand == "laeuft") return {409, "PREVIEW_APPLYING", "Diese Karte wird gerade angewendet.", json::object()};
    if (zustand != "verworfen") {
        // Die Config-Vorschau gehoert der Plan-Route: Verworfen wird ueber sie.
        const bool ok = ki.value("werkzeug", std::string()) == kConfigWerkzeug
            ? rufe_route(app, "POST", "/api/pi/action-plans/previews/" + url_kodiert(preview_id) + "/dismiss", {}, "{}").status == 200
            : store.transition(preview_id, "dismissed");
        if (!ok) return {409, "PREVIEW_STATE_CHANGED", "Die Karte lässt sich nicht mehr verwerfen.", json::object()};
        merke_notiz(state, ki.value("gespraech_id", std::string()), "Die Person hat die Karte „" + ki.value("titel", std::string()) + "“ verworfen.");
        try {
            protokolliere(state, "ki", ki.value("werkzeug", std::string("karte")), ki.value("gespraech_id", std::string()), preview_id,
                          {{"karte_id", karte_id}, {"aktion", "verwerfen"}}, "OK", "person", 0);
        } catch (const std::exception& ex) {
            std::cerr << "[ki] Protokoll fehlgeschlagen: " << ex.what() << std::endl;
        }
    }
    return {204, "", "", json::object()};
}

std::vector<std::string> nimm_notizen(const std::shared_ptr<AppState>& state, const std::string& gespraech_id) {
    std::vector<std::string> out;
    if (!gespraech_gueltig(gespraech_id)) return out;
    std::lock_guard<std::mutex> lock(notiz_mutex());
    const fs::path datei = gespraech_ordner(state, gespraech_id) / "notizen.json";
    json liste;
    {
        std::ifstream in(datei);
        if (!in) return out;
        liste = json::parse(in, nullptr, false);
    }
    std::error_code ec;
    fs::remove(datei, ec);
    if (liste.is_array())
        for (const auto& eintrag : liste)
            if (eintrag.is_string()) out.push_back(eintrag.get<std::string>());
    return out;
}

}  // namespace tile_compile::werkzeuge
