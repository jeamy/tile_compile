#include "services/ki/ki_altbestand.hpp"

#include "app_state.hpp"
#include "services/ki/ki_modus.hpp"
#include "services/pi/pi_database.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include "time_utils.hpp"

#include <sqlite3.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace tile_compile::ki {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::mutex& bericht_mutex() { static std::mutex m; return m; }
json& bericht_ablage() { static json b = json::object(); return b; }
bool& sperre_ablage() { static bool s = false; return s; }

// Eintraege, die schon fuer sich den Altbestand anzeigen und immer entfernt werden.
const char* const kAusloeser[] = {
    "context_chat", "run_chat", "pi_decisions", "memories.jsonl", "shadow_predictions.jsonl",
    "jev_decisions_settings.json", "jev_decisions.log", "pi_agent_traffic.log"};
// Eintraege, die auch neben einer alten Datenbank bleiben.
const std::set<std::string> kBleibt = {"ki_gespraeche", "ki_verbrauch.jsonl", "scan_metrics_cache"};

struct Lauf {
    json geloescht = json::array();
    json reste = json::array();
    bool gesperrt = false;
    bool alte_datenbank = false;
};

bool vorhanden(const fs::path& pfad) {
    std::error_code ec;
    const auto st = fs::symlink_status(pfad, ec);
    return !ec && st.type() != fs::file_type::not_found;
}

// Entfernt den Eintrag selbst; einer Verknuepfung wird nicht gefolgt.
bool entferne(const fs::path& pfad, Lauf& lauf) {
    if (!vorhanden(pfad)) return true;
    std::error_code ec;
    fs::remove_all(pfad, ec);
    if (ec || vorhanden(pfad)) {
        lauf.reste.push_back({{"pfad", pfad.string()}, {"grund", ec ? ec.message() : std::string("nicht entfernt")}});
        return false;
    }
    lauf.geloescht.push_back(pfad.string());
    return true;
}

enum class DbStand { fehlt, aktuell, alt, unklar };

DbStand datenbank_stand(const fs::path& datei, std::string& grund) {
    std::error_code ec;
    const auto st = fs::symlink_status(datei, ec);
    if (ec || st.type() == fs::file_type::not_found) return DbStand::fehlt;
    if (!fs::is_regular_file(st)) return DbStand::alt;
    if (fs::file_size(datei, ec) == 0 && !ec) return DbStand::aktuell;
    sqlite3* db = nullptr;
    int rc = sqlite3_open_v2(datei.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr);
    DbStand stand = DbStand::unklar;
    auto lies_zahl = [&](const char* sql, long long& wert) {
        sqlite3_stmt* st2 = nullptr;
        rc = sqlite3_prepare_v2(db, sql, -1, &st2, nullptr);
        if (rc == SQLITE_OK) {
            rc = sqlite3_step(st2);
            if (rc == SQLITE_ROW) { wert = sqlite3_column_int64(st2, 0); rc = SQLITE_OK; }
        }
        sqlite3_finalize(st2);
        return rc == SQLITE_OK;
    };
    if (rc == SQLITE_OK) {
        sqlite3_busy_timeout(db, 2000);
        long long version = 0, tabellen = 0;
        if (lies_zahl("PRAGMA user_version", version) && lies_zahl("SELECT count(*) FROM sqlite_master", tabellen)) {
            if (version >= tile_compile::pi::kPiDatabaseSchemaVersion) stand = DbStand::aktuell;
            else if (version == 0 && tabellen == 0) stand = DbStand::aktuell;
            else stand = DbStand::alt;
        }
    }
    // Nur "keine Datenbank" und "beschaedigt" gelten als unlesbar; ein Zugriffsfehler loescht nichts.
    if (stand == DbStand::unklar) {
        if (rc == SQLITE_NOTADB || rc == SQLITE_CORRUPT) stand = DbStand::alt;
        else grund = db ? sqlite3_errmsg(db) : "nicht zu oeffnen";
    }
    if (db) sqlite3_close(db);
    return stand;
}

void bereinige_pi_ordner(const fs::path& ordner, Lauf& lauf) {
    std::error_code ec;
    if (!fs::is_directory(ordner, ec) || ec) return;
    const fs::path datei = ordner / tile_compile::pi::kPiDatabaseFileName;
    std::string grund;
    const DbStand stand = datenbank_stand(datei, grund);
    if (stand == DbStand::unklar)
        lauf.reste.push_back({{"pfad", datei.string()}, {"grund", "Stand nicht lesbar: " + grund}});
    if (stand == DbStand::alt) {
        lauf.alte_datenbank = true;
        // Die Datenbank zuerst: Bleibt sie liegen, bleibt der PI-Speicher aus.
        if (!entferne(datei, lauf)) lauf.gesperrt = true;
        entferne(fs::path(datei.string() + "-wal"), lauf);
        entferne(fs::path(datei.string() + "-shm"), lauf);
        std::vector<fs::path> eintraege;
        for (fs::directory_iterator it(ordner, ec), ende; !ec && it != ende; it.increment(ec)) eintraege.push_back(it->path());
        if (ec) lauf.reste.push_back({{"pfad", ordner.string()}, {"grund", ec.message()}});
        for (const auto& eintrag : eintraege)
            if (!kBleibt.count(eintrag.filename().string())) entferne(eintrag, lauf);
        return;
    }
    for (const char* name : kAusloeser) entferne(ordner / name, lauf);
}

// Laufordner: alles unter dem Runs-Verzeichnis, das einen Ordner "artifacts" hat. Verknuepfungen
// wird nicht gefolgt; ein nicht lesbarer Ordner wird gemeldet und uebersprungen.
void bereinige_laufordner(const fs::path& ordner, int tiefe, Lauf& lauf) {
    static const std::set<std::string> kNichtHinein = {"artifacts", "outputs", "cache", "logs", "work", "tmp"};
    std::error_code ec;
    const auto st = fs::symlink_status(ordner, ec);
    if (ec || !fs::is_directory(st)) return;
    const fs::path artefakte = ordner / "artifacts";
    const auto ast = fs::symlink_status(artefakte, ec);
    if (!ec && fs::is_directory(ast)) {
        entferne(artefakte / "pi_run_chat_history.json", lauf);
        entferne(artefakte / "pi_outcome_recorded.json", lauf);
    }
    if (tiefe <= 0) return;
    ec.clear();
    fs::directory_iterator it(ordner, ec);
    if (ec) {
        lauf.reste.push_back({{"pfad", ordner.string()}, {"grund", "Laufordner nicht lesbar: " + ec.message()}});
        return;
    }
    std::vector<fs::path> unterordner;
    for (fs::directory_iterator ende; !ec && it != ende; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.empty() || name[0] == '.' || kNichtHinein.count(name)) continue;
        std::error_code sec;
        if (fs::is_directory(it->symlink_status(sec)) && !sec) unterordner.push_back(it->path());
    }
    for (const auto& unter : unterordner) bereinige_laufordner(unter, tiefe - 1, lauf);
}

// Alte Schluessel in ui_state.json. "pi.storage_dir" bleibt.
void bereinige_ui_state(const std::shared_ptr<AppState>& state, Lauf& lauf) {
    const fs::path pfad = state->runtime.runtime_dir / "ui_state.json";
    json inhalt;
    {
        std::ifstream in(pfad);
        if (!in) return;
        inhalt = json::parse(in, nullptr, false);
    }
    if (!inhalt.is_object()) return;
    std::vector<std::string> entfernt;
    if (inhalt.erase("ai")) entfernt.push_back("ai");
    if (inhalt.contains("gui2") && inhalt["gui2"].is_object() && inhalt["gui2"].erase("scanAi")) entfernt.push_back("gui2.scanAi");
    // Der gemerkte Lauf-Bezug zeigt in die alte Datenbank.
    if (lauf.alte_datenbank && inhalt.erase("pi_active_context")) entfernt.push_back("pi_active_context");
    if (entfernt.empty()) return;
    const fs::path neu = fs::path(pfad.string() + ".neu");
    {
        std::ofstream out(neu, std::ios::trunc);
        out << inhalt.dump(2);
        if (!out) { lauf.reste.push_back({{"pfad", pfad.string()}, {"grund", "nicht schreibbar"}}); return; }
    }
    std::error_code ec;
    fs::rename(neu, pfad, ec);
    if (ec) { lauf.reste.push_back({{"pfad", pfad.string()}, {"grund", ec.message()}}); fs::remove(neu, ec); return; }
    for (const auto& name : entfernt) lauf.geloescht.push_back(pfad.string() + "#" + name);
    std::lock_guard<std::mutex> lk(state->state_mutex);
    state->ui_state_loaded = false;
}

}  // namespace

json altbestand_bereinigen(const std::shared_ptr<AppState>& state) {
    Lauf lauf;
    const auto& rt = state->runtime;
    // Testnaht: Die Tests starten das Backend mit dem echten Projektordner; die festen Orte unter
    // dem Projektordner liegen fuer sie in ihrem eigenen Verzeichnis.
    fs::path projekt = rt.project_root;
    if (const char* roh = std::getenv("TILE_COMPILE_KI_ALTBESTAND_PROJEKT"); roh && *roh) projekt = fs::path(roh);

    // PI-Speicherordner, jeder einmal.
    std::vector<fs::path> kandidaten = {tile_compile::pi::default_pi_storage_dir(state),
                                        tile_compile::pi::pi_storage_dir(state),
                                        projekt / "runs" / ".pi_memory"};
    if (const char* roh = std::getenv("TILE_COMPILE_PI_STORAGE_DIR"); roh && *roh) {
        const fs::path p(roh);
        kandidaten.push_back(p.is_absolute() ? p : projekt / p);
    }
    std::set<std::string> gesehen;
    for (const auto& kandidat : kandidaten) {
        std::error_code ec;
        const fs::path echt = fs::weakly_canonical(kandidat, ec);
        if (ec || echt.empty() || !gesehen.insert(echt.string()).second) continue;
        bereinige_pi_ordner(echt, lauf);
    }

    // Weitere feste Orte.
    entferne(rt.runtime_dir / "ai_scan_config.json", lauf);
    entferne(rt.runtime_dir / ".ai_analyses", lauf);
    entferne(projekt / ".tile_compile" / "pi_model_capabilities.json", lauf);

    // Laufordner.
    std::set<std::string> wurzeln;
    for (const auto& wurzel : {rt.runs_dir, projekt / "runs"}) {
        std::error_code ec;
        const fs::path echt = fs::weakly_canonical(wurzel, ec);
        if (ec || echt.empty() || !wurzeln.insert(echt.string()).second) continue;
        bereinige_laufordner(echt, 4, lauf);
    }

    bereinige_ui_state(state, lauf);

    const json bericht = {{"geloescht", lauf.geloescht}, {"reste", lauf.reste},
                          {"gesperrt", lauf.gesperrt}, {"zeit", utc_now_iso()}};
    {
        std::lock_guard<std::mutex> lk(bericht_mutex());
        bericht_ablage() = bericht;
        sperre_ablage() = lauf.gesperrt;
    }
    modus_sperren(lauf.gesperrt);
    if (!lauf.geloescht.empty() || !lauf.reste.empty()) {
        std::cout << "[KI Altbestand] geloescht: " << lauf.geloescht.size() << ", Reste: " << lauf.reste.size() << std::endl;
        for (const auto& pfad : lauf.geloescht) std::cout << "[KI Altbestand]   - " << pfad.get<std::string>() << std::endl;
        for (const auto& rest : lauf.reste)
            std::cerr << "[KI Altbestand]   ! " << rest.value("pfad", std::string()) << ": " << rest.value("grund", std::string()) << std::endl;
        if (lauf.gesperrt)
            std::cerr << "[KI Altbestand] Eine alte PI-Datenbank liess sich nicht entfernen: PI-Speicher und KI bleiben aus." << std::endl;
        state->ui_event_store.push("pi.altbestand", "Altbestand gelöscht",
                                   {{"geloescht", lauf.geloescht.size()}, {"reste", lauf.reste}, {"gesperrt", lauf.gesperrt}});
    }
    return bericht;
}

json altbestand_bericht() {
    std::lock_guard<std::mutex> lk(bericht_mutex());
    return bericht_ablage().is_object() && !bericht_ablage().empty()
        ? bericht_ablage()
        : json{{"geloescht", json::array()}, {"reste", json::array()}, {"gesperrt", false}};
}

bool altbestand_gesperrt() {
    std::lock_guard<std::mutex> lk(bericht_mutex());
    return sperre_ablage();
}

}  // namespace tile_compile::ki
