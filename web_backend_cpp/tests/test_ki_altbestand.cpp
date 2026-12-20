// Start cleanup of the old KI data (docs/api/ki_mcp_contract_de.md, 10.5) on a fixture directory:
// what is deleted, what stays, what is reported and caught up on the next start.
#include "backend_test_harness.hpp"

#include <sqlite3.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

const char* const kKey = "sk-DUMMYKEY-0123456789";
const char* const kText = "GEHEIMTEXT-der-alten-KI";

void schreibe(const fs::path& pfad, const std::string& inhalt) {
    fs::create_directories(pfad.parent_path());
    std::ofstream out(pfad, std::ios::binary | std::ios::trunc);
    out << inhalt;
}

// An old database (schema 8) with rows and a WAL file that is left beside it.
void alte_datenbank(const fs::path& ordner) {
    fs::create_directories(ordner);
    const fs::path datei = ordner / "pi_store_v2.sqlite";
    for (const char* anhang : {"", "-wal", "-shm"}) fs::remove(fs::path(datei.string() + anhang));
    sqlite3* db = nullptr;
    if (sqlite3_open(datei.string().c_str(), &db) != SQLITE_OK) throw TestFailure("cannot create old database");
    const std::string sql =
        "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0;"
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE jev_documents(proposal_id TEXT, part TEXT, json TEXT);"
        "CREATE TABLE decision_records(decision_id TEXT, json TEXT);"
        "CREATE TABLE memories(seq INTEGER PRIMARY KEY AUTOINCREMENT, memory_id TEXT NOT NULL, json TEXT NOT NULL);"
        "CREATE TABLE run_index(run_uid TEXT PRIMARY KEY, config_sha256 TEXT NOT NULL, started_at TEXT NOT NULL, json TEXT NOT NULL);"
        "CREATE TABLE assistant_thread_events(event_id TEXT PRIMARY KEY, run_uid TEXT, created_at INTEGER, json TEXT);"
        "CREATE TABLE action_previews(preview_id TEXT PRIMARY KEY, action_plan_id TEXT, expires_at INTEGER, state TEXT, json TEXT);"
        "INSERT INTO meta VALUES('alt','" + std::string(kText) + "');"
        "INSERT INTO memories(memory_id, json) VALUES('m1','{\"t\":\"" + std::string(kText) + "\"}');"
        "INSERT INTO run_index VALUES('run_alt','sha256:x','2025-01-01T00:00:00Z','{}');"
        "INSERT INTO assistant_thread_events VALUES('e1','run_alt',1,'{\"t\":\"" + std::string(kText) + "\"}');"
        "INSERT INTO action_previews VALUES('p1','plan',1,'pending','{}');"
        "INSERT INTO jev_documents VALUES('p1','request','{\"prompt\":\"" + std::string(kText) + "\"}');"
        "INSERT INTO decision_records VALUES('d1','{\"text\":\"" + std::string(kText) + "\"}');"
        "PRAGMA user_version = 8;";
    char* fehler = nullptr;
    if (sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &fehler) != SQLITE_OK) {
        const std::string text = fehler ? fehler : "?";
        sqlite3_free(fehler);
        sqlite3_close(db);
        throw TestFailure("old database fixture: " + text);
    }
    int an = 1;
    sqlite3_db_config(db, SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, 1, &an);
    sqlite3_close(db);
    if (!fs::exists(fs::path(datei.string() + "-wal"))) throw TestFailure("old database fixture has no WAL file");
}

struct DbBlick { long version = -1; long alte_tabellen = -1; };

DbBlick blick(const fs::path& ordner) {
    DbBlick out;
    sqlite3* db = nullptr;
    if (sqlite3_open_v2((ordner / "pi_store_v2.sqlite").string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
        if (db) sqlite3_close(db);
        return out;
    }
    auto zahl = [&](const char* sql) {
        sqlite3_stmt* st = nullptr;
        long wert = -1;
        if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW)
            wert = static_cast<long>(sqlite3_column_int64(st, 0));
        sqlite3_finalize(st);
        return wert;
    };
    out.version = zahl("PRAGMA user_version");
    out.alte_tabellen = zahl("SELECT count(*) FROM sqlite_master WHERE name LIKE 'jev_%' OR name LIKE 'decision_%' "
                             "OR name LIKE 'analysis_%' OR name IN ('assistant_thread_events','memory_dedupe_backup')");
    sqlite3_close(db);
    return out;
}

long zeilen(const fs::path& ordner, const std::string& tabelle) {
    sqlite3* db = nullptr;
    long wert = -1;
    if (sqlite3_open_v2((ordner / "pi_store_v2.sqlite").string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK) {
        sqlite3_stmt* st = nullptr;
        if (sqlite3_prepare_v2(db, ("SELECT count(*) FROM " + tabelle).c_str(), -1, &st, nullptr) == SQLITE_OK &&
            sqlite3_step(st) == SQLITE_ROW) wert = static_cast<long>(sqlite3_column_int64(st, 0));
        sqlite3_finalize(st);
    }
    if (db) sqlite3_close(db);
    return wert;
}

std::set<std::string> namen(const fs::path& ordner) {
    std::set<std::string> out;
    std::error_code ec;
    for (fs::directory_iterator it(ordner, ec), ende; !ec && it != ende; it.increment(ec)) out.insert(it->path().filename().string());
    return out;
}

// Every regular file below `wurzel` that contains `nadel` (links are not followed).
std::vector<std::string> fundstellen(const fs::path& wurzel, const std::string& nadel) {
    std::vector<std::string> out;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(wurzel, fs::directory_options::skip_permission_denied, ec), ende;
         !ec && it != ende; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->is_symlink(ec)) continue;
        std::ifstream in(it->path(), std::ios::binary);
        const std::string inhalt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (inhalt.find(nadel) != std::string::npos) out.push_back(it->path().string());
    }
    return out;
}

// The daily maintenance runs once right after the start, in its own thread.
bool warte_auf(const fs::path& pfad) {
    for (int i = 0; i < 100; ++i) {
        if (fs::exists(pfad)) return true;
        usleep(50 * 1000);
    }
    return false;
}

bool rest_nennt(const json& bericht, const fs::path& pfad) {
    for (const auto& rest : bericht["reste"])
        if (rest.value("pfad", std::string()).find(pfad.string()) == 0) return true;
    return false;
}

// The old stock of one PI storage directory, with entries that must survive.
void alter_pi_ordner(const fs::path& ordner, const fs::path& aussen) {
    alte_datenbank(ordner);
    schreibe(ordner / "context_chat" / "a.json", std::string("{\"t\":\"") + kText + "\"}");
    schreibe(ordner / "run_chat" / "b.json", std::string("{\"t\":\"") + kText + "\"}");
    schreibe(ordner / "pi_decisions" / "p1" / "request.json", std::string("{\"t\":\"") + kText + "\"}");
    schreibe(ordner / "live_image_chat" / "alt.json", "{\"operation_history\":[]}");
    schreibe(ordner / "presets" / "alt.json", "{}");
    schreibe(ordner / "pi_backups" / "pi_backup_1_1.sqlite", "alt");
    schreibe(ordner / "memories.jsonl", std::string("{\"t\":\"") + kText + "\"}\n");
    schreibe(ordner / "shadow_predictions.jsonl", "{}\n");
    schreibe(ordner / "jev_decisions_settings.json", std::string("{\"api_key\":\"") + kKey + "\"}");
    schreibe(ordner / "jev_decisions.log", kText);
    schreibe(ordner / "pi_agent_traffic.log", std::string(kKey) + " " + kText);
    schreibe(ordner / "pi_retention_deletion_journal.jsonl", "");
    schreibe(ordner / "sonstiges.txt", "alt");
    schreibe(ordner / "ki_gespraeche" / "g1" / "gespraech.json", "{\"bleibt\":true}");
    schreibe(ordner / "ki_verbrauch.jsonl", "{\"bleibt\":true}\n");
    schreibe(ordner / "scan_metrics_cache" / "m.json", "{\"bleibt\":true}");
    fs::create_symlink(aussen / "ziel.txt", ordner / "verknuepfung.txt");
    fs::create_directory_symlink(aussen / "zielordner", ordner / "verknuepfter_ordner");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    const bool root = geteuid() == 0;  // permission checks do not hold for root
    std::vector<fs::path> gesperrte_ordner;
    auto rechte_zurueck = [&]() {
        for (const auto& ordner : gesperrte_ordner) chmod(ordner.c_str(), 0755);
        gesperrte_ordner.clear();
    };
    try {
        // --- A start without old data deletes nothing, and what the new layer writes survives.
        harness.start();
        const fs::path wurzel = harness.fixture_root();
        const fs::path vorgabe = wurzel / "runs" / ".pi_memory";
        const auto leer = harness.get_json("/api/ki/altbestand");
        expect_equal(leer["_http_status"].get<long>(), 200L, "altbestand route answers");
        expect_true(leer["geloescht"].empty() && leer["reste"].empty(), "a start without old data deletes nothing");
        expect_true(!leer["gesperrt"].get<bool>(), "a start without old data is not locked");
        expect_equal(blick(vorgabe).version, 10L, "the PI database is created with schema 10");
        expect_equal(blick(vorgabe).alte_tabellen, 0L, "schema 10 has none of the old tables");
        schreibe(vorgabe / "live_image_chat" / "neu.json", "{\"operation_history\":[]}");
        schreibe(vorgabe / "presets" / "neu.json", "{}");
        expect_true(fs::exists(vorgabe / "pi_retention_deletion_journal.jsonl"), "the new store keeps its deletion journal");
        const auto frage = harness.post_json("/api/pi/assistant/ask", {{"question", "Was sagt der letzte Scan zu den Frames?"}});
        expect_equal(frage["_http_status"].get<long>(), 200L, "local answer works");
        expect_true(!fs::exists(vorgabe / "context_chat") && !fs::exists(vorgabe / "run_chat"),
                    "a local answer creates neither context_chat nor run_chat");
        harness.restart();
        const auto wieder = harness.get_json("/api/ki/altbestand");
        expect_true(wieder["geloescht"].empty() && wieder["reste"].empty(), "a second start deletes nothing either");
        for (const char* name : {"live_image_chat/neu.json", "presets/neu.json", "pi_retention_deletion_journal.jsonl", "pi_store_v2.sqlite"})
            expect_true(fs::exists(vorgabe / name), std::string("new entry beside schema 10 survives: ") + name);
        expect_true(warte_auf(vorgabe / "pi_backups"), "backups beside schema 10 survive");

        // --- Old stock in three PI directories, the runtime directory, the project and the runs.
        harness.halt();  // the fixture is prepared while the process is down
        const fs::path aussen = wurzel / "aussen";
        schreibe(aussen / "ziel.txt", "ziel bleibt");
        schreibe(aussen / "zielordner" / "datei.txt", "ziel bleibt");
        const fs::path woanders = wurzel / "pi_woanders";
        const fs::path projekt = wurzel / "altbestand_projekt";
        const fs::path projekt_pi = projekt / "runs" / ".pi_memory";
        const fs::path fremd = wurzel / "fremd";
        schreibe(fremd / "notizen.txt", "gehoert nicht zur KI");
        schreibe(fremd / "presets" / "eigene.json", "{}");
        schreibe(fremd / "pi_backups" / "x.sqlite", "fremd");
        const auto fremd_vorher = namen(fremd);
        fs::remove_all(vorgabe);
        alter_pi_ordner(vorgabe, aussen);
        alter_pi_ordner(woanders, aussen);
        alter_pi_ordner(projekt_pi, aussen);
        schreibe(projekt / ".tile_compile" / "pi_model_capabilities.json", "{}");
        schreibe(harness.runtime_dir() / "ai_scan_config.json", std::string("{\"api_key\":\"") + kKey + "\"}");
        schreibe(harness.runtime_dir() / ".ai_analyses" / "a1.json", std::string("{\"t\":\"") + kText + "\"}");
        schreibe(harness.runtime_dir() / "ui_state.json", json{
            {"ai", {{"scan_analysis", {{"api_key", kKey}, {"model", "x/y"}}}}},
            {"gui2", {{"scanAi", {{"latestAnalysisId", "a1"}}}, {"anderes", 1}}},
            {"pi_active_context", {{"run_uid", "run_alt"}}},
            {"pi.storage_dir", woanders.string()},
            {"bleibt", true}}.dump(2));

        const std::string uid_a = "run_0123456789abcdef0123456789abcdef";
        const fs::path lauf_a = harness.create_run("lauf_a", {}, "OSC");
        schreibe(lauf_a / "artifacts" / "pi_run_chat_history.json", std::string("{\"t\":\"") + kText + "\"}");
        schreibe(lauf_a / "artifacts" / "pi_outcome_recorded.json", "{}");
        schreibe(lauf_a / "artifacts" / "pi_run_provenance.json", json{{"run_uid", uid_a}, {"config_sha256", "sha256:a"},
                                                                       {"started_at", "2026-01-01T00:00:00Z"}}.dump());
        schreibe(lauf_a / "outputs" / "stacked_rgb.fits", "bild");
        schreibe(lauf_a / "cache" / "c.bin", "cache");
        const fs::path lauf_b = wurzel / "runs" / "reihe" / "L";
        schreibe(lauf_b / "artifacts" / "pi_run_chat_history.json", "{}");
        schreibe(lauf_b / "artifacts" / "stats.json", "{}");
        const fs::path lauf_zu = wurzel / "runs" / "zu";
        schreibe(lauf_zu / "unter" / "artifacts" / "pi_run_chat_history.json", "{}");
        if (!root) {
            // an unreachable run directory, an entry that cannot be deleted, and a database that cannot be deleted
            chmod(lauf_zu.c_str(), 0000); gesperrte_ordner.push_back(lauf_zu);
            chmod((vorgabe / "run_chat").c_str(), 0555); gesperrte_ordner.push_back(vorgabe / "run_chat");
            chmod(projekt_pi.c_str(), 0555); gesperrte_ordner.push_back(projekt_pi);
        }
        // A configured PI directory that is a foreign directory without any mark of the PI store.
        harness.set_env("TILE_COMPILE_PI_STORAGE_DIR", fremd.string());
        harness.restart();

        // --- The first request after the start already sees the result: the pass ends before the listener.
        const auto bericht = harness.get_json("/api/ki/altbestand");
        expect_equal(bericht["_http_status"].get<long>(), 200L, "altbestand report after the cleanup");
        expect_true(!bericht["geloescht"].empty(), "the cleanup reports what it deleted");
        const std::set<std::string> bleibt = {"ki_gespraeche", "ki_verbrauch.jsonl", "scan_metrics_cache"};
        if (!root) {
            expect_true(bericht["gesperrt"].get<bool>(), "an old database that cannot be deleted locks PI and KI");
            expect_equal(harness.get_json("/api/ki/einstellungen")["modus_wirksam"].get<std::string>(), "aus", "the KI is off while locked");
            expect_true(rest_nennt(bericht, lauf_zu), "the unreachable run directory is reported");
            expect_true(rest_nennt(bericht, vorgabe / "run_chat"), "the entry that cannot be deleted is reported");
            expect_true(rest_nennt(bericht, projekt_pi), "the database that cannot be deleted is reported");
            auto erwartet = bleibt; erwartet.insert("run_chat");
            expect_true(namen(vorgabe) == erwartet, "default PI directory keeps only the exempt entries and the blocked one");
        } else {
            expect_true(namen(vorgabe) == bleibt, "default PI directory keeps only the exempt entries");
        }
        expect_true(!fs::exists(woanders / "pi_store_v2.sqlite-wal") || blick(woanders).version == 10, "old WAL file is gone");
        for (const char* name : {"context_chat", "pi_decisions", "live_image_chat", "presets", "memories.jsonl",
                                 "shadow_predictions.jsonl", "jev_decisions_settings.json", "jev_decisions.log",
                                 "pi_agent_traffic.log", "sonstiges.txt", "verknuepfung.txt", "verknuepfter_ordner"})
            expect_true(!fs::exists(fs::symlink_status(vorgabe / name)), std::string("old entry removed: ") + name);
        expect_equal(slurp_file(aussen / "ziel.txt"), std::string("ziel bleibt"), "the target of a link is untouched");
        expect_equal(slurp_file(aussen / "zielordner" / "datei.txt"), std::string("ziel bleibt"), "the target of a linked directory is untouched");
        expect_equal(slurp_file(vorgabe / "ki_gespraeche" / "g1" / "gespraech.json"), std::string("{\"bleibt\":true}"), "conversations of the new KI stay");
        expect_true(namen(fremd) == fremd_vorher, "a configured foreign directory without PI marks is untouched");
        expect_equal(slurp_file(fremd / "pi_backups" / "x.sqlite"), std::string("fremd"), "foreign files keep their content");
        expect_true(!fs::exists(harness.runtime_dir() / "ai_scan_config.json"), "old AI config removed");
        expect_true(!fs::exists(harness.runtime_dir() / ".ai_analyses"), "old AI analyses removed");
        expect_true(!fs::exists(projekt / ".tile_compile" / "pi_model_capabilities.json"), "old model list removed");
        const auto ui = json::parse(slurp_file(harness.runtime_dir() / "ui_state.json"));
        expect_true(!ui.contains("ai") && !ui["gui2"].contains("scanAi") && !ui.contains("pi_active_context"), "old ui_state keys removed");
        expect_true(ui["bleibt"].get<bool>() && ui["gui2"]["anderes"] == 1 && ui["pi.storage_dir"] == woanders.string(),
                    "other ui_state keys stay");
        // run directories lose only the two files
        expect_true(!fs::exists(lauf_a / "artifacts" / "pi_run_chat_history.json") &&
                    !fs::exists(lauf_a / "artifacts" / "pi_outcome_recorded.json"), "run loses the two old files");
        expect_true(fs::exists(lauf_a / "artifacts" / "pi_run_provenance.json") && fs::exists(lauf_a / "outputs" / "stacked_rgb.fits") &&
                    fs::exists(lauf_a / "cache" / "c.bin") && fs::exists(lauf_a / "config.yaml"), "provenance, images, cache and config stay");
        expect_true(!fs::exists(lauf_b / "artifacts" / "pi_run_chat_history.json") && fs::exists(lauf_b / "artifacts" / "stats.json"),
                    "nested run loses only the old file");

        // --- Next start with the obstacles gone: everything is caught up.
        harness.halt();
        rechte_zurueck();
        harness.restart();
        const auto nachgeholt = harness.get_json("/api/ki/altbestand");
        expect_true(nachgeholt["reste"].empty(), "nothing is left after the obstacles are gone: " + nachgeholt["reste"].dump());
        expect_true(!nachgeholt["gesperrt"].get<bool>(), "the lock ends with the old database");
        expect_true(namen(vorgabe) == bleibt, "default PI directory keeps only the exempt entries");
        expect_true(namen(projekt_pi) == bleibt, "project PI directory keeps only the exempt entries");
        expect_true(!fs::exists(lauf_zu / "unter" / "artifacts" / "pi_run_chat_history.json"), "the unreachable run is caught up");
        expect_equal(blick(woanders).version, 10L, "the configured PI directory holds an empty schema 10 database");
        expect_equal(blick(woanders).alte_tabellen, 0L, "no old table in the new database");
        expect_true(fundstellen(wurzel, kKey).empty(), "the dummy key is in no file any more");
        expect_true(fundstellen(wurzel, kText).empty(), "the old text is in no file any more");
        expect_true(fundstellen(harness.fixture_root().parent_path(), kKey).empty(), "the log does not repeat the key");
        const auto bezug = harness.get_json("/api/pi/assistant/run-context?run_id=lauf_a");
        expect_equal(bezug["_http_status"].get<long>(), 200L, "old run resolves again");
        expect_equal(bezug["run_uid"].get<std::string>(), uid_a, "the old run is registered again with its run_uid");
        expect_equal(zeilen(woanders, "memories") + zeilen(woanders, "run_index") - 1 + zeilen(woanders, "action_previews"), 0L,
                     "the new database starts empty (but for the run just registered)");

        // --- And one more start: nothing of the new store is taken for old stock.
        expect_true(warte_auf(woanders / "pi_backups"), "the new store writes its backup");
        schreibe(woanders / "live_image_chat" / "neu.json", "{\"operation_history\":[]}");
        schreibe(woanders / "presets" / "neu.json", "{}");
        harness.restart();
        const auto ruhig = harness.get_json("/api/ki/altbestand");
        expect_true(ruhig["geloescht"].empty() && ruhig["reste"].empty(), "a start on the new store deletes nothing: " + ruhig.dump());
        expect_true(fs::exists(woanders / "live_image_chat" / "neu.json") && fs::exists(woanders / "presets" / "neu.json") &&
                    warte_auf(woanders / "pi_backups"), "new sessions, presets and backups survive");
        expect_equal(harness.get_json("/api/pi/assistant/run-context?run_id=lauf_a")["run_uid"].get<std::string>(), uid_a,
                     "the run keeps its run_uid");
    } catch (const std::exception& e) {
        rechte_zurueck();
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    rechte_zurueck();
    return 0;
}
