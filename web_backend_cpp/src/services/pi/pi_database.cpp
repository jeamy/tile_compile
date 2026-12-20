#include "services/pi/pi_database.hpp"

#include <sqlite3.h>

#include <map>
#include <stdexcept>
#include <system_error>

namespace tile_compile::pi {
namespace {

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

std::map<std::string, std::weak_ptr<PiDatabase>>& registry() {
    static std::map<std::string, std::weak_ptr<PiDatabase>> r;
    return r;
}

[[noreturn]] void throw_sqlite(sqlite3* db, const std::string& what) {
    throw std::runtime_error("PI database " + what + ": " + (db ? sqlite3_errmsg(db) : "no connection"));
}

struct Stmt {
    sqlite3* db{nullptr};
    sqlite3_stmt* st{nullptr};
    Stmt(sqlite3* d, const std::string& sql, const std::vector<PiSqlValue>& params) : db(d) {
        if (sqlite3_prepare_v2(db, sql.c_str(), -1, &st, nullptr) != SQLITE_OK) throw_sqlite(db, "prepare");
        int idx = 1;
        for (const auto& p : params) {
            int rc = SQLITE_OK;
            if (std::holds_alternative<std::nullptr_t>(p)) {
                rc = sqlite3_bind_null(st, idx);
            } else if (std::holds_alternative<std::int64_t>(p)) {
                rc = sqlite3_bind_int64(st, idx, std::get<std::int64_t>(p));
            } else {
                const auto& s = std::get<std::string>(p);
                rc = sqlite3_bind_text(st, idx, s.data(), static_cast<int>(s.size()), SQLITE_TRANSIENT);
            }
            if (rc != SQLITE_OK) throw_sqlite(db, "bind");
            ++idx;
        }
    }
    ~Stmt() { if (st) sqlite3_finalize(st); }
    Stmt(const Stmt&) = delete;
    Stmt& operator=(const Stmt&) = delete;
};

PiSqlValue column_value(sqlite3_stmt* st, int i) {
    switch (sqlite3_column_type(st, i)) {
        case SQLITE_INTEGER: return static_cast<std::int64_t>(sqlite3_column_int64(st, i));
        case SQLITE_NULL: return nullptr;
        default: {
            const unsigned char* t = sqlite3_column_text(st, i);
            const int n = sqlite3_column_bytes(st, i);
            return std::string(reinterpret_cast<const char*>(t ? t : reinterpret_cast<const unsigned char*>("")),
                               static_cast<std::size_t>(n));
        }
    }
}

const char* kSchema = R"SQL(
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Schema v10 (docs/api/ki_mcp_contract_de.md, 10.4). Es entsteht leer; fuer aeltere Staende gibt es
-- keinen Uebergang: die Altbestand-Bereinigung beim Start entfernt deren Datei vor dem ersten Oeffnen.
-- Memories: Append-only Ereignistabellen; Merge-Logik im Store.
CREATE TABLE IF NOT EXISTS memories (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    json      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_memory_id ON memories(memory_id);

CREATE TABLE IF NOT EXISTS memory_reviews (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    json      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memory_reviews_memory_id ON memory_reviews(memory_id);

CREATE TABLE IF NOT EXISTS memory_outcomes (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    json      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memory_outcomes_memory_id ON memory_outcomes(memory_id);

CREATE TABLE IF NOT EXISTS memory_shadow (
    seq  INTEGER PRIMARY KEY AUTOINCREMENT,
    json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS action_previews (
    preview_id     TEXT PRIMARY KEY,
    action_plan_id TEXT NOT NULL,
    expires_at     INTEGER NOT NULL,
    state          TEXT NOT NULL CHECK(state IN ('pending','applied','dismissed')),
    json           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS action_previews_plan ON action_previews(action_plan_id);
CREATE INDEX IF NOT EXISTS action_previews_expiry ON action_previews(expires_at);

CREATE TABLE IF NOT EXISTS run_index (
    run_uid       TEXT PRIMARY KEY,
    config_sha256 TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    json          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS run_index_fingerprint ON run_index(config_sha256, started_at);
CREATE TABLE IF NOT EXISTS run_aliases (
    run_key TEXT PRIMARY KEY,
    run_uid TEXT NOT NULL REFERENCES run_index(run_uid)
);
CREATE INDEX IF NOT EXISTS run_aliases_uid ON run_aliases(run_uid);

CREATE TABLE IF NOT EXISTS run_learning_snapshots (
    snapshot_id    TEXT PRIMARY KEY,
    run_uid        TEXT NOT NULL REFERENCES run_index(run_uid),
    content_sha256 TEXT NOT NULL,
    created_at     INTEGER NOT NULL,
    json           TEXT NOT NULL,
    summary_json   TEXT NOT NULL,
    UNIQUE(run_uid, content_sha256)
);
CREATE INDEX IF NOT EXISTS run_learning_snapshots_uid ON run_learning_snapshots(run_uid);
CREATE TABLE IF NOT EXISTS run_learning_state (
    run_uid            TEXT PRIMARY KEY REFERENCES run_index(run_uid),
    artifacts_state    TEXT NOT NULL,
    excluded           INTEGER NOT NULL DEFAULT 0,
    exclusion_code     TEXT NOT NULL DEFAULT '',
    latest_snapshot_id TEXT NOT NULL REFERENCES run_learning_snapshots(snapshot_id)
);
CREATE TABLE IF NOT EXISTS run_learning_previews (
    run_uid         TEXT PRIMARY KEY REFERENCES run_index(run_uid),
    snapshot_id     TEXT NOT NULL REFERENCES run_learning_snapshots(snapshot_id),
    png_base64      TEXT NOT NULL,
    source_artifact TEXT NOT NULL DEFAULT ''
);
CREATE TRIGGER IF NOT EXISTS run_learning_snapshots_no_update BEFORE UPDATE ON run_learning_snapshots
BEGIN SELECT RAISE(ABORT, 'run learning snapshots are immutable'); END;

CREATE TABLE IF NOT EXISTS retention_deletion_journal (
    operation_id TEXT PRIMARY KEY,
    context_uid  TEXT NOT NULL,
    operation    TEXT NOT NULL CHECK(operation IN ('forget_run','pi_reset')),
    created_at   TEXT NOT NULL,
    categories   TEXT NOT NULL DEFAULT ''
);

-- Protokoll der Werkzeugaufrufe von eingebauter KI und MCP (docs/api/ki_mcp_contract_de.md, 10.1).
-- run_uid bewusst ohne Fremdschluessel: auch Werkzeuge ohne Lauf werden protokolliert.
CREATE TABLE IF NOT EXISTS ki_werkzeug_ereignisse (
    seq           INTEGER PRIMARY KEY AUTOINCREMENT,
    zeit          TEXT NOT NULL,
    weg           TEXT NOT NULL CHECK (weg IN ('ki','mcp')),
    werkzeug      TEXT NOT NULL,
    art           TEXT NOT NULL CHECK (art IN ('lesen','schreiben')),
    run_uid       TEXT,
    gespraech_id  TEXT,
    aufruf_id     TEXT,
    preview_id    TEXT,
    eingabe       TEXT NOT NULL,
    ergebnis_code TEXT NOT NULL,
    dauer_ms      INTEGER NOT NULL,
    akteur        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ki_werkzeug_ereignisse_zeit ON ki_werkzeug_ereignisse(zeit);
CREATE INDEX IF NOT EXISTS ki_werkzeug_ereignisse_run ON ki_werkzeug_ereignisse(run_uid);
)SQL";

} // namespace

nlohmann::json pi_sql_json(const PiSqlValue& value) {
    if (!std::holds_alternative<std::string>(value)) return nlohmann::json::object();
    auto parsed = nlohmann::json::parse(std::get<std::string>(value), nullptr, false);
    if (parsed.is_discarded()) return nlohmann::json::object();
    return parsed;
}

std::string pi_sql_text(const PiSqlValue& value) {
    if (std::holds_alternative<std::string>(value)) return std::get<std::string>(value);
    if (std::holds_alternative<std::int64_t>(value)) return std::to_string(std::get<std::int64_t>(value));
    return "";
}

std::int64_t pi_sql_int(const PiSqlValue& value) {
    if (std::holds_alternative<std::int64_t>(value)) return std::get<std::int64_t>(value);
    if (std::holds_alternative<std::string>(value)) {
        try { return std::stoll(std::get<std::string>(value)); } catch (...) { return 0; }
    }
    return 0;
}

PiDatabase::PiDatabase(std::filesystem::path dir, std::filesystem::path path)
    : _dir(std::move(dir)), _path(std::move(path)) {}

PiDatabase::~PiDatabase() {
    if (_db) sqlite3_close(_db);
}

std::shared_ptr<PiDatabase> PiDatabase::open(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) throw std::runtime_error("failed to create PI storage directory: " + ec.message());
    const std::filesystem::path path = dir / kPiDatabaseFileName;
    const std::string key = std::filesystem::absolute(path).lexically_normal().string();

    const auto restore_marker = dir / "pi_restore.in_progress.json";
    std::error_code marker_ec;
    const auto marker_status = std::filesystem::symlink_status(restore_marker, marker_ec);
    const bool restore_pending = !marker_ec && marker_status.type() != std::filesystem::file_type::not_found;
    if (marker_ec && marker_ec != std::errc::no_such_file_or_directory)
        throw std::runtime_error("cannot inspect PI restore marker before database open");

    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = registry().find(key);
    if (it != registry().end()) {
        if (auto existing = it->second.lock()) {
            if (std::filesystem::exists(path) && existing->_restore_blocked == restore_pending) {
                return existing;
            }
        }
        registry().erase(it);
    }
    std::shared_ptr<PiDatabase> db(new PiDatabase(dir, path));
    const int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
    if (sqlite3_open_v2(path.string().c_str(), &db->_db, flags, nullptr) != SQLITE_OK) {
        const std::string msg = db->_db ? sqlite3_errmsg(db->_db) : "open failed";
        throw std::runtime_error("failed to open PI database " + path.string() + ": " + msg);
    }
    sqlite3_busy_timeout(db->_db, 5000);
    if (restore_pending) {
        db->_restore_blocked = true;
    } else {
        db->execute("PRAGMA journal_mode=WAL");
        db->execute("PRAGMA synchronous=NORMAL");
        db->execute("PRAGMA foreign_keys=ON");
        db->init_schema();
    }
    registry()[key] = db;
    return db;
}

int PiDatabase::execute(const std::string& sql, const std::vector<PiSqlValue>& params) {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    if (_restore_blocked) throw std::runtime_error("PI database is blocked after an incomplete restore; recovery is required");
    if (params.empty()) {
        char* err = nullptr;
        if (sqlite3_exec(_db, sql.c_str(), nullptr, nullptr, &err) != SQLITE_OK) {
            const std::string msg = err ? err : "exec failed";
            sqlite3_free(err);
            throw std::runtime_error("PI database exec: " + msg);
        }
        return sqlite3_changes(_db);
    }
    Stmt s(_db, sql, params);
    int rc = SQLITE_OK;
    while ((rc = sqlite3_step(s.st)) == SQLITE_ROW) {}
    if (rc != SQLITE_DONE) throw_sqlite(_db, "step");
    return sqlite3_changes(_db);
}

std::vector<PiSqlRow> PiDatabase::query(const std::string& sql, const std::vector<PiSqlValue>& params) {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    if (_restore_blocked) throw std::runtime_error("PI database is blocked after an incomplete restore; recovery is required");
    Stmt s(_db, sql, params);
    std::vector<PiSqlRow> rows;
    const int cols = sqlite3_column_count(s.st);
    int rc = SQLITE_OK;
    while ((rc = sqlite3_step(s.st)) == SQLITE_ROW) {
        PiSqlRow row;
        row.reserve(static_cast<std::size_t>(cols));
        for (int i = 0; i < cols; ++i) row.push_back(column_value(s.st, i));
        rows.push_back(std::move(row));
    }
    if (rc != SQLITE_DONE) throw_sqlite(_db, "step");
    return rows;
}

std::int64_t PiDatabase::last_insert_rowid() {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    return static_cast<std::int64_t>(sqlite3_last_insert_rowid(_db));
}

PiDatabase::Tx::Tx(PiDatabase& db) : _db(db), _lock(db._mutex) {
    // Tiefe ueber sqlite3_get_autocommit: nur die aeusserste Tx beginnt wirklich.
    _outermost = sqlite3_get_autocommit(db._db) != 0;
    if (_outermost) db.execute("BEGIN IMMEDIATE");
}

PiDatabase::Tx::~Tx() {
    if (_outermost && !_done) {
        try { _db.execute("ROLLBACK"); } catch (...) {}
    }
}

void PiDatabase::Tx::commit() {
    if (_done) return;
    _done = true;
    if (_outermost) _db.execute("COMMIT");
}

std::string PiDatabase::meta_get(const std::string& key, const std::string& fallback) {
    auto rows = query("SELECT value FROM meta WHERE key = ?", {key});
    return rows.empty() ? fallback : pi_sql_text(rows[0][0]);
}

void PiDatabase::meta_set(const std::string& key, const std::string& value) {
    execute("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            {key, value});
}

int PiDatabase::schema_version() {
    auto rows = query("PRAGMA user_version");
    return rows.empty() ? 0 : static_cast<int>(pi_sql_int(rows[0][0]));
}

void PiDatabase::init_schema() {
    Tx tx(*this);
    const int version = schema_version();
    if (version != 0 && version != kPiDatabaseSchemaVersion)
        throw std::runtime_error("Unsupported PI database schema: " + std::to_string(version));
    if (version == 0) {
        execute(kSchema);
        execute("PRAGMA user_version = " + std::to_string(kPiDatabaseSchemaVersion));
    }
    tx.commit();
}

void PiDatabase::backup_to(const std::filesystem::path& destination) {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    sqlite3* target = nullptr;
    const std::string path = destination.string();
    if (sqlite3_open_v2(path.c_str(), &target, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
        const std::string error = target ? sqlite3_errmsg(target) : "open failed";
        if (target) sqlite3_close(target);
        throw std::runtime_error("PI backup destination open failed: " + error);
    }
    sqlite3_busy_timeout(target, 5000);
    sqlite3_backup* backup = sqlite3_backup_init(target, "main", _db, "main");
    if (!backup) {
        const std::string error = sqlite3_errmsg(target);
        sqlite3_close(target);
        throw std::runtime_error("PI backup initialization failed: " + error);
    }
    int rc = SQLITE_OK;
    do {
        rc = sqlite3_backup_step(backup, -1);
        if (rc == SQLITE_BUSY || rc == SQLITE_LOCKED) sqlite3_sleep(25);
    } while (rc == SQLITE_BUSY || rc == SQLITE_LOCKED);
    const int finish_rc = sqlite3_backup_finish(backup);
    if (rc != SQLITE_DONE || finish_rc != SQLITE_OK) {
        const std::string error = sqlite3_errmsg(target);
        sqlite3_close(target);
        throw std::runtime_error("PI backup failed: " + error);
    }
    if (sqlite3_close(target) != SQLITE_OK) throw std::runtime_error("PI backup destination close failed");
}

void PiDatabase::restore_from(const std::filesystem::path& source) {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    sqlite3* input = nullptr;
    const std::string path = source.string();
    if (sqlite3_open_v2(path.c_str(), &input, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
        const std::string error = input ? sqlite3_errmsg(input) : "open failed";
        if (input) sqlite3_close(input);
        throw std::runtime_error("PI restore source open failed: " + error);
    }
    sqlite3_busy_timeout(input, 5000);
    sqlite3_backup* backup = sqlite3_backup_init(_db, "main", input, "main");
    if (!backup) {
        const std::string error = sqlite3_errmsg(_db);
        sqlite3_close(input);
        throw std::runtime_error("PI restore initialization failed: " + error);
    }
    int rc = SQLITE_OK;
    do {
        rc = sqlite3_backup_step(backup, -1);
        if (rc == SQLITE_BUSY || rc == SQLITE_LOCKED) sqlite3_sleep(25);
    } while (rc == SQLITE_BUSY || rc == SQLITE_LOCKED);
    const int finish_rc = sqlite3_backup_finish(backup);
    const int close_rc = sqlite3_close(input);
    if (rc != SQLITE_DONE || finish_rc != SQLITE_OK || close_rc != SQLITE_OK)
        throw std::runtime_error("PI restore failed; active database must remain unavailable until recovery: " + std::string(sqlite3_errmsg(_db)));
    _restore_blocked = false;
    execute("PRAGMA foreign_keys=ON");
    execute("PRAGMA journal_mode=WAL");
    init_schema();
}

void PiDatabase::set_restore_blocked(bool blocked) {
    std::lock_guard<std::recursive_mutex> lock(_mutex);
    _restore_blocked = blocked;
}

} // namespace tile_compile::pi
