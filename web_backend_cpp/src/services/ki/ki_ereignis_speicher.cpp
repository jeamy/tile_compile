#include "services/ki/ki_ereignis_speicher.hpp"

#include "services/ki/ki_einstellungen.hpp"
#include "services/pi/pi_database.hpp"
#include "time_utils.hpp"

#include <algorithm>
#include <cctype>

namespace tile_compile::ki {

namespace {

const char* kEntfernt = "[entfernt]";

std::string klein(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return text;
}

bool geheimer_name(const std::string& name) {
    const std::string n = klein(name);
    // "einmal_id" und "preview_id" sind keine Geheimnisse; "key" allein und als Wortteil schon.
    for (const char* teil : {"key", "token", "secret", "passwor", "authorization", "credential"})
        if (n.find(teil) != std::string::npos) return true;
    return false;
}

std::string filtere_text(const std::string& text) {
    // "Bearer <wert>" in freiem Text.
    std::string out = text;
    const std::string low = klein(text);
    std::size_t pos = 0;
    while ((pos = low.find("bearer ", pos)) != std::string::npos) {
        std::size_t end = pos + 7;
        while (end < out.size() && !std::isspace(static_cast<unsigned char>(out[end])) && out[end] != '"') ++end;
        if (end > pos + 7 && out.size() == low.size()) {
            for (std::size_t i = pos + 7; i < end; ++i) out[i] = '*';
        }
        pos = end;
    }
    return out;
}

}  // namespace

nlohmann::json filtere_geheimnisse(const nlohmann::json& wert) {
    if (wert.is_object()) {
        nlohmann::json out = nlohmann::json::object();
        for (auto it = wert.begin(); it != wert.end(); ++it) {
            if (geheimer_name(it.key()) && !it.value().is_null() && !it.value().is_boolean()) out[it.key()] = kEntfernt;
            else out[it.key()] = filtere_geheimnisse(it.value());
        }
        return out;
    }
    if (wert.is_array()) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto& item : wert) out.push_back(filtere_geheimnisse(item));
        return out;
    }
    if (wert.is_string()) return filtere_text(wert.get<std::string>());
    return wert;
}

std::string eingabe_fuer_protokoll(const nlohmann::json& eingabe, std::size_t max_zeichen) {
    std::string text = filtere_geheimnisse(eingabe).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    // Bekannte Key-Werte verschwinden auch dort, wo kein Feldname sie verraet; vor dem Kuerzen.
    text = entferne_keys(std::move(text));
    if (text.size() <= max_zeichen) return text;
    // Abgeschnittener Text ist kein gueltiges JSON mehr; er wird deshalb als Text verpackt.
    std::size_t cut = max_zeichen > 64 ? max_zeichen - 64 : 0;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    return nlohmann::json({{"gekuerzt", true}, {"anfang", text.substr(0, cut)}})
        .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

KiEreignisSpeicher::KiEreignisSpeicher(std::filesystem::path storage_dir) : _storage_dir(std::move(storage_dir)) {}

void KiEreignisSpeicher::protokolliere(const WerkzeugEreignis& e) const {
    using tile_compile::pi::PiSqlValue;
    auto optional_text = [](const std::string& text) -> PiSqlValue {
        if (text.empty()) return nullptr;
        return text;
    };
    auto db = tile_compile::pi::PiDatabase::open(_storage_dir);
    db->execute(
        "INSERT INTO ki_werkzeug_ereignisse(zeit, weg, werkzeug, art, run_uid, gespraech_id, aufruf_id, preview_id, "
        "eingabe, ergebnis_code, dauer_ms, akteur) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        {utc_now_iso(), e.weg, e.werkzeug, e.art, optional_text(e.run_uid), optional_text(e.gespraech_id),
         optional_text(e.aufruf_id), optional_text(e.preview_id), eingabe_fuer_protokoll(e.eingabe),
         e.ergebnis_code, e.dauer_ms, e.akteur});
}

nlohmann::json KiEreignisSpeicher::liste(const std::string& run_uid, const std::string& weg, std::int64_t ab,
                                         int anzahl) const {
    using tile_compile::pi::PiSqlValue;
    anzahl = std::max(1, std::min(500, anzahl));
    std::string sql = "SELECT seq, zeit, weg, werkzeug, art, run_uid, gespraech_id, aufruf_id, preview_id, eingabe, "
                      "ergebnis_code, dauer_ms, akteur FROM ki_werkzeug_ereignisse WHERE 1=1";
    std::vector<PiSqlValue> params;
    if (!run_uid.empty()) { sql += " AND run_uid = ?"; params.emplace_back(run_uid); }
    if (!weg.empty()) { sql += " AND weg = ?"; params.emplace_back(weg); }
    if (ab > 0) { sql += " AND seq < ?"; params.emplace_back(ab); }
    sql += " ORDER BY seq DESC LIMIT ?";
    params.emplace_back(static_cast<std::int64_t>(anzahl + 1));
    auto db = tile_compile::pi::PiDatabase::open(_storage_dir);
    const auto rows = db->query(sql, params);
    nlohmann::json items = nlohmann::json::array();
    nlohmann::json weiter = nullptr;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (static_cast<int>(i) >= anzahl) {
            weiter = items.back()["seq"];
            break;
        }
        auto text_or_null = [&](std::size_t col) -> nlohmann::json {
            if (std::holds_alternative<std::nullptr_t>(row[col])) return nullptr;
            return tile_compile::pi::pi_sql_text(row[col]);
        };
        items.push_back({
            {"seq", tile_compile::pi::pi_sql_int(row[0])},
            {"zeit", tile_compile::pi::pi_sql_text(row[1])},
            {"weg", tile_compile::pi::pi_sql_text(row[2])},
            {"werkzeug", tile_compile::pi::pi_sql_text(row[3])},
            {"art", tile_compile::pi::pi_sql_text(row[4])},
            {"run_uid", text_or_null(5)},
            {"gespraech_id", text_or_null(6)},
            {"aufruf_id", text_or_null(7)},
            {"preview_id", text_or_null(8)},
            {"eingabe", tile_compile::pi::pi_sql_text(row[9])},
            {"ergebnis_code", tile_compile::pi::pi_sql_text(row[10])},
            {"dauer_ms", tile_compile::pi::pi_sql_int(row[11])},
            {"akteur", tile_compile::pi::pi_sql_text(row[12])},
        });
    }
    return {{"items", items}, {"weiter", weiter}};
}

}  // namespace tile_compile::ki
