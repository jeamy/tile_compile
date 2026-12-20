#pragma once
// Protokoll der Werkzeugaufrufe in `ki_werkzeug_ereignisse`
// (docs/api/ki_mcp_contract_de.md, Abschnitt 10.1). Die eingebaute KI und MCP schreiben hierher.

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile::ki {

struct WerkzeugEreignis {
    std::string weg;            // "ki" | "mcp"
    std::string werkzeug;
    std::string art;            // "lesen" | "schreiben"
    std::string run_uid;        // "" = keiner
    std::string gespraech_id;   // "" = keins
    std::string aufruf_id;
    std::string preview_id;
    nlohmann::json eingabe;     // wird gefiltert und gekuerzt gespeichert
    std::string ergebnis_code;  // "OK" oder ein Fehlercode
    std::int64_t dauer_ms{0};
    std::string akteur;
};

/// Ersetzt Werte geheimer Felder (key, token, secret, passwort, authorization) und
/// Bearer-Angaben durch "[entfernt]". Geschieht vor dem Kuerzen.
nlohmann::json filtere_geheimnisse(const nlohmann::json& wert);

/// Gefilterte Eingabe als JSON-Text mit hoechstens `max_zeichen` Zeichen.
std::string eingabe_fuer_protokoll(const nlohmann::json& eingabe, std::size_t max_zeichen = 4096);

class KiEreignisSpeicher {
public:
    explicit KiEreignisSpeicher(std::filesystem::path storage_dir);
    void protokolliere(const WerkzeugEreignis& ereignis) const;
    /// Neueste zuerst. `ab` ist die seq, unter der weitergelesen wird (0 = von vorn).
    nlohmann::json liste(const std::string& run_uid, const std::string& weg, std::int64_t ab, int anzahl) const;

private:
    std::filesystem::path _storage_dir;
};

}  // namespace tile_compile::ki
