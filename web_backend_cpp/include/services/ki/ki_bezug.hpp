#pragma once
// Bezug: eine Stelle der Oberflaeche, auf die sich ein Gespraech bezieht
// (docs/api/ki_mcp_contract_de.md, Abschnitt 7). Das Frontend sendet nur die Form; aufgeloest
// wird hier, ueber dieselben Routen, die auch die Oberflaeche liest.

#include "app_state.hpp"
#include "crow_app.hpp"

#include <memory>
#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile::ki {

struct BezugErgebnis {
    std::string code;           // "" = ok, sonst BEZUG_UNBEKANNT | BEZUG_VERALTET | BEZUG_ABGELAUFEN | INVALID_ARGUMENTS | GESPRAECH_UNBEKANNT
    std::string meldung;
    nlohmann::json daten = nlohmann::json::object();
    bool ok() const { return code.empty(); }
};

/// Legt einen Bezug an und loest ihn auf. `gespraech_id` leer = neues Gespraech (die Kennung
/// steht in der Antwort). Antwort: `{bezug_id, gespraech_id, form, aufgeloest}`.
BezugErgebnis lege_bezug_an(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& gespraech_id,
                            const std::string& form, const nlohmann::json& entwurf, const std::string& auswahl,
                            const std::string& sprache = "de", const std::string& lauf = "",
                            const nlohmann::json& element = nullptr);

/// Liest einen Bezug des Gespraechs neu aufgeloest. `bezug_id` leer = der juengste des Gespraechs.
/// Eine geaenderte Datei hinter `log:` oder `artefakt:` ergibt BEZUG_VERALTET.
BezugErgebnis lies_bezug(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& gespraech_id,
                         const std::string& bezug_id);

/// Wie `lies_bezug`, aber fuer den Weg `mcp`: nur mit gueltiger Freigabe.
BezugErgebnis lies_freigegebenen_bezug(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& bezug_id);

/// Gibt einen Bezug 15 Minuten fuer MCP frei: `{bezug_id, laeuft_ab}`.
BezugErgebnis gib_bezug_frei(const std::shared_ptr<AppState>& state, const std::string& bezug_id);

/// Die Gespraechs-Kennung, die in einer `bezug_id` steckt ("" = ungueltig).
std::string gespraech_von_bezug(const std::string& bezug_id);

/// Gibt es zu dieser (noch nicht gespeicherten) Gespraechs-Kennung schon einen Bezug?
bool hat_bezuege(const std::shared_ptr<AppState>& state, const std::string& gespraech_id);

/// Kurzer Text fuer die lokale Antwort ohne Modell: was das Programm selbst zum Bezug weiss.
std::string bezug_als_text(const nlohmann::json& bezug, const std::string& sprache = "de");

}  // namespace tile_compile::ki
