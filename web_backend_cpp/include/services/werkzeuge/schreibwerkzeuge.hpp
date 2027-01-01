#pragma once
// Schreibvertrag der eingebauten KI und von MCP (docs/api/ki_mcp_contract_de.md, Abschnitte 4.5
// und 6): Jede Aktion mit Wirkung legt erst eine Vorschau an. Eingeloest wird sie durch die Person
// (Karte, Weg `ki`) oder durch einen zweiten Aufruf mit Bestaetigung (Weg `mcp`).

#include "app_state.hpp"
#include "crow_app.hpp"

#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace tile_compile::werkzeuge {

struct KartenAntwort {
    int status{200};            // HTTP-Status fuer die Route
    std::string code;           // "" = ok
    std::string meldung;
    nlohmann::json daten = nlohmann::json::object();
};

/// Die Person bestaetigt eine Karte. `einmal_id` macht eine doppelte Zustellung wirkungslos.
KartenAntwort karte_anwenden(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& karte_id,
                             const std::string& einmal_id);

/// Die Person verwirft eine Karte.
KartenAntwort karte_verwerfen(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& karte_id);

/// Die Karte mit ihrem Zustand (`wartet`, `angewendet`, `verworfen`, `abgelaufen`, `laeuft`).
KartenAntwort karte_lesen(const std::shared_ptr<AppState>& state, const std::string& karte_id);

/// Das Bild mit den vorgeschlagenen Schritten einer Karte, ohne etwas zu aendern: `{image_base64, image_mime}`.
KartenAntwort karte_vorschau(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& karte_id, int edge);

/// Notizen des Programms fuer die naechste Nachricht eines Gespraechs (Ergebnis einer Karte).
/// Liefert sie und leert den Vorrat.
std::vector<std::string> nimm_notizen(const std::shared_ptr<AppState>& state, const std::string& gespraech_id);

}  // namespace tile_compile::werkzeuge
