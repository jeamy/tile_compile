#pragma once
// Gespraechsschicht der eingebauten KI (docs/api/ki_mcp_contract_de.md, Abschnitt 3):
// Werkzeugschleife, Budget, Verlauf. Die Ereignisse gehen an eine Senke; `/ws/ki` reicht
// sie an die GUI weiter.

#include "app_state.hpp"
#include "crow_app.hpp"
#include "services/ki/ki_anbieter.hpp"

#include <atomic>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile::ki {

struct KiFrage {
    std::string gespraech_id;   // "" = neues Gespraech
    std::string text;
    std::string bereich = "allgemein";
    std::string sprache = "de";
};

/// Nachricht `bereit` fuer eine neue Verbindung.
nlohmann::json bereit_nachricht();

/// Beantwortet eine Frage. Sendet die Nachrichten aus Vertrag 3.3 und zum Schluss immer
/// genau ein `fertig`. Blockiert bis dahin; `abbruch` beendet die laufende Runde.
void beantworte(const std::shared_ptr<AppState>& state, CrowApp& app, const KiFrage& frage,
                const std::atomic<bool>& abbruch, const KiEreignisSenke& sende);

/// Verbindungsprobe (Vertrag 2.4): `{ok, code, meldung, dauer_ms}`.
nlohmann::json pruefe_verbindung(const std::shared_ptr<AppState>& state, const std::string& angebot,
                                 const std::string& modell);

/// Die festen Systemregeln (Vertrag 3.5).
std::string systemregeln(const std::string& modus, const std::string& sprache);

/// Laedt ein gespeichertes Gespraech; null, wenn es fehlt oder die Kennung ungueltig ist.
nlohmann::json lade_gespraech(const std::shared_ptr<AppState>& state, const std::string& gespraech_id);

}  // namespace tile_compile::ki
