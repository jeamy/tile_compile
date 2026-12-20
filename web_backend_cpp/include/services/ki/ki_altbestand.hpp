#pragma once

#include <memory>
#include <nlohmann/json.hpp>

struct AppState;

namespace tile_compile::ki {

// Bereinigung des Altbestands der frueheren KI (docs/api/ki_mcp_contract_de.md, 10.5).
// Laeuft bei jedem Start vor dem ersten Oeffnen der PI-Datenbank und vor dem Listener; erkannt
// wird an festen Orten und Namen, einen Vermerk "schon bereinigt" gibt es nicht.
// Ergebnis: {"geloescht": [pfad...], "reste": [{"pfad", "grund"}...], "gesperrt": bool, "zeit"}.
nlohmann::json altbestand_bereinigen(const std::shared_ptr<AppState>& state);

// Ergebnis des letzten Durchgangs dieses Prozesses (leer vor dem ersten).
nlohmann::json altbestand_bericht();

// true, wenn eine alte PI-Datenbank nicht entfernt werden konnte: PI-Speicher und KI bleiben aus.
bool altbestand_gesperrt();

}  // namespace tile_compile::ki
