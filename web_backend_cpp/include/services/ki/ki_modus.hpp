#pragma once
// Rechte-Modus der KI (docs/api/ki_mcp_contract_de.md, Abschnitt 5.1) und die Orte ihrer Dateien.

#include <filesystem>
#include <string>

namespace tile_compile::ki {

enum class KiModus { aus = 0, lesen = 1, schreiben = 2 };

std::string modus_name(KiModus modus);
/// "aus" | "lesen" | "schreiben"; alles andere ergibt `vorgabe`.
KiModus modus_aus_text(const std::string& text, KiModus vorgabe);

/// Konfigurationsverzeichnis der KI: TILE_COMPILE_KI_CONFIG_DIR, sonst das
/// Konfigurationsverzeichnis des Benutzers fuer tile_compile.
std::filesystem::path ki_config_dir();

/// Obergrenze aus TILE_COMPILE_KI_MODUS (ohne Variable: schreiben).
KiModus modus_obergrenze();

/// Der geltende Modus: `modus` aus ki_einstellungen.json (Vorgabe lesen), begrenzt
/// durch die Obergrenze. Wird bei jedem Aufruf neu gelesen.
KiModus aktueller_modus();

}  // namespace tile_compile::ki
