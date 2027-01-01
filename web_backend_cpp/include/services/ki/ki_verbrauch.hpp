#pragma once
// Verbrauchsprotokoll `ki_verbrauch.jsonl` und Monatsbudget
// (docs/api/ki_mcp_contract_de.md, Abschnitt 5.3).

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace tile_compile::ki {

struct KiVerbrauchsPosten {
    std::string gespraech_id;
    std::string angebot;
    std::string modell;
    std::int64_t eingabe_tokens{0};
    std::int64_t ausgabe_tokens{0};
    std::int64_t cache_schreiben_tokens{0};
    std::int64_t cache_lesen_tokens{0};
    bool geschaetzt{false};
    bool abo{false};          // ueber ein Abo: ohne Preis und ohne Budget
    std::int64_t dauer_ms{0};
    std::string grund;
};

/// Kosten in USD oder nullopt, wenn fuer das Modell Eingabe- oder Ausgabepreis fehlt.
std::optional<double> kosten_von(const nlohmann::json& einstellungen, const KiVerbrauchsPosten& posten);

/// Hoechstbetrag einer Runde: geschaetzte Eingabe, zum hoeheren Preis von Eingabe und Cache-Schreiben, und volle Ausgabe. nullopt = Preis fehlt.
std::optional<double> hoechstbetrag(const nlohmann::json& einstellungen, const std::string& modell,
                                    std::int64_t eingabe_tokens, std::int64_t max_ausgabe_tokens);

class KiVerbrauch {
public:
    /// `daten_dir` ist das Datenverzeichnis der KI.
    explicit KiVerbrauch(std::filesystem::path daten_dir);

    /// Reserviert `betrag` gegen das Monatsbudget. 0 = abgelehnt (BUDGET_ERREICHT), sonst die
    /// Kennung der Reservierung. Ohne Budget wird immer reserviert.
    std::uint64_t reserviere(const nlohmann::json& einstellungen, double betrag);
    /// Schreibt den Posten ins Protokoll und gibt die Reservierung frei. Liefert die Kosten.
    std::optional<double> buche(const nlohmann::json& einstellungen, const KiVerbrauchsPosten& posten,
                                std::uint64_t reservierung);
    void gib_frei(std::uint64_t reservierung);

    /// Summen des Monats `JJJJ-MM` ("" = laufender Monat in Ortszeit).
    nlohmann::json uebersicht(const nlohmann::json& einstellungen, const std::string& monat) const;

    static std::string laufender_monat();

private:
    std::filesystem::path _datei;
    double gebucht_im_monat(const std::string& monat) const;
};

/// Datenverzeichnis der KI: TILE_COMPILE_KI_DATA_DIR, sonst `rueckfall` (der PI-Speicherordner).
std::filesystem::path ki_daten_dir(const std::filesystem::path& rueckfall);

}  // namespace tile_compile::ki
