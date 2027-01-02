#pragma once
// Einstellungen der KI in `ki_einstellungen.json` (docs/api/ki_mcp_contract_de.md, Abschnitt 10.2)
// und die Keys in `ki_keys.json` (Abschnitt 5.2).

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace tile_compile::ki {

struct KiAngebot {
    std::string kennung;
    std::string umsetzung;      // "anthropic" | "openai_kompatibel" | "chatgpt" (Abo, Anmeldung per Konto)
    std::string name;
    std::string adresse;
    std::vector<std::string> modelle;
    bool key_noetig{false};
    bool bilder{false};
    std::string effort_feld;    // nur openai_kompatibel, "" = Effort nicht senden
    bool eager_input_streaming{true};  // nur anthropic
};

struct KiGrenzen {
    int max_runden = 12;
    int max_ausgabe_tokens = 16000;
    int zeitlimit_s = 300;
};

/// Die Einstellungen mit allen Vorgaben (ohne Datei).
nlohmann::json einstellungen_vorgabe();

/// Liest die Datei; fehlende oder ungueltige Teile werden durch die Vorgabe ersetzt.
nlohmann::json lade_einstellungen();

/// Prueft `eingabe` (Objekt aus 10.2, Teile duerfen fehlen), ergaenzt aus dem gespeicherten
/// Stand und schreibt atomar. Liefert "" oder die erste Verletzung; `gespeichert` ist der neue Stand.
std::string speichere_einstellungen(const nlohmann::json& eingabe, nlohmann::json& gespeichert);

/// Traegt Preise fuer Modelle ein, fuer die noch keine stehen (Eingabe und Ausgabe leer); eigene bleiben.
void ergaenze_preise(const nlohmann::json& preise);

std::optional<KiAngebot> angebot_aus(const nlohmann::json& einstellungen, const std::string& kennung);
KiGrenzen grenzen_aus(const nlohmann::json& einstellungen);

/// "schema://host:port" einer Adresse (Port aus dem Schema, wenn keiner dasteht), klein. "" = unlesbar.
std::string ziel_von(const std::string& adresse);
/// Host einer Adresse ohne Klammern, klein.
std::string host_von(const std::string& adresse);

// --- Keys -------------------------------------------------------------------------------

/// Name der Umgebungsvariable `TILE_COMPILE_KI_<NAME>_KEY`.
std::string key_variable(const std::string& kennung);

/// "fehlt" | "umgebung" | "gespeichert".
std::string key_zustand(const KiAngebot& angebot);
/// Der Key des Angebots: Umgebung, dann Datei (nur wenn `ziel` zur Adresse passt). "" = keiner.
std::string key_fuer(const KiAngebot& angebot);
/// Speichert den Key fuer das Ziel des Angebots (0600, atomar). "" oder eine Meldung.
std::string setze_key(const KiAngebot& angebot, const std::string& key);
void entferne_key(const std::string& kennung);

/// Der Eintrag einer Anmeldung per Konto in `ki_keys.json` (0600); leeres Objekt, wenn keiner da ist.
nlohmann::json lies_konto(const std::string& name);
bool schreibe_konto(const std::string& name, const nlohmann::json& konto);

/// Ersetzt jeden bekannten Key- und Token-Wert (Umgebung und Datei) durch "[entfernt]".
std::string entferne_keys(std::string text);

/// Schreibt `inhalt` atomar; `privat` setzt unter POSIX die Rechte 0600.
bool schreibe_atomar(const std::string& pfad, const std::string& inhalt, bool privat);

}  // namespace tile_compile::ki
