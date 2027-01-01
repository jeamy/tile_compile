#pragma once
// Anbieter-Vertrag der eingebauten KI (docs/api/ki_mcp_contract_de.md, Abschnitt 2).
//
// Ein Anbieter fuehrt genau eine Runde: Er sendet den Verlauf, liest den Strom und meldet
// Ereignisse. Werkzeuge fuehrt er nie aus; die Schleife gehoert der Gespraechsschicht.

#include "services/ki/ki_einstellungen.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace tile_compile::ki {

struct KiAnfrage {
    std::string modell;
    std::string effort;              // "" | low | medium | high | xhigh | max
    std::string systemregeln;
    nlohmann::json verlauf = nlohmann::json::array();    // neutrale Form, Vertrag 2.3
    nlohmann::json werkzeuge = nlohmann::json::array();  // [{name, beschreibung, eingabe_schema}]
    int max_ausgabe_tokens = 16000;
    /// Ende des Zeitlimits der Nachricht (alle Runden zusammen).
    std::chrono::steady_clock::time_point frist = std::chrono::steady_clock::time_point::max();
    /// Ordner, auf den sich `daten_ref` der Bildteile bezieht.
    std::filesystem::path bild_ordner;
};

using KiEreignisSenke = std::function<void(const nlohmann::json&)>;

class KiAnbieter {
public:
    virtual ~KiAnbieter() = default;
    /// Eine Runde. Ruft `ereignis` fuer jedes Ereignis aus Vertrag 2.2 auf und kehrt nach
    /// `fertig` oder `fehler` zurueck. `verbrauch` kommt immer genau einmal davor.
    virtual void fuehre(const KiAnfrage& anfrage, const std::atomic<bool>& abbruch,
                        const KiEreignisSenke& ereignis) = 0;
};

/// Liefert die Umsetzung des Angebots. `key` darf leer sein.
std::unique_ptr<KiAnbieter> erzeuge_anbieter(const KiAngebot& angebot, std::string key);

/// Fragt die Modell-Liste des Anbieters ab (Anthropic: GET /v1/models, OpenAI-kompatibel: GET /models).
/// `{ok, code, meldung, modelle: [{id, name}]}`, nach `id` sortiert.
nlohmann::json hole_modelle(const KiAngebot& angebot, const std::string& key);

/// Schaetzung aus der Laenge: Bytes durch 3, aufgerundet.
std::int64_t schaetze_tokens(std::size_t bytes);
/// Schaetzung der Eingabe einer Anfrage (Systemregeln, Werkzeugschemata, Verlauf, Bilder).
std::int64_t schaetze_eingabe(const KiAnfrage& anfrage);

std::string base64_kodiert(const std::string& bytes);

struct HttpAntwort {
    long status{0};          // 0: keine Antwort
    std::string rumpf;       // hoechstens 4 MB
};
/// Eine kurze Anfrage (Anmeldung, Tokens). Umleitungen werden nie verfolgt; ohne Verschluesselung geht sie
/// nur an diesen Rechner.
HttpAntwort http_anfrage(const std::string& methode, const std::string& url, const std::vector<std::string>& kopf,
                         const std::string& rumpf = "");

}  // namespace tile_compile::ki
