#pragma once
// Die Bezugsarten des Klickmodus (docs/api/ki_klick_v1_de.md): Kennwerte, Frame-Kurven, Scan und
// Kalibrierung, Vergleich, Bildausschnitt, Vorschau und Elemente der Oberflaeche. Gelesen wird aus den
// Artefakten der Laeufe und ueber die vorhandenen Routen.

#include "app_state.hpp"
#include "crow_app.hpp"

#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace tile_compile::ki {

struct KlickAufloesung {
    std::string code;       // "" = ok
    std::string meldung;
    nlohmann::json inhalt = nlohmann::json::object();
    nlohmann::json datei = nullptr;   // Stand hinter einem Ausschnitt; weicht er spaeter ab, ist der Bezug veraltet
};

bool ist_klick_art(const std::string& art);

/// `lauf_dir` leer = unbekannter Lauf. `element` kommt aus dem Browser (nur `element:`).
KlickAufloesung loese_klick(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& art, const std::string& rest,
                            const nlohmann::json& element);

/// Kurzstand eines Laufs als Beigabe zu einem Bezug; null, wenn es ihn nicht gibt.
nlohmann::json lauf_kontext(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& lauf);

/// Die Kennwerte des letzten Scans, auf die sich ein sinnvoller Wertebereich stuetzt.
nlohmann::json scan_daten(CrowApp& app);

struct BezugBild {
    std::string jpeg;
    int breite{0};
    int hoehe{0};
};

/// Die Bilder zu einem aufgeloesten Bezug (nur `ausschnitt`): ganzes Bild verkleinert, dann der Ausschnitt.
std::vector<BezugBild> bezug_bilder(CrowApp& app, const nlohmann::json& aufgeloest);

}  // namespace tile_compile::ki
