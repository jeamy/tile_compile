#pragma once
// Werkzeugregister fuer die eingebaute KI und fuer MCP
// (docs/api/ki_mcp_contract_de.md, Abschnitt 4).
//
// Ein Werkzeug wird einmal beschrieben. Die Lesewerkzeuge rufen die bestehenden Routen im
// selben Prozess auf (CrowApp::handle_full), damit Werkzeug und Route nie auseinanderlaufen:
// Was die GUI ueber die Route sieht, sieht das Modell ueber das Werkzeug.

#include "app_state.hpp"
#include "crow_app.hpp"
#include "services/ki/ki_modus.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tile_compile::werkzeuge {

inline constexpr std::size_t kMaxAntwortZeichen = 24000;
inline constexpr int kMaxBildKante = 1600;

struct WerkzeugKontext {
    std::shared_ptr<AppState> state;
    CrowApp* app{nullptr};
    std::string weg;            // "ki" | "mcp"
    std::string gespraech_id;
    std::string aufruf_id;
    std::string akteur;         // Modell oder Name des MCP-Clients
};

struct WerkzeugBild {
    std::string daten;          // rohe Bytes
    std::string medientyp;
};

struct WerkzeugErgebnis {
    bool ok{true};
    std::string code;           // bei !ok
    std::string meldung;        // bei !ok
    nlohmann::json ergebnis = nlohmann::json::object();
    nlohmann::json details = nlohmann::json::object();
    bool gekuerzt{false};
    nlohmann::json weiter = nullptr;
    std::vector<WerkzeugBild> bilder;
    std::string run_uid;        // fuer das Protokoll, falls bekannt
    std::string preview_id;     // fuer das Protokoll, falls der Aufruf eine Vorschau anlegt oder einloest
    nlohmann::json karte = nullptr;   // Weg `ki`: die Karte fuer die Oberflaeche (Vertrag 6.2)

    static WerkzeugErgebnis fehler(std::string code, std::string meldung,
                                   nlohmann::json details = nlohmann::json::object());
};

struct Werkzeug {
    std::string name;
    std::string version;
    std::string art;            // "lesen" | "schreiben"
    std::string bestaetigung;   // "keine" | "vorschau"
    std::vector<std::string> wege;
    std::string beschreibung;
    nlohmann::json eingabe_schema;
    nlohmann::json ausgabe_schema;
    std::function<WerkzeugErgebnis(const WerkzeugKontext&, const nlohmann::json&)> ausfuehren;
};

/// Antwort einer Route, die im selben Prozess aufgerufen wurde.
struct InterneAntwort {
    int status{0};
    std::string body;
    std::string content_type;
    std::string diagnose;       // Kopfzeile X-HMS-Diagnostics, falls die Route sie setzt
    nlohmann::json json() const { return nlohmann::json::parse(body, nullptr, false); }
};

/// Ruft eine Route dieses Backends ohne Netz auf. `pfad` ohne Query; Werte werden kodiert.
InterneAntwort rufe_route(CrowApp& app, const std::string& methode, const std::string& pfad,
                          const std::vector<std::pair<std::string, std::string>>& query = {},
                          const std::string& body = "");

std::string url_kodiert(const std::string& text);

/// Prueft `wert` gegen den Teil von JSON Schema, den die Werkzeuge verwenden (type, required,
/// properties, additionalProperties, enum, minimum, maximum, maxLength, items). "" = gueltig,
/// sonst die erste Verletzung.
std::string pruefe_schema(const nlohmann::json& schema, const nlohmann::json& wert, const std::string& pfad = "");

/// Baut das JSON nach Vertrag 4.2 und kuerzt es auf kMaxAntwortZeichen.
nlohmann::json ergebnis_json(const std::string& werkzeug, WerkzeugErgebnis& ergebnis);

class WerkzeugRegister {
public:
    static const std::vector<Werkzeug>& alle();
    static const Werkzeug* finde(const std::string& name);
    /// Die Werkzeuge, die Modus und Weg zulassen.
    static std::vector<const Werkzeug*> sichtbar(tile_compile::ki::KiModus modus, const std::string& weg);
    /// Prueft Modus, Weg und Schema, fuehrt aus und schreibt das Ereignis ins Protokoll.
    static WerkzeugErgebnis rufe(const WerkzeugKontext& kontext, const std::string& name, const nlohmann::json& eingabe);
};

/// Die Lesewerkzeuge aus Vertrag 4.4.
std::vector<Werkzeug> lesewerkzeuge();

/// Ordner der mitgelieferten Doku: TILE_COMPILE_DOCS_DIR, sonst `<projekt>/docs` (Checkout,
/// Docker-Image), sonst `<projekt>/web_backend_cpp/docs` (Pakete).
std::filesystem::path doku_verzeichnis(const std::shared_ptr<AppState>& state);
/// Die vorhandenen Dokumente: `[{kennung, sprache, titel}]`.
nlohmann::json doku_liste(const std::shared_ptr<AppState>& state);
/// Markdown eines Dokuments (`benutzer`) oder eines Abschnitts (`benutzer#12`); leer, wenn es
/// das nicht gibt.
std::optional<std::string> doku_text(const std::shared_ptr<AppState>& state, const std::string& kennung, const std::string& sprache);
/// Die Schreibwerkzeuge aus Vertrag 4.5 (schreibwerkzeuge.cpp).
std::vector<Werkzeug> schreibwerkzeuge();

}  // namespace tile_compile::werkzeuge
