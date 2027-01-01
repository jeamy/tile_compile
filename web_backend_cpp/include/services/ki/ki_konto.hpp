#pragma once
// Anmeldung per Konto (docs/api/ki_konto_v1_de.md): OpenRouter (OAuth PKCE) und "Sign in with ChatGPT".
// Tokens und Keys bleiben in ki_keys.json; nichts davon geht an den Browser oder in ein Protokoll.

#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile::ki {

struct KontoAntwort {
    int status{200};
    std::string code;        // "" = ok
    std::string meldung;
    nlohmann::json daten = nlohmann::json::object();
};

/// Zustand beider Anmeldungen. `eigener_rechner`: nur dann mit der E-Mail-Adresse.
nlohmann::json konto_status(bool eigener_rechner);

/// `port`: unter dem der Browser das Backend erreicht; dorthin kommt der Ruecksprung.
KontoAntwort openrouter_anmelden(int port, bool ohne_ruecksprung);
/// Der eingefuegte Code des Wegs ohne Ruecksprung.
KontoAntwort openrouter_code(const std::string& code);
/// Der Ruecksprung; `state` muss zum offenen Vorgang passen.
KontoAntwort openrouter_rueckkehr(const std::string& code, const std::string& state);

}  // namespace tile_compile::ki
