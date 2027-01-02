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

/// Fuer ein Angebot bei OpenRouter: die Preise seiner Modelle (und des gewaehlten) aus dessen Modell-Liste
/// uebernehmen, soweit keine eigenen stehen. Andere Angebote und eine nicht erreichbare Liste aendern nichts.
void openrouter_preise(const std::string& angebot);

// --- ChatGPT ------------------------------------------------------------------------------

/// Die Adresse der Responses API fuer Anfragen ueber das Abo.
std::string chatgpt_api_url();
/// `neu`: ein anderes Konto statt des gemerkten.
KontoAntwort chatgpt_anmelden(int port, bool neu);
KontoAntwort chatgpt_rueckkehr(const std::string& code, const std::string& state, const std::string& client_id, const std::string& error);
KontoAntwort chatgpt_abmelden();
/// Der gueltige Zugangs-Token, bei Bedarf erneuert. Ohne Token steht in `grund`, warum:
/// KONTO_ABGEMELDET (keine Anmeldung, keine Abo-Erlaubnis oder der Refresh-Token gilt nicht mehr), NETZ,
/// ANBIETER_UEBERLASTET, ANFRAGE_UNGUELTIG oder ANTWORT_UNLESBAR (Erneuern gescheitert, Anmeldung bleibt).
std::string chatgpt_zugang(std::string* grund = nullptr);
/// Wie `chatgpt_zugang`, aber ohne Netz: gibt es eine Anmeldung mit Abo-Erlaubnis?
bool chatgpt_nutzbar();

}  // namespace tile_compile::ki
