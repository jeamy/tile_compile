#pragma once
// Gemeinsames der beiden Anmeldungen (ki_konto.cpp, ki_konto_chatgpt.cpp).

#include "services/ki/ki_konto.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tile_compile::ki {

nlohmann::json openrouter_status();
nlohmann::json chatgpt_status(bool eigener_rechner);

namespace konto {

/// Eine Anmeldung von ihrem Beginn bis zum Ende; lebt nur im Speicher.
struct Vorgang {
    std::string stand;        // "" | wartet | fertig | fehler
    std::string meldung;
    std::string verifier, state, nonce, client_id, redirect_uri;
    bool ohne_ruecksprung{false};
    std::chrono::steady_clock::time_point frist;
};

std::mutex& schloss();
std::string umgebung(const char* name, const char* vorgabe);
std::string base64url(const std::string& bytes);
std::string zufall(std::size_t bytes);
std::string pkce_challenge(const std::string& verifier);
std::string url_wert(const std::string& text);
std::string abfrage(const std::vector<std::pair<std::string, std::string>>& werte);
KontoAntwort fehler(int status, const std::string& code, const std::string& meldung);
nlohmann::json vorgang_json(const Vorgang& v);
bool offen(const Vorgang& v);
/// Fuegt ein Angebot zu den Einstellungen; "" oder die Verletzung.
std::string angebot_anlegen(const nlohmann::json& neu);

inline std::string in_minuten(int minuten) {
    const std::time_t t = std::time(nullptr) + minuten * 60;
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

}  // namespace konto
}  // namespace tile_compile::ki
