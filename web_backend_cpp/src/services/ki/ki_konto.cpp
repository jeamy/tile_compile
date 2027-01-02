#include "services/ki/ki_konto.hpp"

#include "services/ki/ki_anbieter.hpp"
#include "services/ki/ki_einstellungen.hpp"
#include "services/ki/ki_konto_intern.hpp"

#include <openssl/rand.h>
#include <openssl/sha.h>

#include <cctype>
#include <cmath>
#include <set>
#include <cstdlib>
#include <mutex>

using nlohmann::json;

namespace tile_compile::ki {

namespace konto {

std::mutex& schloss() {
    static std::mutex m;
    return m;
}

std::string umgebung(const char* name, const char* vorgabe) {
    const char* wert = std::getenv(name);
    std::string out = wert && *wert ? wert : vorgabe;
    while (!out.empty() && out.back() == '/') out.pop_back();
    return out;
}

std::string base64url(const std::string& bytes) {
    std::string out = base64_kodiert(bytes);
    while (!out.empty() && out.back() == '=') out.pop_back();
    for (char& c : out) c = c == '+' ? '-' : c == '/' ? '_' : c;
    return out;
}

std::string zufall(std::size_t bytes) {
    std::string roh(bytes, '\0');
    if (RAND_bytes(reinterpret_cast<unsigned char*>(roh.data()), static_cast<int>(bytes)) != 1)
        throw std::runtime_error("no randomness");
    return base64url(roh);
}

std::string pkce_challenge(const std::string& verifier) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(verifier.data()), verifier.size(), hash);
    return base64url(std::string(reinterpret_cast<char*>(hash), sizeof(hash)));
}

std::string url_wert(const std::string& text) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : text) {
        if (std::isalnum(c) || c == '-' || c == '.' || c == '_' || c == '~') out.push_back(static_cast<char>(c));
        else out += std::string("%") + hex[c >> 4] + hex[c & 15];
    }
    return out;
}

std::string abfrage(const std::vector<std::pair<std::string, std::string>>& werte) {
    std::string out;
    for (const auto& [name, wert] : werte) out += (out.empty() ? "" : "&") + name + "=" + url_wert(wert);
    return out;
}

KontoAntwort fehler(int status, const std::string& code, const std::string& meldung) { return {status, code, meldung, json::object()}; }

json vorgang_json(const Vorgang& v) {
    if (v.stand.empty()) return nullptr;
    const bool abgelaufen = v.stand == "wartet" && std::chrono::steady_clock::now() >= v.frist;
    return {{"stand", abgelaufen ? "fehler" : v.stand}, {"ohne_ruecksprung", v.ohne_ruecksprung},
            {"meldung", abgelaufen ? "Die Anmeldung ist abgelaufen. Bitte neu beginnen." : v.meldung}};
}

bool offen(const Vorgang& v) { return v.stand == "wartet" && std::chrono::steady_clock::now() < v.frist; }

std::string angebot_anlegen(const json& neu) {
    const json einstellungen = lade_einstellungen();
    json angebote = einstellungen.value("angebote", json::array());
    angebote.push_back(neu);
    json gespeichert;
    return speichere_einstellungen({{"angebote", angebote}}, gespeichert);
}

}  // namespace konto

namespace {

using namespace konto;

Vorgang& openrouter_vorgang() {
    static Vorgang v;
    return v;
}

std::string openrouter_url() { return umgebung("TILE_COMPILE_KI_OPENROUTER_URL", "https://openrouter.ai"); }

/// Das Angebot, dessen Adresse zu OpenRouter fuehrt; "" solange es keines gibt.
std::optional<KiAngebot> openrouter_angebot() {
    const json einstellungen = lade_einstellungen();
    for (const auto& a : einstellungen.value("angebote", json::array()))
        if (a.value("umsetzung", std::string()) == "openai_kompatibel" && ziel_von(a.value("adresse", std::string())) == ziel_von(openrouter_url()))
            return angebot_aus(einstellungen, a.value("kennung", std::string()));
    return std::nullopt;
}

/// `nochmal`: der Vorgang bleibt offen, dieselbe Anmeldung laesst sich noch einmal einloesen.
KontoAntwort openrouter_einloesen(const std::string& code, const std::string& verifier, bool ohne_ruecksprung, bool& nochmal) {
    const auto antwort = http_anfrage("POST", openrouter_url() + "/api/v1/auth/keys", {"content-type: application/json"},
                                      json({{"code", code}, {"code_verifier", verifier}, {"code_challenge_method", "S256"}}).dump());
    const json body = json::parse(antwort.rumpf, nullptr, false);
    const std::string key = body.is_object() && body.contains("key") && body["key"].is_string() ? body["key"].get<std::string>() : std::string();
    // Keine Antwort, oder ein vertippter Code: noch einmal versuchen.
    nochmal = antwort.status == 0 || (ohne_ruecksprung && antwort.status == 403);
    if (antwort.status != 200 || key.empty())
        return fehler(502, "ANBIETER", antwort.status == 0 ? "OpenRouter ist nicht erreichbar."
                                                           : "OpenRouter hat den Code abgelehnt (" + std::to_string(antwort.status) + ").");
    auto angebot = openrouter_angebot();
    if (!angebot) {
        const std::string verletzung = angebot_anlegen({{"kennung", "openrouter"}, {"umsetzung", "openai_kompatibel"}, {"name", "OpenRouter"},
                                                        {"adresse", openrouter_url() + "/api/v1"}, {"modelle", json::array()},
                                                        {"key_noetig", true}, {"bilder", true}, {"effort_feld", ""}});
        if (!verletzung.empty()) return fehler(500, "INTERNAL", verletzung);
        angebot = openrouter_angebot();
    }
    if (!angebot) return fehler(500, "INTERNAL", "Das Angebot liess sich nicht anlegen.");
    if (const std::string verletzung = setze_key(*angebot, key); !verletzung.empty()) return fehler(500, "INTERNAL", verletzung);
    return {200, "", "", {{"zustand", key_zustand(*angebot)}, {"angebot", angebot->kennung}}};
}

/// Loest den offenen Vorgang ein und haelt sein Ende fest.
KontoAntwort openrouter_beenden(const std::string& code) {
    std::string verifier;
    bool ohne_ruecksprung = false;
    {
        std::lock_guard<std::mutex> lock(schloss());
        Vorgang& v = openrouter_vorgang();
        if (!offen(v)) return fehler(409, "KEIN_VORGANG", "Es ist keine Anmeldung offen, oder sie ist abgelaufen.");
        verifier = v.verifier;
        ohne_ruecksprung = v.ohne_ruecksprung;
    }
    bool nochmal = false;
    const KontoAntwort out = openrouter_einloesen(code, verifier, ohne_ruecksprung, nochmal);
    std::lock_guard<std::mutex> lock(schloss());
    Vorgang& v = openrouter_vorgang();
    if (v.verifier == verifier) {
        v.stand = out.code.empty() ? "fertig" : nochmal ? "wartet" : "fehler";
        v.meldung = out.meldung;
    }
    return out;
}

bool code_gueltig(const std::string& code) {
    return !code.empty() && code.size() <= 2000 && std::all_of(code.begin(), code.end(), [](unsigned char c) { return c > 0x20 && c < 0x7f; });
}

}  // namespace

namespace {

/// USD je Token (als Text) zu USD je 1 Mio. Tokens; null, was fehlt oder schwankt ("-1").
json je_million(const json& preise, const char* feld) {
    if (!preise.is_object() || !preise.contains(feld) || !preise[feld].is_string()) return nullptr;
    char* ende = nullptr;
    const std::string text = preise[feld].get<std::string>();
    const double wert = std::strtod(text.c_str(), &ende);
    if (ende == text.c_str() || wert < 0 || wert > 1) return nullptr;
    return std::round(wert * 1e12) / 1e6;
}

const std::pair<const char*, const char*> kPreisfelder[] = {
    {"eingabe", "prompt"}, {"ausgabe", "completion"}, {"cache_schreiben", "input_cache_write"}, {"cache_lesen", "input_cache_read"}};

/// Ein Preis in der Form der Einstellungen; null, wenn Eingabe oder Ausgabe fehlt.
json preis_aus(const json& pricing) {
    json out = json::object();
    for (const auto& [eigen, fremd] : kPreisfelder) out[eigen] = je_million(pricing, fremd);
    if (out["eingabe"].is_null() || out["ausgabe"].is_null()) return nullptr;
    json stufen = json::array();
    for (const auto& o : pricing.value("overrides", json::array())) {
        if (!o.is_object()) continue;
        if (o.contains("min_prompt_tokens") && o["min_prompt_tokens"].is_number_integer() && o["min_prompt_tokens"].get<std::int64_t>() > 0) {
            // Eine Stufe nennt nur, was sich aendert.
            json stufe = out;
            stufe["ab_eingabe_tokens"] = o["min_prompt_tokens"];
            for (const auto& [eigen, fremd] : kPreisfelder)
                if (const json wert = je_million(o, fremd); !wert.is_null()) stufe[eigen] = wert;
            if (stufen.size() < 10) stufen.push_back(std::move(stufe));
        } else {
            // Nach Tageszeit: Fuer das Budget zaehlt der hoehere Preis.
            for (const auto& [eigen, fremd] : kPreisfelder)
                if (const json wert = je_million(o, fremd); !wert.is_null() && (out[eigen].is_null() || wert > out[eigen])) out[eigen] = wert;
        }
    }
    if (!stufen.empty()) out["stufen"] = std::move(stufen);
    return out;
}

}  // namespace

void openrouter_preise(const std::string& kennung) {
    const json einstellungen = lade_einstellungen();
    const auto angebot = angebot_aus(einstellungen, kennung);
    if (!angebot || angebot->umsetzung != "openai_kompatibel" || ziel_von(angebot->adresse) != ziel_von(openrouter_url())) return;
    std::vector<std::string> modelle = angebot->modelle;
    if (einstellungen["wahl"].value("angebot", std::string()) == kennung) modelle.push_back(einstellungen["wahl"].value("modell", std::string()));
    const json bekannt = einstellungen.value("preise", json::object());
    std::set<std::string> fehlt;
    for (const auto& m : modelle) {
        const json p = bekannt.value(m, json::object());
        if (!m.empty() && p.value("eingabe", json(nullptr)).is_null() && p.value("ausgabe", json(nullptr)).is_null()) fehlt.insert(m);
    }
    if (fehlt.empty()) return;
    std::string basis = angebot->adresse;
    while (!basis.empty() && basis.back() == '/') basis.pop_back();
    const auto antwort = http_anfrage("GET", basis + "/models", {"accept: application/json"});
    const json liste = json::parse(antwort.rumpf, nullptr, false);
    if (antwort.status != 200 || !liste.is_object() || !liste.contains("data") || !liste["data"].is_array()) return;
    json preise = json::object();
    for (const auto& m : liste["data"]) {
        if (!m.is_object() || !m.contains("id") || !m["id"].is_string() || !fehlt.count(m["id"].get<std::string>())) continue;
        const json preis = preis_aus(m.value("pricing", json::object()));
        if (!preis.is_null()) preise[m["id"].get<std::string>()] = preis;
    }
    ergaenze_preise(preise);
}

KontoAntwort openrouter_anmelden(int port, bool ohne_ruecksprung) {
    Vorgang v;
    v.verifier = zufall(48);
    v.state = zufall(24);
    v.ohne_ruecksprung = ohne_ruecksprung;
    v.stand = "wartet";
    v.frist = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    std::vector<std::pair<std::string, std::string>> werte = {{"code_challenge", pkce_challenge(v.verifier)},
                                                              {"code_challenge_method", "S256"}, {"key_label", "tile_compile"}};
    if (!ohne_ruecksprung) {
        werte.emplace_back("callback_url", "http://localhost:" + std::to_string(port) + "/auth/openrouter");
        werte.emplace_back("state", v.state);
    }
    const std::string url = openrouter_url() + "/auth?" + abfrage(werte);
    std::lock_guard<std::mutex> lock(schloss());
    openrouter_vorgang() = v;
    return {200, "", "", {{"url", url}, {"ohne_ruecksprung", ohne_ruecksprung}, {"laeuft_ab", in_minuten(10)}}};
}

KontoAntwort openrouter_code(const std::string& code) {
    if (!code_gueltig(code)) return fehler(400, "INVALID_ARGUMENTS", "Der Code ist leer oder hat Leerzeichen.");
    return openrouter_beenden(code);
}

KontoAntwort openrouter_rueckkehr(const std::string& code, const std::string& state) {
    if (code.empty() && state.empty())
        return fehler(400, "KEIN_VORGANG", "Von OpenRouter kam keine Bestätigung. Zum Abbrechen dieses Fenster schließen; "
                                           "ein neuer Versuch beginnt in den KI-Einstellungen.");
    {
        std::lock_guard<std::mutex> lock(schloss());
        Vorgang& v = openrouter_vorgang();
        if (v.state.empty() || v.ohne_ruecksprung || state != v.state) return fehler(409, "KEIN_VORGANG", "Diese Antwort gehört zu keiner offenen Anmeldung.");
        v.state.clear();   // der erste Ruecksprung zaehlt
    }
    if (!code_gueltig(code)) {
        std::lock_guard<std::mutex> lock(schloss());
        openrouter_vorgang().stand = "fehler";
        openrouter_vorgang().meldung = "Die Anmeldung wurde nicht bestätigt.";
        return fehler(400, "INVALID_ARGUMENTS", "Die Anmeldung wurde nicht bestätigt.");
    }
    return openrouter_beenden(code);
}

json openrouter_status() {
    const auto angebot = openrouter_angebot();
    std::lock_guard<std::mutex> lock(schloss());
    return {{"angebot", angebot ? angebot->kennung : std::string()}, {"vorgang", vorgang_json(openrouter_vorgang())}};
}

json konto_status(bool eigener_rechner) {
    json router = openrouter_status();
    const auto angebot = openrouter_angebot();
    router["angemeldet"] = angebot && key_zustand(*angebot) != "fehlt";
    return {{"chatgpt", chatgpt_status(eigener_rechner)}, {"openrouter", router}};
}

}  // namespace tile_compile::ki
