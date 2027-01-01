// "Sign in with ChatGPT" fuer Open-Source-Programme (https://developers.openai.com/siwc/token-sharing-open-source):
// eigene Client-ID je Konto aus der Anmeldung, Ruecksprung nur nach 127.0.0.1, ID-Token geprueft, Zugang eine
// Stunde, Erneuerung mit wechselndem Refresh-Token.

#include "services/ki/ki_konto_intern.hpp"

#include "services/ki/ki_anbieter.hpp"
#include "services/ki/ki_einstellungen.hpp"

#include <openssl/core_names.h>
#include <openssl/evp.h>
#include <openssl/param_build.h>
#include <openssl/rand.h>
#include <openssl/rsa.h>

#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>

using nlohmann::json;

namespace tile_compile::ki {

namespace {

using namespace konto;

const char* const kKonto = "chatgpt";
const char* const kNutzung = "chatgpt.tokens.use.direct";
const char* const kScopes = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";

std::string auth_url() { return umgebung("TILE_COMPILE_KI_CHATGPT_AUTH_URL", "https://auth.openai.com"); }

Vorgang& chatgpt_vorgang() {
    static Vorgang v;
    return v;
}

/// Nur eine Erneuerung zur selben Zeit: Der Refresh-Token wechselt mit jeder.
std::mutex& erneuerung() {
    static std::mutex m;
    return m;
}

std::string text(const json& j, const char* name) {
    return j.is_object() && j.contains(name) && j[name].is_string() ? j[name].get<std::string>() : std::string();
}

std::string uuid4() {
    unsigned char b[16];
    if (RAND_bytes(b, sizeof(b)) != 1) throw std::runtime_error("no randomness");
    b[6] = static_cast<unsigned char>((b[6] & 0x0f) | 0x40);
    b[8] = static_cast<unsigned char>((b[8] & 0x3f) | 0x80);
    char out[37];
    std::snprintf(out, sizeof(out), "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5],
                  b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return out;
}

std::string von_base64url(const std::string& eingabe) {
    std::string out;
    unsigned puffer = 0;
    int bits = 0;
    for (const char c : eingabe) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '-' || c == '+') v = 62;
        else if (c == '_' || c == '/') v = 63;
        else continue;
        puffer = (puffer << 6) | static_cast<unsigned>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((puffer >> bits) & 0xff));
        }
    }
    return out;
}

bool rs256_stimmt(const std::string& daten, const std::string& signatur, const std::string& n, const std::string& e) {
    std::unique_ptr<BIGNUM, decltype(&BN_free)> bn_n(BN_bin2bn(reinterpret_cast<const unsigned char*>(n.data()), static_cast<int>(n.size()), nullptr), BN_free);
    std::unique_ptr<BIGNUM, decltype(&BN_free)> bn_e(BN_bin2bn(reinterpret_cast<const unsigned char*>(e.data()), static_cast<int>(e.size()), nullptr), BN_free);
    std::unique_ptr<OSSL_PARAM_BLD, decltype(&OSSL_PARAM_BLD_free)> bau(OSSL_PARAM_BLD_new(), OSSL_PARAM_BLD_free);
    if (!bn_n || !bn_e || !bau || !OSSL_PARAM_BLD_push_BN(bau.get(), OSSL_PKEY_PARAM_RSA_N, bn_n.get()) ||
        !OSSL_PARAM_BLD_push_BN(bau.get(), OSSL_PKEY_PARAM_RSA_E, bn_e.get()))
        return false;
    std::unique_ptr<OSSL_PARAM, decltype(&OSSL_PARAM_free)> werte(OSSL_PARAM_BLD_to_param(bau.get()), OSSL_PARAM_free);
    std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)> ctx(EVP_PKEY_CTX_new_from_name(nullptr, "RSA", nullptr), EVP_PKEY_CTX_free);
    EVP_PKEY* roh = nullptr;
    if (!werte || !ctx || EVP_PKEY_fromdata_init(ctx.get()) <= 0 || EVP_PKEY_fromdata(ctx.get(), &roh, EVP_PKEY_PUBLIC_KEY, werte.get()) <= 0) return false;
    std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key(roh, EVP_PKEY_free);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    return md && EVP_DigestVerifyInit(md.get(), nullptr, EVP_sha256(), nullptr, key.get()) == 1 &&
           EVP_DigestVerify(md.get(), reinterpret_cast<const unsigned char*>(signatur.data()), signatur.size(),
                            reinterpret_cast<const unsigned char*>(daten.data()), daten.size()) == 1;
}

/// Die Angaben eines geprueften ID-Tokens, sonst null: Signatur aus den veroeffentlichten Schluesseln,
/// Aussteller, Empfaenger, Ablauf und `nonce`.
json geprueftes_id_token(const std::string& token, const std::string& client_id, const std::string& nonce) {
    const auto p1 = token.find('.'), p2 = token.find('.', p1 == std::string::npos ? 0 : p1 + 1);
    if (p1 == std::string::npos || p2 == std::string::npos) return nullptr;
    const json kopf = json::parse(von_base64url(token.substr(0, p1)), nullptr, false);
    const json inhalt = json::parse(von_base64url(token.substr(p1 + 1, p2 - p1 - 1)), nullptr, false);
    if (text(kopf, "alg") != "RS256" || !inhalt.is_object()) return nullptr;
    const auto antwort = http_anfrage("GET", auth_url() + "/.well-known/jwks.json", {"accept: application/json"});
    const json jwks = json::parse(antwort.rumpf, nullptr, false);
    if (antwort.status != 200 || !jwks.is_object() || !jwks.contains("keys")) return nullptr;
    bool stimmt = false;
    for (const auto& k : jwks["keys"]) {
        if (text(k, "kty") != "RSA" || (!text(kopf, "kid").empty() && text(k, "kid") != text(kopf, "kid"))) continue;
        if (rs256_stimmt(token.substr(0, p2), von_base64url(token.substr(p2 + 1)), von_base64url(text(k, "n")), von_base64url(text(k, "e")))) {
            stimmt = true;
            break;
        }
    }
    const json aud = inhalt.value("aud", json(nullptr));
    const bool empfaenger = aud == json(client_id) || (aud.is_array() && std::find(aud.begin(), aud.end(), json(client_id)) != aud.end());
    const bool gueltig = inhalt.contains("exp") && inhalt["exp"].is_number() &&
                         inhalt["exp"].get<double>() > static_cast<double>(std::time(nullptr)) - 60;
    if (!stimmt || !empfaenger || !gueltig || text(inhalt, "iss") != auth_url() || text(inhalt, "nonce") != nonce || text(inhalt, "sub").empty())
        return nullptr;
    return inhalt;
}

HttpAntwort formular(const std::string& pfad, const std::vector<std::pair<std::string, std::string>>& werte) {
    return http_anfrage("POST", auth_url() + pfad, {"content-type: application/x-www-form-urlencoded", "accept: application/json"}, abfrage(werte));
}

std::vector<std::string> worte(const std::string& text_) {
    std::istringstream in(text_);
    std::vector<std::string> out;
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

/// Uebernimmt die Tokens einer Antwort in den Eintrag; was fehlt, bleibt.
void uebernimm_tokens(json& konto, const json& tokens) {
    for (const char* name : {"access_token", "refresh_token", "id_token"})
        if (!text(tokens, name).empty()) konto[name] = tokens[name];
    konto["laeuft_ab"] = static_cast<std::int64_t>(std::time(nullptr)) +
                         (tokens.contains("expires_in") && tokens["expires_in"].is_number() ? tokens["expires_in"].get<std::int64_t>() : 3600);
    if (!text(tokens, "scope").empty()) konto["scopes"] = worte(text(tokens, "scope"));
}

bool hat_nutzung(const json& konto) {
    const json scopes = konto.value("scopes", json::array());
    return std::find(scopes.begin(), scopes.end(), json(kNutzung)) != scopes.end();
}

/// Was sich nicht schreiben liess (der Refresh-Token ist da schon gewechselt): bleibt im Speicher, bis es gelingt.
std::mutex& ablage() {
    static std::mutex m;
    return m;
}
std::optional<json>& ungeschrieben() {
    static std::optional<json> konto;
    return konto;
}

json konto_lesen() {
    std::lock_guard<std::mutex> lock(ablage());
    if (ungeschrieben()) {
        if (!schreibe_konto(kKonto, *ungeschrieben())) return *ungeschrieben();
        ungeschrieben().reset();
    }
    return lies_konto(kKonto);
}

bool konto_schreiben(const json& konto) {
    std::lock_guard<std::mutex> lock(ablage());
    if (schreibe_konto(kKonto, konto)) {
        ungeschrieben().reset();
        return true;
    }
    ungeschrieben() = konto;
    std::cerr << "[ki] Die Anmeldung bei ChatGPT laesst sich nicht speichern; sie bleibt im Speicher, bis es gelingt." << std::endl;
    return false;
}

/// Beendet die erneuerbare Sitzung beim Anbieter; bei Stoerungen wird es wiederholt.
bool widerrufe(const std::string& refresh_token, const std::string& client_id) {
    for (int versuch = 0; versuch < 3; ++versuch) {
        if (versuch) std::this_thread::sleep_for(std::chrono::milliseconds(500 * versuch));
        const auto antwort = formular("/api/accounts/oauth/revoke",
                                      {{"token", refresh_token}, {"token_type_hint", "refresh_token"}, {"client_id", client_id}});
        if (antwort.status == 200) return true;
        if (antwort.status >= 300 && antwort.status < 500) break;
    }
    return false;
}

/// Ein eigenes Angebot einer Person, das zufaellig `chatgpt` heisst.
bool kennung_belegt() {
    const auto angebot = angebot_aus(lade_einstellungen(), kKonto);
    return angebot && angebot->umsetzung != "chatgpt";
}

void vergiss_tokens(json& konto) {
    for (const char* name : {"access_token", "refresh_token", "id_token", "laeuft_ab", "scopes"}) konto.erase(name);
}

/// Traegt das Angebot `chatgpt` ein und fuellt seine Modelle aus dem Konto.
void angebot_eintragen(const std::string& zugang) {
    json modelle = json::array();
    const auto antwort = http_anfrage("GET", chatgpt_api_url() + "/models", {"accept: application/json", "authorization: Bearer " + zugang});
    const json body = json::parse(antwort.rumpf, nullptr, false);
    if (antwort.status == 200 && body.is_object() && body.contains("models") && body["models"].is_array())
        for (const auto& m : body["models"])
            if (text(m, "visibility") == "list" && !text(m, "slug").empty() && modelle.size() < 100) modelle.push_back(text(m, "slug"));
    json angebote = lade_einstellungen().value("angebote", json::array());
    bool da = false;
    for (auto& a : angebote)
        if (a.value("kennung", std::string()) == kKonto) {
            da = true;
            if (!modelle.empty()) a["modelle"] = modelle;
        }
    if (!da) angebote.push_back({{"kennung", kKonto}, {"umsetzung", "chatgpt"}, {"name", "ChatGPT-Abo"}, {"adresse", chatgpt_api_url()}, {"modelle", modelle}});
    json gespeichert;
    speichere_einstellungen({{"angebote", angebote}}, gespeichert);
}

KontoAntwort beende(const std::string& stand, const std::string& meldung, int status = 502, const std::string& code = "ANBIETER") {
    std::lock_guard<std::mutex> lock(schloss());
    chatgpt_vorgang().stand = stand;
    chatgpt_vorgang().meldung = meldung;
    return stand == "fertig" ? KontoAntwort{} : fehler(status, code, meldung);
}

}  // namespace

std::string chatgpt_api_url() { return umgebung("TILE_COMPILE_KI_CHATGPT_API_URL", "https://api.openai.com/v1"); }

KontoAntwort chatgpt_anmelden(int port, bool neu) {
    if (kennung_belegt())
        return fehler(409, "ANGEBOT_BELEGT", "Ein eigenes Angebot trägt die Kennung „chatgpt“. Benenne oder entferne es, dann geht die Anmeldung.");
    json konto;
    {
        std::lock_guard<std::mutex> lock(erneuerung());
        konto = konto_lesen();
        if (text(konto, "host_id").empty()) {
            konto["host_id"] = "urn:uuid:" + uuid4();
            if (!konto_schreiben(konto)) return fehler(500, "INTERNAL", "Die Anmeldung lässt sich nicht speichern.");
        }
    }
    Vorgang v;
    v.verifier = zufall(48);
    v.state = zufall(24);
    v.nonce = zufall(24);
    v.client_id = neu ? std::string() : text(konto, "client_id");
    v.redirect_uri = "http://127.0.0.1:" + std::to_string(port) + "/auth/callback";
    v.stand = "wartet";
    v.frist = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    std::vector<std::pair<std::string, std::string>> werte = {
        {"client_id", v.client_id.empty() ? "dynamic_agent_client" : v.client_id}};
    if (v.client_id.empty()) werte.emplace_back("agent_name_hint", "tile_compile");
    werte.emplace_back("ext_agent_host_id", konto["host_id"].get<std::string>());
    if (!v.client_id.empty()) {
        if (!text(konto, "id_token").empty()) werte.emplace_back("id_token_hint", text(konto, "id_token"));
        if (!text(konto, "email").empty()) werte.emplace_back("login_hint", text(konto, "email"));
        // Frueher ohne Abo-Nutzung angemeldet: Die Zustimmung wird noch einmal erfragt.
        if (konto.contains("scopes") && !hat_nutzung(konto)) werte.emplace_back("prompt", "consent");
    }
    werte.insert(werte.end(), {{"response_type", "code"}, {"redirect_uri", v.redirect_uri}, {"scope", kScopes}, {"resource", chatgpt_api_url()},
                               {"state", v.state}, {"nonce", v.nonce}, {"code_challenge_method", "S256"},
                               {"code_challenge", pkce_challenge(v.verifier)}});
    const std::string url = auth_url() + "/api/accounts/authorize?" + abfrage(werte);
    std::lock_guard<std::mutex> lock(schloss());
    chatgpt_vorgang() = v;
    return {200, "", "", {{"url", url}, {"laeuft_ab", in_minuten(10)}}};
}

KontoAntwort chatgpt_rueckkehr(const std::string& code, const std::string& state, const std::string& client_id, const std::string& error) {
    Vorgang v;
    {
        std::lock_guard<std::mutex> lock(schloss());
        v = chatgpt_vorgang();
        if (!offen(v) || state != v.state) return fehler(409, "KEIN_VORGANG", "Diese Antwort gehört zu keiner offenen Anmeldung.");
        chatgpt_vorgang().state.clear();   // jede Antwort zaehlt einmal
    }
    if (!error.empty())
        return beende("fehler", error == "access_denied" ? "Die Anmeldung wurde abgelehnt." : "ChatGPT meldet: " + error.substr(0, 60), 400, "INVALID_ARGUMENTS");
    const std::string id = !v.client_id.empty() ? v.client_id : client_id;
    if (id.empty() || id == "dynamic_agent_client" || (!v.client_id.empty() && !client_id.empty() && client_id != v.client_id) || code.empty())
        return beende("fehler", "Die Registrierung bei ChatGPT ist unvollständig.");
    const auto antwort = formular("/api/accounts/oauth/token", {{"grant_type", "authorization_code"}, {"client_id", id}, {"code", code},
                                                               {"code_verifier", v.verifier}, {"redirect_uri", v.redirect_uri},
                                                               {"resource", chatgpt_api_url()}});
    const json tokens = json::parse(antwort.rumpf, nullptr, false);
    if (antwort.status != 200 || text(tokens, "access_token").empty())
        return beende("fehler", antwort.status == 0 ? "ChatGPT ist nicht erreichbar." : "ChatGPT hat den Code abgelehnt (" + std::to_string(antwort.status) + ").");
    const json wer = geprueftes_id_token(text(tokens, "id_token"), id, v.nonce);
    if (wer.is_null()) return beende("fehler", "Das ID-Token ließ sich nicht prüfen. Nichts wurde gespeichert.");
    json konto;
    std::string alter_refresh, alte_id;
    {
        std::lock_guard<std::mutex> lock(erneuerung());
        konto = konto_lesen();
        if (!v.client_id.empty() && !text(konto, "subject").empty() && text(konto, "subject") != text(wer, "sub"))
            return beende("fehler", "Angemeldet wurde ein anderes Konto als das gemerkte. Wähle „anderes Konto“.");
        // Ein anderes Konto ersetzt das gemerkte: Dessen Sitzung wird danach beendet.
        if (text(konto, "client_id") != id || text(konto, "subject") != text(wer, "sub")) {
            alter_refresh = text(konto, "refresh_token");
            alte_id = text(konto, "client_id");
        }
        vergiss_tokens(konto);
        konto["client_id"] = id;
        konto["subject"] = text(wer, "sub");
        konto["email"] = text(wer, "email");
        konto["seit"] = in_minuten(0);
        uebernimm_tokens(konto, tokens);
        if (!konto_schreiben(konto)) return beende("fehler", "Die Anmeldung lässt sich nicht speichern.", 500, "INTERNAL");
    }
    if (!alter_refresh.empty()) widerrufe(alter_refresh, alte_id);
    if (hat_nutzung(konto)) angebot_eintragen(konto["access_token"].get<std::string>());
    return beende("fertig", hat_nutzung(konto) ? "" : "Angemeldet, aber ohne Erlaubnis, das Abo zu nutzen.");
}

std::string chatgpt_zugang(std::string* grund) {
    auto ohne = [&](const char* warum) {
        if (grund) *grund = warum;
        return std::string();
    };
    auto gueltig = [](const json& konto, int reserve) {
        return !text(konto, "access_token").empty() && hat_nutzung(konto) &&
               konto.value("laeuft_ab", static_cast<std::int64_t>(0)) > static_cast<std::int64_t>(std::time(nullptr)) + reserve;
    };
    json konto = konto_lesen();
    if (gueltig(konto, 120)) return text(konto, "access_token");
    std::lock_guard<std::mutex> lock(erneuerung());
    konto = konto_lesen();
    if (gueltig(konto, 120)) return text(konto, "access_token");
    if (text(konto, "refresh_token").empty() || !hat_nutzung(konto)) return ohne("KONTO_ABGEMELDET");
    const auto antwort = formular("/api/accounts/oauth/token", {{"grant_type", "refresh_token"}, {"client_id", text(konto, "client_id")},
                                                               {"refresh_token", text(konto, "refresh_token")}, {"resource", chatgpt_api_url()}});
    const json tokens = json::parse(antwort.rumpf, nullptr, false);
    if (antwort.status == 200 && !text(tokens, "access_token").empty()) {
        uebernimm_tokens(konto, tokens);
        konto_schreiben(konto);
        return hat_nutzung(konto) ? text(konto, "access_token") : ohne("KONTO_ABGEMELDET");
    }
    // Nur ein Refresh-Token, der nicht mehr taugt, wird vergessen; eine Stoerung aendert nichts.
    const std::string code = tokens.is_object() && tokens.contains("error")
                                 ? (tokens["error"].is_string() ? tokens["error"].get<std::string>() : text(tokens["error"], "code"))
                                 : std::string();
    for (const char* tot : {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired", "refresh_token_invalidated",
                            "refresh_token_reused"})
        if (code == tot) {
            vergiss_tokens(konto);
            konto_schreiben(konto);
            return ohne("KONTO_ABGEMELDET");
        }
    if (gueltig(konto, 0)) return text(konto, "access_token");
    return ohne(antwort.status == 0 ? "NETZ"
                : antwort.status >= 500 || antwort.status == 429 ? "ANBIETER_UEBERLASTET"
                : antwort.status >= 300 ? "ANFRAGE_UNGUELTIG"
                                        : "ANTWORT_UNLESBAR");
}

KontoAntwort chatgpt_abmelden() {
    std::lock_guard<std::mutex> lock(erneuerung());
    json konto = konto_lesen();
    const bool bestaetigt = text(konto, "refresh_token").empty() || widerrufe(text(konto, "refresh_token"), text(konto, "client_id"));
    vergiss_tokens(konto);
    if (!konto_schreiben(konto)) return fehler(500, "INTERNAL", "Die Anmeldung lässt sich nicht löschen.");
    {
        std::lock_guard<std::mutex> l(schloss());
        chatgpt_vorgang() = Vorgang{};
    }
    return {200, "", "", {{"ok", true}, {"bestaetigt", bestaetigt}}};
}

bool chatgpt_nutzbar() {
    const json konto = konto_lesen();
    return !text(konto, "refresh_token").empty() && hat_nutzung(konto);
}

json chatgpt_status(bool eigener_rechner) {
    const json konto = konto_lesen();
    const auto eintrag = angebot_aus(lade_einstellungen(), kKonto);
    const bool angebot = eintrag && eintrag->umsetzung == "chatgpt";
    std::lock_guard<std::mutex> lock(schloss());
    return {{"angemeldet", !text(konto, "refresh_token").empty() || !text(konto, "access_token").empty()},
            {"nutzung", hat_nutzung(konto)},
            {"konto", eigener_rechner ? text(konto, "email") : std::string()},
            {"angebot", angebot ? std::string(kKonto) : std::string()},
            {"vorgang", vorgang_json(chatgpt_vorgang())}};
}

}  // namespace tile_compile::ki
