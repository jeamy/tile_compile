// Anmeldung per Konto (docs/api/ki_konto_v1_de.md) gegen einen nachgebauten Anbieter. Keine echte Anmeldung.

#include "ki_test_support.hpp"
#include "mcp_test_support.hpp"

#include <cstdio>
#include <filesystem>
#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/evp.h>
#include <openssl/rsa.h>

namespace {

using namespace ki_test;

void schritt(const char* name) { std::fprintf(stderr, "[ki_konto] %s\n", name); }

const char* kKey = "sk-or-v1-SCHEIN0123456789abcdef";

std::string wert(const std::string& url, const std::string& name) {
    const auto at = url.find(name + "=");
    if (at == std::string::npos) return "";
    const auto von = at + name.size() + 1;
    return url.substr(von, url.find('&', von) - von);
}

Antwort json_antwort(const json& body, int status = 200) {
    Antwort a;
    a.status = status;
    if (status == 200) a.stuecke.push_back({body.dump(), 0});
    else a.rumpf = body.dump();
    return a;
}

std::pair<long, json> post(const BackendHarness& h, const std::string& pfad, const json& body, std::vector<std::string> kopf = {}) {
    kopf.push_back("Content-Type: application/json");
    const auto r = h.post_raw(pfad, body.dump(), kopf);
    json out = json::parse(r.body, nullptr, false);
    return {r.status_code, out.is_discarded() ? json(r.body) : out};
}

void openrouter(char** argv) {
    FakeAnbieter fa;
    BackendHarness h(argv[1], argv[2], argv[3], argv[4]);
    h.set_env("TILE_COMPILE_KI_OPENROUTER_URL", fa.adresse());
    h.start();
    expect_true(h.get_json("/api/app/constants")["api_features"].dump().find("ki_konto") != std::string::npos, "capability");

    schritt("OpenRouter mit Ruecksprung");
    const auto [status, start] = post(h, "/api/ki/konto/openrouter/anmelden", json::object());
    expect_equal(status, 200L, "begin: " + start.dump());
    const std::string url = start["url"].get<std::string>();
    expect_true(url.rfind(fa.adresse() + "/auth?", 0) == 0 && wert(url, "code_challenge_method") == "S256" && wert(url, "code_challenge").size() == 43,
                "address with PKCE: " + url);
    expect_true(wert(url, "callback_url").find("localhost%3A" + std::to_string(h.port()) + "%2Fauth%2Fopenrouter") != std::string::npos, "comes back here");
    const std::string state = wert(url, "state");
    expect_equal(h.get_json("/api/ki/konto")["openrouter"]["vorgang"]["stand"].get<std::string>(), "wartet", "waiting");
    expect_equal(h.get("/auth/openrouter?code=abc&state=falsch").status_code, 409L, "a foreign state is refused");
    expect_equal(static_cast<long>(fa.zahl()), 0L, "nothing sent yet");
    fa.plane(json_antwort({{"key", kKey}}));
    // Der Browser kommt von der Seite des Anbieters.
    const auto zurueck = h.request("GET", "/auth/openrouter?code=ein-code&state=" + state, std::nullopt, {"Sec-Fetch-Site: cross-site", "Sec-Fetch-Mode: navigate"});
    expect_equal(zurueck.status_code, 200L, "back: " + zurueck.body);
    expect_true(zurueck.body.find("Angemeldet") != std::string::npos && zurueck.body.find(kKey) == std::string::npos, "a page without the key");
    const auto body = fa.anfragen().back().body();
    expect_equal(fa.anfragen().back().pfad, "/api/v1/auth/keys", "exchange");
    expect_true(body["code"] == "ein-code" && body["code_verifier"].get<std::string>().size() == 64 && body["code_challenge_method"] == "S256", body.dump());
    const auto konto = h.get_json("/api/ki/konto");
    expect_true(konto["openrouter"]["angemeldet"].get<bool>() && konto["openrouter"]["angebot"] == "openrouter" &&
                konto["openrouter"]["vorgang"]["stand"] == "fertig", konto.dump());
    const auto einstellungen = h.get_json("/api/ki/einstellungen");
    expect_true(einstellungen["keys"]["openrouter"]["zustand"] == "gespeichert", "stored like a typed key");
    expect_true(einstellungen.dump().find(kKey) == std::string::npos && konto.dump().find(kKey) == std::string::npos, "never to the browser");
    expect_equal(h.get("/auth/openrouter?code=noch-einmal&state=" + state).status_code, 409L, "used once");

    schritt("OpenRouter: Code einfuegen, und die Ablehnung");
    const auto [s2, ohne] = post(h, "/api/ki/konto/openrouter/anmelden", {{"ohne_ruecksprung", true}});
    expect_true(s2 == 200 && wert(ohne["url"].get<std::string>(), "callback_url").empty(), "no callback: " + ohne.dump());
    fa.plane(json_antwort({{"error", {{"message", "Invalid code"}}}}, 403));
    const auto [s3, nein] = post(h, "/api/ki/konto/openrouter/code", {{"code", "falsch"}});
    expect_true(s3 == 502 && nein["error"]["code"] == "ANBIETER", nein.dump());
    expect_equal(h.get_json("/api/ki/konto")["openrouter"]["vorgang"]["stand"].get<std::string>(), "wartet", "a mistyped code may be typed again");
    const auto nichts = h.get("/auth/openrouter");
    expect_true(nichts.status_code == 400 && nichts.body.find("Abbrechen") != std::string::npos,
                "a return without anything says what to do: " + nichts.body);
    fa.plane(json_antwort({{"key", std::string(kKey) + "2"}}));
    const auto [s4, ja] = post(h, "/api/ki/konto/openrouter/code", {{"code", "richtig"}});
    expect_true(s4 == 200 && ja["zustand"] == "gespeichert", ja.dump());
    expect_equal(post(h, "/api/ki/konto/openrouter/code", {{"code", "richtig"}}).first, 409L, "no open sign-in");

    schritt("die Preise der Modelle kommen mit, eigene bleiben");
    const json modelle = {{"data", json::array({
        {{"id", "a/eins"}, {"pricing", {{"prompt", "0.000002"}, {"completion", "0.00001"}, {"input_cache_read", "0.0000002"},
                                        {"overrides", json::array({{{"min_prompt_tokens", 200000}, {"prompt", "0.000004"}}})}}}},
        {{"id", "a/zwei"}, {"pricing", {{"prompt", "0.000003"}, {"completion", "0.000015"}}}},
        {{"id", "a/auto"}, {"pricing", {{"prompt", "-1"}, {"completion", "-1"}}}}})}};
    json angebote = h.get_json("/api/ki/einstellungen")["angebote"];
    for (auto& a : angebote)
        if (a["kennung"] == "openrouter") a["modelle"] = json::array({"a/eins", "a/zwei", "a/auto"});
    fa.plane(json_antwort(modelle));
    const auto gewaehlt = ki_put(h, "/api/ki/einstellungen", {{"angebote", angebote}, {"wahl", {{"angebot", "openrouter"}, {"modell", "a/eins"}}},
                                                              {"preise", {{"a/zwei", {{"eingabe", 9}, {"ausgabe", 9}}}}}});
    const json preise = gewaehlt["preise"];
    expect_true(preise["a/eins"]["eingabe"] == 2.0 && preise["a/eins"]["ausgabe"] == 10.0 && preise["a/eins"]["cache_lesen"] == 0.2 &&
                preise["a/eins"]["cache_schreiben"].is_null(), "per million: " + preise.dump());
    expect_true(preise["a/eins"]["stufen"][0]["ab_eingabe_tokens"] == 200000 && preise["a/eins"]["stufen"][0]["eingabe"] == 4.0 &&
                preise["a/eins"]["stufen"][0]["ausgabe"] == 10.0, "tiers: " + preise.dump());
    expect_true(preise["a/zwei"]["eingabe"] == 9.0 && !preise.contains("a/auto"), "own price stays, a variable one is left out: " + preise.dump());

    schritt("nur am eigenen Rechner");
    expect_equal(post(h, "/api/ki/konto/openrouter/anmelden", json::object(), {"X-Forwarded-For: 192.168.1.9"}).first, 403L, "from elsewhere");
    h.stop();
}

// --- ChatGPT: nachgebaute Anmeldung mit eigenem Schluessel --------------------------------------

std::string b64url(const std::string& in) {
    static const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string out;
    unsigned puffer = 0;
    int bits = 0;
    for (const unsigned char c : in) {
        puffer = (puffer << 8) | c;
        bits += 8;
        while (bits >= 6) { bits -= 6; out.push_back(a[(puffer >> bits) & 63]); }
    }
    if (bits) out.push_back(a[(puffer << (6 - bits)) & 63]);
    return out;
}

struct Schluessel {
    EVP_PKEY* key = EVP_RSA_gen(2048);
    ~Schluessel() { EVP_PKEY_free(key); }
    std::string zahl(const char* name) const {
        BIGNUM* bn = nullptr;
        EVP_PKEY_get_bn_param(key, name, &bn);
        std::string out(static_cast<std::size_t>(BN_num_bytes(bn)), '\0');
        BN_bn2bin(bn, reinterpret_cast<unsigned char*>(out.data()));
        BN_free(bn);
        return b64url(out);
    }
    json jwks() const { return {{"keys", json::array({{{"kty", "RSA"}, {"kid", "k1"}, {"n", zahl(OSSL_PKEY_PARAM_RSA_N)}, {"e", zahl(OSSL_PKEY_PARAM_RSA_E)}}})}}; }
    std::string token(const json& inhalt) const {
        const std::string daten = b64url(json({{"alg", "RS256"}, {"kid", "k1"}}).dump()) + "." + b64url(inhalt.dump());
        EVP_MD_CTX* md = EVP_MD_CTX_new();
        EVP_DigestSignInit(md, nullptr, EVP_sha256(), nullptr, key);
        std::size_t n = 0;
        EVP_DigestSign(md, nullptr, &n, reinterpret_cast<const unsigned char*>(daten.data()), daten.size());
        std::string sig(n, '\0');
        EVP_DigestSign(md, reinterpret_cast<unsigned char*>(sig.data()), &n, reinterpret_cast<const unsigned char*>(daten.data()), daten.size());
        EVP_MD_CTX_free(md);
        return daten + "." + b64url(sig.substr(0, n));
    }
};

std::string entschluesselt(const std::string& text) {
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size()) { out.push_back(static_cast<char>(std::stoi(text.substr(i + 1, 2), nullptr, 16))); i += 2; }
        else out.push_back(text[i] == '+' ? ' ' : text[i]);
    }
    return out;
}
std::string feld(const std::string& url, const std::string& name) { return entschluesselt(wert("&" + url.substr(url.find('?') + 1), name)); }

Antwort sse(const std::vector<json>& ereignisse) {
    Antwort a;
    for (const auto& e : ereignisse) a.stuecke.push_back({"event: " + e["type"].get<std::string>() + "\ndata: " + e.dump() + "\n\n", 0});
    return a;
}
json fertig_mit(long ein, long aus) { return {{"type", "response.completed"}, {"response", {{"usage", {{"input_tokens", ein}, {"output_tokens", aus}}}}}}; }

std::string datei(const BackendHarness& h, const std::string& name) {
    for (const auto& e : std::filesystem::recursive_directory_iterator(h.fixture_root()))
        if (e.path().filename() == name) return slurp_file(e.path());
    return "";
}

void chatgpt(char** argv) {
    FakeAnbieter fa;
    Schluessel echt, falsch;
    BackendHarness h(argv[1], argv[2], argv[3], argv[4]);
    h.set_env("TILE_COMPILE_KI_CHATGPT_AUTH_URL", fa.adresse());
    h.set_env("TILE_COMPILE_KI_CHATGPT_API_URL", fa.adresse() + "/v1");
    h.start();

    auto beginnen = [&](json rumpf = json::object()) {
        const auto [status, start] = post(h, "/api/ki/konto/chatgpt/anmelden", rumpf);
        expect_equal(status, 200L, "begin: " + start.dump());
        return start["url"].get<std::string>();
    };
    auto tokens = [&](const Schluessel& k, const std::string& nonce, int gueltig, const std::string& zugang, const std::string& refresh) {
        const json ich = {{"iss", fa.adresse()}, {"aud", "oaiapp_1"}, {"exp", std::time(nullptr) + 600}, {"nonce", nonce}, {"sub", "user-1"},
                          {"email", "a@example.org"}};
        return json_antwort({{"access_token", zugang}, {"refresh_token", refresh}, {"id_token", k.token(ich)}, {"expires_in", gueltig},
                             {"scope", "openid email offline_access resource.invoke chatgpt.tokens.use.direct"}});
    };
    auto zurueck = [&](const std::string& url, const std::string& mehr) {
        return h.request("GET", "/auth/callback?state=" + feld(url, "state") + "&" + mehr, std::nullopt,
                         {"Sec-Fetch-Site: cross-site", "Sec-Fetch-Mode: navigate"});
    };
    const json modelle = {{"models", json::array({{{"slug", "gpt-x"}, {"display_name", "X"}, {"visibility", "list"}},
                                                  {{"slug", "intern"}, {"visibility", "hide"}}})}};

    schritt("ChatGPT: Anmeldung mit dynamischer Registrierung");
    const std::string url = beginnen();
    expect_true(url.rfind(fa.adresse() + "/api/accounts/authorize?", 0) == 0, url);
    expect_true(feld(url, "client_id") == "dynamic_agent_client" && feld(url, "agent_name_hint") == "tile_compile" &&
                feld(url, "ext_agent_host_id").rfind("urn:uuid:", 0) == 0 && feld(url, "resource") == fa.adresse() + "/v1" &&
                feld(url, "redirect_uri") == "http://127.0.0.1:" + std::to_string(h.port()) + "/auth/callback" &&
                feld(url, "scope").find("chatgpt.tokens.use.direct") != std::string::npos && feld(url, "code_challenge").size() == 43, url);
    fa.plane(tokens(falsch, feld(url, "nonce"), 3600, "zugang-gefaelscht", "refresh-gefaelscht"));
    fa.plane(json_antwort(echt.jwks()));
    const auto gefaelscht = zurueck(url, "code=c0&client_id=oaiapp_1");
    expect_true(gefaelscht.status_code == 502 && !h.get_json("/api/ki/konto")["chatgpt"]["angemeldet"].get<bool>(), "a wrong signature: " + gefaelscht.body);

    const std::string url2 = beginnen();
    fa.plane(tokens(echt, feld(url2, "nonce"), 30, "zugang-1-geheim", "refresh-1-geheim"));
    fa.plane(json_antwort(echt.jwks()));
    fa.plane(json_antwort(modelle));
    const auto gut = zurueck(url2, "code=c1&client_id=oaiapp_1");
    expect_equal(gut.status_code, 200L, "back: " + gut.body);
    const auto form = fa.anfragen()[fa.anfragen().size() - 3];
    expect_equal(form.pfad, "/api/accounts/oauth/token", "exchange");
    expect_true(form.rumpf.find("grant_type=authorization_code") != std::string::npos && form.rumpf.find("client_id=oaiapp_1") != std::string::npos &&
                form.rumpf.find("code_verifier=") != std::string::npos, form.rumpf);
    const auto konto = h.get_json("/api/ki/konto");
    expect_true(konto["chatgpt"]["angemeldet"].get<bool>() && konto["chatgpt"]["nutzung"].get<bool>() && konto["chatgpt"]["konto"] == "a@example.org" &&
                konto["chatgpt"]["angebot"] == "chatgpt", konto.dump());
    auto einstellungen = h.get_json("/api/ki/einstellungen");
    expect_true(einstellungen["keys"]["chatgpt"]["zustand"] == "gespeichert", einstellungen.dump());
    expect_true(einstellungen.dump().find("geheim") == std::string::npos && konto.dump().find("geheim") == std::string::npos, "no token leaves");
    expect_true(datei(h, "ki_keys.json").find("refresh-1-geheim") != std::string::npos, "kept with the keys");

    // Eine aeltere Oberflaeche speichert, was sie versteht: Das Angebot bleibt, was es ist.
    json angebote = einstellungen["angebote"];
    for (auto& a : angebote)
        if (a["kennung"] == "chatgpt") { a["umsetzung"] = "openai_kompatibel"; a["adresse"] = "http://127.0.0.1:1/v1"; }
    const auto gespeichert = ki_put(h, "/api/ki/einstellungen", {{"angebote", angebote}, {"modus", "lesen"},
        {"wahl", {{"angebot", "chatgpt"}, {"modell", "gpt-x"}, {"effort", "max"}}}, {"budget", {{"monat_usd", 0.0}}}});
    bool fest = false;
    for (const auto& a : gespeichert["angebote"])
        if (a["kennung"] == "chatgpt") fest = a["umsetzung"] == "chatgpt" && a["adresse"] == fa.adresse() + "/v1" && a["modelle"] == json::array({"gpt-x"});
    expect_true(fest, "the offering keeps its kind and address: " + gespeichert.dump());

    schritt("ChatGPT: eine Frage ueber die Responses API, mit Werkzeug");
    // Der Zugang laeuft in 30 s ab: vorher wird erneuert.
    fa.plane(json_antwort({{"access_token", "zugang-2-geheim"}, {"refresh_token", "refresh-2-geheim"}, {"expires_in", 3600}}));
    fa.plane(sse({{{"type", "response.output_item.done"}, {"item", {{"type", "reasoning"}, {"id", "rs_1"}, {"encrypted_content", "xx"}}}},
                  {{"type", "response.output_item.done"}, {"item", {{"type", "function_call"}, {"call_id", "call_1"}, {"namespace", "tc"},
                                                                      {"name", "tc_kontext"}, {"arguments", "{}"}}}},
                  fertig_mit(100, 5)}));
    fa.plane(sse({{{"type", "response.output_text.delta"}, {"delta", "Alles gut."}}, fertig_mit(120, 7)}));
    const std::size_t vorher = fa.zahl();
    const auto alle = frage(h, "Wie steht es?");
    expect_equal(text_von(alle), "Alles gut.", "answer: " + json(alle).dump().substr(0, 800));
    const auto anfragen = fa.anfragen();
    expect_equal(anfragen[vorher].pfad, "/api/accounts/oauth/token", "refreshed first");
    expect_true(anfragen[vorher].rumpf.find("grant_type=refresh_token") != std::string::npos &&
                anfragen[vorher].rumpf.find("refresh_token=refresh-1-geheim") != std::string::npos, anfragen[vorher].rumpf);
    const auto erste = anfragen[vorher + 1].body(), zweite = anfragen[vorher + 2].body();
    expect_equal(anfragen[vorher + 1].pfad, "/v1/responses", "responses");
    expect_equal(anfragen[vorher + 1].kopf.at("authorization"), "Bearer zugang-2-geheim", "the new token");
    expect_true(erste["store"] == false && erste["stream"] == true && !erste.contains("max_output_tokens") && !erste.contains("max_tokens"), erste.dump().substr(0, 400));
    expect_true(erste["reasoning"]["effort"] == "xhigh" && erste["instructions"].get<std::string>().size() > 100, "effort and rules");
    expect_true(erste["tools"][0]["type"] == "namespace" && erste["tools"][0]["tools"][0]["type"] == "function" &&
                erste["tools"][0]["tools"][0]["strict"] == false, erste["tools"].dump().substr(0, 300));
    const std::string verlauf = zweite["input"].dump();
    expect_true(verlauf.find("\"encrypted_content\":\"xx\"") < verlauf.find("\"function_call\"") &&
                verlauf.find("\"namespace\":\"tc\"") != std::string::npos && verlauf.find("function_call_output") != std::string::npos, verlauf);
    const auto v = vom_typ(alle, "verbrauch");
    expect_true(v.size() == 2 && v[0]["abo"] == true && v[0]["kosten"].is_null(), "no price, no budget: " + json(v).dump());
    const auto monat = h.get_json("/api/ki/verbrauch");
    expect_true(monat["runden_ohne_preis"] == false && monat["modelle"][0]["abo"] == true, monat.dump());
    expect_true(datei(h, "ki_verbrauch.jsonl").find("geheim") == std::string::npos, "no token in the log of use");

    schritt("ChatGPT: die Grenze des Abos");
    fa.plane(json_antwort({{"error", {{"code", "subscription_sharing_usage_limit_exceeded"}, {"message", "limit"}}}}, 429));
    const auto grenze = vom_typ(frage(h, "Noch was?"), "fehler");
    expect_equal(grenze.front().value("code", std::string()), "ABO_LIMIT", "limit");
    fa.plane(sse({{{"type", "response.failed"}, {"response", {{"error", {{"code", "subscription_sharing_user_not_eligible"}}}}}}}));
    expect_equal(vom_typ(frage(h, "Und?"), "fehler").front().value("code", std::string()), "ABO_NICHT_VERFUEGBAR", "failed in the stream");

    schritt("ChatGPT: abmelden, und erneut mit der eigenen Client-ID");
    fa.plane(json_antwort(json::object()));
    const auto [status, weg] = post(h, "/api/ki/konto/chatgpt/abmelden", json::object());
    expect_true(status == 200 && weg["bestaetigt"] == true, weg.dump());
    expect_equal(fa.anfragen().back().pfad, "/api/accounts/oauth/revoke", "revoked");
    expect_true(fa.anfragen().back().rumpf.find("refresh-2-geheim") != std::string::npos, "the refresh token");
    const std::string keys = datei(h, "ki_keys.json");
    expect_true(keys.find("geheim") == std::string::npos && keys.find("oaiapp_1") != std::string::npos, "tokens gone, registration kept: " + keys);
    const std::string url3 = beginnen();
    expect_true(feld(url3, "client_id") == "oaiapp_1" && url3.find("agent_name_hint") == std::string::npos && url3.find("id_token_hint") == std::string::npos, url3);
    expect_equal(feld(url3, "ext_agent_host_id"), feld(url, "ext_agent_host_id"), "the same host");
    expect_equal(zurueck(url3, "error=access_denied").status_code, 400L, "declined");
    expect_equal(h.get_json("/api/ki/konto")["chatgpt"]["vorgang"]["stand"].get<std::string>(), "fehler", "told");
    expect_equal(post(h, "/api/ki/konto/chatgpt/anmelden", json::object(), {"X-Forwarded-For: 192.168.1.9"}).first, 403L, "only at the computer");

    schritt("ChatGPT: Stoerung beim Erneuern, und ein Refresh-Token, der nicht mehr gilt");
    const std::string url4 = beginnen();
    fa.plane(tokens(echt, feld(url4, "nonce"), -10, "zugang-3-geheim", "refresh-3-geheim"));
    fa.plane(json_antwort(echt.jwks()));
    fa.plane(json_antwort(modelle));
    expect_equal(zurueck(url4, "code=c4").status_code, 200L, "signed in again");
    fa.plane(json_antwort({{"error", "unavailable"}}, 503));
    expect_equal(vom_typ(frage(h, "Da?"), "fehler").front().value("code", std::string()), "ANBIETER_UEBERLASTET", "a failed renewal says why");
    expect_true(h.get_json("/api/ki/konto")["chatgpt"]["angemeldet"].get<bool>(), "and stays signed in");
    fa.plane(json_antwort({{"error", "invalid_grant"}}, 400));
    const auto tot = frage(h, "Hallo?");
    expect_true(!h.get_json("/api/ki/konto")["chatgpt"]["angemeldet"].get<bool>(), "signed out: " + json(tot).dump().substr(0, 400));

    schritt("ChatGPT: ohne Abo-Erlaubnis wird neu gefragt; ein anderes Konto beendet die alte Sitzung");
    auto anmelde_als = [&](const std::string& url_, const std::string& client, const std::string& sub, const std::string& refresh, const std::string& scope) {
        const json ich = {{"iss", fa.adresse()}, {"aud", client}, {"exp", std::time(nullptr) + 600}, {"nonce", feld(url_, "nonce")}, {"sub", sub}};
        return json_antwort({{"access_token", "zugang-" + refresh}, {"refresh_token", refresh}, {"id_token", echt.token(ich)}, {"expires_in", 3600},
                             {"scope", scope}});
    };
    const std::string url5 = beginnen();
    fa.plane(anmelde_als(url5, "oaiapp_1", "user-1", "refresh-5-geheim", "openid email offline_access"));
    fa.plane(json_antwort(echt.jwks()));
    expect_equal(zurueck(url5, "code=c5").status_code, 200L, "signed in without plan usage");
    const std::string url6 = beginnen();
    expect_equal(feld(url6, "prompt"), "consent", "asks again: " + url6);
    const std::string url7 = beginnen({{"neu", true}});
    fa.plane(anmelde_als(url7, "oaiapp_2", "user-2", "refresh-7-geheim", "openid offline_access chatgpt.tokens.use.direct"));
    fa.plane(json_antwort(echt.jwks()));
    fa.plane(json_antwort(json::object()));
    fa.plane(json_antwort(modelle));
    const std::size_t davor = fa.zahl();
    expect_equal(zurueck(url7, "code=c7&client_id=oaiapp_2").status_code, 200L, "another account");
    const auto nach = fa.anfragen();
    expect_true(nach[davor + 2].pfad == "/api/accounts/oauth/revoke" && nach[davor + 2].rumpf.find("refresh-5-geheim") != std::string::npos,
                "the old session is ended: " + nach[davor + 2].pfad);

    schritt("ein eigenes Angebot namens chatgpt bleibt, wie es ist");
    json ohne = json::array();
    for (const auto& a : h.get_json("/api/ki/einstellungen")["angebote"])
        if (a["kennung"] != "chatgpt") ohne.push_back(a);
    ki_put(h, "/api/ki/einstellungen", {{"angebote", ohne}});
    ohne.push_back({{"kennung", "chatgpt"}, {"umsetzung", "openai_kompatibel"}, {"name", "Mein eigenes"}, {"adresse", "http://127.0.0.1:1/v1"}});
    const auto eigen = ki_put(h, "/api/ki/einstellungen", {{"angebote", ohne}});
    bool bleibt = false;
    for (const auto& a : eigen["angebote"])
        if (a["kennung"] == "chatgpt") bleibt = a["umsetzung"] == "openai_kompatibel" && a["adresse"] == "http://127.0.0.1:1/v1";
    expect_true(bleibt, "kept: " + eigen.dump());
    const auto [belegt, warum] = post(h, "/api/ki/konto/chatgpt/anmelden", json::object());
    expect_true(belegt == 409 && warum["error"]["code"] == "ANGEBOT_BELEGT", warum.dump());
    h.stop();
}

int laeufe(char** argv) {
    openrouter(argv);
    chatgpt(argv);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <backend> <cli> <runner> <repo_root>\n", argv[0]);
        return 2;
    }
    try {
        return laeufe(argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
