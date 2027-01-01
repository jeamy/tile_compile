// Anmeldung per Konto (docs/api/ki_konto_v1_de.md) gegen einen nachgebauten Anbieter. Keine echte Anmeldung.

#include "ki_test_support.hpp"
#include "mcp_test_support.hpp"

#include <cstdio>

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
    post(h, "/api/ki/konto/openrouter/anmelden", {{"ohne_ruecksprung", true}});
    fa.plane(json_antwort({{"key", std::string(kKey) + "2"}}));
    const auto [s4, ja] = post(h, "/api/ki/konto/openrouter/code", {{"code", "richtig"}});
    expect_true(s4 == 200 && ja["zustand"] == "gespeichert", ja.dump());
    expect_equal(post(h, "/api/ki/konto/openrouter/code", {{"code", "richtig"}}).first, 409L, "no open sign-in");

    schritt("nur am eigenen Rechner");
    expect_equal(post(h, "/api/ki/konto/openrouter/anmelden", json::object(), {"X-Forwarded-For: 192.168.1.9"}).first, 403L, "from elsewhere");
    h.stop();
}

int laeufe(char** argv) {
    openrouter(argv);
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
