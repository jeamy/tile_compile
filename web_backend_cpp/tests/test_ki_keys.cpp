// Keys der eingebauten KI (docs/api/ki_mcp_contract_de.md, Abschnitte 2.6 und 5.2; Plan M2):
// Bindung an das Ziel, kein Redirect, kein Klartext ausserhalb von Loopback, kein Key in
// Antworten, Logs und Dateien.

#include "ki_test_support.hpp"

#include <cstdio>
#include <filesystem>
#include <sys/stat.h>

namespace {

using namespace ki_test;
namespace fs = std::filesystem;

void schritt(const char* name) { std::fprintf(stderr, "[ki_keys] %s\n", name); }

json anthropic(const std::string& kennung, const std::string& adresse) {
    return {{"kennung", kennung}, {"umsetzung", "anthropic"}, {"name", kennung}, {"adresse", adresse},
            {"modelle", json::array({"modell-a"})}};
}

void setze(const BackendHarness& h, const json& angebote, const std::string& wahl) {
    const auto r = ki_put(h, "/api/ki/einstellungen", {{"angebote", angebote}, {"wahl", {{"angebot", wahl}, {"modell", "modell-a"}, {"effort", ""}}}});
    expect_equal(r["_http_status"].get<long>(), 200L, "settings saved: " + r.dump());
}

std::string fehlercode(const std::vector<json>& nachrichten) {
    const auto f = vom_typ(nachrichten, "fehler");
    return f.empty() ? "" : f.front().value("code", std::string());
}

int laeufe(char** argv) {
    const std::string datei_key = "sk-schein-DATEI-0123456789abcdef";
    const std::string umgebung_key = "sk-schein-UMGEBUNG-0123456789abcdef";
    std::string gesehen;    // alles, was das Backend geantwortet hat
    auto merke = [&](const std::vector<json>& nachrichten) { for (const auto& n : nachrichten) gesehen += n.dump() + "\n"; return nachrichten; };

    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.set_env("TILE_COMPILE_KI_FE_KEY", umgebung_key);
    harness.start();
    FakeAnbieter a, b;
    const fs::path key_datei = harness.runtime_dir() / "ki_config" / "ki_keys.json";

    schritt("setzen, Zustand, Rechte");
    {
        setze(harness, json::array({anthropic("fa", a.adresse()), anthropic("fe", a.adresse())}), "fa");
        expect_equal(harness.get_json("/api/ki/einstellungen")["keys"]["fa"]["zustand"].get<std::string>(), "fehlt", "no key yet");
        const auto lokal = merke(frage(harness, "Ohne Key"));
        expect_true(lokal.back()["grund"] == "lokal" && vom_typ(lokal, "gespraech").front()["quelle"] == "lokal", "without a key the program answers itself");
        expect_equal(static_cast<long>(a.zahl()), 0L, "no request without a key");

        const auto gesetzt = harness.request("PUT", "/api/ki/key/fa", json({{"key", datei_key}}).dump(), {"Content-Type: application/json"});
        gesehen += gesetzt.body;
        expect_equal(json::parse(gesetzt.body)["zustand"].get<std::string>(), "gespeichert", "key stored");
        struct stat st{};
        expect_true(stat(key_datei.c_str(), &st) == 0, "key file exists");
        expect_equal(static_cast<long>(st.st_mode & 0777), 0600L, "key file is 0600");
        expect_equal(harness.get("/api/ki/key/fa").status_code, 405L, "no endpoint returns a key");
        expect_equal(harness.request("PUT", "/api/ki/key/gibtsnicht", json({{"key", "x"}}).dump(), {"Content-Type: application/json"}).status_code,
                     404L, "unknown offering");
        expect_equal(harness.request("PUT", "/api/ki/key/fa", json({{"key", "mit leer"}}).dump(), {"Content-Type: application/json"}).status_code,
                     400L, "malformed key is rejected");
        const auto einstellungen = harness.get("/api/ki/einstellungen");
        gesehen += einstellungen.body;
        const json e = json::parse(einstellungen.body);
        expect_equal(e["keys"]["fa"]["zustand"].get<std::string>(), "gespeichert", "state: stored");
        expect_equal(e["keys"]["fe"]["zustand"].get<std::string>(), "umgebung", "state: environment");
    }

    schritt("Umgebung hat Vorrang vor der Datei");
    {
        harness.request("PUT", "/api/ki/key/fe", json({{"key", datei_key}}).dump(), {"Content-Type: application/json"});
        setze(harness, json::array({anthropic("fa", a.adresse()), anthropic("fe", a.adresse())}), "fe");
        a.plane(AnthropicStrom().text({"ok"}).ende("end_turn").antwort());
        merke(frage(harness, "Mit Umgebung"));
        expect_equal(a.anfragen().back().kopf.at("x-api-key"), umgebung_key, "environment key wins");
        setze(harness, json::array({anthropic("fa", a.adresse()), anthropic("fe", a.adresse())}), "fa");
        a.plane(AnthropicStrom().text({"ok"}).ende("end_turn").antwort());
        merke(frage(harness, "Mit Datei"));
        expect_equal(a.anfragen().back().kopf.at("x-api-key"), datei_key, "stored key is used");
    }

    schritt("Modell-Liste");
    {
        Antwort liste;
        liste.stuecke.push_back({R"({"data":[{"id":"modell-b","display_name":"Modell B"},{"id":"modell-a"},{"x":1}],"has_more":false})", 0});
        a.plane(liste);
        const auto antwort = harness.post("/api/ki/modelle", {{"angebot", "fa"}});
        gesehen += antwort.body;
        const json r = json::parse(antwort.body);
        expect_true(r["ok"].get<bool>(), "model list succeeds: " + antwort.body);
        expect_true(r["modelle"].size() == 2, "two models");
        expect_equal(r["modelle"][0]["id"].get<std::string>(), "modell-a", "sorted by id");
        expect_equal(r["modelle"][1]["name"].get<std::string>(), "Modell B", "display name is kept");
        expect_equal(a.anfragen().back().pfad, "/v1/models?limit=1000", "the list is asked with GET /v1/models");
        expect_equal(a.anfragen().back().kopf.at("x-api-key"), datei_key, "the list uses the same key path");
        expect_true(a.anfragen().back().rumpf.empty(), "no body is sent");
        Antwort nein;
        nein.status = 401;
        nein.rumpf = "{}";
        a.plane(nein);
        const json abgelehnt = json::parse(harness.post("/api/ki/modelle", {{"angebot", "fa"}}).body);
        expect_true(!abgelehnt["ok"].get<bool>() && abgelehnt["code"] == "KEY_UNGUELTIG", "a refused key is reported");
        expect_true(!json::parse(harness.post("/api/ki/modelle", {{"angebot", "gibtsnicht"}}).body)["ok"].get<bool>(), "unknown offering");
    }

    schritt("Verbindungsprobe");
    {
        a.plane(AnthropicStrom().text({"OK"}).ende("max_tokens").antwort());
        const auto probe = harness.post("/api/ki/pruefen", {{"angebot", "fa"}, {"modell", "modell-a"}});
        gesehen += probe.body;
        expect_true(json::parse(probe.body)["ok"].get<bool>(), "probe succeeds: " + probe.body);
        const json rumpf = a.anfragen().back().body();
        expect_true(rumpf["max_tokens"] == 16 && !rumpf.contains("tools"), "probe is short and has no tools");
        expect_equal(a.anfragen().back().kopf.at("x-api-key"), datei_key, "probe uses the same key path");
    }

    schritt("der Anbieter nennt den Key in seiner Fehlermeldung");
    {
        Antwort abgelehnt;
        abgelehnt.status = 401;
        abgelehnt.rumpf = json({{"error", {{"type", "authentication_error"}, {"message", "invalid x-api-key " + datei_key}}}}).dump();
        a.plane(abgelehnt);
        const auto alle = merke(frage(harness, "Abgelehnt"));
        expect_equal(fehlercode(alle), "KEY_UNGUELTIG", "401 maps to KEY_UNGUELTIG");
        expect_true(vom_typ(alle, "fehler").front()["meldung"].get<std::string>().find("[entfernt]") != std::string::npos, "key is removed from the message");
        a.plane(abgelehnt);
        const auto probe = harness.post("/api/ki/pruefen", {{"angebot", "fa"}});
        gesehen += probe.body;
        expect_equal(json::parse(probe.body)["code"].get<std::string>(), "KEY_UNGUELTIG", "probe reports the same code");
        // Ein Werkzeug bekommt den Key als Argument: Er steht nicht im Protokoll.
        a.plane(AnthropicStrom().werkzeug("toolu_k", "tc_doku", json({{"thema", "mein key ist " + datei_key}}).dump()).ende("tool_use").antwort());
        a.plane(AnthropicStrom().text({"ok"}).ende("end_turn").antwort());
        merke(frage(harness, "Key als Argument"));
        gesehen += harness.get("/api/ki/ereignisse?weg=ki").body;
    }

    schritt("Redirect auf einen anderen Host");
    {
        Antwort umleitung;
        umleitung.status = 307;
        umleitung.location = b.adresse("/v1/messages");
        a.plane(umleitung);
        const auto alle = merke(frage(harness, "Umleitung"));
        expect_equal(fehlercode(alle), "UMLEITUNG", "redirect is an error");
        a.plane(umleitung);
        const auto probe = harness.post("/api/ki/pruefen", {{"angebot", "fa"}});
        expect_equal(json::parse(probe.body)["code"].get<std::string>(), "UMLEITUNG", "probe does not follow either");
        expect_equal(static_cast<long>(b.zahl()), 0L, "the redirect target never sees a request");
    }

    schritt("Adresse geaendert: Der Key geht nicht mit");
    {
        setze(harness, json::array({anthropic("fa", b.adresse())}), "fa");
        expect_equal(harness.get_json("/api/ki/einstellungen")["keys"]["fa"]["zustand"].get<std::string>(), "fehlt", "key is bound to the old target");
        const auto alle = merke(frage(harness, "Neue Adresse"));
        expect_equal(alle.back()["grund"].get<std::string>(), "lokal", "no usable offering after the change");
        const auto probe = harness.post("/api/ki/pruefen", {{"angebot", "fa"}});
        expect_equal(json::parse(probe.body)["code"].get<std::string>(), "KEY_FEHLT", "probe has no key either");
        // Ein Angebot ohne Key-Pflicht an der neuen Adresse: Es wird gesendet, aber ohne den alten Key.
        setze(harness, json::array({{{"kennung", "fa"}, {"umsetzung", "openai_kompatibel"}, {"adresse", b.adresse("/v1")},
                                     {"modelle", json::array({"modell-a"})}}}), "fa");
        b.plane(OpenAiStrom().text({"ok"}).ende("stop").antwort());
        merke(frage(harness, "Ohne Key an B"));
        expect_equal(static_cast<long>(b.zahl()), 1L, "the new host is reached");
        expect_true(b.anfragen().back().kopf.count("authorization") == 0 && b.anfragen().back().kopf.count("x-api-key") == 0,
                    "the old key does not go to the new host");
        // Zurueck auf die alte Adresse: Der Key gilt wieder.
        setze(harness, json::array({anthropic("fa", a.adresse())}), "fa");
        expect_equal(harness.get_json("/api/ki/einstellungen")["keys"]["fa"]["zustand"].get<std::string>(), "gespeichert", "back at the old target");
    }

    schritt("http ausserhalb von Loopback sendet keinen Key");
    {
        setze(harness, json::array({anthropic("fu", "http://192.0.2.10:9")}), "fu");
        harness.request("PUT", "/api/ki/key/fu", json({{"key", datei_key}}).dump(), {"Content-Type: application/json"});
        const auto start = std::chrono::steady_clock::now();
        const auto alle = merke(frage(harness, "Unsicher"));
        expect_equal(fehlercode(alle), "ZIEL_UNSICHER", "plain http to another host is refused");
        expect_true(std::chrono::steady_clock::now() - start < std::chrono::seconds(3), "refused before any connection");
        const auto probe = harness.post("/api/ki/pruefen", {{"angebot", "fu"}});
        expect_equal(json::parse(probe.body)["code"].get<std::string>(), "ZIEL_UNSICHER", "probe refuses as well");
    }

    schritt("entfernen");
    {
        const auto weg = harness.request("DELETE", "/api/ki/key/fu");
        expect_equal(json::parse(weg.body)["zustand"].get<std::string>(), "fehlt", "key removed");
        expect_true(slurp_file(key_datei).find("\"fu\"") == std::string::npos, "entry is gone from the file");
    }

    schritt("der Key steht nirgends ausser in der Key-Datei");
    {
        gesehen += harness.get("/api/ki/verbrauch").body;
        expect_true(gesehen.find("sk-schein") == std::string::npos, "no response contains a key");
        // Vor dem Stoppen: Danach raeumt der Harness sein Verzeichnis ab.
        expect_true(fs::file_size(harness.log_path()) > 0, "the backend log has content");
        expect_true(slurp_file(harness.log_path()).find("sk-schein") == std::string::npos, "the backend log contains no key");
        int dateien = 0;
        for (const auto& eintrag : fs::recursive_directory_iterator(harness.fixture_root())) {
            if (!eintrag.is_regular_file() || eintrag.path() == key_datei) continue;
            ++dateien;
            expect_true(slurp_file(eintrag.path()).find("sk-schein") == std::string::npos,
                        "no key in " + eintrag.path().string());
        }
        expect_true(dateien > 3, "files were checked");
        expect_true(slurp_file(key_datei).find(datei_key) != std::string::npos, "the key file itself holds the key");
        harness.stop();
    }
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
