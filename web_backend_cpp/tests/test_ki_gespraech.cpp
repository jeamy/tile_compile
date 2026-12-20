// Gespraechsschicht und /ws/ki mit Fake-Anbietern (docs/api/ki_mcp_contract_de.md, Abschnitte 2, 3
// und 5.3; Plan M2). Kein echter Anbieter wird aufgerufen.

#include "ki_test_support.hpp"

#include <cstdio>
#include <filesystem>

namespace {

using namespace ki_test;

void schritt(const char* name) { std::fprintf(stderr, "[ki_gespraech] %s\n", name); }

json angebote(const FakeAnbieter& a, const FakeAnbieter& o) {
    return json::array({
        {{"kennung", "fa"}, {"umsetzung", "anthropic"}, {"name", "Fake A"}, {"adresse", a.adresse()},
         {"modelle", json::array({"modell-a"})}},
        {{"kennung", "fo"}, {"umsetzung", "openai_kompatibel"}, {"name", "Fake O"}, {"adresse", o.adresse("/v1")},
         {"modelle", json::array({"modell-o"})}, {"key_noetig", false}}});
}

void waehle(const BackendHarness& h, const std::string& angebot, const std::string& modell, const json& mehr = json::object()) {
    json rumpf = mehr;
    rumpf["wahl"] = {{"angebot", angebot}, {"modell", modell}, {"effort", ""}};
    const auto r = ki_put(h, "/api/ki/einstellungen", rumpf);
    expect_equal(r["_http_status"].get<long>(), 200L, "settings saved: " + r.dump());
}

long ereignisse_ki(const BackendHarness& h) {
    return static_cast<long>(h.get_json("/api/ki/ereignisse?weg=ki&anzahl=500").value("items", json::array()).size());
}

int laeufe(char** argv) {
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    FakeAnbieter fa, fo;
    const std::string key = "sk-schein-ABCDEFGH12345678";

    schritt("einstellungen");
    {
        const auto vorgabe = harness.get_json("/api/ki/einstellungen");
        expect_equal(vorgabe["modus"].get<std::string>(), "lesen", "default mode");
        expect_equal(vorgabe["wahl"]["modell"].get<std::string>(), "claude-sonnet-5-5", "default model");
        expect_equal(vorgabe["keys"]["anthropic"]["zustand"].get<std::string>(), "fehlt", "no key by default");
        const auto r = ki_put(harness, "/api/ki/einstellungen", {{"angebote", angebote(fa, fo)},
            {"preise", {{"modell-a", {{"eingabe", 1.0}, {"ausgabe", 1000.0}}}}},
            {"grenzen", {{"max_runden", 3}, {"max_ausgabe_tokens", 1024}, {"zeitlimit_s", 30}}}});
        expect_equal(r["_http_status"].get<long>(), 200L, "offerings saved: " + r.dump());
        // The choice never points at an offering that is gone: it moves to the first one and its first model.
        expect_equal(r["wahl"]["angebot"].get<std::string>(), r["angebote"][0]["kennung"].get<std::string>(), "choice follows the offerings");
        expect_equal(r["wahl"]["modell"].get<std::string>(), r["angebote"][0]["modelle"][0].get<std::string>(), "choice takes a model of that offering");
        expect_equal(ki_put(harness, "/api/ki/einstellungen", {{"grenzen", {{"max_runden", 99}}}})["_http_status"].get<long>(), 400L,
                     "limit out of range is rejected");
        expect_equal(ki_put(harness, "/api/ki/einstellungen", {{"angebote", json::array({{{"kennung", "Gross"}, {"umsetzung", "anthropic"}, {"adresse", "https://x"}}})}})["_http_status"].get<long>(),
                     400L, "bad offering id is rejected");
        expect_equal(ki_put(harness, "/api/ki/key/fa", {{"key", key}})["zustand"].get<std::string>(), "gespeichert", "key stored");
        waehle(harness, "fa", "modell-a");
    }

    schritt("anthropic: Text, Werkzeug, zweite Runde, inkrementell");
    std::string gespraech_id;
    {
        fa.plane(AnthropicStrom(100, 250).text({"Ich ", "schaue ", "nach."}).werkzeug("toolu_1", "tc_status", "{}").ende("tool_use").antwort());
        fa.plane(AnthropicStrom(140).text({"Fertig."}).ende("end_turn").antwort());
        const long vorher = ereignisse_ki(harness);
        WsClient ws(harness.port(), "http://127.0.0.1:" + std::to_string(harness.port()));
        expect_true(ws.offen(), "own origin may connect: " + ws.status_zeile());
        const auto bereit = ws.lies();
        expect_true(bereit && (*bereit)["typ"] == "bereit" && (*bereit)["nutzbar"].get<bool>(), "bereit says usable");
        ws.sende({{"typ", "frage"}, {"text", "Wie ist der Stand?"}});
        // Inkrementell: Das erste Textstueck kommt, bevor der Anbieter fertig gesendet hat.
        std::vector<json> alle;
        std::chrono::steady_clock::time_point erster_text{};
        for (;;) {
            auto n = ws.lies();
            expect_true(n.has_value(), "stream continues");
            alle.push_back(*n);
            if ((*n)["typ"] == "text" && erster_text == std::chrono::steady_clock::time_point{}) erster_text = std::chrono::steady_clock::now();
            if ((*n)["typ"] == "fertig") break;
        }
        const auto spanne = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - erster_text).count();
        expect_true(spanne >= 300, "first text arrives well before the end (" + std::to_string(spanne) + " ms)");
        expect_equal(text_von(alle), "Ich schaue nach.Fertig.", "streamed text");
        expect_true(vom_typ(alle, "text").size() >= 4, "text arrives in pieces");
        expect_equal(vom_typ(alle, "gespraech").front()["quelle"].get<std::string>(), "modell", "answer comes from the model");
        gespraech_id = vom_typ(alle, "gespraech").front()["gespraech_id"].get<std::string>();
        expect_equal(vom_typ(alle, "werkzeug_aufruf").front()["werkzeug"].get<std::string>(), "tc_status", "tool call shown");
        const auto ergebnis = vom_typ(alle, "werkzeug_ergebnis");
        expect_true(ergebnis.size() == 1 && ergebnis.front()["ok"].get<bool>() && ergebnis.front()["aufruf_id"] == "toolu_1", "tool result shown");
        expect_equal(static_cast<long>(vom_typ(alle, "verbrauch").size()), 2L, "one usage per round");
        expect_true(vom_typ(alle, "verbrauch").front()["kosten"].is_number(), "priced model has costs");
        expect_equal(alle.back()["grund"].get<std::string>(), "ende", "finished");
        expect_equal(ereignisse_ki(harness), vorher + 1, "tool call is logged with way ki");

        const auto anfragen = fa.anfragen();
        expect_equal(static_cast<long>(anfragen.size()), 2L, "two provider rounds");
        expect_equal(anfragen[0].pfad, "/v1/messages", "anthropic path");
        expect_equal(anfragen[0].kopf.at("x-api-key"), key, "key sent to its target");
        expect_equal(anfragen[0].kopf.at("anthropic-version"), "2026-10-21", "api version");
        const json erste = anfragen[0].body();
        expect_true(erste["stream"].get<bool>() && !erste.contains("temperature") && !erste.contains("thinking") && !erste.contains("tool_choice"),
                    "request body follows the contract");
        bool hat_status = false;
        for (const auto& w : erste["tools"]) {
            hat_status = hat_status || w["name"] == "tc_status";
            expect_true(w.contains("input_schema") && w["eager_input_streaming"].get<bool>(), "tool carries schema and eager streaming");
        }
        expect_true(hat_status, "read tools are offered");
        const json zweite = anfragen[1].body();
        const json letzte = zweite["messages"].back();
        expect_true(letzte["role"] == "user" && letzte["content"][0]["type"] == "tool_result" &&
                    letzte["content"][0]["tool_use_id"] == "toolu_1", "tool result goes back in one user message");
        expect_true(zweite["messages"][1]["content"].back()["type"] == "tool_use", "model turn goes back unchanged");
    }

    schritt("Folgefrage im selben Gespraech");
    {
        fa.plane(AnthropicStrom().text({"Noch da."}).ende("end_turn").antwort());
        const auto alle = frage(harness, "Und jetzt?", gespraech_id);
        expect_equal(alle.back()["grund"].get<std::string>(), "ende", "follow-up finished");
        expect_equal(static_cast<long>(fa.anfragen().back().body()["messages"].size()), 5L, "history is sent again");
        const auto unbekannt = frage(harness, "x", "g_00000000000000000000000000000000");
        expect_equal(vom_typ(unbekannt, "fehler").front()["code"].get<std::string>(), "GESPRAECH_UNBEKANNT", "unknown conversation");
    }

    schritt("abgeschnittener und abgerissener Werkzeugaufruf fuehren nichts aus");
    {
        const long vorher = ereignisse_ki(harness);
        const std::size_t runden = fa.zahl();
        // Ausgabegrenze mitten im Aufruf: Das JSON ist unvollstaendig.
        fa.plane(AnthropicStrom().text({"Moment"}).werkzeug("toolu_2", "tc_laeufe", "{\"anzahl\": 5", false).ende("max_tokens").antwort());
        auto alle = frage(harness, "Schneide ab");
        expect_equal(alle.back()["grund"].get<std::string>(), "abgeschnitten", "truncated round");
        expect_true(vom_typ(alle, "werkzeug_ergebnis").empty() && vom_typ(alle, "werkzeug_aufruf").empty(), "no tool on truncation");
        // Vollstaendiger Aufruf, aber Ausgabegrenze: auch dann nichts.
        fa.plane(AnthropicStrom().werkzeug("toolu_3", "tc_status", "{}").ende("max_tokens").antwort());
        alle = frage(harness, "Schneide nach dem Aufruf ab");
        expect_true(vom_typ(alle, "werkzeug_ergebnis").empty(), "a complete call is not run after max_tokens");
        // Die Leitung reisst mitten im Aufruf ab; noch nichts geliefert, also eine Wiederholung.
        for (int i = 0; i < 2; ++i) {
            Antwort riss = AnthropicStrom().werkzeug("toolu_4", "tc_status", "{", false).antwort();
            riss.abreissen = true;
            fa.plane(riss);
        }
        alle = frage(harness, "Reiss ab");
        expect_equal(vom_typ(alle, "fehler").front()["code"].get<std::string>(), "NETZ", "cut line is a network error");
        expect_equal(static_cast<long>(fa.zahl() - runden), 4L, "exactly one retry");
        expect_equal(static_cast<long>(vom_typ(alle, "verbrauch").size()), 2L, "partial usage is booked for both tries");
        expect_true(vom_typ(alle, "verbrauch").front()["geschaetzt"].get<bool>(), "missing output usage is estimated");
        // Ungueltiges JSON bei regulaerem Ende: das Modell erfaehrt INVALID_ARGUMENTS, nichts laeuft.
        fa.plane(AnthropicStrom().werkzeug("toolu_5", "tc_status", "{\"a\": ").ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Verstanden."}).ende("end_turn").antwort());
        alle = frage(harness, "Kaputte Argumente");
        expect_equal(vom_typ(alle, "werkzeug_ergebnis").front()["code"].get<std::string>(), "INVALID_ARGUMENTS", "broken arguments are reported");
        expect_true(fa.anfragen().back().body()["messages"].back()["content"][0]["is_error"].get<bool>(), "the model sees the error");
        // Argumente, die das Schema verletzen.
        fa.plane(AnthropicStrom().werkzeug("toolu_6", "tc_laeufe", "{\"anzahl\": 5000}").ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Ok."}).ende("end_turn").antwort());
        alle = frage(harness, "Schema");
        expect_equal(vom_typ(alle, "werkzeug_ergebnis").front()["code"].get<std::string>(), "INVALID_ARGUMENTS", "schema violation is rejected");
        // Protokolliert werden nur die Aufrufe, die das Register erreicht haben (toolu_6, abgelehnt).
        expect_equal(ereignisse_ki(harness), vorher + 1, "no tool ran for truncated or broken calls");
    }

    schritt("Rundengrenze");
    {
        for (int i = 0; i < 3; ++i)
            fa.plane(AnthropicStrom().werkzeug("toolu_r" + std::to_string(i), "tc_status", "{}").ende("tool_use").antwort());
        const std::size_t runden = fa.zahl();
        const auto alle = frage(harness, "Immer weiter");
        expect_equal(alle.back()["grund"].get<std::string>(), "runden_grenze", "stops at the round limit");
        expect_equal(static_cast<long>(fa.zahl() - runden), 3L, "exactly max_runden rounds");
    }

    schritt("Abbruch per Nachricht und per Schliessen");
    {
        Antwort haengt = AnthropicStrom().text({"Ich beginne"}).antwort();
        haengt.haengen = true;
        fa.plane(haengt);
        WsClient ws(harness.port());
        ws.lies();
        ws.sende({{"typ", "frage"}, {"text", "Lange Antwort"}});
        for (;;) { auto n = ws.lies(); expect_true(n.has_value(), "text before abort"); if ((*n)["typ"] == "text") break; }
        ws.sende({{"typ", "frage"}, {"text", "Dazwischen"}});
        const auto start = std::chrono::steady_clock::now();
        ws.sende({{"typ", "abbruch"}});
        const auto alle = ws.bis_fertig(5000);
        const auto dauer = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        expect_equal(alle.back()["grund"].get<std::string>(), "abbruch", "abort ends the answer");
        expect_true(dauer < 3000, "abort is prompt (" + std::to_string(dauer) + " ms)");
        expect_equal(vom_typ(alle, "fehler").front()["code"].get<std::string>(), "GESPRAECH_BESCHAEFTIGT", "second question while busy");
        expect_true(!vom_typ(alle, "verbrauch").empty(), "partial usage of the aborted round is booked");
        for (int i = 0; i < 30 && fa.vom_client_beendet() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        expect_equal(static_cast<long>(fa.vom_client_beendet()), 1L, "provider request is closed on abort");

        fa.plane(haengt);
        {
            WsClient zweite(harness.port());
            zweite.lies();
            zweite.sende({{"typ", "frage"}, {"text", "Dann schliesse ich"}});
            for (;;) { auto n = zweite.lies(); expect_true(n.has_value(), "text before close"); if ((*n)["typ"] == "text") break; }
        }
        for (int i = 0; i < 30 && fa.vom_client_beendet() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        expect_equal(static_cast<long>(fa.vom_client_beendet()), 2L, "closing the socket aborts the provider request");
    }

    schritt("openai_kompatibel ohne Key, mit Werkzeug");
    {
        waehle(harness, "fo", "modell-o");
        fo.plane(OpenAiStrom(200).text({"Ich ", "pruefe."}).werkzeug("call_1", "tc_status", "{}").ende("tool_calls").antwort());
        fo.plane(OpenAiStrom().text({"Erledigt."}).ende("stop", false).antwort());
        const auto alle = frage(harness, "Stand?");
        expect_equal(text_von(alle), "Ich pruefe.Erledigt.", "streamed text");
        expect_true(vom_typ(alle, "werkzeug_ergebnis").front()["ok"].get<bool>(), "tool ran");
        expect_equal(alle.back()["grund"].get<std::string>(), "ende", "finished");
        const auto verbrauch = vom_typ(alle, "verbrauch");
        expect_true(!verbrauch[0]["geschaetzt"].get<bool>() && verbrauch[0]["eingabe_tokens"] == 90, "usage from the provider");
        expect_true(verbrauch[1]["geschaetzt"].get<bool>() && verbrauch[1]["eingabe_tokens"].get<long>() > 0, "missing usage is estimated");
        expect_true(verbrauch[0]["kosten"].is_null(), "no price, no budget: costs are null");
        const auto anfragen = fo.anfragen();
        expect_equal(anfragen[0].pfad, "/v1/chat/completions", "openai path");
        expect_true(anfragen[0].kopf.count("authorization") == 0, "no key, no authorization header");
        const json erste = anfragen[0].body();
        expect_true(erste["tools"][0]["type"] == "function" && erste["stream_options"]["include_usage"].get<bool>(), "openai request body");
        const json zweite = anfragen[1].body();
        expect_true(zweite["messages"].back()["role"] == "tool" && zweite["messages"].back()["tool_call_id"] == "call_1", "tool message goes back");
        // Abgeschnitten: kein Werkzeug.
        fo.plane(OpenAiStrom().werkzeug("call_2", "tc_status", "{").ende("length").antwort());
        const auto abgeschnitten = frage(harness, "Abschneiden");
        expect_true(abgeschnitten.back()["grund"] == "abgeschnitten" && vom_typ(abgeschnitten, "werkzeug_ergebnis").empty(), "no tool on length");
    }

    schritt("Budget");
    {
        // Preis fehlt bei aktivem Budget.
        waehle(harness, "fo", "modell-o", {{"budget", {{"monat_usd", 5.0}}}});
        std::size_t runden = fo.zahl();
        auto alle = frage(harness, "Ohne Preis");
        expect_equal(vom_typ(alle, "fehler").front()["code"].get<std::string>(), "PREIS_FEHLT", "model without price is locked under a budget");
        expect_equal(static_cast<long>(fo.zahl() - runden), 0L, "no request without price");

        // modell-a: Ausgabe 1000 USD je Million, 1024 Tokens je Runde -> rund 1,03 USD je Reservierung.
        waehle(harness, "fa", "modell-a", {{"budget", {{"monat_usd", 1.5}}}});
        const double gebucht = harness.get_json("/api/ki/verbrauch")["kosten"].get<double>();
        waehle(harness, "fa", "modell-a", {{"budget", {{"monat_usd", gebucht + 1.5}}}});
        Antwort langsam = AnthropicStrom(10, 1500).text({"a", "b"}).ende("end_turn", 5).antwort();
        fa.plane(langsam);
        runden = fa.zahl();
        WsClient erste(harness.port());
        erste.lies();
        erste.sende({{"typ", "frage"}, {"text", "Erstes Gespraech"}});
        for (;;) { auto n = erste.lies(); expect_true(n.has_value(), "first conversation started"); if ((*n)["typ"] == "gespraech") break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        expect_true(harness.get_json("/api/ki/verbrauch")["reserviert"].get<double>() > 1.0, "the running round holds a reservation");
        alle = frage(harness, "Zweites Gespraech zugleich");
        expect_equal(vom_typ(alle, "fehler").front()["code"].get<std::string>(), "BUDGET_ERREICHT", "two parallel conversations do not exceed the budget");
        expect_equal(erste.bis_fertig().back()["grund"].get<std::string>(), "ende", "first conversation finishes");
        expect_equal(static_cast<long>(fa.zahl() - runden), 1L, "the refused round never reached the provider");
        const auto uebersicht = harness.get_json("/api/ki/verbrauch");
        expect_true(uebersicht["reserviert"].get<double>() == 0.0, "reservation is released");
        expect_true(uebersicht["kosten"].get<double>() < gebucht + 0.1, "the real amount is booked, not the reservation");
        // Danach ist wieder Platz.
        fa.plane(AnthropicStrom(10).text({"geht"}).ende("end_turn", 5).antwort());
        expect_equal(frage(harness, "Drittes").back()["grund"].get<std::string>(), "ende", "budget is free again");
        // Budget kleiner als das Gebuchte: nichts geht mehr.
        waehle(harness, "fa", "modell-a", {{"budget", {{"monat_usd", 0.0}}}});
        alle = frage(harness, "Budget null");
        expect_equal(vom_typ(alle, "fehler").front()["code"].get<std::string>(), "BUDGET_ERREICHT", "spent budget blocks");
        waehle(harness, "fa", "modell-a", {{"budget", {{"monat_usd", nullptr}}}});
    }

    schritt("Modus aus");
    {
        expect_equal(ki_put(harness, "/api/ki/einstellungen", {{"modus", "aus"}})["modus_wirksam"].get<std::string>(), "aus", "mode off");
        WsClient ws(harness.port());
        expect_true(!ws.offen(), "/ws/ki refuses the upgrade when the mode is off: " + ws.status_zeile());
        const auto probe = harness.post("/api/ki/pruefen", {{"angebot", "fo"}, {"modell", "modell-o"}});
        expect_equal(probe.status_code, 409L, "probe is refused when off");
        expect_true(probe.body.find("KI_AUS") != std::string::npos, "probe says KI_AUS");
        expect_equal(harness.get("/api/ki/einstellungen").status_code, 200L, "settings stay reachable");
        ki_put(harness, "/api/ki/einstellungen", {{"modus", "lesen"}});
        // Fremder Origin und fremder Host: kein Upgrade.
        WsClient fremd(harness.port(), "http://localhost:3000");
        expect_true(!fremd.offen(), "foreign origin gets no upgrade");
    }
    harness.stop();

    schritt("Zeitlimit");
    {
        BackendHarness kurz(argv[1], argv[2], argv[3], argv[4]);
        kurz.set_env("TILE_COMPILE_KI_ZEITLIMIT_S", "2");
        kurz.start();
        FakeAnbieter langsam;
        ki_put(kurz, "/api/ki/einstellungen", {{"angebote", json::array({{{"kennung", "fo"}, {"umsetzung", "openai_kompatibel"},
               {"adresse", langsam.adresse("/v1")}, {"modelle", json::array({"m"})}}})}, {"wahl", {{"angebot", "fo"}, {"modell", "m"}, {"effort", ""}}}});
        Antwort haengt = OpenAiStrom().text({"Anfang"}).antwort();
        haengt.haengen = true;
        langsam.plane(haengt);
        const auto start = std::chrono::steady_clock::now();
        const auto alle = frage(kurz, "Das dauert");
        const auto dauer = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        expect_equal(vom_typ(alle, "fehler").front()["code"].get<std::string>(), "ZEITLIMIT", "time limit ends the answer");
        expect_true(dauer >= 1500 && dauer < 6000, "time limit holds (" + std::to_string(dauer) + " ms)");
        kurz.stop();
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
