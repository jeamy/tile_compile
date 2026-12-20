// Bezug, tc_kontext, lokale Antworten und die Gespraechsliste (docs/api/ki_mcp_contract_de.md,
// Abschnitte 3.4, 7 und 9.2; Plan M3). Kein echter Anbieter wird aufgerufen.

#include "ki_test_support.hpp"
#include "mcp_test_support.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace {

using namespace ki_test;

void schritt(const char* name) { std::fprintf(stderr, "[ki_bezug] %s\n", name); }

json bezug(const BackendHarness& h, const json& rumpf) {
    const auto r = h.post_raw("/api/ki/bezug", rumpf.dump(), {"Content-Type: application/json"});
    json out = json::parse(r.body, nullptr, false);
    if (out.is_discarded()) out = json::object();
    out["_http_status"] = r.status_code;
    return out;
}

std::string fehlercode(const json& antwort) {
    return antwort.contains("error") ? antwort["error"].value("code", std::string()) : std::string();
}

json angelegt(const BackendHarness& h, const json& rumpf, const std::string& was) {
    const auto r = bezug(h, rumpf);
    expect_equal(r["_http_status"].get<long>(), 200L, was + ": " + r.dump());
    expect_true(r.value("bezug_id", std::string()).rfind("b_", 0) == 0 && r.value("gespraech_id", std::string()).rfind("g_", 0) == 0,
                was + " has ids");
    return r;
}

std::string fehler_von(const std::vector<json>& nachrichten) {
    const auto f = vom_typ(nachrichten, "fehler");
    return f.empty() ? std::string() : f.front().value("code", std::string());
}

int laeufe(char** argv) {
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    FakeAnbieter fa;

    std::vector<json> events;
    events.push_back({{"ts", "2026-03-11T12:00:00Z"}, {"type", "phase_start"}, {"phase_name", "REGISTRATION"}});
    for (int i = 0; i < 60; ++i)
        events.push_back({{"ts", "2026-03-11T12:00:01Z"}, {"type", "phase_progress"}, {"phase_name", "REGISTRATION"},
                          {"progress", i / 60.0}, {"marke", "zeile_" + std::to_string(i)}});
    events.push_back({{"ts", "2026-03-11T12:05:00Z"}, {"type", "warning"}, {"message", "NADEL im Heuhaufen"}});
    for (int i = 0; i < 30; ++i)
        events.push_back({{"ts", "2026-03-11T12:06:00Z"}, {"type", "phase_progress"}, {"phase_name", "REGISTRATION"}, {"marke", "nach_" + std::to_string(i)}});
    const auto run_dir = harness.create_run("bezug_run", events, "OSC");
    harness.make_file("config.yaml", "data:\n  color_mode: OSC\n");

    {
        const auto r = ki_put(harness, "/api/ki/einstellungen", {{"angebote", json::array({
            {{"kennung", "fa"}, {"umsetzung", "anthropic"}, {"name", "Fake A"}, {"adresse", fa.adresse()}, {"modelle", json::array({"modell-a"})}}})},
            {"wahl", {{"angebot", "fa"}, {"modell", "modell-a"}, {"effort", ""}}},
            {"grenzen", {{"max_runden", 3}, {"max_ausgabe_tokens", 1024}, {"zeitlimit_s", 30}}}});
        expect_equal(r["_http_status"].get<long>(), 200L, "settings saved: " + r.dump());
    }

    schritt("jede Art wird aufgeloest");
    std::string config_bezug, config_gespraech;
    {
        // Parameter: der ungespeicherte Wert steht neben dem gespeicherten, nicht an seiner Stelle.
        const auto c = angelegt(harness, {{"form", "config:data.color_mode"}, {"entwurf", "MONO"}}, "config reference");
        config_bezug = c["bezug_id"].get<std::string>();
        config_gespraech = c["gespraech_id"].get<std::string>();
        const json& a = c["aufgeloest"];
        expect_equal(a.value("art", std::string()), "parameter", "kind parameter");
        expect_equal(a["gespeichert"].get<std::string>(), "OSC", "saved value");
        expect_equal(a["entwurf"].get<std::string>(), "MONO", "draft value");
        expect_true(a["entwurf_weicht_ab"].get<bool>(), "draft differs");
        expect_true(a.contains("schema") && a.contains("vorgabe") && a.contains("hilfe"), "schema, default and help");
        expect_true(slurp_file(harness.config_path()).find("OSC") != std::string::npos, "the draft is not written to the config");
        const auto gleich = angelegt(harness, {{"form", "config:data.color_mode"}, {"entwurf", "OSC"}}, "config reference, same draft");
        expect_true(!gleich["aufgeloest"]["entwurf_weicht_ab"].get<bool>(), "equal draft is not marked");
        const auto ohne = angelegt(harness, {{"form", "config:data.color_mode"}}, "config reference without draft");
        expect_true(!ohne["aufgeloest"].contains("entwurf"), "no draft field without a draft");
        // Hilfetexte kommen aus den Texten der Oberflaeche, in der Sprache der Anfrage (Vorgabe deutsch).
        expect_true(ohne["aufgeloest"]["hilfe"].get<std::string>().find("Farbmodus als Rückfallwert") == 0, "German help by default: " + ohne["aufgeloest"].dump());
        expect_equal(ohne["aufgeloest"].value("name", std::string()), "Farbmodus", "German label");
        expect_true(ohne["aufgeloest"].contains("erklaerung"), "long explanation");
        const auto englisch = angelegt(harness, {{"form", "config:data.color_mode"}, {"sprache", "en"}}, "config reference in English");
        expect_true(englisch["aufgeloest"]["hilfe"].get<std::string>().find("Colour mode used as a fallback") == 0, "English help on request");
        expect_equal(englisch["aufgeloest"].value("name", std::string()), "Color Mode", "English label");
        expect_equal(fehlercode(bezug(harness, {{"form", "config:nix.da"}})), "BEZUG_UNBEKANNT", "unknown parameter");

        const auto l = angelegt(harness, {{"form", "lauf:bezug_run"}}, "run reference");
        expect_equal(l["aufgeloest"].value("lauf", std::string()), "bezug_run", "run id");
        expect_true(l["aufgeloest"]["phasen"].is_array() && !l["aufgeloest"].value("status", std::string()).empty(), "run status and phases");
        expect_equal(fehlercode(bezug(harness, {{"form", "lauf:gibt_es_nicht"}})), "BEZUG_UNBEKANNT", "unknown run");

        const auto p = angelegt(harness, {{"form", "phase:bezug_run:REGISTRATION"}}, "phase reference");
        expect_equal(p["aufgeloest"].value("phase", std::string()), "REGISTRATION", "phase name");
        expect_true(!p["aufgeloest"].value("status", std::string()).empty(), "phase status");
        expect_equal(fehlercode(bezug(harness, {{"form", "phase:bezug_run:GIBT_ES_NICHT"}})), "BEZUG_UNBEKANNT", "unknown phase");

        // Logzeile: ueber ihren Text gefunden, mit 20 Zeilen davor und danach.
        const auto z = angelegt(harness, {{"form", "log:bezug_run:0"}, {"auswahl", "NADEL im Heuhaufen"}}, "log reference by text");
        expect_true(z["aufgeloest"]["zeile"].get<std::string>().find("NADEL") != std::string::npos, "the line is the selected one");
        expect_equal(static_cast<long>(z["aufgeloest"]["davor"].size()), 20L, "20 lines before");
        expect_equal(static_cast<long>(z["aufgeloest"]["danach"].size()), 20L, "20 lines after");
        expect_true(z["aufgeloest"]["davor"].back().get<std::string>().find("zeile_59") != std::string::npos, "the line before is the neighbour");
        const auto n = angelegt(harness, {{"form", "log:bezug_run:3"}}, "log reference by number");
        expect_true(n["aufgeloest"]["zeile"].get<std::string>().find("zeile_1\"") != std::string::npos, "line 3 is the third line: " + n["aufgeloest"]["zeile"].dump());
        expect_equal(static_cast<long>(n["aufgeloest"]["davor"].size()), 2L, "two lines before line 3");
        // Die Oberflaeche zeigt Ereignisse aufbereitet: Ein Text, der so nicht im Log steht, wird nicht einer Zeile zugeschrieben.
        const auto frei = angelegt(harness, {{"form", "log:bezug_run:0"}, {"auswahl", "REGISTRATION | start"}}, "log reference by displayed text");
        expect_true(!frei["aufgeloest"]["im_log_gefunden"].get<bool>() && !frei["aufgeloest"].contains("zeile"), "displayed text is not claimed as a log line");
        expect_equal(frei["aufgeloest"].value("angezeigt", std::string()), "REGISTRATION | start", "the displayed text is kept");
        expect_equal(static_cast<long>(frei["aufgeloest"]["log_ende"].size()), 20L, "the end of the log comes with it");
        expect_equal(fehlercode(bezug(harness, {{"form", "log:bezug_run:0"}})), "BEZUG_UNBEKANNT", "neither line number nor text");
        expect_equal(fehlercode(bezug(harness, {{"form", "log:bezug_run:99999"}})), "BEZUG_UNBEKANNT", "line beyond the end");

        const auto art = angelegt(harness, {{"form", "artefakt:bezug_run:config.yaml"}}, "artifact reference");
        expect_equal(art["aufgeloest"].value("dateiart", std::string()), "yaml", "artifact kind");
        expect_true(art["aufgeloest"]["groesse"].get<long>() > 0, "artifact size");
        expect_equal(fehlercode(bezug(harness, {{"form", "artefakt:bezug_run:../../etc/passwd"}})), "BEZUG_UNBEKANNT", "path outside the run");
        expect_equal(fehlercode(bezug(harness, {{"form", "artefakt:bezug_run:fehlt.fits"}})), "BEZUG_UNBEKANNT", "missing artifact");

        // Ohne Scan gibt es keine Kennzahl.
        expect_equal(fehlercode(bezug(harness, {{"form", "scan:fwhm"}})), "BEZUG_UNBEKANNT", "scan value without a scan");

        const auto falsch = bezug(harness, {{"form", "unsinn:x"}});
        expect_equal(falsch["_http_status"].get<long>(), 400L, "unknown kind is a bad request");
        expect_equal(bezug(harness, {{"form", "ohne_doppelpunkt"}})["_http_status"].get<long>(), 400L, "form without kind");
        expect_equal(bezug(harness, json::object())["_http_status"].get<long>(), 400L, "form is required");
        expect_equal(fehlercode(bezug(harness, {{"form", "lauf:bezug_run"}, {"gespraech_id", "../x"}})), "GESPRAECH_UNBEKANNT", "bad conversation id");
        expect_equal(harness.get("/api/ki/bezug").status_code, 405L, "GET is not allowed");
    }

    schritt("Modell bekommt den Bezug als Teil der Nachricht, tc_kontext liest ihn");
    {
        expect_equal(ki_put(harness, "/api/ki/key/fa", {{"key", "sk-schein-ABCDEFGH12345678"}})["zustand"].get<std::string>(), "gespeichert", "key stored");
        fa.plane(AnthropicStrom(100).text({"Ich lese den Bezug."}).werkzeug("toolu_1", "tc_kontext", "{}").ende("tool_use").antwort());
        fa.plane(AnthropicStrom(140).text({"OSC ist gespeichert."}).ende("end_turn").antwort());
        // Das Gespraech hat noch keine Datei: Der Bezug hat seine Kennung vergeben.
        const auto alle = frage(harness, "Was bedeutet das?", config_gespraech, config_bezug);
        expect_equal(fehler_von(alle), "", "no error: " + json(alle).dump());
        expect_equal(vom_typ(alle, "gespraech").front().value("gespraech_id", std::string()), config_gespraech, "the reference's conversation id is kept");
        expect_equal(vom_typ(alle, "gespraech").front().value("quelle", std::string()), "modell", "source model");
        const auto anfragen = fa.anfragen();
        expect_equal(static_cast<long>(anfragen.size()), 2L, "two rounds");
        expect_true(anfragen[0].rumpf.find("Bezug:") != std::string::npos && anfragen[0].rumpf.find("entwurf_weicht_ab") != std::string::npos,
                    "the resolved reference is in the person's message");
        expect_true(anfragen[1].rumpf.find("aufgeloest") != std::string::npos && anfragen[1].rumpf.find(config_bezug) != std::string::npos,
                    "tc_kontext returns the conversation's reference");
        const auto gespeichert = harness.get_json("/api/ki/gespraeche/" + config_gespraech);
        const json& n = gespeichert["nachrichten"];
        expect_equal(n[0].value("rolle", std::string()), "person", "first message is the person's");
        expect_equal(n[0].value("quelle", std::string()), "lokal", "person's message is marked");
        expect_equal(static_cast<long>(n[0]["teile"].size()), 2L, "text and reference part");
        expect_equal(n[0]["teile"][1].value("bezug_id", std::string()), config_bezug, "the reference part carries its id");
        for (const auto& nachricht : n) expect_true(nachricht.contains("quelle"), "every message carries a source: " + nachricht.dump());
        expect_equal(n[1].value("quelle", std::string()), "modell", "the model's message is marked");
        expect_equal(gespeichert["bezuege"][0].value("bezug_id", std::string()), config_bezug, "the conversation lists its reference");
    }

    schritt("ein Bezug gehoert zu genau einem Gespraech");
    std::string fremd_bezug, fremd_gespraech;
    {
        const auto fremd = angelegt(harness, {{"form", "lauf:bezug_run"}}, "second conversation");
        fremd_bezug = fremd["bezug_id"].get<std::string>();
        fremd_gespraech = fremd["gespraech_id"].get<std::string>();
        expect_true(fremd_gespraech != config_gespraech, "a new conversation");
        const std::size_t vorher = fa.zahl();
        // Gespraech A fragt mit dem Bezug von Gespraech B.
        expect_equal(fehler_von(frage(harness, "Und das?", config_gespraech, fremd_bezug)), "BEZUG_UNBEKANNT", "another conversation's reference");
        expect_equal(fehler_von(frage(harness, "Und das?", config_gespraech, "b_kaputt")), "BEZUG_UNBEKANNT", "malformed reference id");
        expect_equal(static_cast<long>(fa.zahl()), static_cast<long>(vorher), "no provider call for a refused reference");
        // tc_kontext des Modells mit einer fremden Kennung.
        fa.plane(AnthropicStrom(100).werkzeug("toolu_2", "tc_kontext", json({{"bezug_id", fremd_bezug}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom(140).text({"Nichts."}).ende("end_turn").antwort());
        expect_equal(fehler_von(frage(harness, "Lies den anderen.", config_gespraech)), "", "the round itself works");
        const auto letzte = fa.anfragen().back().rumpf;
        expect_true(letzte.find("BEZUG_UNBEKANNT") != std::string::npos && letzte.find("bezug_run") == std::string::npos,
                    "the model cannot read another conversation's reference");
    }

    schritt("MCP liest nur freigegebene Bezuege");
    {
        const auto ohne = werkzeug(harness, "tc_kontext", {{"bezug_id", fremd_bezug}});
        expect_true(ohne["_isError"].get<bool>() && ohne.dump().find("BEZUG_UNBEKANNT") != std::string::npos, "not shared: " + ohne.dump());
        const auto frei = harness.post_raw("/api/ki/bezug/" + fremd_bezug + "/freigabe", "{}", {"Content-Type: application/json"});
        expect_equal(frei.status_code, 200L, "share: " + frei.body);
        expect_true(json::parse(frei.body).value("laeuft_ab", std::string()).size() == 20, "share has an end");
        const auto mit = werkzeug(harness, "tc_kontext", {{"bezug_id", fremd_bezug}});
        expect_true(!mit["_isError"].get<bool>(), "shared reference is readable: " + mit.dump());
        expect_equal(mit["ergebnis"]["aufgeloest"].value("lauf", std::string()), "bezug_run", "shared reference content");
        expect_true(!mit["ergebnis"].contains("gespraech_id"), "the conversation id does not leave");
        // Die Freigabe gilt fuer diesen einen Bezug.
        const auto anderer = werkzeug(harness, "tc_kontext", {{"bezug_id", config_bezug}});
        expect_true(anderer["_isError"].get<bool>(), "another reference stays closed");
        expect_equal(harness.post_raw("/api/ki/bezug/b_gibt_es_nicht/freigabe", "{}", {"Content-Type: application/json"}).status_code, 404L, "share of an unknown reference");
        expect_equal(harness.post_raw("/api/ki/bezug/" + std::string(2, 'b') + "/x", "{}", {"Content-Type: application/json"}).status_code, 404L, "unknown path");
    }

    schritt("geaenderte Datei: BEZUG_VERALTET");
    {
        const auto z = angelegt(harness, {{"form", "log:bezug_run:0"}, {"auswahl", "NADEL im Heuhaufen"}, {"gespraech_id", config_gespraech}}, "log reference");
        const std::string id = z["bezug_id"].get<std::string>();
        expect_equal(z["gespraech_id"].get<std::string>(), config_gespraech, "reference in the given conversation");
        expect_equal(harness.post_raw("/api/ki/bezug/" + id + "/freigabe", "{}", {"Content-Type: application/json"}).status_code, 200L, "share");
        expect_true(!werkzeug(harness, "tc_kontext", {{"bezug_id", id}})["_isError"].get<bool>(), "readable before the change");
        {
            std::ofstream out(run_dir / "logs" / "run_events.jsonl", std::ios::app);
            out << json({{"ts", "2026-03-11T12:07:00Z"}, {"type", "warning"}, {"message", "neu dazu"}}).dump() << "\n";
        }
        const std::size_t vorher = fa.zahl();
        expect_equal(fehler_von(frage(harness, "Was heisst die Zeile?", config_gespraech, id)), "BEZUG_VERALTET", "changed file in the conversation");
        expect_equal(static_cast<long>(fa.zahl()), static_cast<long>(vorher), "no provider call for a stale reference");
        const auto mcp = werkzeug(harness, "tc_kontext", {{"bezug_id", id}});
        expect_true(mcp["_isError"].get<bool>() && mcp.dump().find("BEZUG_VERALTET") != std::string::npos, "changed file over MCP: " + mcp.dump());
    }

    schritt("ohne Key antwortet das Programm, gekennzeichnet");
    std::string lokal_gespraech;
    {
        expect_equal(harness.request("DELETE", "/api/ki/key/fa").status_code, 200L, "key removed");
        const auto b = angelegt(harness, {{"form", "phase:bezug_run:REGISTRATION"}}, "reference without a key");
        lokal_gespraech = b["gespraech_id"].get<std::string>();
        const std::size_t vorher = fa.zahl();
        const auto alle = frage(harness, "Warum haben die Sterne einen schwarzen Kern?", lokal_gespraech, b["bezug_id"].get<std::string>());
        expect_equal(static_cast<long>(fa.zahl()), static_cast<long>(vorher), "no provider call without a key");
        expect_equal(vom_typ(alle, "gespraech").front().value("quelle", std::string()), "lokal", "source local");
        expect_equal(vom_typ(alle, "fertig").front().value("grund", std::string()), "lokal", "ends as local");
        const std::string text = text_von(alle);
        expect_true(text.find("Phase REGISTRATION im Lauf bezug_run") != std::string::npos, "the program says what it knows of the reference: " + text);
        expect_true(text.find("Sterne mit dunklem Kern") != std::string::npos, "fixed hint for the keyword");
        expect_true(text.find("kein Key") != std::string::npos, "says what is missing");
        const auto gespeichert = harness.get_json("/api/ki/gespraeche/" + lokal_gespraech);
        expect_equal(gespeichert["nachrichten"][1].value("quelle", std::string()), "lokal", "the local answer is marked in the file");
        expect_equal(gespeichert["nachrichten"][1].value("rolle", std::string()), "modell", "it stands where the model's would");
        // Ohne Stichwort und ohne Bezug bleibt nur der Hinweis.
        const auto kurz = text_von(frage(harness, "Hallo"));
        expect_true(kurz.find("Mögliche Ursache") == std::string::npos && kurz.find("kein Key") != std::string::npos, "no hint without a keyword: " + kurz);
    }

    schritt("Liste, Suche, Loeschen");
    {
        const auto liste = harness.get_json("/api/ki/gespraeche");
        expect_true(liste["items"].size() >= 3, "conversations are listed: " + liste.dump());
        for (const auto& e : liste["items"])
            expect_true(e.contains("gespraech_id") && e.contains("titel") && e.contains("geaendert"), "list entry fields");
        const auto treffer = harness.get_json("/api/ki/gespraeche?suche=SCHWARZEN%20kern");
        expect_equal(static_cast<long>(treffer["items"].size()), 1L, "search finds by text, ignoring case");
        expect_equal(treffer["items"][0].value("gespraech_id", std::string()), lokal_gespraech, "the found conversation");
        expect_equal(static_cast<long>(harness.get_json("/api/ki/gespraeche?anzahl=1")["items"].size()), 1L, "page size");
        expect_true(harness.get_json("/api/ki/gespraeche?anzahl=1").contains("weiter"), "paging mark");
        expect_equal(harness.get("/api/ki/gespraeche/g_gibt_es_nicht").status_code, 404L, "unknown conversation");
        expect_equal(harness.request("DELETE", "/api/ki/gespraeche/" + fremd_gespraech).status_code, 404L, "a conversation without a file");
        expect_equal(harness.request("DELETE", "/api/ki/gespraeche/" + config_gespraech).status_code, 204L, "delete");
        expect_equal(harness.get("/api/ki/gespraeche/" + config_gespraech).status_code, 404L, "gone after delete");
        // Mit dem Gespraech gehen seine Bezuege.
        expect_equal(harness.post_raw("/api/ki/bezug/" + config_bezug + "/freigabe", "{}", {"Content-Type: application/json"}).status_code, 404L,
                     "the deleted conversation's reference is gone");
    }

    schritt("Modus aus");
    {
        expect_equal(ki_put(harness, "/api/ki/einstellungen", {{"modus", "aus"}})["_http_status"].get<long>(), 200L, "mode off");
        expect_equal(bezug(harness, {{"form", "lauf:bezug_run"}})["_http_status"].get<long>(), 409L, "no reference when off");
    }

    harness.stop();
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
