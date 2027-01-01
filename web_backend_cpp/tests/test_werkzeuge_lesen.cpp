// Lesewerkzeuge ueber MCP: gleicher Inhalt wie die Route, Blaettern, Kuerzen, Fehlercodes,
// Protokoll (docs/api/ki_mcp_contract_de.md, Abschnitte 4 und 10.1; Plan M1).

#include "mcp_test_support.hpp"

#include <cstdio>

namespace {

nlohmann::json ohne_status(nlohmann::json value) {
    value.erase("_http_status");
    return value;
}

void erwarte_fehler(const nlohmann::json& result, const std::string& code, const std::string& what) {
    expect_true(result["_isError"].get<bool>(), what + " should be an error: " + result.dump());
    expect_true(!result["ok"].get<bool>(), what + " ok=false");
    expect_equal(result["code"].get<std::string>(), code, what + " code");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <backend> <cli> <runner> <repo_root>\n", argv[0]);
        return 2;
    }
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    std::string schritt = "Start";
    try {
        harness.start();
        std::vector<nlohmann::json> events;
        events.push_back({{"ts", "2026-03-11T12:00:00Z"}, {"type", "phase_start"}, {"phase_name", "REGISTRATION"}});
        for (int i = 0; i < 300; ++i)
            events.push_back({{"ts", "2026-03-11T12:00:01Z"}, {"type", "phase_progress"}, {"phase_name", "REGISTRATION"},
                              {"progress", i / 300.0}, {"marke", "zeile_" + std::to_string(i)}});
        events.push_back({{"ts", "2026-03-11T12:05:00Z"}, {"type", "warning"}, {"message", "NADEL im Heuhaufen"}});
        harness.create_run("werkzeug_run", events, "OSC");
        harness.create_run("zweiter_run", {{{"ts", "2026-03-12T12:00:00Z"}, {"type", "phase_start"}, {"phase_name", "SCAN"}}}, "MONO");

        // tc_status: Inhalt der beiden Routen und der Modus.
        schritt = "tc_status: Inhalt der beiden Routen und der Modus.";
        {
            const auto result = werkzeug(harness, "tc_status");
            expect_true(result["ok"].get<bool>(), "tc_status ok: " + result.dump());
            expect_equal(result["ergebnis"]["modus"].get<std::string>(), "lesen", "default mode");
            expect_true(result["ergebnis"]["app"] == ohne_status(harness.get_json("/api/app/state")), "tc_status carries /api/app/state");
            expect_true(result["ergebnis"]["guardrails"] == ohne_status(harness.get_json("/api/guardrails")), "tc_status carries /api/guardrails");
        }
        // tc_laeufe: dieselben Eintraege wie /api/runs, blaetterbar.
        schritt = "tc_laeufe: dieselben Eintraege wie /api/runs, blaetterbar.";
        {
            const auto route = harness.get_json("/api/runs");
            const auto all = werkzeug(harness, "tc_laeufe");
            expect_true(all["ergebnis"]["items"] == route["items"], "tc_laeufe equals /api/runs");
            const auto first = werkzeug(harness, "tc_laeufe", {{"anzahl", 1}});
            expect_equal(static_cast<long>(first["ergebnis"]["items"].size()), 1L, "page size");
            expect_true(first["gekuerzt"].get<bool>(), "paged answer says so");
            expect_equal(first["weiter"].get<std::string>(), "1", "next page mark");
            const auto second = werkzeug(harness, "tc_laeufe", {{"anzahl", 1}, {"ab", first["weiter"]}});
            expect_true(second["ergebnis"]["items"][0] == route["items"][1], "second page continues");
            expect_true(second["weiter"].is_null(), "last page has no mark");
        }
        // tc_lauf_status und tc_lauf_config gegen ihre Routen.
        schritt = "tc_lauf_status und tc_lauf_config gegen ihre Routen.";
        {
            const auto route = harness.get_json("/api/runs/werkzeug_run/status");
            const auto result = werkzeug(harness, "tc_lauf_status", {{"lauf", "werkzeug_run"}});
            expect_true(result["ok"].get<bool>(), "tc_lauf_status ok: " + result.dump());
            for (const char* key : {"run_id", "status", "current_phase", "phases", "color_mode"})
                expect_true(result["ergebnis"][key] == route[key], std::string("tc_lauf_status field ") + key);
            expect_true(result["ergebnis"]["events"].size() <= 20, "status keeps the last events only");
            erwarte_fehler(werkzeug(harness, "tc_lauf_status", {{"lauf", "gibt_es_nicht"}}), "RUN_NOT_FOUND", "missing run");

            const auto config_route = harness.get_json("/api/runs/werkzeug_run/config");
            const auto config = werkzeug(harness, "tc_lauf_config", {{"lauf", "werkzeug_run"}});
            expect_equal(config["ergebnis"]["config"].get<std::string>(), config_route["config"].get<std::string>(), "run config text");
            expect_true(config["ergebnis"]["revisionen"].is_array(), "run config revisions");
        }
        // tc_lauf_log: Ende, Blaettern vom Anfang, Suche, Grenze.
        schritt = "tc_lauf_log: Ende, Blaettern vom Anfang, Suche, Grenze.";
        {
            const auto route = harness.get_json("/api/runs/werkzeug_run/logs?tail=5");
            const auto tail = werkzeug(harness, "tc_lauf_log", {{"lauf", "werkzeug_run"}, {"ende", 5}});
            expect_true(tail["ergebnis"]["zeilen"] == route["lines"], "tc_lauf_log tail equals the route");
            const auto head = werkzeug(harness, "tc_lauf_log", {{"lauf", "werkzeug_run"}, {"ab", "0"}, {"anzahl", 10}});
            expect_equal(static_cast<long>(head["ergebnis"]["zeilen"].size()), 10L, "head page size");
            expect_equal(head["weiter"].get<std::string>(), "10", "head page mark");
            const auto next = werkzeug(harness, "tc_lauf_log", {{"lauf", "werkzeug_run"}, {"ab", "10"}, {"anzahl", 10}});
            expect_true(next["ergebnis"]["zeilen"][0] != head["ergebnis"]["zeilen"][9], "next page moves on");
            expect_true(next["ergebnis"]["zeilen"][0].get<std::string>().find("zeile_9") != std::string::npos, "next page starts at line 10");
            const auto found = werkzeug(harness, "tc_lauf_log", {{"lauf", "werkzeug_run"}, {"suche", "nadel"}});
            expect_equal(static_cast<long>(found["ergebnis"]["zeilen"].size()), 1L, "search finds one line");
            erwarte_fehler(werkzeug(harness, "tc_lauf_log", {{"lauf", "werkzeug_run"}, {"anzahl", 401}}), "INVALID_ARGUMENTS", "line limit");
        }
        // Config: lesen, Pfad, pruefen, Parameter.
        schritt = "Config: lesen, Pfad, pruefen, Parameter.";
        {
            const auto route = harness.get_json("/api/config/current");
            const auto all = werkzeug(harness, "tc_config_lesen");
            expect_equal(all["ergebnis"]["yaml"].get<std::string>(), route["config"].get<std::string>(), "config yaml");
            expect_equal(all["ergebnis"]["config_sha256"].get<std::string>(), route["source_sha256"].get<std::string>(), "config hash");
            const auto value = werkzeug(harness, "tc_config_lesen", {{"pfad", "data.color_mode"}});
            expect_equal(value["ergebnis"]["wert"].get<std::string>(), "OSC", "config value by path");
            erwarte_fehler(werkzeug(harness, "tc_config_lesen", {{"pfad", "data.gibt_es_nicht"}}), "CONFIG_PATH_UNKNOWN", "unknown config path");

            const std::string yaml = "data:\n  color_mode: OSC\n";
            const auto validate_route = harness.post_json("/api/config/validate", {{"yaml", yaml}});
            const auto validate = werkzeug(harness, "tc_config_pruefen", {{"yaml", yaml}});
            expect_true(validate["ergebnis"]["gueltig"] == validate_route["ok"], "validate verdict");
            expect_true(validate["ergebnis"]["fehler"] == validate_route["errors"], "validate errors");

            const auto param = werkzeug(harness, "tc_parameter_erklaeren", {{"pfad", "data.color_mode"}});
            expect_equal(param["ergebnis"]["schema"]["type"].get<std::string>(), "string", "parameter type");
            expect_equal(param["ergebnis"]["aktuell"].get<std::string>(), "OSC", "parameter current value");
            const auto group = werkzeug(harness, "tc_parameter_erklaeren", {{"pfad", "data"}});
            expect_true(!group["ergebnis"]["unterpfade"].empty(), "group lists its children");
            erwarte_fehler(werkzeug(harness, "tc_parameter_erklaeren", {{"pfad", "nix.da"}}), "CONFIG_PATH_UNKNOWN", "unknown parameter");
        }
        // Artefakte und Report ueber das bisherige Register.
        schritt = "Artefakte und Report ueber das bisherige Register.";
        {
            const auto route = harness.post_json("/api/pi/tools/call", {{"name", "run.artifacts.summary"}, {"input", {{"run_id", "werkzeug_run"}}}});
            const auto result = werkzeug(harness, "tc_lauf_artefakte", {{"lauf", "werkzeug_run"}});
            expect_true(result["ergebnis"] == route["result"], "artifacts equal the registry result");
            const auto report = werkzeug(harness, "tc_lauf_report", {{"lauf", "werkzeug_run"}});
            expect_equal(report["ergebnis"]["run_id"].get<std::string>(), "werkzeug_run", "report run id");
            erwarte_fehler(werkzeug(harness, "tc_lauf_artefakte", {{"lauf", "gibt_es_nicht"}}), "RUN_CONTEXT_UNAVAILABLE", "artifacts of a missing run");
        }
        // Ohne Scan, ohne Bezug, Lernhistorie, Bildfehler.
        schritt = "Ohne Scan, ohne Bezug, Lernhistorie, Bildfehler.";
        {
            erwarte_fehler(werkzeug(harness, "tc_scan"), "NO_SCAN", "no scan yet");
            erwarte_fehler(werkzeug(harness, "tc_kontext", {{"bezug_id", "bz_unbekannt"}}), "BEZUG_UNBEKANNT", "unknown reference");
            erwarte_fehler(werkzeug(harness, "tc_kontext"), "INVALID_ARGUMENTS", "reference id is required over MCP");
            const auto learning = werkzeug(harness, "tc_lernhistorie");
            expect_true(learning["ergebnis"]["lernarchiv"].is_array() && learning["ergebnis"]["memories"].is_array(), "learning lists");
            erwarte_fehler(werkzeug(harness, "tc_bild", {{"lauf", "werkzeug_run"}, {"pfad", "../../etc/passwd"}}),
                           "ARTIFACT_PATH_INVALID", "image path outside the run");
            erwarte_fehler(werkzeug(harness, "tc_bild", {{"lauf", "werkzeug_run"}, {"pfad", "config.yaml"}}),
                           "UNSUPPORTED_PREVIEW_FORMAT", "image of a text file");
        }
        // Schema-Pruefung: unbekanntes Feld, falscher Typ, fehlendes Pflichtfeld.
        schritt = "Schema-Pruefung: unbekanntes Feld, falscher Typ, fehlendes Pflichtfeld.";
        {
            erwarte_fehler(werkzeug(harness, "tc_laeufe", {{"fremd", 1}}), "INVALID_ARGUMENTS", "unknown field");
            erwarte_fehler(werkzeug(harness, "tc_laeufe", {{"anzahl", "viele"}}), "INVALID_ARGUMENTS", "wrong type");
            erwarte_fehler(werkzeug(harness, "tc_lauf_status"), "INVALID_ARGUMENTS", "missing field");
        }
        // Doku: Suche und Abschnitt, Kuerzen einer zu langen Antwort.
        schritt = "Doku: Suche und Abschnitt, Kuerzen einer zu langen Antwort.";
        {
            const auto list = werkzeug(harness, "tc_doku", {{"thema", "config"}});
            expect_true(list["ok"].get<bool>(), "doc search ok");
            expect_true(!list["ergebnis"]["abschnitte"].empty(), "doc search finds sections");
            const std::string kennung = list["ergebnis"]["abschnitte"][0]["kennung"].get<std::string>();
            const auto section = werkzeug(harness, "tc_doku", {{"abschnitt", kennung}});
            expect_true(section["ok"].get<bool>(), "doc section ok");
            // Das Handbuch der Startseite, in beiden Sprachen, neben dem der alten Oberflaeche.
            for (const char* sprache : {"de", "en"}) {
                const auto v4 = werkzeug(harness, "tc_doku", {{"abschnitt", "web_v4#0"}, {"sprache", sprache}});
                expect_true(v4["ok"].get<bool>() && v4["ergebnis"]["titel"].get<std::string>().find("Web v4") == 0, std::string("guide of web v4: ") + v4.dump().substr(0, 200));
            }
            erwarte_fehler(werkzeug(harness, "tc_doku", {{"abschnitt", "benutzer#99999"}}), "NOT_FOUND", "missing doc section");
            for (const auto& name : {"tc_doku", "tc_laeufe", "tc_status"}) {
                const auto any = werkzeug(harness, name);
                expect_true(any["_content"][0]["text"].get<std::string>().size() <= 24000 + 64, std::string(name) + " stays under the size limit");
            }
        }
        // Eine zu grosse Antwort wird abgeschnitten und sagt das.
        schritt = "Eine zu grosse Antwort wird abgeschnitten und sagt das.";
        {
            std::string big = "data:\n  color_mode: OSC\n";
            for (int i = 0; i < 3000; ++i) big += "# fuellzeile " + std::to_string(i) + " ................\n";
            harness.make_file("config.yaml", big);
            const auto result = werkzeug(harness, "tc_config_lesen");
            expect_true(result["ok"].get<bool>() && result["gekuerzt"].get<bool>(), "oversized answer is marked as cut");
            expect_true(result["ergebnis"].contains("abgeschnitten"), "oversized answer carries the cut text");
            expect_true(result["_content"][0]["text"].get<std::string>().size() <= 24000, "cut answer fits the limit");
            harness.make_file("config.yaml", "data:\n  color_mode: OSC\n");
        }
        // Protokoll: jeder Aufruf steht drin, auch ohne Lauf und auch der abgelehnte.
        schritt = "Protokoll: jeder Aufruf steht drin, auch ohne Lauf und auch der abgelehnte.";
        {
            const auto log = harness.get_json("/api/ki/ereignisse?anzahl=500");
            const auto& items = log["items"];
            auto count = [&](const std::string& tool, const std::string& code) {
                long n = 0;
                for (const auto& item : items)
                    if (item["werkzeug"] == tool && item["ergebnis_code"] == code) ++n;
                return n;
            };
            expect_true(count("tc_status", "OK") >= 1, "tool without a run is logged");
            expect_true(count("tc_lauf_status", "RUN_NOT_FOUND") == 1, "failed call is logged with its code");
            expect_true(count("tc_laeufe", "INVALID_ARGUMENTS") == 2, "rejected calls are logged");
            for (const auto& item : items) {
                expect_equal(item["weg"].get<std::string>(), "mcp", "path of the call");
                expect_equal(item["art"].get<std::string>(), "lesen", "kind of the tool");
                expect_true(item["run_uid"].is_null(), "run_uid is optional");
                expect_true(item["akteur"].get<std::string>().rfind("mcp", 0) == 0, "actor");
                expect_true(item["eingabe"].get<std::string>().size() <= 4096, "logged input is bounded");
            }
            const auto page = harness.get_json("/api/ki/ereignisse?anzahl=2");
            expect_equal(static_cast<long>(page["items"].size()), 2L, "log page size");
            expect_true(page["weiter"].is_number(), "log page mark");
            const auto next = harness.get_json("/api/ki/ereignisse?anzahl=2&ab=" + std::to_string(page["weiter"].get<long>()));
            expect_true(next["items"][0]["seq"].get<long>() < page["items"][1]["seq"].get<long>(), "log pages go backwards");
        }
        // Geheimnisse in der Eingabe landen nicht im Protokoll.
        schritt = "Geheimnisse in der Eingabe landen nicht im Protokoll.";
        {
            werkzeug(harness, "tc_doku", {{"thema", "Authorization: Bearer sk-geheim-123456"}});
            const auto log = harness.get_json("/api/ki/ereignisse?anzahl=1");
            expect_true(log["items"][0]["eingabe"].get<std::string>().find("sk-geheim-123456") == std::string::npos,
                        "bearer value is filtered from the log");
        }
        schritt = "Kennzahlen je Frame: nicht berechnet, berechnet, von einem anderen Ordner.";
        {
            const auto scanne = [&](const std::string& ordner) {
                harness.make_file(ordner + "/frame_0001.fit");
                const auto scan = harness.post_json("/api/scan", {{"input_dir", (harness.fixture_root() / ordner).string()}});
                harness.wait_for_job(scan["job_id"].get<std::string>());
            };
            erwarte_fehler(werkzeug(harness, "tc_scan", {{"teil", "metriken"}}), "NO_SCAN", "metrics without a scan");
            scanne("scan_a");
            const auto fehlt = werkzeug(harness, "tc_scan", {{"teil", "metriken"}});
            erwarte_fehler(fehlt, "NO_SCAN_METRICS", "metrics nobody computed");
            expect_true(fehlt["_content"][0]["text"].get<std::string>().find("POST /api/scan/metrics") != std::string::npos,
                        "the answer names the way to compute them");
            const auto start = harness.post_json("/api/scan/metrics", nlohmann::json::object());
            harness.wait_for_job(start["job_id"].get<std::string>());
            const auto da = werkzeug(harness, "tc_scan", {{"teil", "metriken"}});
            expect_true(da["ok"].get<bool>() && da["ergebnis"].contains("aggregate"), "computed metrics are told");
            expect_true(!da["ergebnis"].contains("hinweis"), "metrics of the last scan need no note");
            scanne("scan_b");
            const auto alt = werkzeug(harness, "tc_scan", {{"teil", "metriken"}});
            expect_true(alt["ergebnis"].value("hinweis", std::string()).find("scan_b") != std::string::npos,
                        "metrics of another folder say so");
        }
        harness.stop();
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "[%s] %s\n", schritt.c_str(), e.what());
        return 1;
    }
    return 0;
}
