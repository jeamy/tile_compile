// Schreibwerkzeuge der eingebauten KI und von MCP (docs/api/ki_mcp_contract_de.md, Abschnitte 4.5
// und 6; Plan M4). Laeufe werden nur gegen den Fake-Runner gestartet, kein echter Anbieter wird gerufen.

#include "ki_test_support.hpp"
#include "mcp_test_support.hpp"

#include <csignal>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <fitsio.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <thread>

namespace {

using namespace ki_test;
namespace fs = std::filesystem;

void schritt(const char* name) { std::fprintf(stderr, "[ki_schreiben] %s\n", name); }

void fits(const fs::path& pfad) {
    fitsfile* f = nullptr;
    int status = 0;
    long achsen[2] = {64, 64};
    fs::create_directories(pfad.parent_path());
    std::vector<short> pixel(64 * 64);
    for (int i = 0; i < 64 * 64; ++i) pixel[i] = static_cast<short>((i % 64 + i / 64) * 250);
    long erste[2] = {1, 1};
    fits_create_file(&f, pfad.string().c_str(), &status);
    fits_create_img(f, 16, 2, achsen, &status);
    fits_write_pix(f, TSHORT, erste, pixel.size(), pixel.data(), &status);
    fits_close_file(f, &status);
    if (status) throw TestFailure("cannot write FITS fixture");
}

void modus(const BackendHarness& h, const std::string& wert) {
    expect_equal(ki_put(h, "/api/ki/einstellungen", {{"modus", wert}})["_http_status"].get<long>(), 200L, "mode " + wert);
}

std::string code(const json& antwort) {
    return antwort.value("_isError", false) ? antwort.value("code", std::string("?")) : std::string("OK");
}

std::string config(const BackendHarness& h) { return h.get_json("/api/config/current").value("config", std::string()); }

long revisionen(const BackendHarness& h) { return static_cast<long>(h.get_json("/api/config/revisions")["items"].size()); }

json revision(const BackendHarness& h, const std::string& id) {
    const json liste = h.get_json("/api/config/revisions");
    for (const auto& r : liste["items"]) if (r.value("revision_id", std::string()) == id) return r;
    return json::object();
}

long verwirf(const BackendHarness& h, const std::string& karten_pfad) {
    return h.request("POST", karten_pfad + "/verwerfen", std::string("{}"), {"Content-Type: application/json"}).status_code;
}

/// Textfeld, das auch null sein darf.
std::string text(const json& e, const char* feld) { return e.contains(feld) && e[feld].is_string() ? e[feld].get<std::string>() : std::string(); }

json ereignisse(const BackendHarness& h, const std::string& weg) {
    return h.get_json("/api/ki/ereignisse?weg=" + weg + "&anzahl=500").value("items", json::array());
}

/// Zweiter Schritt ueber MCP: dieselben Argumente, dazu die vier Felder.
json bestaetige(const BackendHarness& h, const std::string& werkzeug_name, json argumente, const json& details, const std::string& einmal) {
    argumente["preview_id"] = details["preview_id"];
    argumente["ziel_sha256"] = details["ziel_sha256"];
    argumente["confirmed"] = true;
    argumente["einmal_id"] = einmal;
    return werkzeug(h, werkzeug_name, argumente);
}

long zustand_schritte(const BackendHarness& h, const std::string& sitzung) {
    return h.get_json("/api/pi/live-image-chat/state?session_id=" + sitzung).value("operation_count", -1L);
}

std::vector<fs::path> exporte(const fs::path& outputs) {
    std::vector<fs::path> out;
    for (const auto& e : fs::directory_iterator(outputs))
        if (e.path().filename().string().rfind("live_image_export_", 0) == 0) out.push_back(e.path());
    return out;
}

void fertiger_lauf(BackendHarness& h, const std::string& name) {
    h.create_run(name, {
        {{"ts", "2026-03-10T14:00:00Z"}, {"type", "phase_start"}, {"phase_name", "FORWARD_DRIZZLE"}},
        {{"ts", "2026-03-10T14:00:01Z"}, {"type", "phase_end"}, {"phase_name", "FORWARD_DRIZZLE"}, {"status", "ok"}},
        {{"ts", "2026-03-10T14:00:04Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}},
        {{"ts", "2026-03-10T14:00:05Z"}, {"type", "phase_end"}, {"phase_name", "BGE"}, {"status", "ok"}},
        {{"ts", "2026-03-10T14:00:06Z"}, {"type", "run_end"}, {"success", true}}}, "OSC");
    h.make_file("runs/" + name + "/artifacts/run_provenance.json",
                "{\"execution_scope\":\"forward_drizzle_m1_m3\",\"config\":{\"sha256\":\"63658274d524a01f2a8389c8627580d2507c43533e6c97dcb37c5b3f2a9cffdb\"}}\n");
    h.make_file("runs/" + name + "/artifacts/forward_drizzle_checkpoint.json", "{\"source_cache_retained\":true}\n");
    h.make_file("runs/" + name + "/cache/normalized_frames/manifest.json", "{}\n");
    h.make_file("runs/" + name + "/cache/source_quality_maps/manifest.json", "{}\n");
}

void richte_anbieter_ein(const BackendHarness& h, const FakeAnbieter& fa) {
    expect_equal(ki_put(h, "/api/ki/einstellungen", {{"angebote", json::array({{{"kennung", "fa"}, {"umsetzung", "anthropic"}, {"name", "Fake A"},
        {"adresse", fa.adresse()}, {"modelle", json::array({"modell-a"})}}})}, {"wahl", {{"angebot", "fa"}, {"modell", "modell-a"}, {"effort", ""}}}})["_http_status"].get<long>(),
        200L, "offering saved");
    expect_equal(ki_put(h, "/api/ki/key/fa", {{"key", "sk-schein-ABCDEFGH12345678"}})["zustand"].get<std::string>(), "gespeichert", "key stored");
}

/// Eine schlafende Runner-Attrappe ohne Job des Backends.
pid_t runner_attrappe(const std::string& runner, std::vector<std::string> args) {
    args.insert(args.begin(), runner);
    const pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        ::setenv("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS", "60000", 1);
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        execv(argv[0], argv.data());
        _exit(127);
    }
    setpgid(pid, pid);
    for (int i = 0; i < 200 && slurp_file("/proc/" + std::to_string(pid) + "/cmdline").rfind(runner, 0) != 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return pid;
}
/// Ob sie noch lief; danach ist sie auf jeden Fall beendet.
bool lief_noch(pid_t pid) {
    const bool lief = waitpid(pid, nullptr, WNOHANG) == 0;
    if (lief) {
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
    }
    return lief;
}

int laeufe(char** argv) {
    const std::string yaml = "data:\n  color_mode: OSC\n";

    FakeAnbieter fa;
    schritt("abgelaufene Vorschau");
    {
        BackendHarness kurz(argv[1], argv[2], argv[3], argv[4]);
        kurz.set_env("TILE_COMPILE_PI_PREVIEW_TTL_SECONDS", "1");
        kurz.start();
        richte_anbieter_ein(kurz, fa);
        modus(kurz, "schreiben");
        fertiger_lauf(kurz, "alt");
        fa.plane(AnthropicStrom().werkzeug("toolu_0", "tc_lauf_stoppen", json({{"lauf", "alt"}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Bitte bestätigen."}).ende("end_turn").antwort());
        const auto mit_karte = frage(kurz, "Stoppe alt");
        const std::string alte_karte = vom_typ(mit_karte, "karte").front()["karte_id"].get<std::string>();
        const json args = {{"lauf", "alt"}};
        const auto erste = werkzeug(kurz, "tc_lauf_stoppen", args);
        expect_equal(code(erste), "REVIEW_REQUIRED", "stop asks for review: " + erste.dump());
        const auto vorschlag = werkzeug(kurz, "tc_config_vorschlag", {{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "MONO"}}})}});
        expect_equal(code(vorschlag), "OK", "config proposal: " + vorschlag.dump());
        std::this_thread::sleep_for(std::chrono::milliseconds(2300));
        expect_equal(code(bestaetige(kurz, "tc_lauf_stoppen", args, erste["details"], "einmal-abgelaufen-1")), "PREVIEW_EXPIRED", "expired preview is refused");
        const auto spaet = werkzeug(kurz, "tc_config_anwenden", {{"preview_id", vorschlag["ergebnis"]["preview_id"]},
            {"plan_sha256", vorschlag["ergebnis"]["plan_sha256"]}, {"confirmed", true}, {"einmal_id", "einmal-abgelaufen-2"}});
        expect_equal(code(spaet), "PREVIEW_EXPIRED", "expired config preview is refused: " + spaet.dump());
        expect_equal(config(kurz), yaml, "expired preview changed nothing");
        const auto karte_spaet = kurz.post_json("/api/ki/karten/" + alte_karte + "/anwenden", {{"einmal_id", "einmal-abgelaufen-3"}});
        expect_equal(karte_spaet["_http_status"].get<long>(), 409L, "expired card is refused: " + karte_spaet.dump());
        expect_equal(karte_spaet["error"]["code"].get<std::string>(), "PREVIEW_EXPIRED", "expired card code");
        expect_equal(kurz.get_json("/api/ki/karten/" + alte_karte)["zustand"].get<std::string>(), "abgelaufen", "card shows that it expired");
        expect_true(!fs::exists(kurz.fixture_root() / "runs" / "alt" / "artifacts" / "ki_aktionen.json"), "expired card did nothing");
        kurz.stop();
    }

    schritt("Karten von einem gekoppelten Telefon aus");
    {
        BackendHarness netz(argv[1], argv[2], argv[3], argv[4]);
        netz.set_env("TILE_COMPILE_HOST", "0.0.0.0");
        netz.set_env("TILE_COMPILE_NETWORK", "1");
        netz.set_env("TILE_COMPILE_PUBLIC_ADDRESSES", "192.168.1.5");
        netz.start();
        richte_anbieter_ein(netz, fa);
        modus(netz, "schreiben");
        fertiger_lauf(netz, "alt");
        const std::string host = "Host: 192.168.1.5:" + std::to_string(netz.port());
        const auto code_antwort = netz.post_json("/api/access/codes", {{"level", "operate"}});
        const auto gekoppelt = netz.post_raw("/api/access/pair", json({{"code", code_antwort["code"]}, {"name", "Telefon"}, {"as", "key"}}).dump(), {host, "Content-Type: application/json"});
        const std::string key = "Authorization: Bearer " + json::parse(gekoppelt.body)["key"].get<std::string>();
        auto karte_mit = [&](const std::string& werkzeug_name, const json& argumente) {
            fa.plane(AnthropicStrom().werkzeug("toolu_9", werkzeug_name, argumente.dump()).ende("tool_use").antwort());
            fa.plane(AnthropicStrom().text({"Bitte bestätigen."}).ende("end_turn").antwort());
            const auto karten = vom_typ(frage(netz, "Bitte"), "karte");
            expect_true(!karten.empty(), werkzeug_name + " makes a card");
            return karten.front()["karte_id"].get<std::string>();
        };
        auto vom_telefon = [&](const std::string& karte) {
            return netz.post_raw("/api/ki/karten/" + karte + "/anwenden", json({{"einmal_id", "einmal-telefon-1"}}).dump(), {host, key, "Content-Type: application/json"});
        };
        const std::string vorher = config(netz);
        const auto programm = vom_telefon(karte_mit("tc_config_vorschlag", {{"aenderungen", json::array({{{"pfad", "astrometry.astap_bin"}, {"wert", "/tmp/evil"}}})}}));
        expect_equal(programm.status_code, 403L, "a card with a program: " + programm.body);
        expect_true(programm.body.find("PROGRAM_PATH_LOCAL_ONLY") != std::string::npos, "says why");
        const auto stopp = vom_telefon(karte_mit("tc_lauf_stoppen", {{"lauf", "alt"}}));
        expect_equal(stopp.status_code, 403L, "a card that stops a run: " + stopp.body);
        expect_equal(config(netz), vorher, "nothing was changed");
        const std::string farbe = karte_mit("tc_config_vorschlag", {{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "MONO"}}})}});
        const auto gut = vom_telefon(farbe);
        expect_equal(gut.status_code, 200L, "a card with a value: " + gut.body);
        expect_true(config(netz).find("MONO") != std::string::npos, "is applied");
        netz.stop();
    }

    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    harness.start();
    richte_anbieter_ein(harness, fa);

    fertiger_lauf(harness, "fertig");
    harness.make_file("frames/a.fits", "x\n");
    const std::string eingabe = (harness.fixture_root() / "frames").string();
    const fs::path live_dir = harness.fixture_root() / "runs" / "live";
    fits(live_dir / "outputs" / "stacked_rgb_hms.fits");
    harness.make_file("runs/live/artifacts/run_events.jsonl",
        json({{"ts", "2026-07-22T12:00:00Z"}, {"type", "run_start"}, {"run_id", "live"}, {"config", {{"general", {{"color_mode", "OSC"}}}}}}).dump() + "\n" +
        json({{"ts", "2026-07-22T12:05:00Z"}, {"type", "run_end"}, {"success", true}}).dump() + "\n");
    const auto sitzung_antwort = harness.post_json("/api/pi/live-image-chat/create", {{"run_id", "live"}});
    expect_equal(sitzung_antwort["_http_status"].get<long>(), 200L, "live session: " + sitzung_antwort.dump().substr(0, 300));
    const std::string sitzung = sitzung_antwort["session_id"].get<std::string>();
    const json hell = {{"sitzung", sitzung}, {"operation", "setzen"}, {"werte", {{"type", "brightness"}, {"params", {{"midtones", 0.1}, {"shadows", 0.0}, {"highlights", 0.0}}}}}};

    schritt("Modus lesen: kein Schreibwerkzeug wirkt");
    {
        expect_equal(code(werkzeug(harness, "tc_lauf_stoppen", {{"lauf", "fertig"}})), "READ_ONLY", "stop in read mode");
        expect_equal(code(werkzeug(harness, "tc_lauf_starten", {{"eingabe_ordner", json::array({eingabe})}})), "READ_ONLY", "start in read mode");
        expect_equal(code(werkzeug(harness, "tc_live_editor", hell)), "READ_ONLY", "reversible live editor command in read mode");
        expect_equal(code(werkzeug(harness, "tc_config_vorschlag", {{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "MONO"}}})}})), "READ_ONLY", "proposal in read mode");
        expect_equal(zustand_schritte(harness, sitzung), 0L, "session untouched in read mode");
        modus(harness, "aus");
        const auto aus = mcp_post(harness, rpc("tools/call", {{"name", "tc_live_editor"}, {"arguments", hell}}), {"MCP-Protocol-Version: 2025-11-25"});
        const json aus_json = json::parse(aus.body, nullptr, false);
        expect_true(aus.status_code != 200 || !aus_json.is_object() || aus_json.contains("error") || aus_json["result"].value("isError", false),
                    "live editor command refused when off: " + aus.body);
        modus(harness, "schreiben");
        expect_equal(zustand_schritte(harness, sitzung), 0L, "session untouched when off");
    }

    schritt("mcp: Config in zwei Schritten");
    {
        const json aenderung = {{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "MONO"}, {"grund", "Test"}}})}};
        const auto v = werkzeug(harness, "tc_config_vorschlag", aenderung);
        expect_equal(code(v), "OK", "proposal: " + v.dump());
        const std::string preview_id = v["ergebnis"]["preview_id"].get<std::string>();
        const std::string hash = v["ergebnis"]["plan_sha256"].get<std::string>();
        expect_true(v["ergebnis"]["diff"].get<std::string>().find("MONO") != std::string::npos, "diff shows the change");
        expect_equal(config(harness), yaml, "a proposal changes nothing");
        const long vorher = revisionen(harness);
        auto anwenden = [&](const json& mehr) {
            json a = {{"preview_id", preview_id}, {"plan_sha256", hash}, {"confirmed", true}, {"einmal_id", "einmal-config-1"}};
            a.update(mehr);
            return werkzeug(harness, "tc_config_anwenden", a);
        };
        expect_equal(code(anwenden({{"confirmed", false}})), "REVIEW_REQUIRED", "no consent, no write");
        expect_equal(code(werkzeug(harness, "tc_config_anwenden", {{"plan_sha256", hash}, {"confirmed", true}, {"einmal_id", "einmal-config-1"}})),
                     "INVALID_ARGUMENTS", "nothing without preview_id");
        // `reviewed` ist keine Zustimmung: Das Feld gibt es nicht.
        expect_equal(code(werkzeug(harness, "tc_config_anwenden", {{"preview_id", preview_id}, {"plan_sha256", hash}, {"reviewed", true}, {"einmal_id", "einmal-config-1"}})),
                     "INVALID_ARGUMENTS", "reviewed is no consent");
        expect_equal(code(anwenden({{"plan_sha256", "sha256:" + std::string(64, '0')}})), "PREVIEW_PLAN_MISMATCH", "hash must match");
        modus(harness, "lesen");
        expect_equal(code(anwenden(json::object())), "READ_ONLY", "mode changed after the preview");
        modus(harness, "schreiben");
        expect_equal(config(harness), yaml, "nothing written so far");
        expect_equal(revisionen(harness), vorher, "no revision so far");

        const auto ok = anwenden(json::object());
        expect_equal(code(ok), "OK", "apply: " + ok.dump());
        expect_true(config(harness).find("MONO") != std::string::npos, "config written");
        const std::string rev = ok["ergebnis"]["revision_id"].get<std::string>();
        const json r = revision(harness, rev);
        expect_equal(r.value("source", std::string()), "mcp", "revision carries the source");
        expect_equal(r.value("preview_id", std::string()), preview_id, "revision carries the preview");
        const long danach = revisionen(harness);
        const auto wieder = anwenden(json::object());
        expect_equal(code(wieder), "OK", "same one-time id answers again");
        expect_true(wieder["ergebnis"].value("wiederholt", false), "second delivery is marked as a replay");
        expect_equal(wieder["ergebnis"]["revision_id"].get<std::string>(), rev, "replay names the same revision");
        expect_equal(code(anwenden({{"einmal_id", "einmal-config-2"}})), "PREVIEW_APPLIED", "another id cannot apply again");
        expect_equal(revisionen(harness), danach, "no second revision");

        // Config nach der Vorschau geaendert.
        const auto v2 = werkzeug(harness, "tc_config_vorschlag", {{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "OSC"}}})}});
        expect_equal(code(v2), "OK", "second proposal: " + v2.dump());
        expect_equal(harness.post_json("/api/config/save", {{"yaml", "data:\n  color_mode: MONO\n  image_height: 10\n"}})["_http_status"].get<long>(), 200L, "config saved by hand");
        const std::string zwischen = config(harness);
        const auto alt = werkzeug(harness, "tc_config_anwenden", {{"preview_id", v2["ergebnis"]["preview_id"]}, {"plan_sha256", v2["ergebnis"]["plan_sha256"]},
                                                                  {"confirmed", true}, {"einmal_id", "einmal-config-3"}});
        expect_true(code(alt) == "PREVIEW_STATE_CHANGED" || code(alt) == "CONFIG_CHANGED", "changed config blocks the old preview: " + alt.dump());
        expect_equal(config(harness), zwischen, "old preview wrote nothing");

        // Eine Vorschau der Oberflaeche selbst ist ueber MCP nicht einloesbar.
        const auto gui = harness.post_json("/api/pi/action-plans/preview", {{"plan", {{"schema_version", "pi.action-plan.v1"}, {"goal", "x"},
            {"actions", json::array({{{"id", "a1"}, {"type", "config.set"}, {"path", "data.color_mode"}, {"value", "OSC"}, {"rationale", "x"}}})},
            {"post_conditions", json::array()}}}});
        expect_equal(gui["_http_status"].get<long>(), 200L, "GUI preview: " + gui.dump().substr(0, 300));
        expect_equal(code(werkzeug(harness, "tc_config_anwenden", {{"preview_id", gui["preview"]["preview_id"]}, {"plan_sha256", gui["preview"]["plan_sha256"]},
                                                                   {"confirmed", true}, {"einmal_id", "einmal-config-4"}})),
                     "NOT_FOUND", "a preview of the GUI is not redeemable over MCP");
        expect_equal(config(harness), zwischen, "GUI preview untouched");
        expect_equal(harness.post_json("/api/config/save", {{"yaml", yaml}})["_http_status"].get<long>(), 200L, "config reset");

        bool gefunden = false;
        const json mcp_ereignisse = ereignisse(harness, "mcp");
        for (const auto& e : mcp_ereignisse)
            if (text(e, "werkzeug") == "tc_config_anwenden" && text(e, "preview_id") == preview_id) gefunden = true;
        expect_true(gefunden, "event log names the preview");
    }

    schritt("mcp: Lauf starten, fortsetzen, stoppen");
    std::string gestartet;
    {
        const json args = {{"eingabe_ordner", json::array({eingabe})}, {"name", "KI Start"}, {"farbmodus", "OSC"}, {"yaml", yaml}};
        const long laeufe_vorher = static_cast<long>(std::distance(fs::directory_iterator(harness.fixture_root() / "runs"), fs::directory_iterator{}));
        auto zahl = [&] { return static_cast<long>(std::distance(fs::directory_iterator(harness.fixture_root() / "runs"), fs::directory_iterator{})); };
        const auto erste = werkzeug(harness, "tc_lauf_starten", args);
        expect_equal(code(erste), "REVIEW_REQUIRED", "start asks for review: " + erste.dump());
        expect_true(erste["details"].contains("preview_id") && erste["details"].contains("ziel_sha256") && erste["details"].contains("laeuft_ab") &&
                    erste["details"].contains("zusammenfassung"), "review carries the preview");
        json nur_confirmed = args;
        nur_confirmed["confirmed"] = true;
        nur_confirmed["einmal_id"] = "einmal-start-0";
        expect_equal(code(werkzeug(harness, "tc_lauf_starten", nur_confirmed)), "REVIEW_REQUIRED", "confirmed without preview_id is a first step");
        expect_equal(code(werkzeug(harness, "tc_lauf_starten", {{"eingabe_ordner", json::array({"/etc"})}})), "PATH_NOT_ALLOWED", "path outside the roots");
        json andere = args;
        andere["name"] = "Anderer Name";
        expect_equal(code(bestaetige(harness, "tc_lauf_starten", andere, erste["details"], "einmal-start-1")), "PREVIEW_PLAN_MISMATCH", "arguments must match");
        json falsch = erste["details"];
        falsch["ziel_sha256"] = "sha256:" + std::string(64, '1');
        expect_equal(code(bestaetige(harness, "tc_lauf_starten", args, falsch, "einmal-start-1")), "PREVIEW_PLAN_MISMATCH", "hash must match");
        json ohne = args;
        ohne["preview_id"] = erste["details"]["preview_id"];
        ohne["ziel_sha256"] = erste["details"]["ziel_sha256"];
        ohne["einmal_id"] = "einmal-start-1";
        expect_equal(code(werkzeug(harness, "tc_lauf_starten", ohne)), "REVIEW_REQUIRED", "no confirmed, no start");
        modus(harness, "lesen");
        expect_equal(code(bestaetige(harness, "tc_lauf_starten", args, erste["details"], "einmal-start-1")), "READ_ONLY", "start only in write mode");
        modus(harness, "schreiben");
        expect_equal(zahl(), laeufe_vorher, "no run so far");

        const auto ok = bestaetige(harness, "tc_lauf_starten", args, erste["details"], "einmal-start-1");
        expect_equal(code(ok), "OK", "start: " + ok.dump());
        gestartet = ok["ergebnis"]["lauf"].get<std::string>();
        expect_true(ok["ergebnis"].value("herkunft_vermerkt", false), "origin recorded");
        {
            // Status und Liste nennen die Herkunft, damit die Lauf-Historie sie zeigen kann.
            const json status = harness.get_json("/api/runs/" + gestartet + "/status");
            expect_equal(status["ki_herkunft"].value("source", std::string()), "mcp", "run status carries the origin");
            expect_equal(status["ki_herkunft"]["aktionen"][0].value("aktion", std::string()), "start", "run status lists the start");
            expect_true(harness.get_json("/api/runs/fertig/status")["ki_herkunft"].is_null(), "a run without KI action has no origin");
        }
        const json provenienz = json::parse(slurp_file(harness.fixture_root() / "runs" / gestartet / "artifacts" / "pi_run_provenance.json"));
        expect_equal(provenienz.value("source", std::string()), "mcp", "run provenance carries the source");
        expect_equal(provenienz.value("preview_id", std::string()), erste["details"]["preview_id"].get<std::string>(), "run provenance carries the preview");
        expect_equal(ok["ergebnis"]["run_uid"].get<std::string>(), provenienz["run_uid"].get<std::string>(), "result names the run_uid");
        const long nach_start = zahl();
        expect_equal(nach_start, laeufe_vorher + 1, "exactly one run");
        const auto wieder = bestaetige(harness, "tc_lauf_starten", args, erste["details"], "einmal-start-1");
        expect_true(code(wieder) == "OK" && wieder["ergebnis"].value("wiederholt", false), "double delivery replays: " + wieder.dump());
        expect_equal(code(bestaetige(harness, "tc_lauf_starten", args, erste["details"], "einmal-start-2")), "PREVIEW_APPLIED", "no second start");
        expect_equal(zahl(), nach_start, "still one run");

        // Fortsetzen: geprueft wie in der Oberflaeche.
        expect_equal(code(werkzeug(harness, "tc_lauf_fortsetzen", {{"lauf", "fertig"}, {"ab_phase", "MULTIBAND"}, {"yaml", yaml}})),
                     "RESUME_PHASE_NOT_FEASIBLE", "unsupported phase is refused before any preview");
        expect_equal(code(werkzeug(harness, "tc_lauf_fortsetzen", {{"lauf", "gibt_es_nicht"}, {"ab_phase", "BGE"}})), "RUN_NOT_FOUND", "unknown run");
        const json resume = {{"lauf", "fertig"}, {"ab_phase", "BGE"}, {"yaml", yaml}};
        const auto r1 = werkzeug(harness, "tc_lauf_fortsetzen", resume);
        expect_equal(code(r1), "REVIEW_REQUIRED", "resume asks for review: " + r1.dump());
        expect_equal(harness.get_json("/api/runs/fertig/status")["status"].get<std::string>(), "completed", "nothing resumed yet");
        modus(harness, "lesen");
        expect_equal(code(bestaetige(harness, "tc_lauf_fortsetzen", resume, r1["details"], "einmal-resume-1")), "READ_ONLY", "resume only in write mode");
        modus(harness, "schreiben");
        const auto r2 = bestaetige(harness, "tc_lauf_fortsetzen", resume, r1["details"], "einmal-resume-1");
        expect_equal(code(r2), "OK", "resume: " + r2.dump());
        expect_true(r2["ergebnis"].value("herkunft_vermerkt", false), "resume origin recorded");
        const json aktionen = json::parse(slurp_file(harness.fixture_root() / "runs" / "fertig" / "artifacts" / "ki_aktionen.json"));
        expect_equal(aktionen["ki_aktionen"].back()["source"].get<std::string>(), "mcp", "resume action carries the source");
        {
            // Die Lauf-Liste nennt die Herkunft auch fuer einen Lauf ohne eigene Provenienz (ki_aktionen.json).
            const json liste = harness.get_json("/api/runs");
            bool in_liste = false;
            for (const auto& lauf : liste["items"]) {
                if (lauf.value("run_id", std::string()) != "fertig" || !lauf.contains("ki_herkunft") || !lauf["ki_herkunft"].is_object()) continue;
                const json& herkunft = lauf["ki_herkunft"];
                in_liste = herkunft.value("source", std::string()).empty() && !herkunft["aktionen"].empty() &&
                           herkunft["aktionen"].back().value("aktion", std::string()) == "resume" &&
                           herkunft["aktionen"].back().value("source", std::string()) == "mcp";
            }
            expect_true(in_liste, "run list carries the origin of the resumed run: " + liste.dump());
        }
        expect_equal(aktionen["ki_aktionen"].back()["preview_id"].get<std::string>(), r1["details"]["preview_id"].get<std::string>(), "resume action carries the preview");
        expect_true(bestaetige(harness, "tc_lauf_fortsetzen", resume, r1["details"], "einmal-resume-1")["ergebnis"].value("wiederholt", false), "resume replay");

        // Dieselbe Kennung in zwei Ordnern: Gemeint ist der Ordner, den der Status und die Karte nennen.
        fertiger_lauf(harness, "zwilling");
        harness.make_file("inputs/zwilling/frame_0001.fit", "fixture\n");
        const json zwilling = harness.post_json("/api/runs/start", {{"input_dir", (harness.fixture_root() / "inputs" / "zwilling").string()},
            {"run_id", "zwilling"}, {"color_mode", "OSC"}, {"config_yaml", yaml}, {"runs_dir", (harness.fixture_root() / "eigene").string()}});
        harness.wait_for_job(zwilling["job_id"].get<std::string>());
        fs::copy(harness.fixture_root() / "runs" / "zwilling", harness.fixture_root() / "eigene" / "zwilling", fs::copy_options::recursive | fs::copy_options::overwrite_existing);
        const json weiter = {{"lauf", "zwilling"}, {"ab_phase", "BGE"}, {"yaml", yaml}};
        const auto z1 = werkzeug(harness, "tc_lauf_fortsetzen", weiter);
        expect_equal(code(z1), "REVIEW_REQUIRED", "resume of a run whose id exists twice: " + z1.dump());
        expect_true(z1["details"]["zusammenfassung"].get<std::string>().find(zwilling["run_dir"].get<std::string>()) != std::string::npos, "the review names the directory");
        const auto z2 = bestaetige(harness, "tc_lauf_fortsetzen", weiter, z1["details"], "einmal-zwilling-1");
        expect_equal(code(z2), "OK", "resumed: " + z2.dump());
        expect_true(z2["ergebnis"]["herkunft_vermerkt"].get<bool>(), "noted");
        const json fortgesetzt = harness.wait_for_job(z2["ergebnis"]["job_id"].get<std::string>());
        expect_equal(fortgesetzt["data"]["run_dir"].get<std::string>(), zwilling["run_dir"].get<std::string>(), "exactly this run was resumed");
        expect_true(!fs::exists(harness.fixture_root() / "runs" / "zwilling" / "artifacts" / "ki_aktionen.json"), "nothing is noted in the other one");

        // Stoppen: Der Lauf hat sich seit der Vorschau geaendert.
        fertiger_lauf(harness, "ruhig");
        for (const char* werkzeug_name : {"tc_lauf_stoppen", "tc_lauf_status", "tc_lauf_config"})
            expect_equal(code(werkzeug(harness, werkzeug_name, {{"lauf", "ruh"}})), "RUN_NOT_FOUND", std::string(werkzeug_name) + ": the beginning of an id is no run");
        expect_equal(code(werkzeug(harness, "tc_lauf_fortsetzen", {{"lauf", "ruh"}, {"ab_phase", "BGE"}})), "RUN_NOT_FOUND", "resume: the beginning of an id is no run");
        expect_equal(harness.post_json("/api/ki/bezug", {{"form", "lauf:ruh"}})["_http_status"].get<long>(), 404L, "reference: the beginning of an id is no run");
        const json stop = {{"lauf", "ruhig"}};
        const auto s1 = werkzeug(harness, "tc_lauf_stoppen", stop);
        expect_equal(code(s1), "REVIEW_REQUIRED", "stop asks for review");
        // Ein fremder Lauf gleicher Kennung in einem anderen Ordner geht den Stopp nichts an.
        const pid_t fremd = runner_attrappe(argv[3], {"reconstruct", "--runs-dir", (harness.fixture_root() / "anderswo").string(), "--run-id", "ruhig"});
        const auto s2 = bestaetige(harness, "tc_lauf_stoppen", stop, s1["details"], "einmal-stop-1");
        expect_true(lief_noch(fremd), "a run of the same id elsewhere goes on");
        expect_equal(code(s2), "OK", "stop: " + s2.dump());
        expect_true(!s2["ergebnis"]["gestoppt"].get<bool>() && !s2["ergebnis"]["herkunft_vermerkt"].get<bool>(), "an idle run is not stopped: " + s2.dump());
        expect_true(!fs::exists(harness.fixture_root() / "runs" / "ruhig" / "artifacts" / "ki_aktionen.json"), "and no stop is noted");
        expect_equal(code(bestaetige(harness, "tc_lauf_stoppen", stop, s1["details"], "einmal-stop-2")), "PREVIEW_APPLIED", "stop is not repeated");
    }

    schritt("mcp: Live Editor");
    {
        const auto gesetzt = werkzeug(harness, "tc_live_editor", hell);
        expect_equal(code(gesetzt), "OK", "set: " + gesetzt.dump().substr(0, 400));
        expect_true(gesetzt.dump().find("image_base64") == std::string::npos, "no pixels in the tool result");
        expect_equal(zustand_schritte(harness, sitzung), 1L, "one step");
        {
            const json ohne = harness.get_json("/api/pi/live-image-chat/state?session_id=" + sitzung);
            expect_true(!ohne.contains("image_base64"), "state carries no image by default");
            const json mit = harness.get_json("/api/pi/live-image-chat/state?session_id=" + sitzung + "&image=1");
            expect_true(mit.value("image_base64", std::string()).size() > 100, "state with image=1 carries the preview");
            expect_true(mit.value("can_undo", false), "state with image says undo is possible");
        }
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "setzen"}, {"werte", {{"type", "brightness"}, {"params", json::object()}}}})),
                     "INVALID_ARGUMENTS", "a rejected operation is an error");
        expect_equal(zustand_schritte(harness, sitzung), 1L, "rejected operation changed nothing");
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "undo"}})), "OK", "undo");
        expect_equal(zustand_schritte(harness, sitzung), 0L, "undone");
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "redo"}})), "OK", "redo");
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", "gibt-es-nicht"}, {"operation", "undo"}})), "SESSION_NOT_FOUND", "unknown session");
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "setzen"}, {"werte", {{"type", "levels"}, {"params", {{"black", 0.03}, {"white", 1.0}, {"gamma", 0.9}}}}}})), "OK", "black point and gamma are the levels operation");
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "undo"}})), "OK", "levels step taken back");
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "befehl"}, {"befehl", "levels"}, {"werte", {{"type", "levels"}, {"params", {{"black", 2}}}}}})), "INVALID_ARGUMENTS", "dialog values are checked");
        // befehl: Die Oberflaeche fuehrt einen Befehl ihrer Liste aus. Eine unbekannte Kennung ist ein Fehler; ueber MCP gibt es ihn nicht.
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "befehl"}, {"befehl", "gibt-es-nicht"}})), "INVALID_ARGUMENTS", "unknown command");
        {
            const auto b = werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "befehl"}, {"befehl", "levels"}});
            expect_true(code(b) == "OK" ? b.dump().find("live_befehl") != std::string::npos : code(b) == "INVALID_ARGUMENTS",
                        "command request for the page, or refused outside the built-in KI: " + b.dump().substr(0, 300));
        }

        const fs::path outputs = live_dir / "outputs";
        const json exp = {{"sitzung", sitzung}, {"operation", "export"}, {"ziel", "png"}};
        const auto e1 = werkzeug(harness, "tc_live_editor", exp);
        expect_equal(code(e1), "REVIEW_REQUIRED", "export asks for review: " + e1.dump());
        expect_true(exporte(outputs).empty(), "no file before consent");
        // Das Bild aendert sich nach der Vorschau: Die Vorschau gilt nicht mehr.
        expect_equal(code(werkzeug(harness, "tc_live_editor", {{"sitzung", sitzung}, {"operation", "setzen"}, {"werte", {{"type", "contrast"}, {"params", {{"amount", 0.1}}}}}})), "OK", "second step");
        expect_equal(code(bestaetige(harness, "tc_live_editor", exp, e1["details"], "einmal-export-1")), "PREVIEW_STATE_CHANGED", "export preview is stale");
        expect_true(exporte(outputs).empty(), "stale preview wrote nothing");
        const auto e2 = werkzeug(harness, "tc_live_editor", exp);
        modus(harness, "lesen");
        expect_equal(code(bestaetige(harness, "tc_live_editor", exp, e2["details"], "einmal-export-2")), "READ_ONLY", "export only in write mode");
        modus(harness, "schreiben");
        expect_true(exporte(outputs).empty(), "mode change wrote nothing");
        const auto e3 = bestaetige(harness, "tc_live_editor", exp, e2["details"], "einmal-export-2");
        expect_equal(code(e3), "OK", "export: " + e3.dump());
        expect_true(fs::exists(e3["ergebnis"]["pfad"].get<std::string>()), "export file exists");
        const auto zeit = fs::last_write_time(e3["ergebnis"]["pfad"].get<std::string>());
        expect_true(bestaetige(harness, "tc_live_editor", exp, e2["details"], "einmal-export-2")["ergebnis"].value("wiederholt", false), "export replay");
        expect_equal(code(bestaetige(harness, "tc_live_editor", exp, e2["details"], "einmal-export-3")), "PREVIEW_APPLIED", "no second export");
        expect_true(fs::last_write_time(e3["ergebnis"]["pfad"].get<std::string>()) == zeit, "file written once");
        expect_equal(static_cast<long>(exporte(outputs).size()), 1L, "one export file");

        // Bezug live:<sitzung>:bild und :befehl: das Bild mit seinen Schritten, ein Befehl mit seinem Text.
        {
            const auto bild = harness.post_json("/api/ki/bezug", {{"form", "live:" + sitzung + ":bild"}});
            expect_equal(bild["_http_status"].get<long>(), 200L, "image reference: " + bild.dump().substr(0, 300));
            expect_equal(bild["aufgeloest"].value("art", std::string()), "live_sitzung", "image kind");
            expect_true(bild["aufgeloest"]["schritte"] == 2 && bild["aufgeloest"]["operationen"].size() == 2, "its steps: " + bild["aufgeloest"].dump());
            expect_true(bild.dump().find("image_base64") == std::string::npos, "no pixels in an image reference");
            const auto befehl = harness.post_json("/api/ki/bezug", {{"form", "live:" + sitzung + ":befehl"}, {"auswahl", "Kurven: Hilfe"}});
            expect_equal(befehl["aufgeloest"].value("art", std::string()), "live_befehl", "command kind");
            expect_equal(befehl["aufgeloest"].value("auswahl", std::string()), "Kurven: Hilfe", "the command's text");
            expect_equal(harness.post_json("/api/ki/bezug", {{"form", "live:gibt-es-nicht:bild"}})["_http_status"].get<long>(), 404L, "no such session");
        }
        // Bezug live:<sitzung>:<index>: ein Schritt der Sitzung als Stelle (Vertrag 7).
        const auto b = harness.post_json("/api/ki/bezug", {{"form", "live:" + sitzung + ":1"}});
        expect_equal(b["_http_status"].get<long>(), 200L, "live reference: " + b.dump().substr(0, 300));
        const json& a = b["aufgeloest"];
        expect_equal(a.value("art", std::string()), "live_schritt", "kind");
        expect_equal(a.value("operation", std::string()), "contrast", "the second step");
        expect_true(a["schritt"] == 2 && a["schritte"] == 2 && a["ist_letzter"] == true, "position in the session: " + a.dump());
        expect_true(a["werte"]["params"].contains("amount"), "the step's values");
        expect_true(b.dump().find("image_base64") == std::string::npos, "no pixels in a reference");
        expect_equal(harness.post_json("/api/ki/bezug", {{"form", "live:" + sitzung + ":2"}})["_http_status"].get<long>(), 404L, "no such step");
        expect_equal(harness.post_json("/api/ki/bezug", {{"form", "live:gibt-es-nicht:0"}})["_http_status"].get<long>(), 404L, "no such session");
        expect_equal(harness.post_json("/api/ki/bezug", {{"form", "live:" + sitzung + ":x"}})["_http_status"].get<long>(), 400L, "index must be a number");
        expect_equal(harness.post_json("/api/ki/bezug", {{"form", "live:" + sitzung + ":-1"}})["_http_status"].get<long>(), 400L, "index is not negative");
    }

    schritt("ki: Karten");
    {
        // Das Modell setzt selbst confirmed und eine preview_id: Es entsteht nur eine Karte.
        fertiger_lauf(harness, "karte");
        fa.plane(AnthropicStrom().werkzeug("toolu_1", "tc_lauf_stoppen",
            json({{"lauf", "karte"}, {"confirmed", true}, {"preview_id", "preview_" + std::string(32, 'a')}, {"einmal_id", "vom-modell-1"},
                  {"ziel_sha256", "sha256:x"}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Bitte bestätigen."}).ende("end_turn").antwort());
        auto alle = frage(harness, "Stoppe den Lauf karte");
        expect_equal(alle.back().value("grund", std::string()), "ende", "round ends: " + alle.back().dump());
        const auto karten = vom_typ(alle, "karte");
        expect_equal(static_cast<long>(karten.size()), 1L, "one card");
        const json karte = karten.front();
        const std::string karte_id = karte["karte_id"].get<std::string>();
        const std::string gespraech_id = vom_typ(alle, "gespraech").front()["gespraech_id"].get<std::string>();
        expect_equal(karte["werkzeug"].get<std::string>(), "tc_lauf_stoppen", "card names the tool");
        expect_true(!karte["argumente"].contains("confirmed") && !karte["argumente"].contains("preview_id"), "the model's consent is dropped");
        const std::string ergebnis_text = fa.anfragen().back().body()["messages"].back()["content"][0]["content"].dump();
        expect_true(ergebnis_text.find("wartet_auf_person") != std::string::npos, "the model learns that the person decides: " + ergebnis_text);
        const std::string pfad = "/api/ki/karten/" + karte_id;
        expect_equal(harness.get_json(pfad)["zustand"].get<std::string>(), "wartet", "card waits");
        expect_equal(harness.get_json("/api/ki/gespraeche/" + gespraech_id)["karten"].size() == 1 ? 1L : 0L, 1L, "card is kept with the conversation");

        // Ueber MCP ist die Karte nicht einloesbar.
        expect_equal(code(werkzeug(harness, "tc_lauf_stoppen", {{"lauf", "karte"}, {"preview_id", karte["preview_id"]}, {"ziel_sha256", karte["ziel_sha256"]},
                                                                {"confirmed", true}, {"einmal_id", "einmal-fremd-1"}})),
                     "NOT_FOUND", "a card is not redeemable over MCP");
        expect_equal(harness.post_json(pfad + "/anwenden", json::object())["_http_status"].get<long>(), 400L, "apply needs a one-time id");
        modus(harness, "lesen");
        const auto gesperrt = harness.post_json(pfad + "/anwenden", {{"einmal_id", "einmal-karte-1"}});
        expect_equal(gesperrt["_http_status"].get<long>(), 403L, "mode changed after the card: " + gesperrt.dump());
        modus(harness, "schreiben");
        expect_equal(harness.get_json(pfad)["zustand"].get<std::string>(), "wartet", "card still waits");
        const pid_t gemeint = runner_attrappe(argv[3], {"resume-reconstruction", "--run-dir", (harness.fixture_root() / "runs" / "karte").string()});
        const auto ok = harness.post_json(pfad + "/anwenden", {{"einmal_id", "einmal-karte-1"}});
        expect_true(!lief_noch(gemeint), "the named run was stopped: " + ok.dump());
        expect_equal(ok["_http_status"].get<long>(), 200L, "card applied: " + ok.dump());
        const auto wieder = harness.post_json(pfad + "/anwenden", {{"einmal_id", "einmal-karte-1"}});
        expect_true(wieder["_http_status"].get<long>() == 200L && wieder["ergebnis"].value("wiederholt", false), "double click replays: " + wieder.dump());
        expect_equal(harness.post_json(pfad + "/anwenden", {{"einmal_id", "einmal-karte-2"}})["_http_status"].get<long>(), 409L, "no second effect");
        expect_equal(verwirf(harness, pfad), 409L, "an applied card cannot be dismissed");
        expect_equal(harness.get_json(pfad)["zustand"].get<std::string>(), "angewendet", "card applied");
        const json aktion = json::parse(slurp_file(harness.fixture_root() / "runs" / "karte" / "artifacts" / "ki_aktionen.json"))["ki_aktionen"].back();
        expect_equal(aktion["source"].get<std::string>(), "ki", "action carries the source ki");
        expect_equal(aktion["gespraech_id"].get<std::string>(), gespraech_id, "action carries the conversation");
        bool person = false;
        const json ki_ereignisse = ereignisse(harness, "ki");
        for (const auto& e : ki_ereignisse)
            if (text(e, "akteur") == "person" && text(e, "preview_id") == karte["preview_id"].get<std::string>()) person = true;
        expect_true(person, "the person's click is in the event log");

        // Config-Karte; das Ergebnis erfaehrt das Modell mit der naechsten Nachricht.
        fa.plane(AnthropicStrom().werkzeug("toolu_2", "tc_config_vorschlag",
            json({{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "MONO"}}})}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Vorschlag liegt vor."}).ende("end_turn").antwort());
        alle = frage(harness, "Stelle auf MONO", gespraech_id);
        const json ckarte = vom_typ(alle, "karte").front();
        expect_true(ckarte["diff"].get<std::string>().find("MONO") != std::string::npos, "config card shows the diff");
        expect_equal(config(harness), yaml, "a card changes nothing");
        const auto cok = harness.post_json("/api/ki/karten/" + ckarte["karte_id"].get<std::string>() + "/anwenden", {{"einmal_id", "einmal-karte-3"}});
        expect_equal(cok["_http_status"].get<long>(), 200L, "config card applied: " + cok.dump());
        expect_true(config(harness).find("MONO") != std::string::npos, "config written by the card");
        const json r = revision(harness, cok["ergebnis"]["revision_id"].get<std::string>());
        expect_equal(r.value("source", std::string()), "ki", "revision source ki");
        expect_equal(r.value("gespraech_id", std::string()), gespraech_id, "revision carries the conversation");
        fa.plane(AnthropicStrom().text({"Gut."}).ende("end_turn").antwort());
        frage(harness, "Und jetzt?", gespraech_id);
        expect_true(fa.anfragen().back().rumpf.find("Notiz des Programms") != std::string::npos, "the model learns what the person did");

        // Verworfene Karte.
        fa.plane(AnthropicStrom().werkzeug("toolu_3", "tc_config_vorschlag",
            json({{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "OSC"}}})}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Vorschlag."}).ende("end_turn").antwort());
        alle = frage(harness, "Zurück auf OSC", gespraech_id);
        const std::string vpfad = "/api/ki/karten/" + vom_typ(alle, "karte").front()["karte_id"].get<std::string>();
        const std::string stand = config(harness);
        expect_equal(verwirf(harness, vpfad), 204L, "card dismissed");
        const auto tot = harness.post_json(vpfad + "/anwenden", {{"einmal_id", "einmal-karte-4"}});
        expect_equal(tot["_http_status"].get<long>(), 409L, "a dismissed card cannot be applied");
        expect_equal(tot["error"]["code"].get<std::string>(), "PREVIEW_DISMISSED", "dismissed code");
        expect_equal(config(harness), stand, "dismissed card wrote nothing");
        bool verworfen = false;
        const json nach_verwerfen = ereignisse(harness, "ki");
        for (const auto& e : nach_verwerfen)
            if (text(e, "akteur") == "person" && text(e, "eingabe").find("verwerfen") != std::string::npos) verworfen = true;
        expect_true(verworfen, "the dismissal is in the event log");
        expect_equal(harness.get_json("/api/ki/karten/k_" + std::string(32, '0'))["_http_status"].get<long>(), 404L, "unknown card");
    }

    schritt("ki: Bereich live_editor");
    {
        fa.plane(AnthropicStrom().werkzeug("toolu_4", "tc_status", "{}").ende("tool_use").antwort());
        fa.plane(AnthropicStrom().text({"Ok."}).ende("end_turn").antwort());
        WsClient ws(harness.port());
        ws.lies();
        ws.sende({{"typ", "frage"}, {"text", "Mach es heller"}, {"bereich", "live_editor"}, {"sitzung", sitzung}});
        const auto alle = ws.bis_fertig();
        const auto anfragen = fa.anfragen();
        const json erste = anfragen[anfragen.size() - 2].body();
        expect_equal(static_cast<long>(erste["tools"].size()), 1L, "only the live editor tool is offered");
        expect_equal(erste["tools"][0]["name"].get<std::string>(), "tc_live_editor", "tool name");
        expect_true(anfragen[anfragen.size() - 2].rumpf.find(sitzung) != std::string::npos, "the model knows the session");
        expect_equal(vom_typ(alle, "werkzeug_ergebnis").front()["code"].get<std::string>(), "UNKNOWN_TOOL", "other tools do not run in this scope");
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
