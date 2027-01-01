// Klickmodus (docs/api/ki_klick_v1_de.md): die neuen Bezugsarten, Bilder zum Ausschnitt, kurze Regeln und
// Vorschlaege als Karten. Kein echter Anbieter wird aufgerufen.

#include "ki_test_support.hpp"
#include "mcp_test_support.hpp"

#include <cstdio>
#include <filesystem>
#include <fitsio.h>
#include <thread>

namespace {

using namespace ki_test;
namespace fs = std::filesystem;

void schritt(const char* name) { std::fprintf(stderr, "[ki_klick] %s\n", name); }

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
    double belichtung = 120;
    fits_update_key(f, TDOUBLE, "EXPTIME", &belichtung, nullptr, &status);
    fits_close_file(f, &status);
    if (status) throw TestFailure("cannot write FITS fixture");
}

json bezug(const BackendHarness& h, const json& rumpf, long erwartet = 200) {
    const auto r = h.post_raw("/api/ki/bezug", rumpf.dump(), {"Content-Type: application/json"});
    json out = json::parse(r.body, nullptr, false);
    expect_equal(r.status_code, erwartet, rumpf.dump() + " -> " + r.body.substr(0, 600));
    return out;
}

std::vector<json> klick_frage(const BackendHarness& h, const std::string& text, const json& b) {
    WsClient ws(h.port());
    if (!ws.offen()) throw TestFailure("/ws/ki refused");
    ws.lies();
    ws.sende({{"typ", "frage"}, {"text", text}, {"gespraech_id", b["gespraech_id"]}, {"bezug_id", b["bezug_id"]}, {"stil", "klick"}});
    return ws.bis_fertig();
}

int laeufe(char** argv) {
    BackendHarness h(argv[1], argv[2], argv[3], argv[4]);
    h.start();
    FakeAnbieter fa;
    expect_equal(ki_put(h, "/api/ki/einstellungen", {{"modus", "schreiben"}, {"angebote", json::array({{{"kennung", "fa"}, {"umsetzung", "anthropic"},
        {"name", "Fake A"}, {"adresse", fa.adresse()}, {"modelle", json::array({"modell-a"})}, {"bilder", true}}})},
        {"wahl", {{"angebot", "fa"}, {"modell", "modell-a"}, {"effort", ""}}}})["_http_status"].get<long>(), 200L, "settings");
    expect_equal(ki_put(h, "/api/ki/key/fa", {{"key", "sk-schein-ABCDEFGH12345678"}})["zustand"].get<std::string>(), "gespeichert", "key");

    const json ereignisse = json::array({{{"ts", "2026-03-10T14:00:00Z"}, {"type", "phase_start"}, {"phase_name", "PCC"}},
        {{"ts", "2026-03-10T14:00:01Z"}, {"type", "phase_end"}, {"phase_name", "PCC"}, {"status", "ok"}, {"residual_rms", 0.4}, {"stars_matched", 7}},
        {{"ts", "2026-03-10T14:00:02Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"}, {"target", "made-up"}},
        {{"ts", "2026-03-10T14:00:06Z"}, {"type", "run_end"}, {"success", true}}});
    for (const char* lauf : {"a", "b"}) {
        h.create_run(lauf, std::vector<json>(ereignisse.begin(), ereignisse.end()), "OSC");
        const std::string r = std::string("runs/") + lauf + "/artifacts/";
        json frames = json::array(), metriken = json::array();
        for (int i = 0; i < 10; ++i) {
            frames.push_back({{"valid", i != 3}, {"frame_id", "f" + std::to_string(i)}});
            metriken.push_back({{"fwhm", i == 5 ? 9.0 : 3.0}, {"background", 100 + i}, {"star_count", 50}});
        }
        h.make_file(r + "registration_sampling.json", json({{"frames", frames}}).dump());
        h.make_file(r + "global_metrics.json", json({{"metrics", metriken}}).dump());
        h.make_file(r + "effective_config.json", json({{"expanded_yaml", std::string("pcc:\n  min_stars: 10\n  max_residual_rms: 0.25\nbge:\n  method: ") +
                                                        (lauf == std::string("a") ? "auto" : "none") + "\n"}}).dump());
        h.make_file(r + "bge.json", json({{"applied", true}}).dump());
    }
    fits(h.fixture_root() / "runs" / "a" / "outputs" / "stacked_rgb_hms.fits");

    schritt("die neuen Arten");
    {
        expect_true(h.get_json("/api/app/constants")["api_features"].dump().find("ki_klick") != std::string::npos, "capability");
        const auto k = bezug(h, {{"form", "kennwert:a:pcc:b"}})["aufgeloest"];
        expect_equal(k["werte"][0]["wert"].get<long>(), 7L, "matched stars");
        expect_equal(k["werte"][0]["grenzwert"].get<long>(), 10L, "limit from the run's config");
        expect_true(k["werte"][0]["ueberschritten"].get<bool>(), "fewer stars than wanted");
        expect_equal(k["vergleich"]["lauf"].get<std::string>(), "b", "comparison run");
        const auto alle = bezug(h, {{"form", "kennwert:a:all"}})["aufgeloest"];
        expect_true(alle["werte"].dump().find("lostShare") != std::string::npos && alle["fehlt"].dump().find("forward_drizzle.json") != std::string::npos,
                    "all values, missing files named: " + alle.dump());
        const auto f = bezug(h, {{"form", "frames:a:fwhm:6"}})["aufgeloest"];
        expect_equal(f["frame"]["fwhm"].get<double>(), 9.0, "the frame");
        expect_equal(f["kurven"]["fwhm"]["ausreisser"][0]["frame"].get<long>(), 6L, "outlier");
        expect_equal(f["verwendet"].get<long>(), 9L, "used frames");
        const auto v = bezug(h, {{"form", "vergleich:a:b"}})["aufgeloest"];
        expect_true(v["config_unterschiede"].dump().find("bge.method") != std::string::npos, "config difference: " + v.dump().substr(0, 400));
        const auto p = bezug(h, {{"form", "vorschau:bge:a"}})["aufgeloest"];
        expect_true(p["diagnose"]["applied"].get<bool>(), "preview diagnostics");
        const auto e = bezug(h, {{"form", "element:stats.card"}, {"element", {{"titel", "Sterne"}, {"hilfe", std::string(5000, 'x')}, {"wert", 7}}}},
                                 200)["aufgeloest"];
        expect_true(e["hilfe"].get<std::string>().size() < 2100 && e["angezeigt"] == "7", "element limited");
        const auto c = bezug(h, {{"form", "config:data.color_mode"}, {"lauf", "a"}})["aufgeloest"];
        expect_equal(c["lauf_kontext"]["lauf"].get<std::string>(), "a", "run context");
        const auto kal = bezug(h, {{"form", "kalibrierung:"}})["aufgeloest"];
        expect_equal(kal["art"].get<std::string>(), "kalibrierung", "calibration");
        h.make_file("lights/l1.fits", "x\n");
        fits(h.fixture_root() / "darks" / "d1.fits");
        h.make_file("config.yaml", "calibration:\n  use_dark: true\n  darks_dir: " + (h.fixture_root() / "darks").string() + "\n");
        const auto scan = h.post_json("/api/scan", {{"input_dir", (h.fixture_root() / "lights").string()}});
        for (int i = 0; i < 100 && !h.get_json("/api/scan/latest").value("has_scan", false); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const auto dark = bezug(h, {{"form", "kalibrierung:"}})["aufgeloest"];
        expect_equal(dark["dark"]["dateien"].get<long>(), 1L, "the dark folder is read: " + dark.dump().substr(0, 600));
        expect_equal(dark["dark"]["belichtung_s"]["median"].get<double>(), 120.0, "its exposure");
        expect_true(dark["dark"].contains("passend"), "matched against the lights");
        expect_equal(bezug(h, {{"form", "scan:lights"}})["aufgeloest"]["frames"].get<long>(), 12L, "scanned lights");

        bezug(h, {{"form", "kennwert:a:unsinn"}}, 400);
        bezug(h, {{"form", "kennwert:nix:pcc"}}, 404);
        bezug(h, {{"form", "element:x"}}, 400);
        bezug(h, {{"form", "ausschnitt:lauf:a:0,0,1,1:../b/artifacts/bge.json"}}, 404);
        bezug(h, {{"form", "ausschnitt:lauf:a:0.9,0,0.5,1:outputs/stacked_rgb_hms.fits"}}, 400);
    }

    schritt("Ausschnitt geht als zwei Bilder mit, die Antwort soll kurz sein");
    {
        const auto b = bezug(h, {{"form", "ausschnitt:lauf:a:0.25,0.25,0.5,0.5:outputs/stacked_rgb_hms.fits"}});
        expect_equal(static_cast<long>(fa.zahl()), 0L, "a click alone asks no model");
        fa.plane(AnthropicStrom(100).text({"Gut so."}).ende("end_turn").antwort());
        klick_frage(h, "Was kann ich verbessern?", b);
        const auto body = fa.anfragen().back().body();
        const std::string alles = body.dump();
        long bilder = 0;
        for (const auto& teil : body["messages"][0]["content"]) bilder += teil.value("type", std::string()) == "image" ? 1 : 0;
        expect_equal(bilder, 2L, "whole picture and crop");
        expect_true(body["system"].dump().find("Klickmodus") != std::string::npos, "short rules: " + alles.substr(0, 300));
    }

    schritt("Ausschnitt des Live-Editors: beide Bilder, und veraltet nach einem Schritt");
    {
        fits(h.fixture_root() / "runs" / "b" / "outputs" / "stacked_rgb_hms.fits");
        const auto sitzung = h.post_json("/api/pi/live-image-chat/create", {{"run_id", "b"}})["session_id"].get<std::string>();
        const auto b = bezug(h, {{"form", "ausschnitt:live:" + sitzung + ":0.25,0.25,0.5,0.5"}});
        fa.plane(AnthropicStrom(100).text({"Gut."}).ende("end_turn").antwort());
        klick_frage(h, "Und hier?", b);
        const auto body = fa.anfragen().back().body();
        long bilder = 0;
        for (const auto& teil : body["messages"][0]["content"]) bilder += teil.value("type", std::string()) == "image" ? 1 : 0;
        expect_equal(bilder, 2L, "whole picture and crop of the editor: " + body["messages"][0]["content"].dump().substr(0, 400));
        h.post_json("/api/pi/live-image-chat/reapply", {{"session_id", sitzung}, {"origin", "dialog"},
            {"operations", json::array({{{"type", "contrast"}, {"params", {{"amount", 0.1}}}}})}});
        const std::size_t vorher = fa.zahl();
        const auto alt = klick_frage(h, "Noch?", b);
        expect_equal(vom_typ(alt, "fehler").front().value("code", std::string()), "BEZUG_VERALTET", json(alt).dump().substr(0, 300));
        expect_equal(static_cast<long>(fa.zahl()), static_cast<long>(vorher), "no model for a stale picture");
        const auto hms = bezug(h, {{"form", "vorschau:hms:a"}})["aufgeloest"];
        expect_equal(hms["diagnose"]["target"].get<std::string>(), "made-up", "the phase end stands in: " + hms.dump().substr(0, 400));
    }

    schritt("Vorschlaege als Karten");
    {
        h.make_file("config.yaml", "data:\n  color_mode: OSC\n");
        fa.plane(AnthropicStrom(100).werkzeug("t1", "tc_config_vorschlag",
            json({{"aenderungen", json::array({{{"pfad", "data.color_mode"}, {"wert", "MONO"}, {"grund", "Test"}}})}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom(100).text({"Vorschlag liegt da."}).ende("end_turn").antwort());
        const auto karten = vom_typ(klick_frage(h, "Besser?", bezug(h, {{"form", "config:data.color_mode"}})), "karte");
        expect_equal(static_cast<long>(karten.size()), 1L, "a card");
        expect_equal(karten[0]["aenderungen"][0]["alt"].get<std::string>(), "OSC", "old value");
        expect_equal(karten[0]["aenderungen"][0]["neu"].get<std::string>(), "MONO", "new value");

        const auto sitzung = h.post_json("/api/pi/live-image-chat/create", {{"run_id", "a"}})["session_id"].get<std::string>();
        auto schritte = [&] { return h.get_json("/api/pi/live-image-chat/state?session_id=" + sitzung).value("operation_count", -1L); };
        const auto b = bezug(h, {{"form", "ausschnitt:live:" + sitzung + ":0,0,1,1"}});
        const json hell = {{"type", "brightness"}, {"params", {{"midtones", 0.1}, {"shadows", 0.0}, {"highlights", 0.0}}}};
        const json kontrast = {{"type", "contrast"}, {"params", {{"amount", 0.1}}}};
        fa.plane(AnthropicStrom(100).werkzeug("t2", "tc_live_editor",
            json({{"sitzung", sitzung}, {"operation", "setzen"}, {"werte", hell}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom(100).werkzeug("t3", "tc_live_editor",
            json({{"sitzung", sitzung}, {"operation", "vorschlagen"}, {"schritte", json::array({hell, kontrast})}}).dump()).ende("tool_use").antwort());
        fa.plane(AnthropicStrom(100).text({"Etwas heller."}).ende("end_turn").antwort());
        const auto alle = klick_frage(h, "Mach es schoener", b);
        expect_equal(schritte(), 0L, "nothing applied by the AI");
        const auto karte = vom_typ(alle, "karte");
        expect_equal(static_cast<long>(karte.size()), 1L, "one card: " + json(alle).dump().substr(0, 800));
        expect_equal(static_cast<long>(karte[0]["schritte"].size()), 2L, "the steps");
        const std::string pfad = "/api/ki/karten/" + karte[0]["karte_id"].get<std::string>();
        const auto vorschau = h.get_json(pfad + "/vorschau?edge=480");
        expect_true(vorschau.value("image_base64", std::string()).size() > 100, "preview: " + vorschau.dump().substr(0, 300));
        expect_equal(schritte(), 0L, "preview changes nothing");
        const auto ja = h.post_json(pfad + "/anwenden", {{"einmal_id", "einmal-klick-1"}});
        expect_equal(ja["_http_status"].get<long>(), 200L, "apply: " + ja.dump().substr(0, 300));
        expect_equal(schritte(), 2L, "both steps");
    }

    h.stop();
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
