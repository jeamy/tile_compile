// Preise der KI: Vorgaben, Stufen nach der Eingabe einer Anfrage, Reservierung, und dass gespeicherte
// Preise bleiben, wie sie sind (docs/api/ki_mcp_contract_de.md, 5.3 und 10.2).
#include "ki_test_support.hpp"
#include "services/ki/ki_verbrauch.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace ki_test;
using namespace tile_compile::ki;

namespace {

const json kLang = {{"ab_eingabe_tokens", 100000}, {"eingabe", 0.5}, {"ausgabe", 2.5}, {"cache_schreiben", 0.625}, {"cache_lesen", 0.05}};
const json kHaiku = {{"eingabe", 0.1}, {"ausgabe", 0.5}, {"cache_schreiben", 0.125}, {"cache_lesen", 0.01}, {"stufen", json::array({kLang})}};

double kosten(const json& preis, std::int64_t eingabe, std::int64_t schreiben, std::int64_t lesen, std::int64_t ausgabe) {
    KiVerbrauchsPosten p;
    p.modell = "m";
    p.eingabe_tokens = eingabe;
    p.cache_schreiben_tokens = schreiben;
    p.cache_lesen_tokens = lesen;
    p.ausgabe_tokens = ausgabe;
    return kosten_von({{"preise", {{"m", preis}}}}, p).value_or(-1);
}
double hoechst(const json& preis, std::int64_t eingabe, std::int64_t ausgabe) {
    return hoechstbetrag({{"preise", {{"m", preis}}}}, "m", eingabe, ausgabe).value_or(-1);
}
void gleich(double ist, double soll, const std::string& was) {
    expect_true(std::fabs(ist - soll) < 1e-9, was + ": " + std::to_string(ist) + " statt " + std::to_string(soll));
}

void rechnen() {
    // Millionenpreise: Tokens x Preis / 1e6.
    gleich(kosten(kHaiku, 1000, 2000, 3000, 400), (1000 * 0.1 + 2000 * 0.125 + 3000 * 0.01 + 400 * 0.5) / 1e6, "Grundpreise");
    gleich(kosten(kHaiku, 99999, 0, 0, 10), (99999 * 0.1 + 10 * 0.5) / 1e6, "knapp unter der Stufe");
    gleich(kosten(kHaiku, 100000, 0, 0, 10), (100000 * 0.5 + 10 * 2.5) / 1e6, "genau ab der Stufe, auch die Ausgabe");
    gleich(kosten(kHaiku, 1000, 9000, 90000, 10), (1000 * 0.5 + 9000 * 0.625 + 90000 * 0.05 + 10 * 2.5) / 1e6, "Cache-Tokens zaehlen zur Eingabe");
    json zwei = kHaiku;
    const json ganz_lang = {{"ab_eingabe_tokens", 500000}, {"eingabe", 3.0}, {"ausgabe", 4.0}};
    zwei["stufen"].insert(zwei["stufen"].begin(), ganz_lang);
    gleich(kosten(zwei, 0, 0, 600000, 0), 600000 * 3.0 / 1e6, "die hoechste erreichte Stufe, in jeder Reihenfolge, ohne Cache-Preis ihr Eingabepreis");
    const json alt = {{"eingabe", 2.0}, {"ausgabe", 10.0}, {"cache_schreiben", nullptr}, {"cache_lesen", nullptr}};
    gleich(kosten(alt, 10, 20, 30, 40), (60 * 2.0 + 40 * 10.0) / 1e6, "ohne Stufen und Cache-Preise wie bisher");
    gleich(hoechst(alt, 1000, 100), (1000 * 2.0 + 100 * 10.0) / 1e6, "Reservierung wie bisher");
    gleich(hoechst(kHaiku, 1000, 100), (1000 * 0.125 + 100 * 0.5) / 1e6, "Reservierung: die Eingabe kann in den Cache geschrieben werden");
    gleich(hoechst(kHaiku, 100000, 100), (100000 * 0.625 + 100 * 2.5) / 1e6, "Reservierung in der Stufe");
    gleich(hoechst(kHaiku, 79000, 100), (79000 * 0.125 + 100 * 0.5) / 1e6, "Reservierung weit unter der Stufe");
    gleich(hoechst(kHaiku, 90000, 100), (90000 * 0.625 + 100 * 2.5) / 1e6, "Reservierung knapp unter der Stufe: mit deren Preisen");
    json billiger = kHaiku;
    billiger["stufen"][0] = {{"ab_eingabe_tokens", 100000}, {"eingabe", 0.01}, {"ausgabe", 0.01}};
    gleich(hoechst(billiger, 90000, 100), (90000 * 0.125 + 100 * 0.5) / 1e6, "eine billigere Stufe senkt sie nicht");
    gleich(hoechst({{"eingabe", 1.0}}, 1, 1), -1, "ohne Ausgabepreis kein Betrag");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        rechnen();
        harness.start();
        const std::string pfad = "/api/ki/einstellungen";
        const json vorgabe = harness.get_json(pfad)["preise"];
        const auto cache = [&](const char* modell, double schreiben, double lesen) {
            gleich(vorgabe[modell]["cache_schreiben"].get<double>(), schreiben, std::string(modell) + " cache_schreiben");
            gleich(vorgabe[modell]["cache_lesen"].get<double>(), lesen, std::string(modell) + " cache_lesen");
        };
        cache("claude-sonnet-5-5", 2.5, 0.1);
        cache("claude-haiku-5-5", 0.125, 0.01);
        cache("claude-opus-5-5", 5.0, 0.2);
        cache("claude-fable-5-2", 10.0, 0.2);
        expect_equal(vorgabe["claude-haiku-5-5"].dump(), kHaiku.dump(), "haiku mit seiner Stufe");

        // Eine Datei von frueher: Wo die Grundpreise noch die der Vorgabe sind, kommen Cache-Preise und Stufen dazu,
        // auch fuer null; eigene Preise bleiben. Die Datei selbst bleibt, wie sie ist.
        const fs::path datei = harness.runtime_dir() / "ki_config" / "ki_einstellungen.json";
        fs::create_directories(datei.parent_path());
        const json frueher = {{"schema", "tc.ki-einstellungen.v1"}, {"modus", "lesen"},
            {"preise", {{"claude-haiku-5-5", {{"eingabe", 0.1}, {"ausgabe", 0.5}, {"cache_schreiben", nullptr}, {"cache_lesen", nullptr}}},
                        {"claude-opus-5-5", {{"eingabe", 4}, {"ausgabe", 20}, {"cache_schreiben", 7.0}, {"cache_lesen", nullptr}}},
                        {"claude-sonnet-5-5", {{"eingabe", 3.0}, {"ausgabe", 10.0}, {"cache_schreiben", nullptr}, {"cache_lesen", nullptr}}}}}};
        std::ofstream(datei) << frueher.dump(2);
        const auto preise = [&] { return harness.get_json(pfad)["preise"]; };
        expect_equal(preise()["claude-haiku-5-5"].dump(), kHaiku.dump(), "Cache-Preise und Stufe ergaenzt");
        gleich(preise()["claude-opus-5-5"]["cache_schreiben"].get<double>(), 7.0, "ein eigener Cache-Preis bleibt");
        gleich(preise()["claude-opus-5-5"]["cache_lesen"].get<double>(), 0.2, "der andere kommt dazu");
        expect_equal(preise()["claude-sonnet-5-5"].dump(), frueher["preise"]["claude-sonnet-5-5"].dump(), "ein eigener Grundpreis: nichts ergaenzt");
        expect_equal(slurp_file(datei), frueher.dump(2), "die Datei ist nicht umgeschrieben");
        expect_equal(ki_put(harness, pfad, {{"modus", "schreiben"}})["preise"]["claude-haiku-5-5"].dump(), kHaiku.dump(), "die Antwort auf PUT zeigt dasselbe");
        expect_equal(json::parse(slurp_file(datei))["preise"].dump(), frueher["preise"].dump(), "anderes speichern schreibt die Preise nicht um");
        json ohne_stufen = kHaiku;
        ohne_stufen["stufen"] = json::array();
        ki_put(harness, pfad, {{"preise", {{"claude-haiku-5-5", ohne_stufen}}}});
        expect_true(preise()["claude-haiku-5-5"]["stufen"].empty(), "geloeschte Stufen kommen nicht wieder");

        const auto setze = [&](const json& preis) { return ki_put(harness, pfad, {{"preise", {{"m", preis}}}}); };
        auto antwort = setze(kHaiku);
        expect_equal(antwort["_http_status"].get<long>(), 200L, "Stufen gespeichert: " + antwort.dump());
        expect_equal(harness.get_json(pfad)["preise"]["m"].dump(), kHaiku.dump(), "und wieder gelesen");
        // Die Oberflaeche kennt nur die vier Preise.
        json ohne = kHaiku;
        ohne.erase("stufen");
        ohne["eingabe"] = 0.2;
        antwort = setze(ohne);
        expect_equal(antwort["preise"]["m"]["stufen"].dump(), kHaiku["stufen"].dump(), "ohne das Feld bleiben die Stufen");
        gleich(antwort["preise"]["m"]["eingabe"].get<double>(), 0.2, "der Grundpreis ist neu");
        json leer = ohne;
        leer["stufen"] = json::array();
        expect_true(setze(leer)["preise"]["m"]["stufen"].empty(), "eine leere Liste loescht sie");
        const std::string stand = harness.get_json(pfad)["preise"].dump();
        const auto abgelehnt = [&](json stufen, const std::string& was) {
            json preis = ohne;
            preis["stufen"] = std::move(stufen);
            const auto r = setze(preis);
            expect_equal(r["_http_status"].get<long>(), 400L, was + ": " + r.dump());
            expect_equal(harness.get_json(pfad)["preise"].dump(), stand, was + ": nichts gespeichert");
        };
        json falsch = kLang;
        abgelehnt(json::array({kLang, kLang}), "doppelte Grenze");
        falsch["ab_eingabe_tokens"] = 0;
        abgelehnt(json::array({falsch}), "Grenze 0");
        falsch = kLang;
        falsch["ausgabe"] = nullptr;
        abgelehnt(json::array({falsch}), "Stufe ohne Ausgabepreis");
        falsch = kLang;
        falsch["cache_lesen"] = -1;
        abgelehnt(json::array({falsch}), "negativer Preis");
        abgelehnt("x", "keine Liste");
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
