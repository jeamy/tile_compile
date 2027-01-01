#include "services/ki/ki_verbrauch.hpp"

#include "time_utils.hpp"

#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>

using nlohmann::json;

namespace tile_compile::ki {

namespace {

// Ein Schloss fuer Datei und Reservierungen: Die Pruefung gegen das Budget und das
// Eintragen der Reservierung sind ein Schritt, sonst ueberschreiten zwei Gespraeche es gemeinsam.
std::mutex& schloss() {
    static std::mutex m;
    return m;
}
std::map<std::uint64_t, double>& reservierungen() {
    static std::map<std::uint64_t, double> m;
    return m;
}
std::uint64_t& naechste_kennung() {
    static std::uint64_t n = 0;
    return n;
}

std::optional<double> zahl(const json& obj, const char* feld) {
    if (!obj.is_object() || !obj.contains(feld) || !obj[feld].is_number()) return std::nullopt;
    return obj[feld].get<double>();
}

/// Die Preise fuer eine Anfrage mit `eingabe_gesamt` Tokens Eingabe, Cache eingeschlossen: die hoechste Stufe,
/// die sie erreicht, sonst die Grundpreise. Sie gelten fuer die ganze Anfrage.
const json* preise_fuer(const json& einstellungen, const std::string& modell, std::int64_t eingabe_gesamt) {
    if (!einstellungen.contains("preise") || !einstellungen["preise"].is_object()) return nullptr;
    const auto it = einstellungen["preise"].find(modell);
    if (it == einstellungen["preise"].end()) return nullptr;
    const json* gilt = &*it;
    if (it->is_object() && it->contains("stufen") && (*it)["stufen"].is_array()) {
        std::int64_t hoechste = 0;
        for (const auto& stufe : (*it)["stufen"]) {
            const std::int64_t ab = stufe.is_object() ? stufe.value("ab_eingabe_tokens", static_cast<std::int64_t>(0)) : 0;
            if (ab > hoechste && eingabe_gesamt >= ab) { hoechste = ab; gilt = &stufe; }
        }
    }
    return gilt;
}

/// Monat `JJJJ-MM` in Ortszeit aus einem UTC-Zeitstempel "JJJJ-MM-TTThh:mm:ss…Z".
std::string monat_von(const std::string& zeit) {
    std::tm tm{};
    if (zeit.size() < 19 || std::sscanf(zeit.c_str(), "%d-%d-%dT%d:%d:%d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday,
                                        &tm.tm_hour, &tm.tm_min, &tm.tm_sec) != 6)
        return "";
    tm.tm_year -= 1900;
    tm.tm_mon -= 1;
#ifdef _WIN32
    const std::time_t t = _mkgmtime(&tm);
    std::tm lokal{};
    localtime_s(&lokal, &t);
#else
    const std::time_t t = timegm(&tm);
    std::tm lokal{};
    localtime_r(&t, &lokal);
#endif
    char buf[16];
    std::strftime(buf, sizeof(buf), "%Y-%m", &lokal);
    return buf;
}

/// Was der Posten kostet, mit den Preisen fuer eine Anfrage von `eingabe_gesamt` Tokens.
std::optional<double> kosten_in_stufe(const json& einstellungen, const KiVerbrauchsPosten& p, std::int64_t eingabe_gesamt) {
    const json* preise = preise_fuer(einstellungen, p.modell, eingabe_gesamt);
    if (!preise) return std::nullopt;
    const auto eingabe = zahl(*preise, "eingabe");
    const auto ausgabe = zahl(*preise, "ausgabe");
    if (!eingabe || !ausgabe) return std::nullopt;
    // Fehlt ein Cache-Preis, gilt der Eingabepreis, in einer Stufe deren eigener.
    const double schreiben = zahl(*preise, "cache_schreiben").value_or(*eingabe);
    const double lesen = zahl(*preise, "cache_lesen").value_or(*eingabe);
    return (static_cast<double>(p.eingabe_tokens) * *eingabe + static_cast<double>(p.ausgabe_tokens) * *ausgabe +
            static_cast<double>(p.cache_schreiben_tokens) * schreiben + static_cast<double>(p.cache_lesen_tokens) * lesen) / 1e6;
}

}  // namespace

std::optional<double> kosten_von(const json& einstellungen, const KiVerbrauchsPosten& p) {
    if (p.abo) return std::nullopt;
    return kosten_in_stufe(einstellungen, p, p.eingabe_tokens + p.cache_schreiben_tokens + p.cache_lesen_tokens);
}

std::optional<double> hoechstbetrag(const json& einstellungen, const std::string& modell,
                                    std::int64_t eingabe_tokens, std::int64_t max_ausgabe_tokens) {
    KiVerbrauchsPosten p;
    p.modell = modell;
    p.ausgabe_tokens = max_ausgabe_tokens;
    std::optional<double> hoechster;
    // Die Eingabe ist nur geschaetzt: Bis zu einem Viertel darueber zaehlt auch die Stufe, die sie dann erreichte.
    // Und was in den Cache geschrieben wird, kostet meist mehr als die Eingabe selbst.
    for (const std::int64_t erreicht : {eingabe_tokens, eingabe_tokens + (eingabe_tokens + 3) / 4})
        for (const bool in_den_cache : {false, true}) {
            p.eingabe_tokens = in_den_cache ? 0 : eingabe_tokens;
            p.cache_schreiben_tokens = in_den_cache ? eingabe_tokens : 0;
            const auto kosten = kosten_in_stufe(einstellungen, p, erreicht);
            if (!kosten) return std::nullopt;
            hoechster = std::max(hoechster.value_or(0.0), *kosten);
        }
    return hoechster;
}

std::filesystem::path ki_daten_dir(const std::filesystem::path& rueckfall) {
    const char* dir = std::getenv("TILE_COMPILE_KI_DATA_DIR");
    return dir && *dir ? std::filesystem::path(dir) : rueckfall;
}

KiVerbrauch::KiVerbrauch(std::filesystem::path daten_dir) : _datei(std::move(daten_dir) / "ki_verbrauch.jsonl") {}

std::string KiVerbrauch::laufender_monat() { return monat_von(utc_now_iso()); }

double KiVerbrauch::gebucht_im_monat(const std::string& monat) const {
    double summe = 0;
    std::ifstream in(_datei);
    std::string zeile;
    while (std::getline(in, zeile)) {
        const json posten = json::parse(zeile, nullptr, false);
        if (!posten.is_object() || monat_von(posten.value("zeit", std::string())) != monat) continue;
        summe += zahl(posten, "kosten").value_or(0.0);
    }
    return summe;
}

std::uint64_t KiVerbrauch::reserviere(const json& einstellungen, double betrag) {
    std::lock_guard<std::mutex> lock(schloss());
    const auto budget = einstellungen.contains("budget") ? zahl(einstellungen["budget"], "monat_usd") : std::nullopt;
    if (budget) {
        double offen = 0;
        for (const auto& [id, wert] : reservierungen()) offen += wert;
        if (gebucht_im_monat(laufender_monat()) + offen + betrag > *budget) return 0;
    }
    const std::uint64_t id = ++naechste_kennung();
    reservierungen()[id] = betrag;
    return id;
}

void KiVerbrauch::gib_frei(std::uint64_t reservierung) {
    std::lock_guard<std::mutex> lock(schloss());
    reservierungen().erase(reservierung);
}

std::optional<double> KiVerbrauch::buche(const json& einstellungen, const KiVerbrauchsPosten& p, std::uint64_t reservierung) {
    const auto kosten = kosten_von(einstellungen, p);
    std::lock_guard<std::mutex> lock(schloss());
    std::error_code ec;
    std::filesystem::create_directories(_datei.parent_path(), ec);
    std::ofstream out(_datei, std::ios::app);
    if (out) {
        const json zeile = {{"zeit", utc_now_iso()}, {"gespraech_id", p.gespraech_id}, {"angebot", p.angebot},
                            {"modell", p.modell}, {"eingabe_tokens", p.eingabe_tokens}, {"ausgabe_tokens", p.ausgabe_tokens},
                            {"cache_schreiben_tokens", p.cache_schreiben_tokens}, {"cache_lesen_tokens", p.cache_lesen_tokens},
                            {"geschaetzt", p.geschaetzt}, {"dauer_ms", p.dauer_ms},
                            {"kosten", kosten ? json(*kosten) : json(nullptr)}, {"waehrung", "USD"}, {"grund", p.grund}};
        json mit = zeile;
        if (p.abo) mit["abo"] = true;
        out << mit.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    }
    // Erst buchen, dann freigeben: Dazwischen sieht kein anderes Gespraech das Budget zu gross.
    reservierungen().erase(reservierung);
    return kosten;
}

json KiVerbrauch::uebersicht(const json& einstellungen, const std::string& monat_eingabe) const {
    const std::string monat = monat_eingabe.empty() ? laufender_monat() : monat_eingabe;
    std::lock_guard<std::mutex> lock(schloss());
    std::map<std::string, json> je_modell;
    double summe = 0;
    bool ohne_preis = false;
    std::ifstream in(_datei);
    std::string zeile;
    while (std::getline(in, zeile)) {
        const json posten = json::parse(zeile, nullptr, false);
        if (!posten.is_object() || monat_von(posten.value("zeit", std::string())) != monat) continue;
        const std::string schluessel = posten.value("angebot", std::string()) + "\n" + posten.value("modell", std::string());
        json& eintrag = je_modell[schluessel];
        if (eintrag.is_null())
            eintrag = {{"angebot", posten.value("angebot", std::string())}, {"modell", posten.value("modell", std::string())},
                       {"runden", 0}, {"eingabe_tokens", 0}, {"ausgabe_tokens", 0}, {"cache_schreiben_tokens", 0},
                       {"cache_lesen_tokens", 0}, {"geschaetzte_runden", 0}, {"kosten", 0.0}, {"runden_ohne_preis", 0}};
        eintrag["runden"] = eintrag["runden"].get<int>() + 1;
        for (const char* feld : {"eingabe_tokens", "ausgabe_tokens", "cache_schreiben_tokens", "cache_lesen_tokens"})
            eintrag[feld] = eintrag[feld].get<std::int64_t>() + posten.value(feld, static_cast<std::int64_t>(0));
        if (posten.value("geschaetzt", false)) eintrag["geschaetzte_runden"] = eintrag["geschaetzte_runden"].get<int>() + 1;
        if (posten.value("abo", false)) eintrag["abo"] = true;
        if (const auto kosten = zahl(posten, "kosten")) {
            eintrag["kosten"] = eintrag["kosten"].get<double>() + *kosten;
            summe += *kosten;
        } else if (!posten.value("abo", false)) {
            eintrag["runden_ohne_preis"] = eintrag["runden_ohne_preis"].get<int>() + 1;
            ohne_preis = true;
        }
    }
    json modelle = json::array();
    for (auto& [schluessel, eintrag] : je_modell) modelle.push_back(std::move(eintrag));
    double offen = 0;
    for (const auto& [id, wert] : reservierungen()) offen += wert;
    const auto budget = einstellungen.contains("budget") ? zahl(einstellungen["budget"], "monat_usd") : std::nullopt;
    return {{"monat", monat}, {"waehrung", "USD"}, {"modelle", std::move(modelle)}, {"kosten", summe},
            {"runden_ohne_preis", ohne_preis}, {"budget_monat_usd", budget ? json(*budget) : json(nullptr)},
            {"reserviert", monat == laufender_monat() ? offen : 0.0}};
}

}  // namespace tile_compile::ki
