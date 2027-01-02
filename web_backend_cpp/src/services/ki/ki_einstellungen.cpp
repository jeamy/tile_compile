#include "services/ki/ki_einstellungen.hpp"

#include "services/ki/ki_konto.hpp"

#include "services/ki/ki_modus.hpp"
#include "time_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using nlohmann::json;

namespace tile_compile::ki {

namespace {

std::mutex& datei_mutex() {
    static std::mutex m;
    return m;
}

std::string klein(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return text;
}

json lies_json(const fs::path& pfad) {
    std::ifstream in(pfad);
    if (!in) return nullptr;
    return json::parse(in, nullptr, false);
}

bool kennung_gueltig(const std::string& kennung) {
    if (kennung.empty() || kennung.size() > 40) return false;
    return std::all_of(kennung.begin(), kennung.end(), [](unsigned char ch) {
        return (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_';
    });
}

json preis(double eingabe, double ausgabe, double cache_schreiben, double cache_lesen) {
    return {{"eingabe", eingabe}, {"ausgabe", ausgabe}, {"cache_schreiben", cache_schreiben}, {"cache_lesen", cache_lesen}};
}

/// Prueft die vier Preise in `roh`; was fehlt, ist null. "" oder die Verletzung.
std::string pruefe_preise(const json& roh, const std::string& stelle, json& out) {
    for (const char* feld : {"eingabe", "ausgabe", "cache_schreiben", "cache_lesen"}) {
        const json wert = roh.contains(feld) ? roh[feld] : json(nullptr);
        if (!wert.is_null() && (!wert.is_number() || wert.get<double>() < 0 || wert.get<double>() > 1e6))
            return stelle + "." + feld + " ist eine Zahl ab 0 oder leer";
        out[feld] = wert;
    }
    return "";
}

/// Preisstufen eines Modells, aufsteigend nach `ab_eingabe_tokens`. "" oder die Verletzung.
std::string pruefe_stufen(const json& roh, const std::string& stelle, json& out) {
    out = json::array();
    if (roh.is_null()) return "";
    if (!roh.is_array() || roh.size() > 10) return stelle + " ist eine Liste mit hoechstens 10 Eintraegen";
    for (const auto& eintrag : roh) {
        if (!eintrag.is_object()) return stelle + " enthaelt Objekte";
        const json ab = eintrag.contains("ab_eingabe_tokens") ? eintrag["ab_eingabe_tokens"] : json(nullptr);
        if (!ab.is_number_integer() || ab.get<std::int64_t>() < 1 || ab.get<std::int64_t>() > 1000000000)
            return stelle + ".ab_eingabe_tokens ist eine ganze Zahl ab 1";
        json stufe = {{"ab_eingabe_tokens", ab.get<std::int64_t>()}};
        if (const std::string fehler = pruefe_preise(eintrag, stelle, stufe); !fehler.empty()) return fehler;
        if (stufe["eingabe"].is_null() || stufe["ausgabe"].is_null()) return stelle + " braucht eingabe und ausgabe";
        for (const auto& vorhanden : out)
            if (vorhanden["ab_eingabe_tokens"] == stufe["ab_eingabe_tokens"]) return stelle + ": ab_eingabe_tokens ist doppelt";
        out.push_back(std::move(stufe));
    }
    std::sort(out.begin(), out.end(), [](const json& a, const json& b) {
        return a["ab_eingabe_tokens"].get<std::int64_t>() < b["ab_eingabe_tokens"].get<std::int64_t>();
    });
    return "";
}

/// Prueft ein Angebot und bringt es in die feste Form. "" oder die Verletzung.
std::string pruefe_angebot(const json& roh, bool ist_abo, json& out) {
    if (!roh.is_object()) return "angebote: Eintrag ist kein Objekt";
    const std::string kennung = roh.value("kennung", std::string());
    if (!kennung_gueltig(kennung)) return "angebote: kennung besteht aus a-z, 0-9 und _";
    // Das Angebot der Anmeldung bleibt, was es ist, auch wenn eine aeltere Oberflaeche seine Umsetzung nicht
    // kennt; sein Token geht nie an eine andere Adresse. Ein eigenes Angebot dieses Namens bleibt, was es war.
    const bool abo = kennung == "chatgpt" && (ist_abo || roh.value("umsetzung", std::string()) == "chatgpt");
    const std::string umsetzung = abo ? std::string("chatgpt") : roh.value("umsetzung", std::string());
    if (!abo && umsetzung != "anthropic" && umsetzung != "openai_kompatibel")
        return "angebote." + kennung + ": umsetzung ist anthropic oder openai_kompatibel";
    const std::string adresse = abo ? chatgpt_api_url() : roh.value("adresse", std::string());
    if (ziel_von(adresse).empty()) return "angebote." + kennung + ": adresse beginnt mit http:// oder https://";
    json modelle = json::array();
    if (roh.contains("modelle")) {
        if (!roh["modelle"].is_array()) return "angebote." + kennung + ": modelle ist eine Liste";
        for (const auto& m : roh["modelle"]) {
            if (!m.is_string() || m.get<std::string>().empty() || m.get<std::string>().size() > 200)
                return "angebote." + kennung + ": modelle enthaelt Texte";
            modelle.push_back(m);
        }
    }
    auto wahr = [&](const char* feld, bool vorgabe) {
        return roh.contains(feld) && roh[feld].is_boolean() ? roh[feld].get<bool>() : vorgabe;
    };
    std::string name = roh.value("name", kennung);
    if (name.size() > 80) name = name.substr(0, 80);
    std::string effort_feld = roh.contains("effort_feld") && roh["effort_feld"].is_string()
        ? roh["effort_feld"].get<std::string>() : std::string();
    if (effort_feld.size() > 40) return "angebote." + kennung + ": effort_feld ist zu lang";
    out = {{"kennung", kennung}, {"umsetzung", umsetzung}, {"name", name}, {"adresse", adresse},
           {"modelle", modelle},
           // Anthropic braucht immer einen Key.
           {"key_noetig", umsetzung != "openai_kompatibel" ? true : wahr("key_noetig", false)},
           {"bilder", abo || wahr("bilder", umsetzung == "anthropic")},
           {"effort_feld", effort_feld},
           {"eager_input_streaming", wahr("eager_input_streaming", true)}};
    return "";
}

std::string pruefe_zahl(const json& obj, const char* feld, int min, int max, int& out) {
    if (!obj.contains(feld)) return "";
    if (!obj[feld].is_number_integer()) return std::string("grenzen.") + feld + " ist eine ganze Zahl";
    const long long v = obj[feld].get<long long>();
    if (v < min || v > max)
        return std::string("grenzen.") + feld + " liegt zwischen " + std::to_string(min) + " und " + std::to_string(max);
    out = static_cast<int>(v);
    return "";
}

/// Bringt `roh` in die feste Form; was fehlt, kommt aus `basis`. "" oder die erste Verletzung.
std::string normalisiere(const json& roh, const json& basis, json& out) {
    if (!roh.is_object()) return "Einstellungen sind ein Objekt";
    out = basis;
    out["schema"] = "tc.ki-einstellungen.v1";
    if (roh.contains("modus")) {
        if (!roh["modus"].is_string()) return "modus ist aus, lesen oder schreiben";
        const std::string m = roh["modus"].get<std::string>();
        if (m != "aus" && m != "lesen" && m != "schreiben") return "modus ist aus, lesen oder schreiben";
        out["modus"] = m;
    }
    if (roh.contains("angebote")) {
        if (!roh["angebote"].is_array() || roh["angebote"].size() > 20) return "angebote ist eine Liste mit hoechstens 20 Eintraegen";
        json liste = json::array();
        for (const auto& eintrag : roh["angebote"]) {
            json fest;
            bool ist_abo = false;
            for (const auto& bisher : basis.value("angebote", json::array()))
                if (eintrag.is_object() && bisher.value("kennung", std::string()) == eintrag.value("kennung", std::string()))
                    ist_abo = bisher.value("umsetzung", std::string()) == "chatgpt";
            const std::string fehler = pruefe_angebot(eintrag, ist_abo, fest);
            if (!fehler.empty()) return fehler;
            for (const auto& vorhanden : liste)
                if (vorhanden["kennung"] == fest["kennung"]) return "angebote: kennung " + fest["kennung"].get<std::string>() + " ist doppelt";
            liste.push_back(std::move(fest));
        }
        out["angebote"] = std::move(liste);
    }
    if (roh.contains("wahl")) {
        if (!roh["wahl"].is_object()) return "wahl ist ein Objekt";
        for (const char* feld : {"angebot", "modell", "effort"})
            if (roh["wahl"].contains(feld)) {
                if (!roh["wahl"][feld].is_string() || roh["wahl"][feld].get<std::string>().size() > 200)
                    return std::string("wahl.") + feld + " ist ein Text";
                out["wahl"][feld] = roh["wahl"][feld];
            }
        const std::string effort = out["wahl"].value("effort", std::string());
        if (!effort.empty() && effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh" && effort != "max")
            return "wahl.effort ist leer, low, medium, high, xhigh oder max";
    }
    if (roh.contains("grenzen")) {
        if (!roh["grenzen"].is_object()) return "grenzen ist ein Objekt";
        KiGrenzen g = grenzen_aus(out);
        for (const std::string& fehler : {pruefe_zahl(roh["grenzen"], "max_runden", 1, 40, g.max_runden),
                                          pruefe_zahl(roh["grenzen"], "max_ausgabe_tokens", 1024, 64000, g.max_ausgabe_tokens),
                                          pruefe_zahl(roh["grenzen"], "zeitlimit_s", 30, 1800, g.zeitlimit_s)})
            if (!fehler.empty()) return fehler;
        out["grenzen"] = {{"max_runden", g.max_runden}, {"max_ausgabe_tokens", g.max_ausgabe_tokens}, {"zeitlimit_s", g.zeitlimit_s}};
    }
    if (roh.contains("preise")) {
        if (!roh["preise"].is_object() || roh["preise"].size() > 200) return "preise ist ein Objekt je Modell";
        json preise = json::object();
        for (auto it = roh["preise"].begin(); it != roh["preise"].end(); ++it) {
            if (!it.value().is_object()) return "preise." + it.key() + " ist ein Objekt";
            json p = json::object();
            if (const std::string fehler = pruefe_preise(it.value(), "preise." + it.key(), p); !fehler.empty()) return fehler;
            if (it.value().contains("stufen")) {
                json stufen;
                if (const std::string fehler = pruefe_stufen(it.value()["stufen"], "preise." + it.key() + ".stufen", stufen); !fehler.empty()) return fehler;
                p["stufen"] = std::move(stufen);  // auch leer: geloescht ist etwas anderes als nie gesetzt
            }
            preise[it.key()] = std::move(p);
        }
        out["preise"] = std::move(preise);
    }
    if (roh.contains("budget")) {
        if (!roh["budget"].is_object()) return "budget ist ein Objekt";
        const json wert = roh["budget"].contains("monat_usd") ? roh["budget"]["monat_usd"] : json(nullptr);
        if (!wert.is_null() && (!wert.is_number() || wert.get<double>() < 0 || wert.get<double>() > 1e6))
            return "budget.monat_usd ist eine Zahl ab 0 oder leer";
        out["budget"] = {{"monat_usd", wert}};
    }
    // Die Wahl zeigt auf ein Angebot, das es gibt: Nach dem Loeschen oder Neuanlegen eines Angebots
    // gilt sonst eine Kennung weiter, die die Seite nicht mehr anzeigt (sie zeigt dann das erste).
    if (out.contains("angebote") && out["angebote"].is_array() && !out["angebote"].empty()) {
        const std::string gewaehlt = out["wahl"].value("angebot", std::string());
        const json* treffer = nullptr;
        for (const auto& angebot : out["angebote"])
            if (angebot.value("kennung", std::string()) == gewaehlt) treffer = &angebot;
        if (!treffer) {
            treffer = &out["angebote"][0];
            out["wahl"]["angebot"] = treffer->value("kennung", std::string());
            out["wahl"]["modell"] = "";
        }
        const json modelle = treffer->value("modelle", json::array());
        if (out["wahl"].value("modell", std::string()).empty() && modelle.is_array() && !modelle.empty()) out["wahl"]["modell"] = modelle[0];
    }
    return "";
}

fs::path einstellungen_pfad() { return ki_config_dir() / "ki_einstellungen.json"; }
fs::path keys_pfad() { return ki_config_dir() / "ki_keys.json"; }

std::string env_text(const std::string& name) {
    const char* value = std::getenv(name.c_str());
    return value ? std::string(value) : std::string();
}

json lade_keys() {
    json datei = lies_json(keys_pfad());
    if (!datei.is_object() || !datei.contains("keys") || !datei["keys"].is_object())
        return {{"schema", "tc.ki-keys.v1"}, {"keys", json::object()}};
    return datei;
}

std::string key_aus_umgebung(const KiAngebot& angebot) {
    std::string key = env_text(key_variable(angebot.kennung));
    if (key.empty() && angebot.umsetzung == "anthropic") key = env_text("ANTHROPIC_API_KEY");
    return key;
}

std::string key_aus_datei(const KiAngebot& angebot) {
    const json datei = lade_keys();
    if (!datei["keys"].contains(angebot.kennung)) return "";
    const json& eintrag = datei["keys"][angebot.kennung];
    if (!eintrag.is_object()) return "";
    // Der Key gilt nur fuer das Ziel, fuer das er gesetzt wurde.
    if (eintrag.value("ziel", std::string()) != ziel_von(angebot.adresse)) return "";
    return eintrag.value("key", std::string());
}

}  // namespace

bool schreibe_atomar(const std::string& pfad, const std::string& inhalt, bool privat) {
    std::error_code ec;
    const fs::path ziel(pfad);
    fs::create_directories(ziel.parent_path(), ec);
    const fs::path temp = ziel.string() + ".tmp";
#ifndef _WIN32
    const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, privat ? 0600 : 0644);
    if (fd < 0) return false;
    if (privat) ::fchmod(fd, 0600);
    std::size_t geschrieben = 0;
    while (geschrieben < inhalt.size()) {
        const ssize_t n = ::write(fd, inhalt.data() + geschrieben, inhalt.size() - geschrieben);
        if (n <= 0) { ::close(fd); fs::remove(temp, ec); return false; }
        geschrieben += static_cast<std::size_t>(n);
    }
    ::fsync(fd);
    ::close(fd);
#else
    (void)privat;
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out << inhalt;
        if (!out) return false;
    }
#endif
    fs::rename(temp, ziel, ec);
    if (ec) { fs::remove(temp, ec); return false; }
    return true;
}

json einstellungen_vorgabe() {
    json haiku = preis(0.10, 0.50, 0.125, 0.01);
    json lang = preis(0.50, 2.50, 0.625, 0.05);
    lang["ab_eingabe_tokens"] = 100000;
    haiku["stufen"] = json::array({std::move(lang)});
    return {
        {"schema", "tc.ki-einstellungen.v1"},
        {"modus", "lesen"},
        {"angebote", json::array({{{"kennung", "anthropic"}, {"umsetzung", "anthropic"}, {"name", "Anthropic"},
                                   {"adresse", "https://api.anthropic.com"},
                                   {"modelle", json::array({"claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "claude-fable-5-2"})},
                                   {"key_noetig", true}, {"bilder", true}, {"effort_feld", ""},
                                   {"eager_input_streaming", true}}})},
        {"wahl", {{"angebot", "anthropic"}, {"modell", "claude-sonnet-5-5"}, {"effort", "medium"}}},
        {"grenzen", {{"max_runden", 12}, {"max_ausgabe_tokens", 16000}, {"zeitlimit_s", 300}}},
        {"preise", {{"claude-sonnet-5-5", preis(2.0, 10.0, 2.5, 0.1)}, {"claude-opus-5-5", preis(4.0, 20.0, 5.0, 0.2)},
                    {"claude-haiku-5-5", std::move(haiku)}, {"claude-fable-5-2", preis(8.0, 40.0, 10.0, 0.2)}}},
        {"budget", {{"monat_usd", nullptr}}}};
}

namespace {

/// Ergaenzt fehlende Cache-Preise und Stufen aus der Vorgabe, solange Eingabe- und Ausgabepreis eines Modells noch
/// die der Vorgabe sind: Wer sie nie geaendert hat, meint die Preise des Anbieters. Nur im Ergebnis, nicht in der Datei.
/// Ein leerer Cache-Preis (null) gilt als fehlend, eine leere Liste `stufen` als geloescht.
json mit_vorgabepreisen(json einstellungen) {
    const json vorgabe = einstellungen_vorgabe()["preise"];
    for (auto it = vorgabe.begin(); it != vorgabe.end(); ++it) {
        if (!einstellungen["preise"].contains(it.key())) continue;
        json& preis = einstellungen["preise"][it.key()];
        if (preis["eingabe"] != it.value()["eingabe"] || preis["ausgabe"] != it.value()["ausgabe"]) continue;
        for (const char* feld : {"cache_schreiben", "cache_lesen"})
            if (preis[feld].is_null()) preis[feld] = it.value()[feld];
        if (!preis.contains("stufen") && it.value().contains("stufen")) preis["stufen"] = it.value()["stufen"];
    }
    return einstellungen;
}

/// Wie gespeichert, ohne Ergaenzung.
json lade_gespeicherte() {
    std::lock_guard<std::mutex> lock(datei_mutex());
    const json datei = lies_json(einstellungen_pfad());
    json out;
    if (datei.is_object() && normalisiere(datei, einstellungen_vorgabe(), out).empty()) return out;
    // Eine Datei, die nur den Modus traegt oder beschaedigt ist: Vorgabe, der Modus bleibt.
    out = einstellungen_vorgabe();
    if (datei.is_object() && datei.contains("modus") && datei["modus"].is_string())
        out["modus"] = modus_name(modus_aus_text(datei["modus"].get<std::string>(), KiModus::lesen));
    return out;
}

}  // namespace

json lade_einstellungen() { return mit_vorgabepreisen(lade_gespeicherte()); }

std::string speichere_einstellungen(const json& eingabe, json& gespeichert) {
    const json basis = lade_gespeicherte();  // Ergaenztes wird nicht nebenbei mitgespeichert
    std::lock_guard<std::mutex> lock(datei_mutex());
    json neu;
    // Wer nur die vier Preise kennt (die Oberflaeche), schickt keine Stufen mit und loescht sie damit nicht.
    json ergaenzt = eingabe;
    if (ergaenzt.is_object() && ergaenzt.contains("preise") && ergaenzt["preise"].is_object())
        for (auto it = ergaenzt["preise"].begin(); it != ergaenzt["preise"].end(); ++it)
            if (it.value().is_object() && !it.value().contains("stufen") && basis["preise"].contains(it.key()) && basis["preise"][it.key()].contains("stufen"))
                it.value()["stufen"] = basis["preise"][it.key()]["stufen"];
    const std::string fehler = normalisiere(ergaenzt, basis, neu);
    if (!fehler.empty()) return fehler;
    if (!schreibe_atomar(einstellungen_pfad().string(), neu.dump(2) + "\n", false))
        return "Die Einstellungen lassen sich nicht schreiben.";
    gespeichert = mit_vorgabepreisen(std::move(neu));
    return "";
}

void ergaenze_preise(const json& neu) {
    json preise = lade_gespeicherte().value("preise", json::object());
    bool geaendert = false;
    for (auto it = neu.begin(); it != neu.end(); ++it) {
        const json alt = preise.value(it.key(), json::object());
        if (!alt.value("eingabe", json(nullptr)).is_null() || !alt.value("ausgabe", json(nullptr)).is_null()) continue;
        preise[it.key()] = it.value();
        geaendert = true;
    }
    json gespeichert;
    if (geaendert) speichere_einstellungen({{"preise", preise}}, gespeichert);
}

std::optional<KiAngebot> angebot_aus(const json& einstellungen, const std::string& kennung) {
    if (!einstellungen.contains("angebote") || !einstellungen["angebote"].is_array()) return std::nullopt;
    for (const auto& a : einstellungen["angebote"]) {
        if (a.value("kennung", std::string()) != kennung) continue;
        KiAngebot out;
        out.kennung = kennung;
        out.umsetzung = a.value("umsetzung", std::string());
        out.name = a.value("name", kennung);
        out.adresse = a.value("adresse", std::string());
        for (const auto& m : a.value("modelle", json::array())) if (m.is_string()) out.modelle.push_back(m.get<std::string>());
        out.key_noetig = a.value("key_noetig", false);
        out.bilder = a.value("bilder", false);
        out.effort_feld = a.value("effort_feld", std::string());
        out.eager_input_streaming = a.value("eager_input_streaming", true);
        return out;
    }
    return std::nullopt;
}

KiGrenzen grenzen_aus(const json& einstellungen) {
    KiGrenzen g;
    if (einstellungen.contains("grenzen") && einstellungen["grenzen"].is_object()) {
        const json& o = einstellungen["grenzen"];
        g.max_runden = o.value("max_runden", g.max_runden);
        g.max_ausgabe_tokens = o.value("max_ausgabe_tokens", g.max_ausgabe_tokens);
        g.zeitlimit_s = o.value("zeitlimit_s", g.zeitlimit_s);
    }
    return g;
}

std::string ziel_von(const std::string& adresse) {
    const std::string text = klein(adresse);
    std::string schema;
    if (text.rfind("https://", 0) == 0) schema = "https";
    else if (text.rfind("http://", 0) == 0) schema = "http";
    else return "";
    std::string rest = text.substr(schema.size() + 3);
    const auto ende = rest.find_first_of("/?#");
    if (ende != std::string::npos) rest = rest.substr(0, ende);
    // Benutzerangaben in der Adresse gibt es nicht.
    if (rest.empty() || rest.find('@') != std::string::npos) return "";
    std::string host = rest, port;
    if (rest[0] == '[') {
        const auto zu = rest.find(']');
        if (zu == std::string::npos) return "";
        host = rest.substr(0, zu + 1);
        if (zu + 1 < rest.size()) {
            if (rest[zu + 1] != ':') return "";
            port = rest.substr(zu + 2);
        }
    } else {
        const auto doppelpunkt = rest.rfind(':');
        if (doppelpunkt != std::string::npos) { host = rest.substr(0, doppelpunkt); port = rest.substr(doppelpunkt + 1); }
    }
    if (host.empty()) return "";
    if (port.empty()) port = schema == "https" ? "443" : "80";
    if (!std::all_of(port.begin(), port.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; }) || port.size() > 5) return "";
    return schema + "://" + host + ":" + port;
}

std::string host_von(const std::string& adresse) {
    const std::string ziel = ziel_von(adresse);
    if (ziel.empty()) return "";
    std::string rest = ziel.substr(ziel.find("://") + 3);
    rest = rest.substr(0, rest.rfind(':'));
    if (!rest.empty() && rest.front() == '[' && rest.back() == ']') rest = rest.substr(1, rest.size() - 2);
    return rest;
}

std::string key_variable(const std::string& kennung) {
    std::string name = kennung;
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    return "TILE_COMPILE_KI_" + name + "_KEY";
}

std::string key_zustand(const KiAngebot& angebot) {
    if (angebot.umsetzung == "chatgpt") return chatgpt_nutzbar() ? "gespeichert" : "fehlt";
    if (!key_aus_umgebung(angebot).empty()) return "umgebung";
    std::lock_guard<std::mutex> lock(datei_mutex());
    return key_aus_datei(angebot).empty() ? "fehlt" : "gespeichert";
}

std::string key_fuer(const KiAngebot& angebot) {
    if (angebot.umsetzung == "chatgpt") return chatgpt_zugang();  // der Grund ohne Token: chatgpt_zugang(&grund)
    const std::string umgebung = key_aus_umgebung(angebot);
    if (!umgebung.empty()) return umgebung;
    std::lock_guard<std::mutex> lock(datei_mutex());
    return key_aus_datei(angebot);
}

std::string setze_key(const KiAngebot& angebot, const std::string& key) {
    if (angebot.umsetzung == "chatgpt") return "Dieses Angebot nutzt die Anmeldung, keinen Key.";
    if (key.empty() || key.size() > 4096) return "Der Key ist leer oder zu lang.";
    for (unsigned char ch : key)
        if (ch < 0x21 || ch > 0x7E) return "Der Key enthaelt Leerzeichen oder Sonderzeichen.";
    const std::string ziel = ziel_von(angebot.adresse);
    if (ziel.empty()) return "Das Angebot hat keine gueltige Adresse.";
    std::lock_guard<std::mutex> lock(datei_mutex());
    json datei = lade_keys();
    datei["schema"] = "tc.ki-keys.v1";
    datei["keys"][angebot.kennung] = {{"ziel", ziel}, {"key", key}, {"gesetzt", utc_now_iso()}};
    if (!schreibe_atomar(keys_pfad().string(), datei.dump(2) + "\n", true)) return "Die Key-Datei laesst sich nicht schreiben.";
    return "";
}

void entferne_key(const std::string& kennung) {
    std::lock_guard<std::mutex> lock(datei_mutex());
    json datei = lade_keys();
    if (!datei["keys"].contains(kennung)) return;
    datei["keys"].erase(kennung);
    schreibe_atomar(keys_pfad().string(), datei.dump(2) + "\n", true);
}

json lies_konto(const std::string& name) {
    std::lock_guard<std::mutex> lock(datei_mutex());
    const json datei = lade_keys();
    if (!datei.contains("konten") || !datei["konten"].contains(name) || !datei["konten"][name].is_object()) return json::object();
    return datei["konten"][name];
}

bool schreibe_konto(const std::string& name, const json& konto) {
    std::lock_guard<std::mutex> lock(datei_mutex());
    json datei = lade_keys();
    datei["konten"][name] = konto;
    return schreibe_atomar(keys_pfad().string(), datei.dump(2) + "\n", true);
}

std::string entferne_keys(std::string text) {
    std::vector<std::string> werte;
    {
        std::lock_guard<std::mutex> lock(datei_mutex());
        const json datei = lade_keys();
        for (auto it = datei["keys"].begin(); it != datei["keys"].end(); ++it)
            if (it.value().is_object()) werte.push_back(it.value().value("key", std::string()));
        if (datei.contains("konten") && datei["konten"].is_object())
            for (const auto& konto : datei["konten"])
                for (const char* feld : {"access_token", "refresh_token", "id_token"})
                    if (konto.is_object() && konto.contains(feld) && konto[feld].is_string()) werte.push_back(konto[feld].get<std::string>());
        const json einstellungen = lies_json(einstellungen_pfad());
        if (einstellungen.is_object() && einstellungen.contains("angebote") && einstellungen["angebote"].is_array())
            for (const auto& a : einstellungen["angebote"])
                if (a.is_object()) werte.push_back(env_text(key_variable(a.value("kennung", std::string()))));
    }
    werte.push_back(env_text("ANTHROPIC_API_KEY"));
    werte.push_back(env_text("TILE_COMPILE_KI_ANTHROPIC_KEY"));
    werte.push_back(env_text("TILE_COMPILE_MCP_TOKEN"));
    for (const auto& wert : werte) {
        if (wert.size() < 6) continue;
        std::size_t pos = 0;
        while ((pos = text.find(wert, pos)) != std::string::npos) {
            text.replace(pos, wert.size(), "[entfernt]");
            pos += 10;
        }
    }
    return text;
}

}  // namespace tile_compile::ki
