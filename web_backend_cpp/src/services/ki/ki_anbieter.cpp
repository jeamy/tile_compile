#include "services/ki/ki_anbieter.hpp"

#include "services/download_manager.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

using nlohmann::json;

namespace tile_compile::ki {

namespace {

// --- Transport ----------------------------------------------------------------------------

struct Transport {
    long status{0};
    bool gesendet{false};       // false: vor dem Senden abgelehnt
    bool abbruch{false};
    bool zeitlimit{false};
    bool netzfehler{false};
    std::string fehler_rumpf;   // Rumpf einer Antwort ausserhalb 2xx, begrenzt
};

struct TransportZustand {
    CURL* curl{nullptr};
    const std::atomic<bool>* abbruch{nullptr};
    std::chrono::steady_clock::time_point frist;
    std::function<void(const char*, std::size_t)> daten;
    Transport* ergebnis{nullptr};
};

std::size_t schreibe(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
    auto* z = static_cast<TransportZustand*>(userdata);
    const std::size_t n = size * nmemb;
    long status = 0;
    curl_easy_getinfo(z->curl, CURLINFO_RESPONSE_CODE, &status);
    if (status >= 200 && status < 300) {
        z->daten(ptr, n);
    } else if (z->ergebnis->fehler_rumpf.size() < 8192) {
        z->ergebnis->fehler_rumpf.append(ptr, std::min<std::size_t>(n, 8192 - z->ergebnis->fehler_rumpf.size()));
    }
    return n;
}

int fortschritt(void* userdata, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto* z = static_cast<TransportZustand*>(userdata);
    if (z->abbruch->load()) { z->ergebnis->abbruch = true; return 1; }
    if (std::chrono::steady_clock::now() >= z->frist) { z->ergebnis->zeitlimit = true; return 1; }
    return 0;
}

Transport sende(const std::string& url, const std::vector<std::string>& kopfzeilen, const std::string& rumpf,
                const std::atomic<bool>& abbruch, std::chrono::steady_clock::time_point frist,
                std::function<void(const char*, std::size_t)> daten, bool get = false) {
    Transport ergebnis;
    CURL* curl = curl_easy_init();
    if (!curl) { ergebnis.netzfehler = true; return ergebnis; }
    TransportZustand zustand{curl, &abbruch, frist, std::move(daten), &ergebnis};
    curl_slist* liste = nullptr;
    for (const auto& zeile : kopfzeilen) liste = curl_slist_append(liste, zeile.c_str());
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    if (get) {
        curl_easy_setopt(curl, CURLOPT_HTTPGET, 1L);
    } else {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, rumpf.c_str());
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(rumpf.size()));
    }
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, liste);
    // Redirects werden nie verfolgt: Der Key geht nur an das Ziel des Angebots.
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, schreibe);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &zustand);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, fortschritt);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &zustand);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
    // 90 s ohne ein Byte gelten als Abbruch der Leitung.
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 90L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
#if (defined(_WIN32) || defined(__APPLE__)) && defined(CURLSSLOPT_NATIVE_CA)
    curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_NATIVE_CA));
#endif
    // Wo libcurl keinen brauchbaren Zertifikatsspeicher mitbringt (Pakete unter Windows und macOS),
    // gilt dasselbe Bundle wie fuer die Katalog-Downloads.
    const std::string ca_bundle = find_ca_bundle();
    if (!ca_bundle.empty()) curl_easy_setopt(curl, CURLOPT_CAINFO, ca_bundle.c_str());
    ergebnis.gesendet = true;
    const CURLcode code = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &ergebnis.status);
    if (code != CURLE_OK && !ergebnis.abbruch && !ergebnis.zeitlimit) ergebnis.netzfehler = true;
    curl_slist_free_all(liste);
    curl_easy_cleanup(curl);
    return ergebnis;
}

// --- SSE ----------------------------------------------------------------------------------

/// Zerlegt einen SSE-Strom in Ereignisse (`event:` und zusammengesetzte `data:`-Zeilen).
class SseLeser {
public:
    explicit SseLeser(std::function<void(const std::string&, const std::string&)> ereignis)
        : _ereignis(std::move(ereignis)) {}

    void fuettere(const char* daten, std::size_t n) {
        _puffer.append(daten, n);
        std::size_t start = 0;
        for (;;) {
            const std::size_t ende = _puffer.find('\n', start);
            if (ende == std::string::npos) break;
            std::string zeile = _puffer.substr(start, ende - start);
            if (!zeile.empty() && zeile.back() == '\r') zeile.pop_back();
            start = ende + 1;
            verarbeite(zeile);
        }
        _puffer.erase(0, start);
    }

private:
    void verarbeite(const std::string& zeile) {
        if (zeile.empty()) {
            if (_hat_daten) _ereignis(_name, _daten);
            _name.clear();
            _daten.clear();
            _hat_daten = false;
            return;
        }
        if (zeile[0] == ':') return;
        const auto doppelpunkt = zeile.find(':');
        const std::string feld = zeile.substr(0, doppelpunkt);
        std::string wert = doppelpunkt == std::string::npos ? "" : zeile.substr(doppelpunkt + 1);
        if (!wert.empty() && wert[0] == ' ') wert.erase(0, 1);
        if (feld == "event") _name = wert;
        else if (feld == "data") {
            if (_hat_daten) _daten.push_back('\n');
            _daten += wert;
            _hat_daten = true;
        }
    }

    std::function<void(const std::string&, const std::string&)> _ereignis;
    std::string _puffer, _name, _daten;
    bool _hat_daten{false};
};

// --- Gemeinsames ----------------------------------------------------------------------------

bool ist_loopback_host(const std::string& host) {
    return host == "localhost" || host == "::1" || host.rfind("127.", 0) == 0;
}

std::string ohne_schraegstrich(std::string adresse) {
    while (!adresse.empty() && adresse.back() == '/') adresse.pop_back();
    return adresse;
}

std::string lies_datei(const std::filesystem::path& pfad) {
    std::ifstream in(pfad, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

/// `daten_ref` ist ein Dateiname im Bildordner, nie ein Pfad.
std::string bild_daten(const KiAnfrage& anfrage, const json& teil) {
    const std::string ref = teil.value("daten_ref", std::string());
    if (ref.empty() || ref.find('/') != std::string::npos || ref.find('\\') != std::string::npos || ref.find("..") != std::string::npos)
        return "";
    return lies_datei(anfrage.bild_ordner / ref);
}

const char* meldung_fuer(const std::string& code) {
    static const std::map<std::string, const char*> texte = {
        {"KEY_FEHLT", "Für dieses Angebot ist kein Key hinterlegt."},
        {"KEY_UNGUELTIG", "Der Anbieter hat den Key abgelehnt."},
        {"MODELL_UNBEKANNT", "Der Anbieter kennt das Modell oder die Adresse nicht."},
        {"ANFRAGE_UNGUELTIG", "Der Anbieter hat die Anfrage als ungültig abgelehnt."},
        {"RATENLIMIT", "Der Anbieter begrenzt gerade die Zahl der Anfragen."},
        {"ANBIETER_UEBERLASTET", "Der Anbieter ist überlastet oder gestört."},
        {"NETZ", "Die Verbindung zum Anbieter ist nicht zustande gekommen oder abgebrochen."},
        {"UMLEITUNG", "Der Anbieter leitet auf eine andere Adresse um; Umleitungen werden nicht verfolgt."},
        {"ZIEL_UNSICHER", "Ein Key wird unverschlüsselt nur an diesen Rechner gesendet. Die Adresse braucht https."},
        {"ZEITLIMIT", "Das Zeitlimit der Nachricht ist erreicht."},
        {"ABO_LIMIT", "Die Nutzungsgrenze deines ChatGPT-Abos ist erreicht (chatgpt.com/settings/usage)."},
        {"ABO_NICHT_VERFUEGBAR", "Dieses ChatGPT-Konto kann das Abo hier nicht nutzen."},
        {"KONTO_ABGEMELDET", "Die Anmeldung bei ChatGPT gilt nicht mehr. Bitte neu anmelden."},
        {"ANTWORT_UNLESBAR", "Die Antwort des Anbieters ließ sich nicht lesen."}};
    const auto it = texte.find(code);
    return it == texte.end() ? "Unbekannter Fehler." : it->second;
}

bool wiederholbar(const std::string& code) {
    return code == "RATENLIMIT" || code == "ANBIETER_UEBERLASTET" || code == "NETZ";
}

std::string code_fuer_status(long status) {
    if (status == 401 || status == 403) return "KEY_UNGUELTIG";
    if (status == 404) return "MODELL_UNBEKANNT";
    if (status == 400 || status == 413 || status == 422) return "ANFRAGE_UNGUELTIG";
    if (status == 429) return "RATENLIMIT";
    if (status >= 500) return "ANBIETER_UEBERLASTET";
    if (status >= 300 && status < 400) return "UMLEITUNG";
    return "ANTWORT_UNLESBAR";
}

/// Zustand einer Runde, den beide Umsetzungen gleich abschliessen.
struct Runde {
    const KiAngebot& angebot;
    const std::string& key;
    const KiAnfrage& anfrage;
    const KiEreignisSenke& ereignis;
    std::size_t rumpf_bytes{0};

    std::int64_t eingabe{-1}, ausgabe{-1}, cache_schreiben{0}, cache_lesen{0};
    std::size_t ausgabe_bytes{0};
    json teile = json::array();     // Beitrag des Modells in neutraler Form
    std::string strom_fehler;       // Fehlercode aus dem Strom
    std::string strom_meldung;
    std::string grund;              // gesetzt, wenn der Strom regulaer endete
    bool abgeschlossen{false};      // message_stop bzw. [DONE] gesehen
    std::string status_code_genau;  // Fehlercode statt des aus dem HTTP-Status abgeleiteten

    std::string sauber(std::string text) const {
        // Der Key dieser Anfrage und jeder andere bekannte Key verschwinden vor dem Kuerzen.
        if (key.size() >= 4) {
            std::size_t pos = 0;
            while ((pos = text.find(key, pos)) != std::string::npos) { text.replace(pos, key.size(), "[entfernt]"); pos += 10; }
        }
        text = entferne_keys(std::move(text));
        if (text.size() > 300) {
            std::size_t cut = 300;
            while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
            text = text.substr(0, cut) + " …";
        }
        return text;
    }

    void text(const std::string& stueck) {
        if (stueck.empty()) return;
        ausgabe_bytes += stueck.size();
        if (!teile.empty() && teile.back().value("typ", std::string()) == "text")
            teile.back()["text"] = teile.back()["text"].get<std::string>() + stueck;
        else
            teile.push_back({{"typ", "text"}, {"text", stueck}});
        ereignis({{"typ", "text"}, {"text", stueck}});
    }

    void sende_verbrauch() {
        bool geschaetzt = false;
        if (eingabe < 0) { eingabe = schaetze_tokens(rumpf_bytes); geschaetzt = true; }
        if (ausgabe < 0) { ausgabe = schaetze_tokens(ausgabe_bytes); geschaetzt = true; }
        ereignis({{"typ", "verbrauch"}, {"eingabe_tokens", eingabe}, {"ausgabe_tokens", ausgabe},
                  {"cache_schreiben_tokens", cache_schreiben}, {"cache_lesen_tokens", cache_lesen},
                  {"geschaetzt", geschaetzt}});
    }

    void sende_fehler(const std::string& code, const std::string& zusatz = "") {
        std::string meldung = meldung_fuer(code);
        if (!zusatz.empty()) meldung += " (" + sauber(zusatz) + ")";
        ereignis({{"typ", "fehler"}, {"code", code}, {"meldung", meldung}, {"wiederholbar", wiederholbar(code)}});
    }

    void sende_fertig(const std::string& g) {
        ereignis({{"typ", "fertig"}, {"grund", g}, {"nachricht", {{"rolle", "modell"}, {"teile", teile}}}});
    }

    /// Schliesst die Runde nach dem Transport ab: `verbrauch`, dann `fertig` oder `fehler`.
    void schliesse(const Transport& t) {
        if (!t.gesendet || (t.status != 0 && (t.status < 200 || t.status >= 300))) {
            // Nichts gestreamt: Die Anfrage wurde nicht angenommen, es gibt keinen Verbrauch.
            eingabe = 0;
            ausgabe = 0;
        }
        if (t.abbruch) { sende_verbrauch(); sende_fertig("abbruch"); return; }
        if (t.zeitlimit) { sende_verbrauch(); sende_fehler("ZEITLIMIT"); return; }
        if (t.status != 0 && (t.status < 200 || t.status >= 300)) {
            std::string zusatz;
            const json rumpf = json::parse(t.fehler_rumpf, nullptr, false);
            if (rumpf.is_object() && rumpf.contains("error")) {
                if (rumpf["error"].is_object()) zusatz = rumpf["error"].value("message", std::string());
                else if (rumpf["error"].is_string()) zusatz = rumpf["error"].get<std::string>();
            }
            sende_verbrauch();
            sende_fehler(status_code_genau.empty() ? code_fuer_status(t.status) : status_code_genau, zusatz);
            return;
        }
        if (t.netzfehler) { sende_verbrauch(); sende_fehler("NETZ"); return; }
        if (!strom_fehler.empty()) { sende_verbrauch(); sende_fehler(strom_fehler, strom_meldung); return; }
        if (!abgeschlossen || grund.empty()) { sende_verbrauch(); sende_fehler("NETZ"); return; }
        if (grund == "werkzeuge") {
            // Erst jetzt, nach dem regulaeren Ende, werden die vollstaendigen Aufrufe gemeldet.
            for (const auto& teil : teile)
                if (teil.value("typ", std::string()) == "werkzeug_aufruf" && !teil.value("ungueltig", false))
                    ereignis({{"typ", "werkzeug_aufruf"}, {"aufruf_id", teil["aufruf_id"]},
                              {"werkzeug", teil["werkzeug"]}, {"eingabe", teil["eingabe"]}});
        }
        sende_verbrauch();
        sende_fertig(grund);
    }
};

/// Fuegt einen Aufruf an; unlesbare Argumente ergeben einen als ungueltig markierten Teil.
void fuege_aufruf_an(Runde& runde, const std::string& id, const std::string& name, const std::string& argumente) {
    json eingabe = argumente.empty() ? json::object() : json::parse(argumente, nullptr, false);
    const bool gueltig = eingabe.is_object();
    json teil = {{"typ", "werkzeug_aufruf"}, {"aufruf_id", id}, {"werkzeug", name},
                 {"eingabe", gueltig ? eingabe : json::object()}};
    if (!gueltig) teil["ungueltig"] = true;
    runde.ausgabe_bytes += argumente.size() + name.size();
    runde.teile.push_back(std::move(teil));
}

/// Vorpruefung vor dem Senden. Liefert "" oder den Fehlercode.
std::string vorpruefung(const KiAngebot& angebot, const std::string& key) {
    if (angebot.key_noetig && key.empty()) return "KEY_FEHLT";
    const std::string ziel = ziel_von(angebot.adresse);
    if (ziel.empty()) return "ANFRAGE_UNGUELTIG";
    if (!key.empty() && ziel.rfind("http://", 0) == 0 && !ist_loopback_host(host_von(angebot.adresse))) return "ZIEL_UNSICHER";
    return "";
}

std::string text_aus_inhalt(const json& inhalt) {
    std::string text;
    if (!inhalt.is_array()) return text;
    for (const auto& teil : inhalt)
        if (teil.value("typ", std::string()) == "text") text += teil.value("text", std::string());
    return text;
}

// --- anthropic --------------------------------------------------------------------------------

class AnthropicAnbieter : public KiAnbieter {
public:
    AnthropicAnbieter(KiAngebot angebot, std::string key) : _angebot(std::move(angebot)), _key(std::move(key)) {}

    void fuehre(const KiAnfrage& anfrage, const std::atomic<bool>& abbruch, const KiEreignisSenke& ereignis) override {
        Runde runde{_angebot, _key, anfrage, ereignis};
        const std::string vor = vorpruefung(_angebot, _key);
        if (!vor.empty()) {
            runde.eingabe = 0;
            runde.ausgabe = 0;
            runde.sende_verbrauch();
            runde.sende_fehler(vor);
            return;
        }
        const std::string rumpf = baue_rumpf(anfrage).dump(-1, ' ', false, json::error_handler_t::replace);
        runde.rumpf_bytes = rumpf.size();

        // Bloecke des Stroms nach ihrem Index.
        struct Block { std::string typ, id, name, json_text; json roh; };
        std::map<int, Block> bloecke;
        std::string stop_reason;

        SseLeser leser([&](const std::string& name, const std::string& daten) {
            const json e = json::parse(daten, nullptr, false);
            if (!e.is_object()) { if (runde.strom_fehler.empty()) runde.strom_fehler = "ANTWORT_UNLESBAR"; return; }
            const std::string typ = e.value("type", name);
            if (typ == "message_start") {
                const json usage = e.contains("message") && e["message"].is_object() ? e["message"].value("usage", json::object()) : json::object();
                if (usage.contains("input_tokens") && usage["input_tokens"].is_number_integer()) runde.eingabe = usage["input_tokens"].get<std::int64_t>();
                runde.cache_schreiben = usage.value("cache_creation_input_tokens", static_cast<std::int64_t>(0));
                runde.cache_lesen = usage.value("cache_read_input_tokens", static_cast<std::int64_t>(0));
            } else if (typ == "content_block_start") {
                const int index = e.value("index", 0);
                const json block = e.value("content_block", json::object());
                Block b;
                b.typ = block.value("type", std::string());
                b.id = block.value("id", std::string());
                b.name = block.value("name", std::string());
                b.roh = block;
                bloecke[index] = std::move(b);
                if (bloecke[index].typ == "text") runde.text(block.value("text", std::string()));
            } else if (typ == "content_block_delta") {
                const auto it = bloecke.find(e.value("index", 0));
                if (it == bloecke.end()) return;
                const json delta = e.value("delta", json::object());
                const std::string art = delta.value("type", std::string());
                if (art == "text_delta") runde.text(delta.value("text", std::string()));
                else if (art == "input_json_delta") it->second.json_text += delta.value("partial_json", std::string());
                else if (art == "thinking_delta")
                    it->second.roh["thinking"] = it->second.roh.value("thinking", std::string()) + delta.value("thinking", std::string());
                else if (art == "signature_delta")
                    it->second.roh["signature"] = it->second.roh.value("signature", std::string()) + delta.value("signature", std::string());
            } else if (typ == "content_block_stop") {
                const auto it = bloecke.find(e.value("index", 0));
                if (it == bloecke.end()) return;
                Block& b = it->second;
                if (b.typ == "tool_use") fuege_aufruf_an(runde, b.id, b.name, b.json_text);
                else if (b.typ == "thinking" || b.typ == "redacted_thinking")
                    runde.teile.push_back({{"typ", "anbieter_roh"}, {"umsetzung", "anthropic"}, {"modell", anfrage.modell}, {"block", b.roh}});
                bloecke.erase(it);
            } else if (typ == "message_delta") {
                const json delta = e.value("delta", json::object());
                if (delta.contains("stop_reason") && delta["stop_reason"].is_string()) stop_reason = delta["stop_reason"].get<std::string>();
                const json usage = e.value("usage", json::object());
                if (usage.contains("output_tokens") && usage["output_tokens"].is_number_integer()) runde.ausgabe = usage["output_tokens"].get<std::int64_t>();
            } else if (typ == "message_stop") {
                runde.abgeschlossen = true;
            } else if (typ == "error") {
                const json fehler = e.value("error", json::object());
                const std::string art = fehler.value("type", std::string());
                runde.strom_fehler = art == "overloaded_error" ? "ANBIETER_UEBERLASTET"
                                   : art == "rate_limit_error" ? "RATENLIMIT" : "ANTWORT_UNLESBAR";
                runde.strom_meldung = fehler.value("message", std::string());
            }
            // ping und Unbekanntes: ignorieren.
        });

        std::vector<std::string> kopf = {"content-type: application/json", "anthropic-version: 2026-10-21",
                                         "accept: text/event-stream", "x-api-key: " + _key};
        const Transport t = sende(ohne_schraegstrich(_angebot.adresse) + "/v1/messages", kopf, rumpf, abbruch, anfrage.frist,
                                  [&](const char* daten, std::size_t n) { leser.fuettere(daten, n); });

        if (stop_reason == "end_turn" || stop_reason == "stop_sequence") runde.grund = "ende";
        else if (stop_reason == "tool_use") runde.grund = "werkzeuge";
        else if (stop_reason == "max_tokens") runde.grund = "abgeschnitten";
        else if (stop_reason == "refusal") runde.grund = "abgelehnt";
        else if (runde.abgeschlossen && runde.strom_fehler.empty()) runde.strom_fehler = "ANTWORT_UNLESBAR";  // auch pause_turn
        runde.schliesse(t);
    }

private:
    json baue_rumpf(const KiAnfrage& a) const {
        json messages = json::array();
        for (const auto& nachricht : a.verlauf) {
            const std::string rolle = nachricht.value("rolle", std::string());
            json content = json::array();
            for (const auto& teil : nachricht.value("teile", json::array())) {
                const std::string typ = teil.value("typ", std::string());
                if (typ == "text") {
                    if (!teil.value("text", std::string()).empty()) content.push_back({{"type", "text"}, {"text", teil["text"]}});
                } else if (typ == "bild") {
                    const std::string daten = bild_daten(a, teil);
                    if (!daten.empty())
                        content.push_back({{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", teil.value("medientyp", "image/jpeg")},
                                                                         {"data", base64_kodiert(daten)}}}});
                } else if (typ == "werkzeug_aufruf") {
                    content.push_back({{"type", "tool_use"}, {"id", teil.value("aufruf_id", std::string())},
                                       {"name", teil.value("werkzeug", std::string())}, {"input", teil.value("eingabe", json::object())}});
                } else if (typ == "werkzeug_ergebnis") {
                    json inhalt = json::array();
                    for (const auto& stueck : teil.value("inhalt", json::array())) {
                        if (stueck.value("typ", std::string()) == "text") inhalt.push_back({{"type", "text"}, {"text", stueck.value("text", std::string())}});
                        else if (stueck.value("typ", std::string()) == "bild") {
                            const std::string daten = bild_daten(a, stueck);
                            if (!daten.empty())
                                inhalt.push_back({{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", stueck.value("medientyp", "image/jpeg")},
                                                                                {"data", base64_kodiert(daten)}}}});
                        }
                    }
                    json block = {{"type", "tool_result"}, {"tool_use_id", teil.value("aufruf_id", std::string())}, {"content", inhalt}};
                    if (!teil.value("ok", true)) block["is_error"] = true;
                    content.push_back(std::move(block));
                } else if (typ == "anbieter_roh") {
                    // Nur an dieselbe Umsetzung und dasselbe Modell zurueck.
                    if (teil.value("umsetzung", std::string()) == "anthropic" && teil.value("modell", std::string()) == a.modell)
                        content.push_back(teil.value("block", json::object()));
                }
            }
            if (content.empty()) continue;
            messages.push_back({{"role", rolle == "modell" ? "assistant" : "user"}, {"content", std::move(content)}});
        }
        json rumpf = {{"model", a.modell}, {"max_tokens", a.max_ausgabe_tokens}, {"stream", true},
                      {"messages", std::move(messages)}, {"cache_control", {{"type", "ephemeral"}}}};
        if (!a.systemregeln.empty()) rumpf["system"] = a.systemregeln;
        if (!a.effort.empty()) rumpf["output_config"] = {{"effort", a.effort}};
        if (a.werkzeuge.is_array() && !a.werkzeuge.empty()) {
            json tools = json::array();
            for (const auto& w : a.werkzeuge) {
                json tool = {{"name", w.value("name", std::string())}, {"description", w.value("beschreibung", std::string())},
                             {"input_schema", w.value("eingabe_schema", json::object())}};
                if (_angebot.eager_input_streaming) tool["eager_input_streaming"] = true;
                tools.push_back(std::move(tool));
            }
            rumpf["tools"] = std::move(tools);
        }
        return rumpf;
    }

    KiAngebot _angebot;
    std::string _key;
};

// --- openai_kompatibel --------------------------------------------------------------------------

class OpenAiAnbieter : public KiAnbieter {
public:
    OpenAiAnbieter(KiAngebot angebot, std::string key) : _angebot(std::move(angebot)), _key(std::move(key)) {}

    void fuehre(const KiAnfrage& anfrage, const std::atomic<bool>& abbruch, const KiEreignisSenke& ereignis) override {
        Runde runde{_angebot, _key, anfrage, ereignis};
        const std::string vor = vorpruefung(_angebot, _key);
        if (!vor.empty()) {
            runde.eingabe = 0;
            runde.ausgabe = 0;
            runde.sende_verbrauch();
            runde.sende_fehler(vor);
            return;
        }
        const std::string rumpf = baue_rumpf(anfrage).dump(-1, ' ', false, json::error_handler_t::replace);
        runde.rumpf_bytes = rumpf.size();

        struct Aufruf { std::string id, name, argumente; };
        std::map<int, Aufruf> aufrufe;
        std::string finish_reason;

        SseLeser leser([&](const std::string&, const std::string& daten) {
            if (daten == "[DONE]") { runde.abgeschlossen = true; return; }
            const json e = json::parse(daten, nullptr, false);
            if (!e.is_object()) { if (runde.strom_fehler.empty()) runde.strom_fehler = "ANTWORT_UNLESBAR"; return; }
            if (e.contains("error")) {
                runde.strom_fehler = "ANTWORT_UNLESBAR";
                if (e["error"].is_object()) runde.strom_meldung = e["error"].value("message", std::string());
                return;
            }
            if (e.contains("usage") && e["usage"].is_object()) {
                const json& u = e["usage"];
                if (u.contains("prompt_tokens") && u["prompt_tokens"].is_number_integer()) runde.eingabe = u["prompt_tokens"].get<std::int64_t>();
                if (u.contains("completion_tokens") && u["completion_tokens"].is_number_integer()) runde.ausgabe = u["completion_tokens"].get<std::int64_t>();
            }
            if (!e.contains("choices") || !e["choices"].is_array() || e["choices"].empty()) return;
            const json& wahl = e["choices"][0];
            if (wahl.contains("finish_reason") && wahl["finish_reason"].is_string()) finish_reason = wahl["finish_reason"].get<std::string>();
            const json delta = wahl.value("delta", json::object());
            if (delta.contains("content") && delta["content"].is_string()) runde.text(delta["content"].get<std::string>());
            if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
                for (const auto& stueck : delta["tool_calls"]) {
                    Aufruf& a = aufrufe[stueck.value("index", 0)];
                    if (stueck.contains("id") && stueck["id"].is_string()) a.id = stueck["id"].get<std::string>();
                    const json funktion = stueck.value("function", json::object());
                    if (funktion.contains("name") && funktion["name"].is_string()) a.name += funktion["name"].get<std::string>();
                    if (funktion.contains("arguments") && funktion["arguments"].is_string()) a.argumente += funktion["arguments"].get<std::string>();
                }
            }
        });

        std::vector<std::string> kopf = {"content-type: application/json", "accept: text/event-stream"};
        if (!_key.empty()) kopf.push_back("authorization: Bearer " + _key);
        const Transport t = sende(ohne_schraegstrich(_angebot.adresse) + "/chat/completions", kopf, rumpf, abbruch, anfrage.frist,
                                  [&](const char* daten, std::size_t n) { leser.fuettere(daten, n); });

        if (finish_reason == "stop") runde.grund = "ende";
        else if (finish_reason == "tool_calls") runde.grund = "werkzeuge";
        else if (finish_reason == "length") runde.grund = "abgeschnitten";
        else if (finish_reason == "content_filter") runde.grund = "abgelehnt";
        else if (runde.abgeschlossen && runde.strom_fehler.empty()) runde.strom_fehler = "ANTWORT_UNLESBAR";
        // Manche Server senden kein [DONE]; ein gemeldeter Grund genuegt als regulaeres Ende.
        if (!runde.grund.empty() && !t.netzfehler) runde.abgeschlossen = true;
        if (runde.grund == "werkzeuge") {
            int n = 0;
            for (auto& [index, a] : aufrufe)
                fuege_aufruf_an(runde, a.id.empty() ? "call_" + std::to_string(++n) : a.id, a.name, a.argumente);
        }
        runde.schliesse(t);
    }

private:
    json baue_rumpf(const KiAnfrage& a) const {
        json messages = json::array();
        if (!a.systemregeln.empty()) messages.push_back({{"role", "system"}, {"content", a.systemregeln}});
        auto bild_teil = [&](const json& teil) -> json {
            const std::string daten = _angebot.bilder ? bild_daten(a, teil) : std::string();
            if (daten.empty()) return nullptr;
            return {{"type", "image_url"}, {"image_url", {{"url", "data:" + teil.value("medientyp", std::string("image/jpeg")) + ";base64," + base64_kodiert(daten)}}}};
        };
        for (const auto& nachricht : a.verlauf) {
            const std::string rolle = nachricht.value("rolle", std::string());
            const json teile = nachricht.value("teile", json::array());
            if (rolle == "person") {
                json content = json::array();
                for (const auto& teil : teile) {
                    if (teil.value("typ", std::string()) == "text") content.push_back({{"type", "text"}, {"text", teil.value("text", std::string())}});
                    else if (teil.value("typ", std::string()) == "bild") { json b = bild_teil(teil); if (!b.is_null()) content.push_back(std::move(b)); }
                }
                if (!content.empty()) messages.push_back({{"role", "user"}, {"content", std::move(content)}});
            } else if (rolle == "modell") {
                json m = {{"role", "assistant"}};
                std::string text;
                json calls = json::array();
                for (const auto& teil : teile) {
                    if (teil.value("typ", std::string()) == "text") text += teil.value("text", std::string());
                    else if (teil.value("typ", std::string()) == "werkzeug_aufruf")
                        calls.push_back({{"id", teil.value("aufruf_id", std::string())}, {"type", "function"},
                                         {"function", {{"name", teil.value("werkzeug", std::string())},
                                                       {"arguments", teil.value("eingabe", json::object()).dump()}}}});
                }
                if (text.empty() && calls.empty()) continue;
                m["content"] = text.empty() ? json(nullptr) : json(text);
                if (!calls.empty()) m["tool_calls"] = std::move(calls);
                messages.push_back(std::move(m));
            } else if (rolle == "werkzeug") {
                json bilder = json::array();
                for (const auto& teil : teile) {
                    if (teil.value("typ", std::string()) != "werkzeug_ergebnis") continue;
                    messages.push_back({{"role", "tool"}, {"tool_call_id", teil.value("aufruf_id", std::string())},
                                        {"content", text_aus_inhalt(teil.value("inhalt", json::array()))}});
                    for (const auto& stueck : teil.value("inhalt", json::array()))
                        if (stueck.value("typ", std::string()) == "bild") { json b = bild_teil(stueck); if (!b.is_null()) bilder.push_back(std::move(b)); }
                }
                // Bilder kennt die Rolle `tool` nicht; sie folgen als Nachricht der Person.
                if (!bilder.empty()) messages.push_back({{"role", "user"}, {"content", std::move(bilder)}});
            }
        }
        json rumpf = {{"model", a.modell}, {"max_tokens", a.max_ausgabe_tokens}, {"stream", true},
                      {"stream_options", {{"include_usage", true}}}, {"messages", std::move(messages)}};
        if (!a.effort.empty() && !_angebot.effort_feld.empty()) rumpf[_angebot.effort_feld] = a.effort;
        if (a.werkzeuge.is_array() && !a.werkzeuge.empty()) {
            json tools = json::array();
            for (const auto& w : a.werkzeuge)
                tools.push_back({{"type", "function"}, {"function", {{"name", w.value("name", std::string())},
                                                                     {"description", w.value("beschreibung", std::string())},
                                                                     {"parameters", w.value("eingabe_schema", json::object())}}}});
            rumpf["tools"] = std::move(tools);
        }
        return rumpf;
    }

    KiAngebot _angebot;
    std::string _key;
};

// --- chatgpt: Responses API ueber das Abo --------------------------------------------------------

/// Die Fehlercodes des Abos (errors-and-recovery) auf die eigenen.
std::string abo_code(const std::string& code) {
    if (code == "subscription_sharing_usage_limit_exceeded") return "ABO_LIMIT";
    if (code == "subscription_sharing_user_not_eligible") return "ABO_NICHT_VERFUEGBAR";
    if (code == "subscription_sharing_invalid_user") return "KONTO_ABGEMELDET";
    if (code == "subscription_sharing_usage_unavailable" || code == "subscription_sharing_user_unavailable") return "ANBIETER_UEBERLASTET";
    if (code == "subscription_sharing_unsupported_capability") return "ANFRAGE_UNGUELTIG";
    return "";
}

const char* const kNamensraum = "tc";

class ChatGptAnbieter : public KiAnbieter {
public:
    ChatGptAnbieter(KiAngebot angebot, std::string token) : _angebot(std::move(angebot)), _token(std::move(token)) {}

    void fuehre(const KiAnfrage& anfrage, const std::atomic<bool>& abbruch, const KiEreignisSenke& ereignis) override {
        Runde runde{_angebot, _token, anfrage, ereignis};
        const std::string vor = _token.empty() ? std::string("KONTO_ABGEMELDET") : vorpruefung(_angebot, _token);
        if (!vor.empty()) {
            runde.eingabe = 0;
            runde.ausgabe = 0;
            runde.sende_verbrauch();
            runde.sende_fehler(vor);
            return;
        }
        const std::string rumpf = baue_rumpf(anfrage).dump(-1, ' ', false, json::error_handler_t::replace);
        runde.rumpf_bytes = rumpf.size();
        bool aufruf = false, abgelehnt = false;

        auto verbrauch = [&](const json& antwort) {
            const json u = antwort.value("usage", json::object());
            if (!u.is_object()) return;
            const json details = u.value("input_tokens_details", json::object());
            if (details.is_object()) runde.cache_lesen = details.value("cached_tokens", static_cast<std::int64_t>(0));
            if (u.contains("input_tokens") && u["input_tokens"].is_number_integer())
                runde.eingabe = u["input_tokens"].get<std::int64_t>() - runde.cache_lesen;
            if (u.contains("output_tokens") && u["output_tokens"].is_number_integer()) runde.ausgabe = u["output_tokens"].get<std::int64_t>();
        };
        auto gescheitert = [&](const json& fehler) {
            const std::string code = abo_code(fehler.value("code", std::string()));
            runde.strom_fehler = code.empty() ? "ANTWORT_UNLESBAR" : code;
            runde.strom_meldung = fehler.value("message", std::string());
        };
        SseLeser leser([&](const std::string& name, const std::string& daten) {
            if (daten == "[DONE]") return;
            const json e = json::parse(daten, nullptr, false);
            if (!e.is_object()) { if (runde.strom_fehler.empty()) runde.strom_fehler = "ANTWORT_UNLESBAR"; return; }
            const std::string typ = e.value("type", name);
            if (typ == "response.output_text.delta") {
                runde.text(e.value("delta", std::string()));
            } else if (typ == "response.refusal.delta") {
                abgelehnt = true;
                runde.text(e.value("delta", std::string()));
            } else if (typ == "response.output_item.done") {
                const json item = e.value("item", json::object());
                const std::string art = item.value("type", std::string());
                if (art == "function_call") {
                    aufruf = true;
                    fuege_aufruf_an(runde, item.value("call_id", std::string()), item.value("name", std::string()), item.value("arguments", std::string()));
                } else if (art == "reasoning") {
                    // Ohne Speicherung beim Anbieter gehen die Denkschritte mit dem Verlauf zurueck.
                    runde.teile.push_back({{"typ", "anbieter_roh"}, {"umsetzung", "chatgpt"}, {"modell", anfrage.modell}, {"block", item}});
                }
            } else if (typ == "response.completed") {
                verbrauch(e.value("response", json::object()));
                runde.grund = aufruf ? "werkzeuge" : abgelehnt ? "abgelehnt" : "ende";
                runde.abgeschlossen = true;
            } else if (typ == "response.incomplete") {
                const json antwort = e.value("response", json::object());
                verbrauch(antwort);
                const json warum = antwort.value("incomplete_details", json::object());
                runde.grund = warum.is_object() && warum.value("reason", std::string()) == "content_filter" ? "abgelehnt" : "abgeschnitten";
                runde.abgeschlossen = true;
            } else if (typ == "response.failed") {
                const json antwort = e.value("response", json::object());
                verbrauch(antwort);
                const json fehler = antwort.value("error", json::object());
                gescheitert(fehler.is_object() ? fehler : json::object());
            } else if (typ == "error") {
                gescheitert(e.contains("error") && e["error"].is_object() ? e["error"] : e);
            }
        });

        const std::vector<std::string> kopf = {"content-type: application/json", "accept: text/event-stream", "authorization: Bearer " + _token};
        Transport t = sende(ohne_schraegstrich(_angebot.adresse) + "/responses", kopf, rumpf, abbruch, anfrage.frist,
                            [&](const char* daten, std::size_t n) { leser.fuettere(daten, n); });
        if (t.status != 0 && (t.status < 200 || t.status >= 300)) {
            // Vor dem Strom: { error: { code } } oder nur { detail }.
            const json fehler = json::parse(t.fehler_rumpf, nullptr, false);
            if (fehler.is_object() && fehler.contains("error") && fehler["error"].is_object())
                runde.status_code_genau = abo_code(fehler["error"].value("code", std::string()));
            else if (fehler.is_object() && fehler.contains("detail") && fehler["detail"].is_string())
                t.fehler_rumpf = json({{"error", {{"message", fehler["detail"]}}}}).dump();
            if (runde.status_code_genau.empty() && t.status == 401) runde.status_code_genau = "KONTO_ABGEMELDET";
            if (runde.status_code_genau.empty() && t.status == 403) runde.status_code_genau = "ABO_NICHT_VERFUEGBAR";
        }
        runde.schliesse(t);
    }

private:
    json baue_rumpf(const KiAnfrage& a) const {
        json input = json::array();
        auto bild_teil = [&](const json& teil) -> json {
            const std::string daten = bild_daten(a, teil);
            if (daten.empty()) return nullptr;
            return {{"type", "input_image"}, {"image_url", "data:" + teil.value("medientyp", std::string("image/jpeg")) + ";base64," + base64_kodiert(daten)}};
        };
        for (const auto& nachricht : a.verlauf) {
            const std::string rolle = nachricht.value("rolle", std::string());
            const json teile = nachricht.value("teile", json::array());
            if (rolle == "person") {
                json content = json::array();
                for (const auto& teil : teile) {
                    if (teil.value("typ", std::string()) == "text") content.push_back({{"type", "input_text"}, {"text", teil.value("text", std::string())}});
                    else if (teil.value("typ", std::string()) == "bild") { json b = bild_teil(teil); if (!b.is_null()) content.push_back(std::move(b)); }
                }
                if (!content.empty()) input.push_back({{"role", "user"}, {"content", std::move(content)}});
            } else if (rolle == "modell") {
                for (const auto& teil : teile) {
                    const std::string typ = teil.value("typ", std::string());
                    if (typ == "text" && !teil.value("text", std::string()).empty())
                        input.push_back({{"role", "assistant"}, {"content", json::array({{{"type", "output_text"}, {"text", teil["text"]}}})}});
                    else if (typ == "werkzeug_aufruf")
                        input.push_back({{"type", "function_call"}, {"call_id", teil.value("aufruf_id", std::string())}, {"namespace", kNamensraum},
                                         {"name", teil.value("werkzeug", std::string())}, {"arguments", teil.value("eingabe", json::object()).dump()}});
                    else if (typ == "anbieter_roh" && teil.value("umsetzung", std::string()) == "chatgpt" && teil.value("modell", std::string()) == a.modell)
                        input.push_back(teil.value("block", json::object()));
                }
            } else if (rolle == "werkzeug") {
                json bilder = json::array();
                for (const auto& teil : teile) {
                    if (teil.value("typ", std::string()) != "werkzeug_ergebnis") continue;
                    input.push_back({{"type", "function_call_output"}, {"call_id", teil.value("aufruf_id", std::string())},
                                     {"output", text_aus_inhalt(teil.value("inhalt", json::array()))}});
                    for (const auto& stueck : teil.value("inhalt", json::array()))
                        if (stueck.value("typ", std::string()) == "bild") { json b = bild_teil(stueck); if (!b.is_null()) bilder.push_back(std::move(b)); }
                }
                if (!bilder.empty()) input.push_back({{"role", "user"}, {"content", std::move(bilder)}});
            }
        }
        // Kein max_output_tokens, temperature und Aehnliches: Dieser Weg lehnt sie ab (preview-limitations).
        json rumpf = {{"model", a.modell}, {"input", std::move(input)}, {"store", false}, {"stream", true}};
        if (!a.systemregeln.empty()) rumpf["instructions"] = a.systemregeln;
        if (!a.effort.empty()) rumpf["reasoning"] = {{"effort", a.effort == "max" ? std::string("xhigh") : a.effort}};
        if (a.werkzeuge.is_array() && !a.werkzeuge.empty()) {
            // Werkzeuge stehen in einem Namensraum.
            json tools = json::array();
            for (const auto& w : a.werkzeuge)
                tools.push_back({{"type", "function"}, {"name", w.value("name", std::string())}, {"description", w.value("beschreibung", std::string())},
                                 {"parameters", w.value("eingabe_schema", json::object())}, {"strict", false}});
            rumpf["tools"] = json::array({{{"type", "namespace"}, {"name", kNamensraum}, {"description", "Werkzeuge von tile_compile."},
                                           {"tools", std::move(tools)}}});
        }
        return rumpf;
    }

    KiAngebot _angebot;
    std::string _token;
};

}  // namespace

HttpAntwort http_anfrage(const std::string& methode, const std::string& url, const std::vector<std::string>& kopf,
                         const std::string& rumpf) {
    HttpAntwort out;
    const std::string ziel = ziel_von(url);
    if (ziel.empty() || (ziel.rfind("http://", 0) == 0 && !ist_loopback_host(host_von(url)))) return out;
    std::string daten;
    const std::atomic<bool> abbruch{false};
    const Transport t = sende(url, kopf, rumpf, abbruch, std::chrono::steady_clock::now() + std::chrono::seconds(30),
                              [&](const char* d, std::size_t n) { if (daten.size() < (4u << 20)) daten.append(d, n); }, methode == "GET");
    if (t.netzfehler || t.zeitlimit) return out;
    out.status = t.status;
    out.rumpf = t.status >= 200 && t.status < 300 ? std::move(daten) : t.fehler_rumpf;
    return out;
}

std::int64_t schaetze_tokens(std::size_t bytes) { return static_cast<std::int64_t>((bytes + 2) / 3); }

std::int64_t schaetze_eingabe(const KiAnfrage& a) {
    std::size_t bytes = a.systemregeln.size() + a.werkzeuge.dump(-1, ' ', false, json::error_handler_t::replace).size() +
                        a.verlauf.dump(-1, ' ', false, json::error_handler_t::replace).size();
    std::int64_t tokens = schaetze_tokens(bytes);
    // Je Bild breite × hoehe / 750, aufgerundet.
    std::function<void(const json&)> zaehle = [&](const json& knoten) {
        if (knoten.is_object()) {
            if (knoten.value("typ", std::string()) == "bild")
                tokens += (static_cast<std::int64_t>(knoten.value("breite", 0)) * knoten.value("hoehe", 0) + 749) / 750;
            for (const auto& kind : knoten) zaehle(kind);
        } else if (knoten.is_array()) {
            for (const auto& kind : knoten) zaehle(kind);
        }
    };
    zaehle(a.verlauf);
    return tokens;
}

std::string base64_kodiert(const std::string& bytes) {
    static const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const unsigned b0 = static_cast<unsigned char>(bytes[i]);
        const unsigned b1 = i + 1 < bytes.size() ? static_cast<unsigned char>(bytes[i + 1]) : 0;
        const unsigned b2 = i + 2 < bytes.size() ? static_cast<unsigned char>(bytes[i + 2]) : 0;
        out.push_back(alphabet[b0 >> 2]);
        out.push_back(alphabet[((b0 & 3) << 4) | (b1 >> 4)]);
        out.push_back(i + 1 < bytes.size() ? alphabet[((b1 & 15) << 2) | (b2 >> 6)] : '=');
        out.push_back(i + 2 < bytes.size() ? alphabet[b2 & 63] : '=');
    }
    return out;
}

json hole_modelle(const KiAngebot& angebot, const std::string& key) {
    auto fehler = [](const std::string& code, const std::string& meldung = "") {
        return json{{"ok", false}, {"code", code}, {"meldung", meldung.empty() ? std::string(meldung_fuer(code)) : meldung}, {"modelle", json::array()}};
    };
    const std::string vor = vorpruefung(angebot, key);
    if (!vor.empty()) return fehler(vor);
    const bool anthropic = angebot.umsetzung == "anthropic";
    std::vector<std::string> kopf = {"accept: application/json"};
    if (anthropic) {
        kopf.push_back("anthropic-version: 2026-10-21");
        kopf.push_back("x-api-key: " + key);
    } else if (!key.empty()) {
        kopf.push_back("authorization: Bearer " + key);
    }
    const std::string url = ohne_schraegstrich(angebot.adresse) + (anthropic ? "/v1/models?limit=1000" : "/models");
    std::string rumpf;
    const std::atomic<bool> abbruch{false};
    const Transport t = sende(url, kopf, "", abbruch, std::chrono::steady_clock::now() + std::chrono::seconds(20),
                              [&](const char* daten, std::size_t n) { if (rumpf.size() < (4u << 20)) rumpf.append(daten, n); }, true);
    if (t.zeitlimit) return fehler("ZEITLIMIT");
    if (t.netzfehler) return fehler("NETZ");
    if (t.status < 200 || t.status >= 300) return fehler(t.status == 404 ? "ANTWORT_UNLESBAR" : code_fuer_status(t.status),
                                                         t.status == 404 ? "Der Anbieter nennt keine Modell-Liste." : "");
    const json antwort = json::parse(rumpf, nullptr, false);
    if (angebot.umsetzung == "chatgpt") {
        // Das Konto nennt `models` mit `slug`; angezeigt werden die fuer die Liste bestimmten, in seiner Reihenfolge.
        if (!antwort.is_object() || !antwort.contains("models") || !antwort["models"].is_array()) return fehler("ANTWORT_UNLESBAR");
        json modelle = json::array();
        for (const auto& m : antwort["models"])
            if (m.is_object() && m.value("visibility", std::string()) == "list" && m.contains("slug") && m["slug"].is_string())
                modelle.push_back({{"id", m["slug"]}, {"name", m.value("display_name", std::string())}});
        return {{"ok", true}, {"code", "OK"}, {"meldung", ""}, {"modelle", modelle}};
    }
    const json* daten = antwort.is_object() && antwort.contains("data") && antwort["data"].is_array() ? &antwort["data"]
                      : antwort.is_array() ? &antwort : nullptr;
    if (!daten) return fehler("ANTWORT_UNLESBAR");
    std::vector<std::pair<std::string, std::string>> liste;
    for (const auto& m : *daten) {
        if (!m.is_object() || !m.contains("id") || !m["id"].is_string()) continue;
        const std::string id = m["id"].get<std::string>();
        if (id.empty() || id.size() > 200) continue;
        liste.emplace_back(id, m.contains("display_name") && m["display_name"].is_string() ? m["display_name"].get<std::string>() : std::string());
        if (liste.size() >= 2000) break;
    }
    std::sort(liste.begin(), liste.end());
    json modelle = json::array();
    for (const auto& [id, name] : liste) modelle.push_back({{"id", id}, {"name", name}});
    return {{"ok", true}, {"code", "OK"}, {"meldung", ""}, {"modelle", modelle}};
}

std::unique_ptr<KiAnbieter> erzeuge_anbieter(const KiAngebot& angebot, std::string key) {
    if (angebot.umsetzung == "anthropic") return std::make_unique<AnthropicAnbieter>(angebot, std::move(key));
    if (angebot.umsetzung == "chatgpt") return std::make_unique<ChatGptAnbieter>(angebot, std::move(key));
    return std::make_unique<OpenAiAnbieter>(angebot, std::move(key));
}

}  // namespace tile_compile::ki
