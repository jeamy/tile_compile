// tile_compile_mcp – stdio-Bruecke zum MCP-Endpunkt eines laufenden tile_compile
// (docs/api/ki_mcp_contract_de.md, Abschnitt 9.3).
//
// Liest JSON-RPC zeilenweise von stdin, sendet jede Nachricht als POST /mcp an das Backend auf
// diesem Rechner und schreibt die Antwort als eine Zeile auf stdout. Meldungen gehen nur auf
// stderr. Die Bruecke startet kein Backend und kennt keine Werkzeuge: Sie reicht nur durch.

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <iostream>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using nlohmann::json;

namespace {

constexpr std::size_t kMaxAntwort = 64u * 1024u * 1024u;

size_t sammle(char* daten, size_t groesse, size_t anzahl, void* ziel) {
    auto* out = static_cast<std::string*>(ziel);
    if (out->size() + groesse * anzahl > kMaxAntwort) return 0;
    out->append(daten, groesse * anzahl);
    return groesse * anzahl;
}

/// Das Token geht nur an diesen Rechner: Ein anderer Host wird nicht angenommen.
bool ist_loopback(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]";
}

void schreibe(const json& nachricht) {
    // Eine Nachricht je Zeile; dump() ohne Einrueckung enthaelt keinen Zeilenumbruch.
    std::cout << nachricht.dump(-1, ' ', false, json::error_handler_t::replace) << "\n" << std::flush;
}

json fehler_antwort(const json& id, const std::string& meldung) {
    return {{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", -32603}, {"message", meldung}}}};
}

int hilfe(std::ostream& out, int code) {
    out << "tile_compile_mcp [--port <n>] [--host 127.0.0.1]\n"
           "stdio-Bruecke zum MCP-Endpunkt eines laufenden tile_compile (Vorgabe Port 8080).\n"
           "Ein Token kommt nur aus der Umgebung: TILE_COMPILE_MCP_TOKEN.\n";
    return code;
}

}  // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    long port = 8080;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") return hilfe(std::cout, 0);
        if ((arg == "--port" || arg == "--host") && i + 1 < argc) {
            const std::string wert = argv[++i];
            if (arg == "--host") {
                host = wert;
            } else {
                char* ende = nullptr;
                port = std::strtol(wert.c_str(), &ende, 10);
                if (wert.empty() || *ende != '\0' || port < 1 || port > 65535) {
                    std::cerr << "tile_compile_mcp: --port braucht eine Zahl von 1 bis 65535\n";
                    return 2;
                }
            }
        } else {
            std::cerr << "tile_compile_mcp: unbekanntes Argument " << arg << "\n";
            return hilfe(std::cerr, 2);
        }
    }
    if (!ist_loopback(host)) {
        std::cerr << "tile_compile_mcp: --host muss dieser Rechner sein (127.0.0.1, localhost oder ::1)\n";
        return 2;
    }
    if (host == "::1") host = "[::1]";
    const std::string adresse = "http://" + host + ":" + std::to_string(port) + "/mcp";
    const char* token_env = std::getenv("TILE_COMPILE_MCP_TOKEN");
    const std::string token = token_env ? token_env : "";

#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "tile_compile_mcp: libcurl laesst sich nicht starten\n";
        return 1;
    }

    std::string version;   // ausgehandelt in `initialize`, danach in jeder Anfrage
    std::string zeile;
    while (std::getline(std::cin, zeile)) {
        if (!zeile.empty() && zeile.back() == '\r') zeile.pop_back();
        if (zeile.find_first_not_of(" \t") == std::string::npos) continue;

        // Nur zum Einordnen gelesen (Kennung, Methode); gesendet wird die Zeile, wie sie kam.
        const json nachricht = json::parse(zeile, nullptr, false);
        const bool anfrage = nachricht.is_object() && nachricht.contains("id") && nachricht.contains("method");
        const json id = anfrage ? nachricht["id"] : json(nullptr);
        const bool initialize = anfrage && nachricht["method"] == "initialize";

        std::string antwort;
        curl_easy_reset(curl);
        curl_slist* kopf = nullptr;
        kopf = curl_slist_append(kopf, "Content-Type: application/json");
        kopf = curl_slist_append(kopf, "Accept: application/json, text/event-stream");
        kopf = curl_slist_append(kopf, "Expect:");
        kopf = curl_slist_append(kopf, "User-Agent: tile_compile_mcp");
        if (!token.empty()) kopf = curl_slist_append(kopf, ("Authorization: Bearer " + token).c_str());
        if (!version.empty() && !initialize) kopf = curl_slist_append(kopf, ("MCP-Protocol-Version: " + version).c_str());
        curl_easy_setopt(curl, CURLOPT_URL, adresse.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, kopf);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, zeile.c_str());
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(zeile.size()));
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, sammle);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &antwort);
        curl_easy_setopt(curl, CURLOPT_NOPROXY, "*");          // Loopback geht nie ueber einen Proxy
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);    // das Token folgt keiner Umleitung
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 5L);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 900L);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        const CURLcode ergebnis = curl_easy_perform(curl);
        long status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        curl_slist_free_all(kopf);

        if (ergebnis != CURLE_OK) {
            std::cerr << "tile_compile_mcp: " << adresse << ": " << curl_easy_strerror(ergebnis) << "\n";
            if (anfrage) schreibe(fehler_antwort(id, "tile_compile läuft nicht: Unter " + adresse +
                                                         " antwortet kein Backend. Starte tile_compile und versuche es noch einmal."));
            continue;
        }
        // 202 ohne Rumpf (Notification): keine Zeile.
        if (antwort.find_first_not_of(" \t\r\n") == std::string::npos && status >= 200 && status < 300) continue;

        const json rumpf = json::parse(antwort, nullptr, false);
        if (rumpf.is_object() && rumpf.contains("jsonrpc")) {
            if (initialize && rumpf.contains("result") && rumpf["result"].is_object() && rumpf["result"].contains("protocolVersion") &&
                rumpf["result"]["protocolVersion"].is_string())
                version = rumpf["result"]["protocolVersion"].get<std::string>();
            schreibe(rumpf);
            continue;
        }
        // Keine JSON-RPC-Antwort: die lokale Grenze hat abgelehnt, oder dort laeuft etwas anderes.
        const std::string grund = status == 401 ? "tile_compile verlangt ein Token. Setze TILE_COMPILE_MCP_TOKEN für die Brücke."
                                : status == 404 ? "tile_compile bietet MCP gerade nicht an: Die KI ist ausgeschaltet, oder das Backend ist nicht nur lokal erreichbar."
                                : "tile_compile hat die Anfrage abgelehnt (HTTP " + std::to_string(status) + ").";
        std::cerr << "tile_compile_mcp: " << adresse << ": HTTP " << status << "\n";
        if (anfrage) schreibe(fehler_antwort(id, grund));
    }
    curl_easy_cleanup(curl);
    curl_global_cleanup();
    return 0;
}
