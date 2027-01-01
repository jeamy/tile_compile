#pragma once
// Helfer der KI-Tests: ein Fake-Anbieter mit echtem Chunk-Versand und ein kleiner WebSocket-Client.

#include "backend_test_harness.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ki_test {

using nlohmann::json;

struct Stueck {
    std::string daten;
    int pause_ms{0};     // Pause vor dem Stueck
};

struct Antwort {
    int status{200};
    std::vector<Stueck> stuecke;
    std::string location;       // fuer 3xx
    std::string rumpf;          // fuer Antworten ausserhalb 2xx
    bool haengen{false};        // nach den Stuecken offen bleiben, bis der Client schliesst
    bool abreissen{false};      // nach den Stuecken ohne Abschluss schliessen
};

struct Anfrage {
    std::string pfad;
    std::map<std::string, std::string> kopf;   // Namen klein
    std::string rumpf;
    json body() const { return json::parse(rumpf, nullptr, false); }
};

/// Ein HTTP-Server auf Loopback, der vorbereitete Antworten Stueck fuer Stueck sendet.
class FakeAnbieter {
public:
    FakeAnbieter() {
        _fd = socket(AF_INET, SOCK_STREAM, 0);
        int eins = 1;
        setsockopt(_fd, SOL_SOCKET, SO_REUSEADDR, &eins, sizeof(eins));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (bind(_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(_fd, 16) != 0)
            throw TestFailure("fake provider cannot listen");
        socklen_t len = sizeof(addr);
        getsockname(_fd, reinterpret_cast<sockaddr*>(&addr), &len);
        _port = ntohs(addr.sin_port);
        _thread = std::thread([this]() { laufe(); });
    }

    ~FakeAnbieter() {
        _stop.store(true);
        shutdown(_fd, SHUT_RDWR);
        close(_fd);
        if (_thread.joinable()) _thread.join();
        for (auto& t : _verbindungen) if (t.joinable()) t.join();
    }

    int port() const { return _port; }
    std::string adresse(const std::string& pfad = "") const { return "http://127.0.0.1:" + std::to_string(_port) + pfad; }

    void plane(Antwort antwort) {
        std::lock_guard<std::mutex> lock(_mutex);
        _antworten.push_back(std::move(antwort));
    }
    std::vector<Anfrage> anfragen() const {
        std::lock_guard<std::mutex> lock(_mutex);
        return _anfragen;
    }
    std::size_t zahl() const { return anfragen().size(); }
    /// Wie oft ein Client eine haengende Antwort von sich aus beendet hat.
    int vom_client_beendet() const { return _beendet.load(); }

private:
    void laufe() {
        while (!_stop.load()) {
            const int c = accept(_fd, nullptr, nullptr);
            if (c < 0) break;
            std::lock_guard<std::mutex> lock(_mutex);
            _verbindungen.emplace_back([this, c]() { bediene(c); });
        }
    }

    static bool sende_alles(int c, const std::string& daten) {
        std::size_t n = 0;
        while (n < daten.size()) {
            const ssize_t w = send(c, daten.data() + n, daten.size() - n, MSG_NOSIGNAL);
            if (w <= 0) return false;
            n += static_cast<std::size_t>(w);
        }
        return true;
    }

    void bediene(int c) {
        std::string roh;
        char buf[4096];
        std::size_t kopf_ende = std::string::npos;
        std::size_t laenge = 0;
        while (true) {
            if (kopf_ende == std::string::npos) {
                kopf_ende = roh.find("\r\n\r\n");
                if (kopf_ende != std::string::npos) {
                    std::string kopf = roh.substr(0, kopf_ende);
                    for (auto& ch : kopf) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    const auto pos = kopf.find("content-length:");
                    if (pos != std::string::npos) laenge = static_cast<std::size_t>(std::stoul(kopf.substr(pos + 15)));
                }
            }
            if (kopf_ende != std::string::npos && roh.size() >= kopf_ende + 4 + laenge) break;
            const ssize_t r = recv(c, buf, sizeof(buf), 0);
            if (r <= 0) { close(c); return; }
            roh.append(buf, static_cast<std::size_t>(r));
        }
        Anfrage anfrage;
        {
            const std::string kopf = roh.substr(0, kopf_ende);
            const auto erste = kopf.find("\r\n");
            const std::string zeile = kopf.substr(0, erste);
            const auto a = zeile.find(' '), b = zeile.rfind(' ');
            anfrage.pfad = zeile.substr(a + 1, b - a - 1);
            std::size_t pos = erste == std::string::npos ? kopf.size() : erste + 2;
            while (pos < kopf.size()) {
                auto ende = kopf.find("\r\n", pos);
                if (ende == std::string::npos) ende = kopf.size();
                const std::string z = kopf.substr(pos, ende - pos);
                const auto dp = z.find(':');
                if (dp != std::string::npos) {
                    std::string name = z.substr(0, dp);
                    for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    std::string wert = z.substr(dp + 1);
                    while (!wert.empty() && wert.front() == ' ') wert.erase(0, 1);
                    anfrage.kopf[name] = wert;
                }
                pos = ende + 2;
            }
            anfrage.rumpf = roh.substr(kopf_ende + 4, laenge);
        }
        Antwort antwort;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            _anfragen.push_back(anfrage);
            if (_antworten.empty()) { antwort.status = 500; antwort.rumpf = "{\"error\":{\"message\":\"nichts geplant\"}}"; }
            else { antwort = _antworten.front(); _antworten.pop_front(); }
        }
        if (antwort.status < 200 || antwort.status >= 300) {
            std::string kopf = "HTTP/1.1 " + std::to_string(antwort.status) + " X\r\nContent-Type: application/json\r\n";
            if (!antwort.location.empty()) kopf += "Location: " + antwort.location + "\r\n";
            kopf += "Content-Length: " + std::to_string(antwort.rumpf.size()) + "\r\nConnection: close\r\n\r\n";
            sende_alles(c, kopf + antwort.rumpf);
            close(c);
            return;
        }
        bool ok = sende_alles(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
        for (const auto& stueck : antwort.stuecke) {
            if (!ok) break;
            if (stueck.pause_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(stueck.pause_ms));
            char groesse[32];
            std::snprintf(groesse, sizeof(groesse), "%zx\r\n", stueck.daten.size());
            ok = sende_alles(c, std::string(groesse) + stueck.daten + "\r\n");
        }
        if (ok && antwort.haengen) {
            // Offen bleiben, bis der Client die Verbindung schliesst.
            for (int i = 0; i < 600 && !_stop.load(); ++i) {
                pollfd p{c, POLLIN, 0};
                if (poll(&p, 1, 100) > 0) {
                    const ssize_t r = recv(c, buf, sizeof(buf), 0);
                    if (r <= 0) { _beendet.fetch_add(1); break; }
                }
            }
        } else if (ok && !antwort.abreissen) {
            sende_alles(c, "0\r\n\r\n");
        }
        close(c);
    }

    int _fd{-1};
    int _port{0};
    std::atomic<bool> _stop{false};
    std::atomic<int> _beendet{0};
    std::thread _thread;
    mutable std::mutex _mutex;
    std::deque<Antwort> _antworten;
    std::vector<Anfrage> _anfragen;
    std::vector<std::thread> _verbindungen;
};

// --- Stroeme der beiden Umsetzungen ------------------------------------------------------------

inline std::string sse(const std::string& name, const json& daten) {
    return "event: " + name + "\ndata: " + daten.dump() + "\n\n";
}

struct AnthropicStrom {
    std::vector<Stueck> stuecke;
    int index{0};
    int pause_ms{0};

    explicit AnthropicStrom(int eingabe_tokens = 100, int pause = 0) : pause_ms(pause) {
        stuecke.push_back({sse("message_start", {{"type", "message_start"},
                           {"message", {{"usage", {{"input_tokens", eingabe_tokens}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", 0}}}}}}), 0});
    }
    AnthropicStrom& text(const std::vector<std::string>& teile) {
        stuecke.push_back({sse("content_block_start", {{"type", "content_block_start"}, {"index", index}, {"content_block", {{"type", "text"}, {"text", ""}}}}), 0});
        for (const auto& t : teile)
            stuecke.push_back({sse("content_block_delta", {{"type", "content_block_delta"}, {"index", index}, {"delta", {{"type", "text_delta"}, {"text", t}}}}), pause_ms});
        stuecke.push_back({sse("content_block_stop", {{"type", "content_block_stop"}, {"index", index}}), 0});
        ++index;
        return *this;
    }
    /// `argumente` wird in zwei Haelften gesendet; `zu` = false laesst den Block offen.
    AnthropicStrom& werkzeug(const std::string& id, const std::string& name, const std::string& argumente, bool zu = true) {
        stuecke.push_back({sse("content_block_start", {{"type", "content_block_start"}, {"index", index},
                           {"content_block", {{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", json::object()}}}}), 0});
        const std::size_t mitte = argumente.size() / 2;
        for (const std::string& teil : {argumente.substr(0, mitte), argumente.substr(mitte)})
            if (!teil.empty())
                stuecke.push_back({sse("content_block_delta", {{"type", "content_block_delta"}, {"index", index},
                                   {"delta", {{"type", "input_json_delta"}, {"partial_json", teil}}}}), 0});
        if (zu) stuecke.push_back({sse("content_block_stop", {{"type", "content_block_stop"}, {"index", index}}), 0});
        ++index;
        return *this;
    }
    AnthropicStrom& ende(const std::string& stop_reason, int ausgabe_tokens = 20) {
        stuecke.push_back({sse("message_delta", {{"type", "message_delta"}, {"delta", {{"stop_reason", stop_reason}}}, {"usage", {{"output_tokens", ausgabe_tokens}}}}), 0});
        stuecke.push_back({sse("message_stop", {{"type", "message_stop"}}), 0});
        return *this;
    }
    Antwort antwort() const { Antwort a; a.stuecke = stuecke; return a; }
};

struct OpenAiStrom {
    std::vector<Stueck> stuecke;
    int pause_ms{0};
    explicit OpenAiStrom(int pause = 0) : pause_ms(pause) {}

    static std::string zeile(const json& daten) { return "data: " + daten.dump() + "\n\n"; }
    OpenAiStrom& text(const std::vector<std::string>& teile) {
        for (const auto& t : teile)
            stuecke.push_back({zeile({{"choices", json::array({{{"index", 0}, {"delta", {{"content", t}}}}})}}), pause_ms});
        return *this;
    }
    OpenAiStrom& werkzeug(const std::string& id, const std::string& name, const std::string& argumente) {
        const std::size_t mitte = argumente.size() / 2;
        stuecke.push_back({zeile({{"choices", json::array({{{"index", 0}, {"delta", {{"tool_calls", json::array({{{"index", 0}, {"id", id}, {"type", "function"},
                           {"function", {{"name", name}, {"arguments", argumente.substr(0, mitte)}}}}})}}}}})}}), 0});
        stuecke.push_back({zeile({{"choices", json::array({{{"index", 0}, {"delta", {{"tool_calls", json::array({{{"index", 0},
                           {"function", {{"arguments", argumente.substr(mitte)}}}}})}}}}})}}), 0});
        return *this;
    }
    /// `mit_verbrauch` = false: wie ein lokaler Server ohne usage.
    OpenAiStrom& ende(const std::string& finish_reason, bool mit_verbrauch = true) {
        stuecke.push_back({zeile({{"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", finish_reason}}})}}), 0});
        if (mit_verbrauch)
            stuecke.push_back({zeile({{"choices", json::array()}, {"usage", {{"prompt_tokens", 90}, {"completion_tokens", 12}}}}), 0});
        stuecke.push_back({"data: [DONE]\n\n", 0});
        return *this;
    }
    Antwort antwort() const { Antwort a; a.stuecke = stuecke; return a; }
};

// --- WebSocket-Client ---------------------------------------------------------------------------

class WsClient {
public:
    /// Verbindet mit /ws/ki. `origin` leer = kein Origin-Kopf.
    WsClient(int port, const std::string& origin = "", const std::string& pfad = "/ws/ki", const std::string& host = "") {
        _fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (connect(_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) throw TestFailure("ws connect failed");
        std::string anfrage = "GET " + pfad + " HTTP/1.1\r\nHost: " + (host.empty() ? "127.0.0.1:" + std::to_string(port) : host) +
                              "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                              "Sec-WebSocket-Version: 13\r\n";
        if (!origin.empty()) anfrage += "Origin: " + origin + "\r\n";
        anfrage += "\r\n";
        send(_fd, anfrage.data(), anfrage.size(), MSG_NOSIGNAL);
        std::string kopf;
        char ch;
        while (kopf.find("\r\n\r\n") == std::string::npos) {
            pollfd p{_fd, POLLIN, 0};
            if (poll(&p, 1, 5000) <= 0) break;
            if (recv(_fd, &ch, 1, 0) <= 0) break;
            kopf.push_back(ch);
        }
        _status_zeile = kopf.substr(0, kopf.find("\r\n"));
        _offen = _status_zeile.find(" 101") != std::string::npos;
    }
    ~WsClient() { schliesse(); }

    bool offen() const { return _offen; }
    const std::string& status_zeile() const { return _status_zeile; }

    void sende(const json& nachricht) {
        const std::string text = nachricht.dump();
        std::string frame;
        frame.push_back(static_cast<char>(0x81));
        if (text.size() < 126) frame.push_back(static_cast<char>(0x80 | text.size()));
        else if (text.size() < 65536) {
            frame.push_back(static_cast<char>(0x80 | 126));
            frame.push_back(static_cast<char>(text.size() >> 8));
            frame.push_back(static_cast<char>(text.size() & 0xFF));
        } else {
            frame.push_back(static_cast<char>(0x80 | 127));
            for (int i = 7; i >= 0; --i) frame.push_back(static_cast<char>((static_cast<uint64_t>(text.size()) >> (8 * i)) & 0xFF));
        }
        const unsigned char maske[4] = {0x11, 0x22, 0x33, 0x44};
        frame.append(reinterpret_cast<const char*>(maske), 4);
        for (std::size_t i = 0; i < text.size(); ++i) frame.push_back(static_cast<char>(text[i] ^ maske[i % 4]));
        send(_fd, frame.data(), frame.size(), MSG_NOSIGNAL);
    }

    /// Die naechste Textnachricht oder nullopt nach `timeout_ms` bzw. beim Schliessen.
    std::optional<json> lies(int timeout_ms = 10000) {
        const auto frist = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            unsigned char kopf[2];
            if (!lies_bytes(kopf, 2, frist)) return std::nullopt;
            const int opcode = kopf[0] & 0x0F;
            uint64_t laenge = kopf[1] & 0x7F;
            if (laenge == 126) {
                unsigned char l[2];
                if (!lies_bytes(l, 2, frist)) return std::nullopt;
                laenge = (static_cast<uint64_t>(l[0]) << 8) | l[1];
            } else if (laenge == 127) {
                unsigned char l[8];
                if (!lies_bytes(l, 8, frist)) return std::nullopt;
                laenge = 0;
                for (int i = 0; i < 8; ++i) laenge = (laenge << 8) | l[i];
            }
            std::string daten(laenge, '\0');
            if (laenge > 0 && !lies_bytes(reinterpret_cast<unsigned char*>(daten.data()), laenge, frist)) return std::nullopt;
            if (opcode == 8) { _offen = false; return std::nullopt; }
            if (opcode != 1) continue;
            json parsed = json::parse(daten, nullptr, false);
            if (parsed.is_discarded()) throw TestFailure("ws message is not JSON: " + daten);
            return parsed;
        }
    }

    /// Liest bis `fertig` (einschliesslich). Wirft, wenn es nicht kommt.
    std::vector<json> bis_fertig(int timeout_ms = 15000) {
        std::vector<json> out;
        const auto frist = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < frist) {
            const auto rest = std::chrono::duration_cast<std::chrono::milliseconds>(frist - std::chrono::steady_clock::now()).count();
            auto n = lies(static_cast<int>(rest));
            if (!n) break;
            out.push_back(*n);
            if (n->value("typ", std::string()) == "fertig") return out;
        }
        std::string gesehen;
        for (const auto& n : out) gesehen += n.dump() + "\n";
        throw TestFailure("no `fertig` from /ws/ki; seen:\n" + gesehen);
    }

    void schliesse() {
        if (_fd >= 0) { shutdown(_fd, SHUT_RDWR); close(_fd); _fd = -1; }
        _offen = false;
    }

private:
    bool lies_bytes(unsigned char* ziel, std::size_t n, std::chrono::steady_clock::time_point frist) {
        std::size_t gelesen = 0;
        while (gelesen < n) {
            const auto rest = std::chrono::duration_cast<std::chrono::milliseconds>(frist - std::chrono::steady_clock::now()).count();
            if (rest <= 0) return false;
            pollfd p{_fd, POLLIN, 0};
            if (poll(&p, 1, static_cast<int>(rest)) <= 0) return false;
            const ssize_t r = recv(_fd, ziel + gelesen, n - gelesen, 0);
            if (r <= 0) { _offen = false; return false; }
            gelesen += static_cast<std::size_t>(r);
        }
        return true;
    }

    int _fd{-1};
    bool _offen{false};
    std::string _status_zeile;
};

// --- Kleines -------------------------------------------------------------------------------------

inline std::vector<json> vom_typ(const std::vector<json>& nachrichten, const std::string& typ) {
    std::vector<json> out;
    for (const auto& n : nachrichten) if (n.value("typ", std::string()) == typ) out.push_back(n);
    return out;
}

inline std::string text_von(const std::vector<json>& nachrichten) {
    std::string out;
    for (const auto& n : vom_typ(nachrichten, "text")) out += n.value("text", std::string());
    return out;
}

inline json ki_put(const BackendHarness& h, const std::string& pfad, const json& rumpf) {
    const auto r = h.request("PUT", pfad, rumpf.dump(), {"Content-Type: application/json"});
    json out = json::parse(r.body, nullptr, false);
    if (out.is_discarded()) out = json::object();
    out["_http_status"] = r.status_code;
    return out;
}

/// Stellt eine Frage auf einer neuen Verbindung und liefert alles bis `fertig`.
inline std::vector<json> frage(const BackendHarness& h, const std::string& text, const std::string& gespraech_id = "",
                               const std::string& bezug_id = "") {
    WsClient ws(h.port());
    if (!ws.offen()) throw TestFailure("/ws/ki refused: " + ws.status_zeile());
    const auto bereit = ws.lies();
    if (!bereit || bereit->value("typ", std::string()) != "bereit") throw TestFailure("no `bereit` from /ws/ki");
    ws.sende({{"typ", "frage"}, {"text", text}, {"gespraech_id", gespraech_id}, {"bezug_id", bezug_id}});
    return ws.bis_fertig();
}

}  // namespace ki_test
