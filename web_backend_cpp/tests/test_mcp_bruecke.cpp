// stdio-Bruecke tile_compile_mcp (docs/api/ki_mcp_contract_de.md, Abschnitt 9.3; Plan M4): gegen
// einen Test-Backend-Prozess und gegen einen mitschreibenden Server.

#include "ki_test_support.hpp"
#include "mcp_test_support.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using namespace ki_test;

void schritt(const char* name) { std::fprintf(stderr, "[mcp_bruecke] %s\n", name); }

/// Die Bruecke als Kindprozess mit Pipes an stdin und stdout.
class Bruecke {
public:
    Bruecke(const std::string& programm, const std::vector<std::string>& argumente, const std::string& token = "") {
        int hin[2], her[2];
        if (pipe(hin) != 0 || pipe(her) != 0) throw TestFailure("pipe failed");
        _pid = fork();
        if (_pid < 0) throw TestFailure("fork failed");
        if (_pid == 0) {
            dup2(hin[0], STDIN_FILENO);
            dup2(her[1], STDOUT_FILENO);
            close(hin[0]); close(hin[1]); close(her[0]); close(her[1]);
            if (token.empty()) unsetenv("TILE_COMPILE_MCP_TOKEN"); else setenv("TILE_COMPILE_MCP_TOKEN", token.c_str(), 1);
            std::vector<char*> argv;
            argv.push_back(const_cast<char*>(programm.c_str()));
            for (const auto& a : argumente) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execv(programm.c_str(), argv.data());
            _exit(127);
        }
        close(hin[0]); close(her[1]);
        _ein = hin[1];
        _aus = her[0];
    }
    ~Bruecke() {
        if (_ein >= 0) close(_ein);
        if (_aus >= 0) close(_aus);
        if (_pid > 0) { kill(_pid, SIGTERM); int s = 0; waitpid(_pid, &s, 0); }
    }

    void sende(const json& nachricht) { sende_roh(nachricht.dump()); }
    void sende_roh(const std::string& zeile) {
        const std::string daten = zeile + "\n";
        if (write(_ein, daten.data(), daten.size()) != static_cast<ssize_t>(daten.size())) throw TestFailure("write to bridge failed");
    }

    /// Die naechste Zeile von stdout; nullopt, wenn bis zum Ablauf keine ganze Zeile kommt.
    std::optional<std::string> zeile(int timeout_ms = 10000) {
        const auto frist = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const auto nl = _puffer.find('\n');
            if (nl != std::string::npos) {
                std::string out = _puffer.substr(0, nl);
                _puffer.erase(0, nl + 1);
                return out;
            }
            const auto rest = std::chrono::duration_cast<std::chrono::milliseconds>(frist - std::chrono::steady_clock::now()).count();
            if (rest <= 0) return std::nullopt;
            pollfd p{_aus, POLLIN, 0};
            if (poll(&p, 1, static_cast<int>(rest)) <= 0) return std::nullopt;
            char buf[8192];
            const ssize_t r = read(_aus, buf, sizeof(buf));
            if (r <= 0) return std::nullopt;
            _puffer.append(buf, static_cast<std::size_t>(r));
        }
    }
    json antwort(const std::string& was) {
        const auto z = zeile();
        if (!z) throw TestFailure("no line from the bridge: " + was);
        const json out = json::parse(*z, nullptr, false);
        if (!out.is_object()) throw TestFailure("bridge line is not a JSON object (" + was + "): " + *z);
        return out;
    }

    /// Schliesst stdin und liefert den Exit-Code.
    int beende() {
        close(_ein); _ein = -1;
        int status = 0;
        waitpid(_pid, &status, 0);
        _pid = -1;
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

private:
    pid_t _pid{-1};
    int _ein{-1};
    int _aus{-1};
    std::string _puffer;
};

std::string chunk(const json& j) { return j.dump(); }

int laeufe(char** argv) {
    const char* pfad = std::getenv("TILE_COMPILE_MCP_BRUECKE");
    expect_true(pfad && *pfad, "TILE_COMPILE_MCP_BRUECKE names the bridge binary");
    const std::string bruecke = pfad;
    const json init = {{"capabilities", json::object()}, {"clientInfo", {{"name", "test"}, {"version", "1"}}}};

    schritt("Backend: beide Versionen und ein unbekanntes Angebot bis tools/list");
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.start();
        const std::string port = std::to_string(harness.port());
        for (const auto& [angebot, erwartet] : std::vector<std::pair<std::string, std::string>>{
                 {"2025-06-18", "2025-06-18"}, {"2025-11-25", "2025-11-25"}, {"2024-11-05", "2025-11-25"}}) {
            Bruecke b(bruecke, {"--port", port});
            json params = init;
            params["protocolVersion"] = angebot;
            b.sende(rpc("initialize", params, 1));
            const auto i = b.antwort("initialize " + angebot);
            expect_equal(i["id"].get<long>(), 1L, "initialize id");
            expect_equal(i["result"]["protocolVersion"].get<std::string>(), erwartet, "negotiated version for " + angebot);
            // Notification: 202 ohne Rumpf, also keine Zeile. Die naechste Zeile gehoert zu tools/list.
            b.sende(rpc("notifications/initialized", json::object(), nullptr));
            b.sende(rpc("tools/list", json::object(), 2));
            const auto liste = b.antwort("tools/list " + angebot);
            expect_equal(liste["id"].get<long>(), 2L, "no stdout line for the notification: " + liste.dump().substr(0, 200));
            expect_true(liste["result"]["tools"].is_array() && !liste["result"]["tools"].empty(), "tools are listed");
            b.sende(rpc("tools/call", {{"name", "tc_status"}, {"arguments", json::object()}}, "drei"));
            const auto ruf = b.antwort("tools/call");
            expect_equal(ruf["id"].get<std::string>(), "drei", "string ids pass through");
            expect_true(ruf["result"]["structuredContent"]["ok"].get<bool>(), "a tool call passes through");
            // Unlesbare Zeile: Der Fehler des Backends kommt durch, die Bruecke laeuft weiter.
            b.sende_roh("{kein json");
            expect_equal(b.antwort("parse error")["error"]["code"].get<long>(), -32700L, "parse error from the backend");
            b.sende_roh("");
            b.sende(rpc("ping", json::object(), 4));
            expect_equal(b.antwort("ping")["id"].get<long>(), 4L, "empty lines are skipped");
            expect_equal(static_cast<long>(b.beende()), 0L, "the bridge ends with stdin");
        }
        harness.stop();
    }

    schritt("Token nur aus der Umgebung");
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_MCP_TOKEN", "bruecken-token-123");
        harness.start();
        const std::string port = std::to_string(harness.port());
        {
            Bruecke b(bruecke, {"--port", port}, "bruecken-token-123");
            b.sende(rpc("ping", json::object(), 1));
            expect_true(b.antwort("ping with token").contains("result"), "the token from the environment is forwarded");
        }
        {
            Bruecke b(bruecke, {"--port", port});
            b.sende(rpc("ping", json::object(), 7));
            const auto r = b.antwort("ping without token");
            expect_equal(r["id"].get<long>(), 7L, "the error answers the request");
            expect_equal(r["error"]["code"].get<long>(), -32603L, "401 becomes a JSON-RPC error");
            expect_true(r["error"]["message"].get<std::string>().find("TILE_COMPILE_MCP_TOKEN") != std::string::npos, "the message names the variable");
            b.sende(rpc("notifications/initialized", json::object(), nullptr));
            b.sende(rpc("ping", json::object(), 8));
            expect_equal(b.antwort("second ping")["id"].get<long>(), 8L, "a refused notification writes no line");
        }
        harness.stop();
    }

    schritt("Kopfzeilen der Folgeanfragen");
    {
        FakeAnbieter server;
        server.plane(Antwort{200, {{chunk({{"jsonrpc", "2.0"}, {"id", 1}, {"result", {{"protocolVersion", "2025-06-18"}}}}), 0}}});
        server.plane(Antwort{200, {}});   // Notification: leerer Rumpf
        server.plane(Antwort{200, {{"{\"jsonrpc\":\"2.0\",\n \"id\":2,\"result\":{}}", 0}}});
        Bruecke b(bruecke, {"--port", std::to_string(server.port())}, "geheim-xyz");
        json params = init;
        params["protocolVersion"] = "2025-11-25";
        b.sende(rpc("initialize", params, 1));
        b.antwort("initialize");
        b.sende(rpc("notifications/initialized", json::object(), nullptr));
        b.sende(rpc("tools/list", json::object(), 2));
        const auto z = b.zeile();
        expect_true(z && z->find('\n') == std::string::npos && json::parse(*z)["id"] == 2, "an answer with a line break becomes one line");
        const auto anfragen = server.anfragen();
        expect_equal(static_cast<long>(anfragen.size()), 3L, "three requests");
        expect_equal(anfragen[0].pfad, "/mcp", "POST /mcp");
        expect_true(anfragen[0].kopf.count("mcp-protocol-version") == 0, "no version header before it is negotiated");
        expect_equal(anfragen[1].kopf.at("mcp-protocol-version"), "2025-06-18", "the negotiated version, not the offered one");
        expect_equal(anfragen[2].kopf.at("mcp-protocol-version"), "2025-06-18", "on every later request");
        expect_equal(anfragen[2].kopf.at("accept"), "application/json, text/event-stream", "accept header");
        expect_equal(anfragen[2].kopf.at("authorization"), "Bearer geheim-xyz", "bearer token");
        expect_equal(json::parse(anfragen[2].rumpf)["method"].get<std::string>(), "tools/list", "the message is forwarded as it came");
    }

    schritt("Backend nicht erreichbar");
    {
        int frei = 0;
        { FakeAnbieter kurz; frei = kurz.port(); }   // der Port ist danach frei
        Bruecke b(bruecke, {"--port", std::to_string(frei)});
        b.sende(rpc("notifications/initialized", json::object(), nullptr));
        b.sende(rpc("tools/list", json::object(), 5));
        const auto r = b.antwort("unreachable");
        expect_equal(r["id"].get<long>(), 5L, "the answer belongs to the request, the notification wrote nothing");
        expect_equal(r["error"]["code"].get<long>(), -32603L, "internal error");
        expect_true(r["error"]["message"].get<std::string>().find("läuft nicht") != std::string::npos, "says that tile_compile is not running");
        expect_equal(static_cast<long>(b.beende()), 0L, "the bridge keeps running and ends with stdin");
    }

    schritt("Argumente");
    {
        Bruecke fremd(bruecke, {"--host", "example.com"}, "geheim-xyz");
        expect_equal(static_cast<long>(fremd.beende()), 2L, "a foreign host is refused");
        Bruecke port(bruecke, {"--port", "abc"});
        expect_equal(static_cast<long>(port.beende()), 2L, "a bad port is refused");
        Bruecke token(bruecke, {"--token", "x"});
        expect_equal(static_cast<long>(token.beende()), 2L, "there is no token argument");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <backend> <cli> <runner> <repo_root>\n", argv[0]);
        return 2;
    }
    std::signal(SIGPIPE, SIG_IGN);
    try {
        return laeufe(argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
