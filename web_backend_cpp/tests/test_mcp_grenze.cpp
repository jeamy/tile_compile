// Lokale Grenze von /mcp und /api/ki (docs/api/ki_mcp_contract_de.md, Abschnitt 8; Plan M1).

#include "mcp_test_support.hpp"
#include "services/ki/ki_grenze.hpp"

#include <cstdio>

namespace {

void regeln_ohne_server() {
    using namespace tile_compile::ki;
    GrenzKonfig cfg;
    cfg.bind_host = "127.0.0.1";
    cfg.port = 8080;
    expect_true(betrieb_erlaubt(cfg, "127.0.0.1") && betrieb_erlaubt(cfg, "192.168.1.20"), "there for the computer and for a phone");
    GrenzKonfig docker = cfg;
    docker.im_container = true;
    expect_true(!betrieb_erlaubt(docker, "127.0.0.1") && !betrieb_erlaubt(docker, "172.17.0.1"), "off in Docker without container mode");
    expect_true(host_erlaubt(cfg, "127.0.0.1:8080") && host_erlaubt(cfg, "LOCALHOST:8080") && host_erlaubt(cfg, "[::1]:8080"),
                "own host names");
    expect_true(!host_erlaubt(cfg, "127.0.0.1:8081") && !host_erlaubt(cfg, "127.0.0.1") && !host_erlaubt(cfg, "[::1]:1"), "a local host with another port");
    expect_true(host_erlaubt(cfg, "192.168.1.5:8080"), "the address a phone uses; names are judged by origin_guard.hpp");
    docker.container = true;
    expect_true(!host_erlaubt(docker, "192.168.1.5:8080") && !host_erlaubt(docker, "example.com:8080"), "in container mode the local hosts only");
    expect_true(origin_erlaubt(cfg, "", "127.0.0.1:8080") && origin_erlaubt(cfg, "http://localhost:8080", "127.0.0.1:8080"), "absent or own origin");
    expect_true(!origin_erlaubt(cfg, "http://localhost:3000", "127.0.0.1:8080") && !origin_erlaubt(cfg, "http://app.localhost:8080", "127.0.0.1:8080") &&
                !origin_erlaubt(cfg, "https://localhost:8080", "127.0.0.1:8080") && !origin_erlaubt(cfg, "null", "127.0.0.1:8080") &&
                !origin_erlaubt(cfg, "http://localhost:8080.evil.test", "127.0.0.1:8080"), "foreign origins");
    cfg.token = "geheim";
    expect_true(token_erlaubt(cfg, "Bearer geheim") && token_erlaubt(cfg, "bearer  geheim"), "token accepted");
    expect_true(!token_erlaubt(cfg, "") && !token_erlaubt(cfg, "Bearer geheim2") && !token_erlaubt(cfg, "Bearer gehei") &&
                !token_erlaubt(cfg, "geheim"), "token rejected");

    // Auf allen Schnittstellen: auch vom Telefon, und nur von der eigenen Seite. In Docker ohne Container-Modus aus.
    GrenzKonfig lan;
    lan.bind_host = "0.0.0.0";
    lan.port = 8080;
    lan.token = "geheim";
    expect_equal(static_cast<long>(pruefe_grenze(lan, "127.0.0.1", "127.0.0.1:8080", "", "Bearer geheim", true)), 0L, "the computer itself");
    expect_equal(static_cast<long>(pruefe_grenze(lan, "192.168.1.20", "192.168.1.5:8080", "http://192.168.1.5:8080", "", false)), 0L, "a phone");
    expect_equal(static_cast<long>(pruefe_grenze(lan, "192.168.1.20", "192.168.1.5:8080", "http://192.168.1.5:3000", "", false)), 403L, "another page there");
    lan.im_container = true;
    expect_equal(static_cast<long>(pruefe_grenze(lan, "172.17.0.1", "127.0.0.1:8080", "", "Bearer geheim", true)), 404L, "off in Docker without container mode");

    // Container-Modus: private Peers, veroeffentlichter Port.
    GrenzKonfig box = lan;
    box.container = true;
    box.public_port = 9090;
    expect_equal(static_cast<long>(pruefe_grenze(box, "172.17.0.1", "127.0.0.1:9090", "http://localhost:9090", "Bearer geheim", true)), 0L, "container ok");
    expect_equal(static_cast<long>(pruefe_grenze(box, "172.17.0.1", "127.0.0.1:8080", "", "Bearer geheim", true)), 400L, "container port is the published one");
    expect_equal(static_cast<long>(pruefe_grenze(box, "172.17.0.1", "127.0.0.1:9090", "http://localhost:8080", "Bearer geheim", true)), 403L, "container origin port");
    expect_equal(static_cast<long>(pruefe_grenze(box, "172.17.0.1", "127.0.0.1:9090", "", "", true)), 401L, "container needs the token");
    expect_equal(static_cast<long>(pruefe_grenze(box, "203.0.113.9", "127.0.0.1:9090", "", "Bearer geheim", true)), 404L, "public peer in container mode");
}

int laeufe(char** argv) {
    const nlohmann::json ping = rpc("ping");

    // Standardfall: Loopback, kein Token.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.start();
        const std::string port = std::to_string(harness.port());
        expect_equal(mcp_post(harness, ping).status_code, 200L, "no origin (bridge) passes");
        expect_equal(mcp_post(harness, ping, {"Origin: http://127.0.0.1:" + port}).status_code, 200L, "own origin passes");
        expect_equal(mcp_post(harness, ping, {"Origin: http://localhost:3000"}).status_code, 403L, "other loopback port");
        expect_equal(mcp_post(harness, ping, {"Origin: http://app.localhost:" + port}).status_code, 403L, "*.localhost origin");
        expect_equal(mcp_post(harness, ping, {"Origin: https://example.com"}).status_code, 403L, "foreign origin");
        expect_equal(mcp_post(harness, ping, {"Host: example.com:" + port}).status_code, 403L, "foreign host");
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:1"}).status_code, 400L, "wrong port in host");
        // Keine CORS-Freigabe auf /mcp und /api/ki.
        // Crow beantwortet OPTIONS selbst; ohne CORS-Kopfzeilen scheitert der Preflight im Browser.
        for (const char* path : {"/mcp", "/api/ki/ereignisse"}) {
            const auto preflight = harness.request("OPTIONS", path, std::nullopt,
                {"Origin: https://example.com", "Access-Control-Request-Method: POST"});
            expect_true(preflight.headers.find("Access-Control-Allow-Origin") == std::string::npos,
                        std::string("no CORS grant on ") + path);
            const auto answer = harness.get_with_headers(path, {"Origin: http://127.0.0.1:" + port});
            expect_true(answer.headers.find("Access-Control-Allow-Origin") == std::string::npos,
                        std::string("no CORS header on ") + path);
        }
        expect_true(harness.request("OPTIONS", "/api/health", std::nullopt,
                                    {"Origin: http://127.0.0.1:" + port, "Access-Control-Request-Method: GET"})
                        .headers.find("Access-Control-Allow-Origin") == std::string::npos,
                    "no route grants CORS to its own page, which needs none");
        expect_equal(harness.get("/api/ki/ereignisse").status_code, 200L, "event log readable");
        expect_equal(harness.get_with_headers("/api/ki/ereignisse", {"Origin: http://localhost:3000"}).status_code, 403L,
                     "event log rejects other loopback port");
        expect_equal(harness.get("/api/ki/einstellungen").status_code, 200L, "settings route answers");
        expect_equal(harness.get_with_headers("/api/ki/einstellungen", {"Origin: http://localhost:3000"}).status_code, 403L,
                     "settings route refuses a foreign origin");
        expect_equal(harness.get_with_headers("/api/ki/einstellungen", {"Host: example.com"}).status_code, 403L,
                     "settings route refuses a foreign host");
        expect_equal(harness.get("/api/ki/gespraeche").status_code, 200L, "the conversation list answers");
        expect_equal(harness.get("/api/ki/karten").status_code, 404L, "later KI routes do not exist yet");
        harness.stop();
    }
    // Token gesetzt.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_MCP_TOKEN", "test-token-123");
        harness.start();
        expect_equal(mcp_post(harness, ping).status_code, 401L, "missing token");
        expect_equal(mcp_post(harness, ping, {"Authorization: Bearer falsch"}).status_code, 401L, "wrong token");
        expect_equal(mcp_post(harness, ping, {"Authorization: Bearer test-token-123"}).status_code, 200L, "right token");
        // Die Reihenfolge: Origin (403) vor Token (401).
        expect_equal(mcp_post(harness, ping, {"Origin: https://example.com"}).status_code, 403L, "origin is checked before token");
        harness.stop();
    }
    // Modus aus: 404 fuer alle Methoden.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_KI_MODUS", "aus");
        harness.start();
        expect_equal(mcp_post(harness, ping).status_code, 404L, "POST /mcp when off");
        expect_equal(harness.get("/mcp").status_code, 404L, "GET /mcp when off");
        expect_equal(harness.request("DELETE", "/mcp").status_code, 404L, "DELETE /mcp when off");
        expect_equal(harness.get("/api/ki/ereignisse").status_code, 200L, "/api/ki stays reachable when off");
        harness.stop();
    }
    // Auf allen Schnittstellen: /mcp nur am eigenen Rechner. Mehr dazu in test_own_machine.cpp.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_HOST", "0.0.0.0");
        harness.set_env("TILE_COMPILE_MCP_TOKEN", "test-token-123");
        harness.start();
        expect_equal(mcp_post(harness, ping, {"Authorization: Bearer test-token-123"}).status_code, 200L, "/mcp for the own computer");
        expect_equal(mcp_post(harness, ping).status_code, 401L, "/mcp without the token");
        expect_equal(mcp_post(harness, ping, {"Host: 192.168.1.5", "Authorization: Bearer test-token-123"}).status_code, 403L, "/mcp for others");
        harness.stop();
    }
    // Container-Modus: veroeffentlichter Port, Token Pflicht.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_HOST", "0.0.0.0");
        harness.set_env("TILE_COMPILE_KI_CONTAINER", "1");
        harness.set_env("TILE_COMPILE_DOCKER_BIND", "127.0.0.1");
        harness.set_env("TILE_COMPILE_PUBLIC_PORT", "18999");
        harness.set_env("TILE_COMPILE_MCP_TOKEN", "test-token-123");
        harness.start();
        const std::string own = std::to_string(harness.port());
        const std::vector<std::string> ok = {"Host: 127.0.0.1:18999", "Authorization: Bearer test-token-123"};
        expect_equal(mcp_post(harness, ping, ok).status_code, 200L, "container: published port and token");
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:18999", "Authorization: Bearer test-token-123",
                                              "Origin: http://localhost:18999"}).status_code, 200L, "container: published origin");
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:" + own, "Authorization: Bearer test-token-123"}).status_code,
                     400L, "container: internal port in host");
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:18999", "Authorization: Bearer test-token-123",
                                              "Origin: http://localhost:" + own}).status_code, 403L, "container: internal port in origin");
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:18999"}).status_code, 401L, "container: no token");
        harness.stop();
    }
    // Container-Modus ohne Token startet nicht: die Routen bleiben aus.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_HOST", "0.0.0.0");
        harness.set_env("TILE_COMPILE_KI_CONTAINER", "1");
        harness.set_env("TILE_COMPILE_DOCKER_BIND", "127.0.0.1");
        harness.set_env("TILE_COMPILE_PUBLIC_PORT", "18999");
        harness.start();
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:18999"}).status_code, 404L, "container mode needs a token to start");
        harness.stop();
    }
    // Container-Modus verlangt, aber Docker veroeffentlicht ins LAN: bleibt aus.
    {
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
        harness.set_env("TILE_COMPILE_HOST", "0.0.0.0");
        harness.set_env("TILE_COMPILE_KI_CONTAINER", "1");
        harness.set_env("TILE_COMPILE_DOCKER_BIND", "0.0.0.0");
        harness.set_env("TILE_COMPILE_PUBLIC_PORT", "18999");
        harness.set_env("TILE_COMPILE_MCP_TOKEN", "test-token-123");
        harness.start();
        expect_equal(mcp_post(harness, ping, {"Host: 127.0.0.1:18999", "Authorization: Bearer test-token-123"}).status_code,
                     404L, "container mode stays off when the port is published to the LAN");
        harness.stop();
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <backend> <cli> <runner> <repo_root>\n", argv[0]);
        return 2;
    }
    try {
        regeln_ohne_server();
        return laeufe(argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
