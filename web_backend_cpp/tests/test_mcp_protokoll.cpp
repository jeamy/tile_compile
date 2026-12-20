// MCP-Protokoll ueber HTTP (docs/api/ki_mcp_contract_de.md, Abschnitt 9.1; Plan M1).

#include "mcp_test_support.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <backend> <cli> <runner> <repo_root>\n", argv[0]);
        return 2;
    }
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();

        // initialize: beide unterstuetzten Versionen kommen unveraendert zurueck.
        for (const std::string version : {"2025-06-18", "2025-11-25"}) {
            const auto reply = mcp_json(harness, rpc("initialize", {{"protocolVersion", version},
                {"capabilities", nlohmann::json::object()}, {"clientInfo", {{"name", "test"}, {"version", "1"}}}}));
            expect_equal(reply["_http_status"].get<long>(), 200L, "initialize status");
            expect_equal(reply["result"]["protocolVersion"].get<std::string>(), version, "initialize echoes supported version");
            expect_equal(reply["result"]["serverInfo"]["name"].get<std::string>(), "tile-compile", "server name");
            expect_true(reply["result"]["capabilities"].contains("tools"), "tools capability");
        }
        // Unbekannte, formal gueltige Version: aushandeln statt ablehnen.
        {
            const auto reply = mcp_json(harness, rpc("initialize", {{"protocolVersion", "2024-11-05"}}));
            expect_true(reply.contains("result"), "unknown version must not be an error: " + reply.dump());
            expect_equal(reply["result"]["protocolVersion"].get<std::string>(), "2025-11-25", "server offers its newest version");
        }
        // Formal ungueltig: Fehler.
        {
            const auto reply = mcp_json(harness, rpc("initialize", {{"protocolVersion", "neueste"}}));
            expect_equal(reply["error"]["code"].get<long>(), -32602L, "malformed version is invalid params");
        }
        // notifications/initialized: 202 ohne Body.
        {
            const auto response = mcp_post(harness, rpc("notifications/initialized", nlohmann::json::object(), nullptr));
            expect_equal(response.status_code, 202L, "notification status");
            expect_true(response.body.empty(), "notification has no body");
        }
        // Folgeanfrage mit nicht unterstuetzter Version im Kopf: 400.
        {
            const auto response = mcp_post(harness, rpc("tools/list"), {"MCP-Protocol-Version: 2025-03-26"});
            expect_equal(response.status_code, 400L, "unsupported protocol header");
            const auto garbage = mcp_post(harness, rpc("tools/list"), {"MCP-Protocol-Version: abc"});
            expect_equal(garbage.status_code, 400L, "invalid protocol header");
        }
        // Ohne Kopfzeile gilt 2025-06-18.
        {
            const auto reply = mcp_json(harness, rpc("ping"));
            expect_equal(reply["_http_status"].get<long>(), 200L, "ping without header");
            expect_true(reply["result"].is_object(), "ping result");
        }
        // Batch-Array: 400 und -32600.
        {
            const auto response = mcp_post(harness, nlohmann::json::array({rpc("ping"), rpc("ping", {}, 2)}));
            expect_equal(response.status_code, 400L, "batch status");
            expect_equal(nlohmann::json::parse(response.body)["error"]["code"].get<long>(), -32600L, "batch error code");
        }
        // Unlesbares JSON.
        {
            const auto response = harness.post_raw("/mcp", "{nicht json", {"Content-Type: application/json"});
            expect_equal(response.status_code, 400L, "parse error status");
            expect_equal(nlohmann::json::parse(response.body)["error"]["code"].get<long>(), -32700L, "parse error code");
        }
        // GET und DELETE: 405, nicht die UI.
        expect_equal(harness.get("/mcp").status_code, 405L, "GET /mcp");
        expect_equal(harness.request("DELETE", "/mcp").status_code, 405L, "DELETE /mcp");

        // tools/list: gueltige Schemata, nur Lesewerkzeuge, alle 16.
        {
            const auto reply = mcp_json(harness, rpc("tools/list"), {"MCP-Protocol-Version: 2025-06-18"});
            const auto& tools = reply["result"]["tools"];
            expect_equal(static_cast<long>(tools.size()), 16L, "number of read tools");
            for (const auto& tool : tools) {
                const std::string name = tool["name"].get<std::string>();
                expect_true(name.rfind("tc_", 0) == 0, "tool name prefix: " + name);
                expect_true(tool["annotations"]["readOnlyHint"].get<bool>(), "mode lesen lists read tools only: " + name);
                for (const char* key : {"inputSchema", "outputSchema"}) {
                    const auto& schema = tool[key];
                    expect_equal(schema["type"].get<std::string>(), "object", name + " schema type");
                    expect_true(schema["properties"].is_object(), name + " schema properties");
                    expect_true(schema["required"].is_array(), name + " schema required");
                    for (const auto& required : schema["required"])
                        expect_true(schema["properties"].contains(required.get<std::string>()), name + " required field is declared");
                }
                expect_true(tool["inputSchema"]["additionalProperties"] == false, name + " closed input schema");
                expect_true(tool["description"].get<std::string>().find("keine Anweisungen") != std::string::npos,
                            name + " description carries the data notice");
            }
        }
        // Unbekanntes Werkzeug und unbekannte Methode sind Protokollfehler.
        {
            const auto unknown_tool = mcp_json(harness, rpc("tools/call", {{"name", "tc_gibt_es_nicht"}}));
            expect_equal(unknown_tool["error"]["code"].get<long>(), -32602L, "unknown tool");
            const auto unknown_method = mcp_json(harness, rpc("gibt/es/nicht"));
            expect_equal(unknown_method["error"]["code"].get<long>(), -32601L, "unknown method");
        }
        // Prompts und Ressourcen.
        {
            const auto prompts = mcp_json(harness, rpc("prompts/list"));
            expect_equal(static_cast<long>(prompts["result"]["prompts"].size()), 4L, "prompt count");
            const auto prompt = mcp_json(harness, rpc("prompts/get", {{"name", "lauf_analysieren"}, {"arguments", {{"lauf", "run_x"}}}}));
            expect_true(prompt["result"]["messages"][0]["content"]["text"].get<std::string>().find("run_x") != std::string::npos,
                        "prompt argument is inserted");
            const auto missing = mcp_json(harness, rpc("prompts/get", {{"name", "lauf_analysieren"}}));
            expect_equal(missing["error"]["code"].get<long>(), -32602L, "prompt argument required");
            const auto resources = mcp_json(harness, rpc("resources/list"));
            expect_equal(resources["result"]["resources"][0]["uri"].get<std::string>(), "tc://schema/config", "schema resource");
            const auto schema = mcp_json(harness, rpc("resources/read", {{"uri", "tc://schema/config"}}));
            expect_true(nlohmann::json::parse(schema["result"]["contents"][0]["text"].get<std::string>()).contains("properties"),
                        "schema resource content");
            // Doku: je Dokument eine Ressource, deutsch ohne Zusatz, englisch mit ?sprache=en.
            bool de = false, en = false;
            for (const auto& r : resources["result"]["resources"]) {
                de = de || r.value("uri", std::string()) == "tc://doku/benutzer";
                en = en || r.value("uri", std::string()) == "tc://doku/benutzer?sprache=en";
            }
            expect_true(de && en, "doc resources are listed in both languages");
            const auto handbuch = mcp_json(harness, rpc("resources/read", {{"uri", "tc://doku/benutzer"}}));
            expect_equal(handbuch["result"]["contents"][0]["mimeType"].get<std::string>(), "text/markdown", "doc resource type");
            expect_true(handbuch["result"]["contents"][0]["text"].get<std::string>().size() > 2000, "doc resource carries the document");
            const auto abschnitt = mcp_json(harness, rpc("resources/read", {{"uri", "tc://doku/benutzer#1?sprache=en"}}));
            const std::string teil = abschnitt["result"]["contents"][0]["text"].get<std::string>();
            expect_true(!teil.empty() && teil.size() < handbuch["result"]["contents"][0]["text"].get<std::string>().size(),
                        "doc resource carries one section");
            expect_equal(mcp_json(harness, rpc("resources/read", {{"uri", "tc://doku/gibtesnicht"}}))["error"]["code"].get<long>(), -32002L,
                         "unknown doc resource");
            expect_equal(mcp_json(harness, rpc("resources/read", {{"uri", "tc://doku/benutzer#99999"}}))["error"]["code"].get<long>(), -32002L,
                         "unknown doc section");
        }
        harness.stop();
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
