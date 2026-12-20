#pragma once
// Gemeinsame Helfer der MCP- und Werkzeug-Tests.

#include "backend_test_harness.hpp"

#include <string>
#include <vector>

inline nlohmann::json rpc(const std::string& method, const nlohmann::json& params = nlohmann::json::object(),
                          const nlohmann::json& id = 1) {
    nlohmann::json msg = {{"jsonrpc", "2.0"}, {"method", method}, {"params", params}};
    if (!id.is_null()) msg["id"] = id;
    return msg;
}

inline HttpResponse mcp_post(const BackendHarness& harness, const nlohmann::json& message,
                             std::vector<std::string> headers = {}) {
    headers.push_back("Content-Type: application/json");
    headers.push_back("Accept: application/json, text/event-stream");
    return harness.post_raw("/mcp", message.dump(), headers);
}

inline nlohmann::json mcp_json(const BackendHarness& harness, const nlohmann::json& message,
                               std::vector<std::string> headers = {}) {
    const HttpResponse response = mcp_post(harness, message, std::move(headers));
    auto parsed = nlohmann::json::parse(response.body, nullptr, false);
    if (parsed.is_discarded()) throw TestFailure("invalid JSON from /mcp: " + response.body);
    parsed["_http_status"] = response.status_code;
    return parsed;
}

/// tools/call; liefert structuredContent mit `_isError`.
inline nlohmann::json werkzeug(const BackendHarness& harness, const std::string& name,
                               const nlohmann::json& arguments = nlohmann::json::object()) {
    const auto reply = mcp_json(harness, rpc("tools/call", {{"name", name}, {"arguments", arguments}}),
                                {"MCP-Protocol-Version: 2025-11-25"});
    if (!reply.contains("result")) throw TestFailure("tools/call " + name + " without result: " + reply.dump());
    nlohmann::json out = reply["result"].value("structuredContent", nlohmann::json::object());
    out["_isError"] = reply["result"].value("isError", false);
    out["_content"] = reply["result"].value("content", nlohmann::json::array());
    return out;
}
