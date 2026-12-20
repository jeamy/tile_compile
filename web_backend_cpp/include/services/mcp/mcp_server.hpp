#pragma once
// MCP ueber Streamable HTTP ohne Sitzung (docs/api/ki_mcp_contract_de.md, Abschnitt 9.1).
// Eine JSON-RPC-Nachricht je Anfrage, Antwort als application/json.

#include "services/werkzeuge/werkzeug_register.hpp"

#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile::mcp {

inline constexpr const char* kNeuesteVersion = "2025-11-25";

bool version_unterstuetzt(const std::string& version);

struct McpAntwort {
    int status{200};
    std::string body;   // leer bei 202
};

/// Verarbeitet den Rumpf einer POST-Anfrage an /mcp. `protokoll_kopf` ist der Wert der
/// Kopfzeile MCP-Protocol-Version ("" = fehlt).
McpAntwort verarbeite(const std::shared_ptr<AppState>& state, CrowApp& app, const std::string& body,
                      const std::string& protokoll_kopf, const std::string& client_name);

}  // namespace tile_compile::mcp
