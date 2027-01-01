#pragma once
#include "app_state.hpp"
#include "crow_app.hpp"
#include "services/ki/ki_grenze.hpp"
#include <memory>
#include <string>

namespace tile_compile::routes {

/// @brief Die Routen unter /api/ki ausser `ereignisse` (docs/api/ki_mcp_contract_de.md, 9.2).
/// @details `pfad` ist der Teil hinter /api/ki/. Die lokale Grenze hat der Aufrufer schon geprueft.
crow::response ki_api(const std::shared_ptr<AppState>& state, CrowApp& app, const tile_compile::ki::GrenzKonfig& grenze,
                      const crow::request& req, const std::string& pfad);

/// @brief Die lokale Grenze mit oder ohne Netzzugang: 0 = erlaubt, sonst der HTTP-Status.
int ki_grenze_status(const std::shared_ptr<AppState>& state, const tile_compile::ki::GrenzKonfig& grenze, const crow::request& req, bool mit_token);

/// @brief Registriert den WebSocket /ws/ki.
void register_ki_ws(CrowApp& app, std::shared_ptr<AppState> state, const tile_compile::ki::GrenzKonfig& grenze);

}  // namespace tile_compile::routes
