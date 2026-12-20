#pragma once
#include "app_state.hpp"
#include "crow_app.hpp"
#include <memory>

namespace tile_compile::routes {

/// @brief Registriert /mcp und die M1-Routen unter /api/ki (docs/api/ki_mcp_contract_de.md).
void register_mcp_routes(CrowApp& app, std::shared_ptr<AppState> state);

}  // namespace tile_compile::routes
