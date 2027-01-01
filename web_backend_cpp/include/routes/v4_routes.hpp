#pragma once
#include "app_state.hpp"
#include "crow_app.hpp"
#include <memory>

/// @brief Registers what web v4 needs beside the routes of all: shared values, orders and its files.
/// @details docs/api/v4_state_orders_de.md.
void register_v4_routes(CrowApp& app, std::shared_ptr<AppState> state);

/// @brief True if the bundle of web v4 is there now.
bool is_v4_installed(const AppState& state);

/// @brief The page itself, for "/v4/". Crow takes that for the same route as "/v4", so main's route for the rest asks here.
crow::response serve_v4_page(const AppState& state);
