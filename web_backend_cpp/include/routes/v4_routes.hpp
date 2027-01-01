#pragma once
#include "app_state.hpp"
#include "crow_app.hpp"
#include <memory>

/// @brief Registers what the web interface needs beside the routes of all: shared values, orders and its files at /ui/.
/// @details docs/api/v4_state_orders_de.md.
void register_v4_routes(CrowApp& app, std::shared_ptr<AppState> state);

/// @brief True if the bundle of the web interface (web_frontend_v4) is there now.
bool is_ui_installed(const AppState& state);

/// @brief The page itself, for "/ui/". Crow takes that for the same route as "/ui", so main's route for the rest asks here.
crow::response serve_ui_page(const AppState& state);

/// @brief Leads from /v4 and all below it, its address in v0.7.0, to the same place at /ui/. The query stays.
crow::response redirect_v4_to_ui(const crow::request& req);
