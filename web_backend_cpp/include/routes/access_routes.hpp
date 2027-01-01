#pragma once
#include "app_state.hpp"
#include "crow_app.hpp"
#include <memory>
#include <optional>

/// @brief Registers the pairing, its page and the devices (docs/api/v4_access_de.md), and what devices are refused
/// beyond the level of a route.
void register_access_routes(CrowApp& app, std::shared_ptr<AppState> state);

/// @brief What a device may not ask for even where its route is open to it; nothing if it may.
/// @details Program paths, folders outside the runs, cards that start something.
std::optional<V4Answer> device_refusal(const std::shared_ptr<AppState>& state, const crow::request& req, const access_control::Caller& caller);

/// @brief Who opens a WebSocket, if that is allowed.
/// @details Crow runs the middlewares before an upgrade but ignores their answers, so each onaccept asks here.
std::optional<access_control::Caller> channel_caller(const std::shared_ptr<AppState>& state, const crow::request& req);

/// @brief The pairing page itself, for "/pair/" (see serve_v4_page).
crow::response serve_pair_page();
