#pragma once
#include "app_state.hpp"
#include <crow.h>
#include <memory>
#include <optional>
#include <string>

/// @brief What in a request from another device only the computer itself may say; nothing if there is no such thing.
/// @details Program paths, and folders that are no run: files are read by way of a run's folder.
std::optional<std::string> reserved_field(const std::shared_ptr<AppState>& state, const crow::request& req);
