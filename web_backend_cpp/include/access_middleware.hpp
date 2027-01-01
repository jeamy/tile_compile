#pragma once
// Judges each request by who is asking and what its route needs, before the route runs.
#include "access_control.hpp"
#include "services/ki/ki_grenze.hpp"

#include <crow.h>

#include <functional>
#include <iostream>
#include <mutex>
#include <optional>

/// @brief What the access control has to know of a Crow request.
inline access_control::Request access_request(const crow::request& req) {
    access_control::Request out;
    out.peer = req.remote_ip_address;
    out.host = req.get_header_value("Host");
    out.cookie = req.get_header_value("Cookie");
    out.authorization = req.get_header_value("Authorization");
    out.http_1_0 = req.http_ver_major == 1 && req.http_ver_minor == 0;
    out.mcp = req.url == "/mcp";
    for (const auto& [name, value] : req.headers) {
        const std::string header = tile_compile::ki::grenze_klein(name);
        for (const char* added : {"forwarded", "x-forwarded", "x-real-ip", "x-original-", "x-client-ip", "true-client-ip", "via", "cf-", "tailscale-", "x-envoy-", "x-proxy"})
            if (header.rfind(added, 0) == 0) out.forwarded = true;
    }
    const auto https = [&](const char* name) { return tile_compile::ki::grenze_klein(req.get_header_value(name)).rfind("https", 0) == 0; };
    out.https = https("X-Forwarded-Proto") || https("Origin");
    return out;
}

/// @brief Leads to another page here. Crow would make http:// of a bare path, also where the page came by https.
inline void redirect_here(const crow::request& req, crow::response& res, const std::string& path) {
    res.code = 302;
    res.set_header("Location", access_request(req).https ? "https://" + req.get_header_value("Host") + path : path);
}

inline V4Answer access_refusal(int status, const std::string& code, const std::string& message, nlohmann::json details = nlohmann::json::object()) {
    return {status, {{"error", {{"code", code}, {"message", message}, {"details", std::move(details)}}}}};
}

/// @brief Nothing if `caller` may send this request as far as its route goes.
inline std::optional<V4Answer> access_by_route(const access_control::Caller& caller, const std::string& method, const std::string& url) {
    const auto needed = access_control::needed(method, url);
    if (caller.level < needed.level) {
        if (caller.level == access_control::Level::everyone) return access_refusal(401, "ACCESS_REQUIRED", "not allowed");
        return access_refusal(403, "ACCESS_LEVEL", "this device may not do that", {{"needed", access_control::level_name(needed.level)}});
    }
    if (needed.ki && !caller.ki) return access_refusal(403, "ACCESS_KI", "this device may not use the KI");
    return std::nullopt;
}

struct AccessMiddleware {
    struct context {};

    access_control::Access* access{nullptr};
    /// What a device may not ask for even where its route is open to it (routes/access_routes.cpp).
    std::function<std::optional<V4Answer>(const crow::request&, const access_control::Caller&)> look_closer;

    void before_handle(crow::request& req, crow::response& res, context&) {
        if (!access) return;
        try {
            const auto caller = access->who(access_request(req));
            if (caller.level == access_control::Level::local) return;
            std::optional<V4Answer> refused;
            if (!access->settings().network) {
                refused = access_refusal(401, "ACCESS_REQUIRED", "not allowed");
                static std::once_flag told;
                std::call_once(told, [&] {
                    std::cerr << "[access] Refused a request that doesn't come from this computer directly (from " << req.remote_ip_address
                              << "). Phones, tablets and a proxy are let in with TILE_COMPILE_NETWORK=1, see docs/reference/access.md." << std::endl;
                });
            } else {
                refused = access_by_route(caller, crow::method_name(req.method), req.url);
                if (!refused && look_closer) refused = look_closer(req, caller);
                // Whoever opens the page is led to the pairing instead of an error.
                const bool page = req.url == "/" || req.url == "/ui" || req.url == "/ui/" || req.url == "/v4" || req.url == "/v4/";
                if (refused && refused->status == 401 && page && req.method == crow::HTTPMethod::Get) {
                    redirect_here(req, res, "/pair/");
                    res.end();
                    return;
                }
            }
            if (refused) answer(res, *refused);
        } catch (const std::exception& e) {
            std::cerr << "[access] A request could not be judged: " << e.what() << std::endl;
            answer(res, access_refusal(401, "ACCESS_REQUIRED", "not allowed"));
        }
    }
    void after_handle(crow::request&, crow::response&, context&) {}

private:
    static void answer(crow::response& res, const V4Answer& what) {
        res.code = what.status;
        res.set_header("Content-Type", "application/json");
        res.write(what.body.dump());
        res.end();
    }
};
