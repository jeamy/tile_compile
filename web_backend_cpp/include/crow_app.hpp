#pragma once
#include "access_middleware.hpp"
#include "order_middleware.hpp"
#include "origin_guard.hpp"
#include <crow.h>

/// @brief What the guard has to know of a Crow request.
inline origin_guard::Request guard_request(const crow::request& req) {
    return {crow::method_name(req.method), req.url, req.get_header_value("Host"), req.get_header_value("Origin"),
            req.get_header_value("Referer"), req.get_header_value("Sec-Fetch-Site")};
}

/// @brief True if the request may be answered; else it is told in the log.
/// @details Crow runs no middleware for a WebSocket upgrade: ws_routes.cpp asks this in its onaccept handlers.
inline bool guard_allows(const crow::request& req) {
    const auto request = guard_request(req);
    const auto verdict = origin_guard::judge(request, origin_guard::config());
    origin_guard::report(verdict, request);
    return verdict == origin_guard::Verdict::allowed;
}

/// @brief Rejects requests of other web sites before any route runs (origin_guard.hpp).
/// @details No answer is open to every site: an origin gets CORS headers only when it is listed in
/// TILE_COMPILE_ALLOWED_ORIGINS. The user interface is served by this backend and needs none.
struct OriginGuardMiddleware {
    struct context {
        std::string cors_origin;
    };

    void before_handle(crow::request& req, crow::response& res, context& ctx) {
        const auto request = guard_request(req);
        const auto verdict = origin_guard::judge(request, origin_guard::config());
        if (verdict != origin_guard::Verdict::allowed) {
            origin_guard::report(verdict, request);
            const bool host = verdict == origin_guard::Verdict::host_not_allowed;
            res.code = 403;
            res.set_header("Content-Type", "application/json");
            res.write(host
                ? R"({"error":{"code":"HOST_NOT_ALLOWED","message":"The backend does not answer under this host name. Its log tells how to allow it (TILE_COMPILE_ALLOWED_HOSTS).","details":{}}})"
                : R"({"error":{"code":"ORIGIN_NOT_ALLOWED","message":"cross-site request rejected; TILE_COMPILE_ALLOWED_ORIGINS lets a page of yours in","details":{}}})");
            res.end();
            return;
        }
        const auto origin = origin_guard::parse_origin(request.origin);
        if (origin_guard::has_own_boundary(request.path) || !origin_guard::origin_is_listed(origin, origin_guard::config())) return;
        ctx.cors_origin = request.origin;
    }
    void after_handle(crow::request& req, crow::response& res, context& ctx) {
        std::string grant;
        grant.swap(ctx.cors_origin);
        // Crow answers OPTIONS itself, before it has read the headers: who asks isn't known here. The answer
        // holds no data, and the request that follows it is judged above.
        if (req.method == crow::HTTPMethod::Options) {
            if (origin_guard::config().origins.empty() || origin_guard::has_own_boundary(req.url)) return;
            grant = "*";
            // Crow closes the connection after the first 16 pieces of such an answer: room for three headers.
            res.headers.clear();
        } else if (!grant.empty()) {
            res.set_header("Vary", "Origin");
        }
        if (grant.empty()) return;
        res.set_header("Access-Control-Allow-Origin", grant);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept");
    }
};

/// @brief Crow application type shared by all route registration modules.
using CrowApp = crow::App<OriginGuardMiddleware, AccessMiddleware, OrderMiddleware>;
