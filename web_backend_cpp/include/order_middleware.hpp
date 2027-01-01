#pragma once
// Orders on every route that has an effect: a request whose JSON body names an order_id is written down
// before its route runs, and carried out only once (docs/api/v4_state_orders_de.md, section 2).
// Requests without order_id pass untouched, unless their JSON nests so deep that it would end the backend.
#include "access_middleware.hpp"
#include "json_guard.hpp"
#include "order_effect.hpp"
#include "sha256_hex.hpp"
#include "v4_store.hpp"

#include <crow.h>

#include <algorithm>
#include <exception>
#include <iostream>

struct OrderMiddleware {
    struct context {
        std::string order_id;  ///< set while a route carries out an order
    };

    V4Store* store{nullptr};
    access_control::Access* access{nullptr};

    void before_handle(crow::request& req, crow::response& res, context& ctx) {
        ctx.order_id.clear();
        if (!store || !may_have_effect(req.method) || req.url.rfind("/api/", 0) != 0) return;
        const auto start = req.body.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return;
        if ((req.body[start] == '{' || req.body[start] == '[') && json_nested_too_deep(req.body))
            return answer(res, refusal("JSON_TOO_DEEP", "the JSON nests too deep"));
        // The key may be written with escapes, as "order\u005fid".
        const bool named = req.body.find("order_id") != std::string::npos;
        if (!named && req.body.find('\\') == std::string::npos) return;
        try {
            auto body = nlohmann::json::parse(req.body, nullptr, false);
            const bool no_orders = takes_no_orders(req.url);
            // Meant as an order, and not readable as one: without its protection nothing is done.
            if (!body.is_object() && named && !no_orders)
                return answer(res, refusal("ORDER_INVALID", "the body names an order_id, but is no JSON object"));
            if (!body.is_object() || !body.contains("order_id")) return;
            if (no_orders)
                return answer(res, refusal("ORDER_NOT_SUPPORTED", "this route takes no orders"));
            OrderRequest order;
            if (const std::string wrong = read_order(body, order); !wrong.empty())
                return answer(res, refusal("ORDER_INVALID", wrong));
            // Who a paired device is, is known.
            if (const auto caller = access ? access->who(access_request(req)) : access_control::Caller{}; caller.is_device()) order.by = caller.device_name;
            order.method = crow::method_name(req.method);
            order.path = req.url;
            // The keys of a parsed object are sorted: their order in the text doesn't count.
            order.checksum = sha256_hex(order.method + "\n" + req.raw_url + "\n" + body.dump());
            for (const char* field : {"run_id", "run_name", "run_dir", "runs_dir", "input_dir", "path", "from_phase"})
                if (body.contains(field) && body[field].is_string() && body[field].get_ref<const std::string&>().size() <= 4096)
                    order.subject[field] = body[field];
            body.erase("expected");
            body.erase("claims");
            if (const auto known = store->accept(order)) return answer(res, *known);
            ctx.order_id = order.id;
            req.body = body.dump();
        } catch (const std::exception& e) {
            std::cerr << "[tile_compile_web_backend] An order could not be taken: " << e.what() << std::endl;
            answer(res, {500, {{"error", {{"code", "INTERNAL_ERROR"}, {"message", "the order could not be taken"}, {"details", nlohmann::json::object()}}}}});
        }
    }

    void after_handle(crow::request&, crow::response& res, context& ctx) {
        const std::string mark = res.get_header_value(kOrderEffectHeader);
        if (!mark.empty()) res.headers.erase(kOrderEffectHeader);
        if (ctx.order_id.empty()) return;
        std::string id;
        id.swap(ctx.order_id);
        try {
            const auto effect = mark == "none" ? V4Store::Effect::none : mark == "unknown" ? V4Store::Effect::unknown : V4Store::Effect::by_status;
            const std::string state = store->finish(id, res.code, res.body, effect);
            auto body = nlohmann::json::parse(res.body, nullptr, false);
            if (!body.is_object()) {
                if (state != "unclear") return;
                // A route that threw answers without words.
                body = {{"error", {{"code", "INTERNAL_ERROR"}, {"message", "the route failed; whether it had its effect is unknown"}, {"details", nlohmann::json::object()}}}};
                res.set_header("Content-Type", "application/json");
            }
            body["order_id"] = id;
            body["order_state"] = state;
            body["replayed"] = false;
            res.body = body.dump();
        } catch (const std::exception& e) {
            std::cerr << "[tile_compile_web_backend] The end of order " << id << " could not be noted: " << e.what() << std::endl;
        }
    }

private:
    static bool may_have_effect(crow::HTTPMethod method) {
        return method == crow::HTTPMethod::Post || method == crow::HTTPMethod::Put || method == crow::HTTPMethod::Patch || method == crow::HTTPMethod::Delete;
    }

    static bool takes_no_orders(const std::string& url) {
        for (const std::string prefix : {"/api/ki", "/api/orders", "/api/app/state/v4"})
            if (url.rfind(prefix, 0) == 0 && (url.size() == prefix.size() || url[prefix.size()] == '/')) return true;
        return false;
    }

    /// Takes order_id and order_by out of the body and reads the rest. Returns what is wrong, or nothing.
    static std::string read_order(nlohmann::json& body, OrderRequest& order) {
        if (!body["order_id"].is_string() || !V4Store::valid_order_id(body["order_id"].get<std::string>()))
            return "order_id must have 16 to 64 characters of A-Z a-z 0-9 _ -";
        order.id = body["order_id"].get<std::string>();
        body.erase("order_id");
        if (body.contains("order_by")) {
            if (!body["order_by"].is_string() || body["order_by"].get_ref<const std::string&>().size() > V4Store::max_by)
                return "order_by must be a short text";
            order.by = body["order_by"].get<std::string>();
            body.erase("order_by");
        }
        if (body.contains("expected")) {
            if (!body["expected"].is_object() || body["expected"].size() > 50) return "expected must be an object of versions by name";
            for (const auto& [name, version] : body["expected"].items()) {
                if (!V4Store::valid_name(name) || !version.is_number_unsigned()) return "expected must be an object of versions by name";
                order.expected[name] = version.get<std::uint64_t>();
            }
        }
        if (body.contains("claims")) {
            if (!body["claims"].is_array()) return "claims must be a list of names";
            for (const auto& claim : body["claims"]) {
                if (!claim.is_string()) return "claims must be a list of names";
                const auto it = order.expected.find(claim.get<std::string>());
                if (it == order.expected.end() || it->second == 0) return "claims must name values of expected that exist";
                if (std::find(order.claims.begin(), order.claims.end(), it->first) == order.claims.end()) order.claims.push_back(it->first);
            }
        }
        return {};
    }

    static V4Answer refusal(const std::string& code, const std::string& message) {
        return {400, {{"error", {{"code", code}, {"message", message}, {"details", nlohmann::json::object()}}}}};
    }

    static void answer(crow::response& res, const V4Answer& what) {
        res.code = what.status;
        res.set_header("Content-Type", "application/json");
        res.write(what.body.dump());
        res.end();
    }
};
