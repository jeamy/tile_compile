#include "routes/access_routes.hpp"

#include "base64url.hpp"
#include "pair_page.hpp"
#include "program_paths.hpp"
#include "routes/route_utils.hpp"
#include "run_event_file.hpp"
#include "services/werkzeuge/schreibwerkzeuge.hpp"

#include <cctype>
#include <filesystem>

namespace fs = std::filesystem;
using namespace tile_compile::routes;
using access_control::Caller;
using access_control::Level;
using nlohmann::json;

namespace {

crow::response respond(const access_control::Answer& answer) {
    crow::response res = json_resp(answer.body, answer.status);
    res.set_header("Cache-Control", "no-store");
    if (!answer.cookie.empty()) res.set_header("Set-Cookie", answer.cookie);
    return res;
}

crow::response bad_request(const std::string& message) {
    return respond({400, {{"error", {{"code", "BAD_REQUEST"}, {"message", message}, {"details", json::object()}}}}, {}});
}

std::optional<std::string> text_field(const json& body, const char* name) {
    if (!body.is_object() || !body.contains(name) || !body[name].is_string()) return std::nullopt;
    return body[name].get<std::string>();
}

std::string percent_decoded(const std::string& text) {
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size() && std::isxdigit(static_cast<unsigned char>(text[i + 1])) && std::isxdigit(static_cast<unsigned char>(text[i + 2]))) {
            out += static_cast<char>(std::stoi(text.substr(i + 1, 2), nullptr, 16));
            i += 2;
        } else {
            out += text[i];
        }
    }
    return out;
}

/// True if a run named like this lies, or would lie, outside the folder of the runs.
bool is_outside_runs(const AppState& state, const std::string& named) {
    if (named.find_first_of("/\\") == std::string::npos && named != "..") return false;
    const fs::path path(named);
    return !BackendRuntime::is_within_root(path.is_absolute() ? path : state.runtime.runs_dir / path, state.runtime.runs_dir);
}

/// True if a folder is no run at all. Files are read by way of a run's folder, so any folder would do for any file.
bool is_no_run(const fs::path& dir) {
    std::error_code ec;
    return !fs::is_directory(dir / "artifacts", ec) && !find_run_event_file(dir);
}

/// Who may only look sees the runs, and no other folder by way of them. Who may operate also sees runs elsewhere.
bool looks_elsewhere(const AppState& state, const crow::request& req, bool may_operate) {
    const auto is_outside_runs = [may_operate](const AppState& app, const std::string& named) {
        if (!::is_outside_runs(app, named)) return false;
        return !may_operate || is_no_run(fs::path(named).is_absolute() ? fs::path(named) : app.runtime.runs_dir / named);
    };
    if (may_operate) {
        const char* path = req.url == "/api/config/current" ? req.url_params.get("path") : nullptr;
        const std::string extension = path ? fs::path(path).extension().string() : ".yaml";
        if (extension != ".yaml" && extension != ".yml") return true;
    }
    for (const char* name : {"run_dir", "runs_dir", "run_id"})
        if (const char* value = req.url_params.get(name); value && is_outside_runs(state, value)) return true;
    if (!may_operate && req.url == "/api/config/current" && req.url_params.get("path")) return true;
    if (!may_operate && req.url == "/api/config/presets" && req.url_params.get("dir")) return true;
    for (const std::string prefix : {"/api/runs/", "/api/ws/runs/"}) {
        if (req.url.rfind(prefix, 0) != 0) continue;
        const std::string id = req.url.substr(prefix.size(), req.url.find('/', prefix.size()) - prefix.size());
        // Both ways, whichever the route reads it by.
        if (is_outside_runs(state, decode_b64_run_id(id)) || is_outside_runs(state, decode_b64_run_id(percent_decoded(id)))) return true;
    }
    return false;
}

std::optional<V4Answer> program_refusal(const AppState& state, const json& body) {
    std::set<std::string> known;
    {
        std::lock_guard<std::mutex> lock(state.config_write_mutex);
        known = program_paths(read_file_str(state.runtime.default_config_path));
    }
    const auto field = foreign_program(body, known);
    if (!field) return std::nullopt;
    return access_refusal(403, "PROGRAM_PATH_LOCAL_ONLY", "which programs run is decided at the computer itself", {{"field", *field}});
}

}  // namespace

std::optional<V4Answer> device_refusal(const std::shared_ptr<AppState>& state, const crow::request& req, const Caller& caller) {
    if (!caller.is_device()) return std::nullopt;
    const auto local_only = [] { return access_refusal(403, "ACCESS_LEVEL", "this is done at the computer itself", {{"needed", "local"}}); };
    if (caller.level < Level::operate && looks_elsewhere(*state, req, false))
        return access_refusal(403, "ACCESS_LEVEL", "this device sees the runs only", {{"needed", "operate"}});
    if (looks_elsewhere(*state, req, true)) return local_only();
    if (req.method == crow::HTTPMethod::Get || req.body.empty()) {
        // A card's request has a body; without one it is refused by its route.
        return std::nullopt;
    }
    const auto body = json::parse(req.body, nullptr, false);
    if (body.is_discarded()) return std::nullopt;
    if (auto refused = program_refusal(*state, body)) return refused;
    if ((req.url == "/api/config/save" || req.url == "/api/config/patch") && body.is_object() && body.contains("path")) {
        const auto path = text_field(body, "path");
        std::error_code ec;
        if (path && !fs::equivalent(fs::path(*path).is_absolute() ? fs::path(*path) : state->runtime.project_root / *path, state->runtime.default_config_path, ec))
            return local_only();
    }
    const std::string cards = "/api/ki/karten/", apply = "/anwenden";
    if (req.url.rfind(cards, 0) == 0 && req.url.size() > cards.size() + apply.size() && req.url.compare(req.url.size() - apply.size(), apply.size(), apply) == 0) {
        const auto card = tile_compile::werkzeuge::karte_lesen(state, req.url.substr(cards.size(), req.url.size() - cards.size() - apply.size()));
        if (!card.code.empty()) return std::nullopt;  // its route tells
        const std::string tool = card.daten.value("werkzeug", std::string());
        // Runs are started, resumed and stopped where a person sees what they start.
        if (tool != "tc_config_vorschlag" && tool != "tc_live_editor") return local_only();
        return program_refusal(*state, card.daten.value("argumente", json::object()));
    }
    return std::nullopt;
}

std::optional<Caller> channel_caller(const std::shared_ptr<AppState>& state, const crow::request& req) {
    if (!guard_allows(req)) return std::nullopt;
    const auto caller = state->access.who(access_request(req));
    if (caller.level == Level::local) return caller;
    if (!state->access.settings().network || access_by_route(caller, "GET", req.url) || device_refusal(state, req, caller)) return std::nullopt;
    return caller;
}

namespace {

crow::response page_file(const char* type, const char* text) {
    crow::response res(200, text);
    res.set_header("Content-Type", type);
    res.set_header("Cache-Control", "no-store");
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'");
    return res;
}

}  // namespace

crow::response serve_pair_page() { return page_file("text/html; charset=utf-8", kPairHtml); }

void register_access_routes(CrowApp& app, std::shared_ptr<AppState> state) {
    auto& middleware = app.get_middleware<AccessMiddleware>();
    middleware.access = &state->access;
    middleware.look_closer = [state](const crow::request& req, const Caller& caller) { return device_refusal(state, req, caller); };

    CROW_ROUTE(app, "/pair")
    ([](const crow::request& req) {
        crow::response res;
        redirect_here(req, res, "/pair/");
        return res;
    });
    CROW_ROUTE(app, "/pair/<path>")
    ([](const std::string& path) {
        if (path == "pair.js") return page_file("text/javascript; charset=utf-8", kPairJs);
        if (path == "pair.css") return page_file("text/css; charset=utf-8", kPairCss);
        return crow::response(404);
    });

    CROW_ROUTE(app, "/api/access/me").methods("GET"_method)
    ([state](const crow::request& req) { return respond({200, state->access.me(state->access.who(access_request(req))), {}}); });

    CROW_ROUTE(app, "/api/access/pair").methods("POST"_method)
    ([state](const crow::request& req) {
        const auto body = json::parse(req.body, nullptr, false);
        const auto code = text_field(body, "code"), name = text_field(body, "name");
        if (!code || !name) return bad_request("code and name are needed");
        return respond(state->access.pair(access_request(req), *code, *name, text_field(body, "as").value_or("") == "key"));
    });

    CROW_ROUTE(app, "/api/access/owner").methods("POST"_method)
    ([state](const crow::request& req) {
        const auto key = text_field(json::parse(req.body, nullptr, false), "key");
        if (!key) return bad_request("key is needed");
        return respond(state->access.owner(access_request(req), *key));
    });

    CROW_ROUTE(app, "/api/access/leave").methods("POST"_method)
    ([state](const crow::request& req) {
        const auto caller = state->access.who(access_request(req));
        if (!caller.is_device()) return bad_request("this is no paired device");
        return respond(state->access.revoke(caller.device_id));
    });

    CROW_ROUTE(app, "/api/access/addresses").methods("GET"_method)
    ([state]() {
        json items = json::array();
        for (const auto& one : state->access.addresses())
            items.push_back({{"address", one.address}, {"interface", one.interface}, {"kind", one.kind}, {"url", one.url}});
        return respond({200, {{"items", items}}, {}});
    });

    CROW_ROUTE(app, "/api/access/codes").methods("POST"_method, "DELETE"_method)
    ([state](const crow::request& req) {
        if (req.method == crow::HTTPMethod::Delete) {
            state->access.drop_code();
            return respond({200, {{"ok", true}}, {}});
        }
        const auto body = json::parse(req.body, nullptr, false);
        const auto level = text_field(body, "level");
        if (!level || (*level != "view" && *level != "operate")) return bad_request("level must be view or operate");
        if (body.contains("address") && !body["address"].is_string()) return bad_request("address must be a text");
        if (body.contains("ki") && !body["ki"].is_boolean()) return bad_request("ki must be true or false");
        return respond(state->access.make_code(*level == "operate" ? Level::operate : Level::view, body.value("ki", true), body.value("address", std::string())));
    });

    CROW_ROUTE(app, "/api/access/devices").methods("GET"_method)
    ([state]() { return respond({200, state->access.devices(), {}}); });

    CROW_ROUTE(app, "/api/access/devices/<string>").methods("PATCH"_method, "DELETE"_method)
    ([state](const crow::request& req, const std::string& id) {
        if (req.method == crow::HTTPMethod::Delete) {
            auto answer = state->access.revoke(id);
            answer.cookie.clear();
            return respond(answer);
        }
        const auto body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return bad_request("invalid JSON");
        std::optional<std::string> name;
        std::optional<Level> level;
        std::optional<bool> ki;
        if (body.contains("name")) {
            name = access_control::Access::clean_name(text_field(body, "name").value_or(""));
            if (!name) return bad_request("name must be one line of up to 80 characters");
        }
        if (body.contains("level")) {
            const std::string wanted = text_field(body, "level").value_or("");
            if (wanted != "view" && wanted != "operate") return bad_request("level must be view or operate");
            level = wanted == "operate" ? Level::operate : Level::view;
        }
        if (body.contains("ki")) {
            if (!body["ki"].is_boolean()) return bad_request("ki must be true or false");
            ki = body["ki"].get<bool>();
        }
        return respond(state->access.change(id, name, level, ki));
    });
}
