#include "routes/v4_routes.hpp"
#include "routes/route_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

namespace fs = std::filesystem;
using namespace tile_compile::routes;

namespace {

crow::response respond(const V4Answer& answer) { return json_resp(answer.body, answer.status); }

crow::response refuse(int status, const std::string& code, const std::string& message) {
    return json_resp({{"error", {{"code", code}, {"message", message}, {"details", nlohmann::json::object()}}}}, status);
}

crow::response bad_name() {
    return refuse(400, "STATE_NAME_INVALID", "a name has up to 64 characters of a-z 0-9 _ . - and begins with a letter");
}

crow::response bad_request(const std::string& message) { return refuse(400, "BAD_REQUEST", message); }

/// The optional name of who asks; false if it is none.
bool read_by(const nlohmann::json& body, std::string& by) {
    if (!body.contains("by")) return true;
    if (!body["by"].is_string() || body["by"].get_ref<const std::string&>().size() > V4Store::max_by) return false;
    by = body["by"].get<std::string>();
    return true;
}

/// True for a name that bundlers give by content, as app-K3J7QWER.js: another content has another name.
bool named_by_content(const fs::path& file) {
    const std::string stem = file.stem().string();
    const auto cut = stem.find_last_of("-.");
    if (cut == std::string::npos || cut == 0 || stem.size() - cut - 1 < 8) return false;
    const std::string mark = stem.substr(cut + 1);
    const auto all = [&](auto fits) { return std::all_of(mark.begin(), mark.end(), fits); };
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    if (all([](char c) { return (c >= 'A' && c <= 'Z') || (c >= '2' && c <= '7'); }))
        return std::any_of(mark.begin(), mark.end(), [](char c) { return c >= 'A' && c <= 'Z'; });
    return all([&](char c) { return digit(c) || (c >= 'a' && c <= 'f'); }) && std::any_of(mark.begin(), mark.end(), digit) &&
           !std::all_of(mark.begin(), mark.end(), digit);
}

std::string content_type(const std::string& extension) {
    static const std::map<std::string, std::string> types = {
        {".html", "text/html; charset=utf-8"}, {".js", "text/javascript; charset=utf-8"}, {".mjs", "text/javascript; charset=utf-8"},
        {".css", "text/css; charset=utf-8"}, {".json", "application/json"}, {".map", "application/json"},
        {".webmanifest", "application/manifest+json"}, {".txt", "text/plain; charset=utf-8"}, {".svg", "image/svg+xml"},
        {".png", "image/png"}, {".jpg", "image/jpeg"}, {".jpeg", "image/jpeg"}, {".webp", "image/webp"}, {".ico", "image/x-icon"},
        {".woff2", "font/woff2"}, {".woff", "font/woff"}, {".ttf", "font/ttf"}, {".wasm", "application/wasm"}};
    const auto it = types.find(extension);
    return it == types.end() ? "application/octet-stream" : it->second;
}

/// A file below `root`, by its type and with how long a browser may keep it.
crow::response serve_file(const fs::path& root, const fs::path& asked) {
    std::error_code ec;
    const auto not_found = [] { return refuse(404, "NOT_FOUND", "no such file"); };
    if (asked.is_absolute() || asked.has_root_name()) return not_found();
    const fs::path file = (root / asked).lexically_normal();
    if (!BackendRuntime::is_within_root(file, root) || !fs::is_regular_file(file, ec)) return not_found();
    std::ifstream in(file, std::ios::binary);
    if (!in) return not_found();
    crow::response res(200, std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
    std::string extension = file.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    res.set_header("Content-Type", content_type(extension));
    res.set_header("X-Content-Type-Options", "nosniff");
    if (extension == ".html") {
        res.set_header("Cache-Control", "no-store");
        res.set_header("Content-Security-Policy", "frame-ancestors 'self'");
    } else {
        res.set_header("Cache-Control", named_by_content(file) ? "public, max-age=31536000, immutable" : "no-cache");
    }
    return res;
}

crow::response serve_ui(const fs::path& root, const std::string& path) {
    std::error_code ec;
    if (!fs::is_regular_file(root / "index.html", ec))
        return refuse(404, "UI_V4_NOT_INSTALLED", "the web interface is not installed here: the folder web_frontend_v4 (or TILE_COMPILE_UI_V4_DIR) is missing; the old one is at /v3/");
    // A place within the page has no extension; a missing file must not come back as the page.
    return serve_file(root, fs::path(path).extension().empty() ? fs::path("index.html") : fs::path(path));
}

}  // namespace

bool is_ui_installed(const AppState& state) {
    std::error_code ec;
    return fs::is_regular_file(state.runtime.ui_v4_dir / "index.html", ec);
}

crow::response serve_ui_page(const AppState& state) { return serve_ui(state.runtime.ui_v4_dir, ""); }

crow::response redirect_v4_to_ui(const crow::request& req) {
    std::string rest = req.raw_url.substr(std::string("/v4").size());
    if (rest.empty() || rest.front() != '/') rest.insert(0, "/");
    crow::response res;
    redirect_here(req, res, "/ui" + rest);
    return res;
}

void register_v4_routes(CrowApp& app, std::shared_ptr<AppState> state) {
    CROW_ROUTE(app, "/api/app/state/v4").methods("GET"_method)
    ([state]() { return respond(state->v4_store.values()); });

    CROW_ROUTE(app, "/api/app/state/v4/<string>").methods("GET"_method)
    ([state](const std::string& name) {
        if (!V4Store::valid_name(name)) return bad_name();
        return respond(state->v4_store.value(name));
    });

    CROW_ROUTE(app, "/api/app/state/v4/<string>").methods("PUT"_method)
    ([state](const crow::request& req, const std::string& name) {
        if (!V4Store::valid_name(name)) return bad_name();
        const auto body = nlohmann::json::parse(req.body, nullptr, false);
        if (!body.is_object()) return bad_request("invalid JSON");
        if (!body.contains("base_version") || !body["base_version"].is_number_unsigned()) return bad_request("base_version must be a version, or 0 for a new value");
        if (!body.contains("value")) return bad_request("value is missing");
        std::string by;
        if (!read_by(body, by)) return bad_request("by must be a short text");
        return respond(state->v4_store.put(name, body["base_version"].get<std::uint64_t>(), body["value"], by));
    });

    CROW_ROUTE(app, "/api/orders").methods("GET"_method)
    ([state](const crow::request& req) {
        const char* which = req.url_params.get("state");
        if (which && std::string(which) != "open") return bad_request("state may only be open");
        const int limit = std::clamp(parse_int_param(req, "limit", 100), 1, 500);
        return respond(state->v4_store.orders(which != nullptr, static_cast<std::size_t>(limit)));
    });

    CROW_ROUTE(app, "/api/orders/<string>").methods("GET"_method)
    ([state](const std::string& id) { return respond(state->v4_store.order(id)); });

    CROW_ROUTE(app, "/api/orders/<string>/release").methods("POST"_method)
    ([state](const crow::request& req, const std::string& id) {
        const auto body = req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body, nullptr, false);
        std::string by;
        if (!body.is_object() || !read_by(body, by)) return bad_request("by must be a short text");
        if (body.contains("force") && !body["force"].is_boolean()) return bad_request("force must be true or false");
        return respond(state->v4_store.release(id, by, body.value("force", false)));
    });

    // A fixed address, whatever lies at /ui/: the web interface and every version of the Pi Roam plugin read labels and
    // help of the parameters here. It stands before /ui/<path>, as Crow takes the first route that fits.
    CROW_ROUTE(app, "/ui/i18n/<path>")
    ([state](const std::string& path) { return serve_file(state->runtime.ui_dir / "i18n", path); });
    CROW_ROUTE(app, "/ui")
    ([](const crow::request& req) {
        crow::response res;
        redirect_here(req, res, "/ui/");
        return res;
    });
    CROW_ROUTE(app, "/ui/<path>")
    ([state](const std::string& path) { return serve_ui(state->runtime.ui_v4_dir, path); });
    CROW_ROUTE(app, "/v4")
    ([](const crow::request& req) { return redirect_v4_to_ui(req); });
    CROW_ROUTE(app, "/v4/<path>")
    ([](const crow::request& req, const std::string&) { return redirect_v4_to_ui(req); });
}
