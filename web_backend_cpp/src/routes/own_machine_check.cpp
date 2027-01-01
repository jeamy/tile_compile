#include "routes/own_machine_check.hpp"

#include "base64url.hpp"
#include "program_paths.hpp"
#include "routes/route_utils.hpp"
#include "run_event_file.hpp"
#include "services/werkzeuge/schreibwerkzeuge.hpp"

#include <cctype>
#include <filesystem>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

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

/// True if `named` is a folder outside the runs that is no run: by way of it any file could be read.
bool is_no_run(const BackendRuntime& runtime, const std::string& named) {
    if (named.find_first_of("/\\") == std::string::npos && named != "..") return false;
    const fs::path dir = fs::path(named).is_absolute() ? fs::path(named) : runtime.runs_dir / named;
    std::error_code ec;
    return !BackendRuntime::is_within_root(dir, runtime.runs_dir) && !fs::is_directory(dir / "artifacts", ec) && !find_run_event_file(dir);
}

std::optional<std::string> program_in(const AppState& state, const json& body) {
    std::set<std::string> known;
    {
        std::lock_guard<std::mutex> lock(state.config_write_mutex);
        known = program_paths(tile_compile::routes::read_file_str(state.runtime.default_config_path));
    }
    return foreign_program(body, known);
}

}  // namespace

std::optional<std::string> reserved_field(const std::shared_ptr<AppState>& state, const crow::request& req) {
    for (const char* name : {"run_dir", "run_id"})
        if (const char* value = req.url_params.get(name); value && is_no_run(state->runtime, value)) return name;
    for (const std::string prefix : {"/api/runs/", "/api/ws/runs/"}) {
        if (req.url.rfind(prefix, 0) != 0) continue;
        const std::string id = req.url.substr(prefix.size(), req.url.find('/', prefix.size()) - prefix.size());
        // Both ways, whichever the route reads it by.
        if (is_no_run(state->runtime, decode_b64_run_id(id)) || is_no_run(state->runtime, decode_b64_run_id(percent_decoded(id)))) return "run_id";
    }
    if (const char* path = req.url == "/api/config/current" ? req.url_params.get("path") : nullptr) {
        const std::string extension = fs::path(path).extension().string();
        if (extension != ".yaml" && extension != ".yml") return "path";
    }
    if (req.method == crow::HTTPMethod::Get || req.body.empty()) return std::nullopt;
    const auto body = json::parse(req.body, nullptr, false);
    if (body.is_discarded()) return std::nullopt;  // the route tells
    if (const auto field = program_in(*state, body)) return field;
    const std::string cards = "/api/ki/karten/", apply = "/anwenden";
    if (req.url.rfind(cards, 0) == 0 && req.url.size() > cards.size() + apply.size() && req.url.compare(req.url.size() - apply.size(), apply.size(), apply) == 0) {
        const auto card = tile_compile::werkzeuge::karte_lesen(state, req.url.substr(cards.size(), req.url.size() - cards.size() - apply.size()));
        if (card.code.empty()) return program_in(*state, card.daten.value("argumente", json::object()));
    }
    return std::nullopt;
}
