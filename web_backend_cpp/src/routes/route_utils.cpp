#include "routes/route_utils.hpp"
#include <filesystem>
#include <fstream>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace tile_compile::routes {

static nlohmann::json allowed_roots_json(const std::shared_ptr<AppState>& state) {
    nlohmann::json roots = nlohmann::json::array();
    for (const auto& root : state->runtime.allowed_roots()) roots.push_back(root.string());
    return roots;
}

crow::response json_resp(const nlohmann::json& j, int status) {
    crow::response res(status, j.dump());
    res.set_header("Content-Type", "application/json");
    return res;
}

crow::response err_resp(const std::string& msg, int status) {
    nlohmann::json err = nlohmann::json::object();
    err["error"] = msg;
    return json_resp(err, status);
}

crow::response err_resp(const std::string& code, const std::string& msg, int status) {
  nlohmann::json j = {
    {"error", true},
    {"code", code},
    {"message", msg}
  };
  return json_resp(j, status);
}

crow::response err_resp(const std::string& code, const std::string& msg, int status, const nlohmann::json& details) {
  nlohmann::json j = {
    {"error", true},
    {"code", code},
    {"message", msg}
  };
  if (!details.is_null()) {
    j["details"] = details;
  }
  return json_resp(j, status);
}

std::optional<crow::response> validate_path(const std::shared_ptr<AppState>& state,
                                           const std::string& path) {
    if (!state) {
        return had_no_effect(err_resp("internal_error", "Application state not available", 500));
    }
    
    if (path.empty()) {
        return err_resp("PATH_INVALID", "Path cannot be empty", 400, {{"path", path}});
    }
    
    auto resolved = state->runtime.resolve_input_path(fs::path(path), true);
    if (resolved.status == PathStatus::not_allowed) {
        return err_resp("PATH_NOT_ALLOWED", "Path is outside allowed roots", 403, {{"path", resolved.path.string()}, {"allowed_roots", allowed_roots_json(state)}});
    }
    if (resolved.status == PathStatus::not_found) {
        return err_resp("PATH_NOT_FOUND", "Path does not exist", 404, {{"path", resolved.path.string()}});
    }
    
    return std::nullopt;
}

std::optional<crow::response> validate_path(const std::shared_ptr<AppState>& state,
                                           fs::path& path,
                                           bool must_exist) {
    if (!state) {
        return had_no_effect(err_resp("internal_error", "Application state not available", 500));
    }
    auto resolved = state->runtime.resolve_input_path(path, must_exist);
    path = resolved.path;
    if (resolved.status == PathStatus::not_allowed) {
        return err_resp("PATH_NOT_ALLOWED", "Path is outside allowed roots", 403, {{"path", path.string()}, {"allowed_roots", allowed_roots_json(state)}});
    }
    if (resolved.status == PathStatus::not_found) {
        return err_resp("PATH_NOT_FOUND", "Path does not exist", 400, {{"path", path.string()}});
    }
    return std::nullopt;
}

std::optional<crow::response> validate_path(const std::shared_ptr<AppState>& state,
                                           fs::path& path,
                                           const std::string& label,
                                           bool must_exist) {
    if (!state) {
        return had_no_effect(err_resp("internal_error", "Application state not available", 500));
    }
    auto resolved = state->runtime.resolve_input_path(path, must_exist);
    path = resolved.path;
    if (resolved.status == PathStatus::not_allowed) {
        return err_resp("PATH_NOT_ALLOWED", label + " is outside allowed roots", 403, {{"path", path.string()}, {"allowed_roots", allowed_roots_json(state)}});
    }
    if (resolved.status == PathStatus::not_found) {
        return err_resp("PATH_NOT_FOUND", label + " does not exist", 400, {{"path", path.string()}});
    }
    return std::nullopt;
}

std::optional<crow::response> resolve_hinted_run_dir(const std::shared_ptr<AppState>& state,
                                                   const std::string& run_id,
                                                   const std::string& run_dir_hint,
                                                   std::filesystem::path& run_dir) {
    if (!state) {
        return had_no_effect(err_resp("internal_error", "Application state not available", 500));
    }
    if (run_dir_hint.empty()) {
        try {
            run_dir = state->runtime.resolve_run_dir(run_id);
        } catch (const std::exception& e) {
            return run_dir_error(e);
        }
        return std::nullopt;
    }
    auto resolved = state->runtime.resolve_input_path(fs::path(run_dir_hint), true);
    run_dir = resolved.path;
    if (resolved.status == PathStatus::not_allowed) {
        return err_resp("PATH_NOT_ALLOWED", "Path not allowed: " + run_dir.string(), 403,
                        {{"path", run_dir.string()}, {"allowed_roots", allowed_roots_json(state)}});
    }
    if (resolved.status == PathStatus::not_found || !fs::is_directory(run_dir)) {
        return err_resp("NOT_FOUND", "run directory not found", 404, {{"path", run_dir.string()}});
    }
    if (!state->runtime.register_run_dir(run_id, run_dir))
        return err_resp("RUN_ID_ALIAS_CONFLICT", "Run id does not identify this allowed directory", 409);
    return std::nullopt;
}

crow::response run_dir_error(const std::exception& error) {
    const auto* ambiguous = dynamic_cast<const RunIdAmbiguous*>(&error);
    const nlohmann::json details = ambiguous ? nlohmann::json{{"run_dirs", ambiguous->run_dirs}} : nlohmann::json::object();
    return json_resp({{"error", {{"code", ambiguous ? "RUN_ID_AMBIGUOUS" : "NOT_FOUND"}, {"message", error.what()}, {"details", details}}}},
                     ambiguous ? 409 : 404);
}

crow::response run_active_resp(const RunActivity& activity, const std::string& run_id, const std::filesystem::path& run_dir) {
    const std::string why = activity.reason == "job_stopping"
        ? "The run was stopped, but its process has not ended yet"
        : activity.reason == "being_deleted" ? "The run's files are being deleted"
        : activity.reason == "log_recent" ? "The run's log was written a short while ago and has no end. Another machine or a container may compute it"
        : activity.reason == "process_unknown_run" ? "A runner started on the command line computes a run in this runs directory, and which one can't be told"
        : "The run is still being computed or resumed";
    // The same form on every route, as the run routes have it: { error: { code, message, details } }.
    const nlohmann::json details = {
        {"run_id", run_id},
        {"run_dir", run_dir.string()},
        {"reason", activity.reason},
        {"job_id", activity.job_id.empty() ? nlohmann::json(nullptr) : nlohmann::json(activity.job_id)},
        {"job_type", activity.job_type.empty() ? nlohmann::json(nullptr) : nlohmann::json(activity.job_type)},
        {"pid", activity.pid ? nlohmann::json(*activity.pid) : nlohmann::json(nullptr)}
    };
    return json_resp({{"error", {{"code", "RUN_ACTIVE"}, {"message", why + ": " + run_dir.string()}, {"details", details}}}}, 409);
}

std::optional<crow::response> refuse_write_into_active_run(const std::shared_ptr<AppState>& state,
                                                           const std::filesystem::path& target,
                                                           std::unique_lock<std::mutex>& activity_lock) {
    if (canonical_run_dir(target, state->runtime.project_root) ==
        canonical_run_dir(state->runtime.default_config_path, state->runtime.project_root))
        return std::nullopt;
    activity_lock = std::unique_lock<std::mutex>(state->run_activity_mutex);
    const auto activity = find_run_activity_around(*state, target);
    if (!activity) return std::nullopt;
    return run_active_resp(*activity, activity->run_dir.filename().string(), activity->run_dir);
}

int parse_int_param(const crow::request& req, const std::string& param_name, int default_value) {
    try {
        auto param = req.url_params.get(param_name);
        if (param) {
            return std::stoi(param);
        }
    } catch (...) {
        // Silently fall back to default on parse error
    }
    return default_value;
}

std::string parse_string_param(const crow::request& req, const std::string& param_name, const std::string& default_value) {
    auto param = req.url_params.get(param_name);
    return param ? std::string(param) : default_value;
}

std::optional<nlohmann::json> parse_json_string(const std::string& raw) {
    auto parsed = nlohmann::json::parse(raw, nullptr, false);
    if (parsed.is_discarded()) return std::nullopt;
    return parsed;
}

YAML::Node json_to_yaml_node(const nlohmann::json& value) {
    if (value.is_object()) {
        YAML::Node node(YAML::NodeType::Map);
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (it.value().is_null()) continue;
            node[it.key()] = json_to_yaml_node(it.value());
        }
        return node;
    }
    if (value.is_array()) {
        YAML::Node node(YAML::NodeType::Sequence);
        for (const auto& item : value) node.push_back(json_to_yaml_node(item));
        return node;
    }
    if (value.is_boolean()) return YAML::Node(value.get<bool>());
    if (value.is_number_integer()) return YAML::Node(value.get<long long>());
    if (value.is_number_unsigned()) return YAML::Node(value.get<unsigned long long>());
    if (value.is_number_float()) {
        double d = value.get<double>();
        if (d != 0.0 && std::isfinite(d)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.4g", d);
            return YAML::Node(std::string(buf));
        }
        return YAML::Node(d);
    }
    if (value.is_null()) return YAML::Node();
    return YAML::Node(value.get<std::string>());
}

std::string yaml_dump(const nlohmann::json& value) {
    YAML::Node node = json_to_yaml_node(value);
    YAML::Emitter out;
    out.SetFloatPrecision(6);
    out.SetDoublePrecision(6);
    out << node;
    return std::string(out.c_str());
}

void set_dotted(nlohmann::json& root, const std::string& dotted_path, const nlohmann::json& value) {
    std::vector<std::string> parts;
    std::istringstream iss(dotted_path);
    std::string part;
    while (std::getline(iss, part, '.')) {
        if (!part.empty()) parts.push_back(part);
    }
    if (parts.empty()) return;

    nlohmann::json* node = &root;
    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        if (!node->contains(parts[i]) || !(*node)[parts[i]].is_object()) (*node)[parts[i]] = nlohmann::json::object();
        node = &(*node)[parts[i]];
    }
    (*node)[parts.back()] = value;
}

std::optional<nlohmann::json> parse_body(const crow::request& req) {
    if (req.body.empty()) return nlohmann::json::object();
    auto parsed = nlohmann::json::parse(req.body, nullptr, false);
    if (parsed.is_discarded()) return std::nullopt;
    if (!parsed.is_object()) return nlohmann::json::object();
    return parsed;
}

crow::response backend_command_failed(const std::string& message, const SubprocessResult& result) {
    return err_resp("BACKEND_COMMAND_FAILED", message, 502, {
        {"exit_code", result.exit_code},
        {"stdout", result.stdout_str},
        {"stderr", result.stderr_str},
    });
}

std::string read_file_str(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool write_file_str(const std::filesystem::path& path, const std::string& text) {
    if (!path.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out) return false;
    out << text;
    return static_cast<bool>(out);
}

nlohmann::json yaml_to_json(const YAML::Node& node) {
    if (!node || node.IsNull()) return nullptr;
    if (node.IsMap()) {
        nlohmann::json out = nlohmann::json::object();
        for (auto it = node.begin(); it != node.end(); ++it) {
            out[it->first.as<std::string>()] = yaml_to_json(it->second);
        }
        return out;
    }
    if (node.IsSequence()) {
        nlohmann::json out = nlohmann::json::array();
        for (auto it = node.begin(); it != node.end(); ++it) {
            out.push_back(yaml_to_json(*it));
        }
        return out;
    }
    try { return node.as<bool>(); } catch (...) {}
    try { return node.as<int>(); } catch (...) {}
    try { return node.as<double>(); } catch (...) {}
    try { return node.as<std::string>(); } catch (...) {}
    return nullptr;
}

std::optional<nlohmann::json> parse_yaml_text(const std::string& yaml_text) {
    if (yaml_text.empty()) return nlohmann::json::object();
    try {
        return yaml_to_json(YAML::Load(yaml_text));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<nlohmann::json> parse_yaml_file(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) return std::nullopt;
    try {
        return yaml_to_json(YAML::Load(f));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

} // namespace tile_compile::routes
