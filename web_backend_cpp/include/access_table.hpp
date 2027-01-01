#pragma once
// What a request from the network has to be allowed for each route (docs/api/v4_access_de.md, section 3).
//
// Every route of the backend stands here, written as in its CROW_ROUTE. What is missing counts as `local`:
// a route somebody adds is closed to the network until it gets a line. test_access.cpp compares both.
#include <string>
#include <string_view>
#include <vector>

namespace access_control {

/// In rising order: each may what those before it may.
enum class Level { everyone, view, operate, local };

inline const char* level_name(Level level) {
    switch (level) {
        case Level::everyone: return "none";
        case Level::view: return "view";
        case Level::operate: return "operate";
        case Level::local: return "local";
    }
    return "none";
}

struct Route {
    const char* methods;  ///< separated by blanks; GET covers HEAD
    const char* path;
    Level level;
    bool ki{false};  ///< asks the built-in KI or reads what it said
};

inline const std::vector<Route>& routes() {
    using enum Level;
    static const std::vector<Route> table = {
        // The pairing and its page. The three pages at the end lead a stranger there.
        {"GET", "/pair", everyone}, {"GET", "/pair/", everyone}, {"GET", "/pair/<path>", everyone},
        {"GET", "/api/access/me", everyone}, {"POST", "/api/access/pair", everyone}, {"POST", "/api/access/owner", everyone},
        {"POST", "/api/access/leave", view},
        {"GET", "/api/access/addresses", local}, {"POST DELETE", "/api/access/codes", local}, {"GET", "/api/access/devices", local},
        {"PATCH DELETE", "/api/access/devices/<string>", local},

        {"GET", "/", view}, {"GET", "/ui", view}, {"GET", "/ui/", view}, {"GET", "/ui/<path>", view},
        {"GET", "/v4", view}, {"GET", "/v4/", view}, {"GET", "/v4/<path>", view}, {"GET", "/<path>", local}, {"GET", "/api/<path>", local},

        {"GET", "/api/health", view}, {"GET", "/api/version", view},
        {"GET", "/api/app/state", view}, {"GET", "/api/app/ui-state", view}, {"POST", "/api/app/ui-state", operate},
        {"GET", "/api/app/constants", view}, {"GET", "/api/app/ui-events", view},
        {"GET", "/api/app/state/v4", view}, {"GET", "/api/app/state/v4/<string>", view}, {"PUT", "/api/app/state/v4/<string>", operate},
        {"GET", "/api/orders", view}, {"GET", "/api/orders/<string>", view}, {"POST", "/api/orders/<string>/release", operate},
        {"GET", "/api/ws/system", view}, {"GET", "/api/ws/runs/<string>", view}, {"GET", "/api/ws/jobs/<string>", view},
        {"GET", "/api/jobs", view}, {"GET", "/api/jobs/<string>", view}, {"POST", "/api/jobs/<string>/cancel", operate},

        {"GET", "/api/fs/roots", operate}, {"GET", "/api/fs/list", operate}, {"POST", "/api/fs/grant-root", local}, {"POST", "/api/fs/open", local},

        {"POST", "/api/scan", operate}, {"GET", "/api/scan/latest", view}, {"GET", "/api/scan/quality", view},
        {"POST", "/api/scan/metrics", operate}, {"GET", "/api/scan/metrics/latest", view}, {"GET", "/api/guardrails", view},

        {"GET", "/api/config/schema", view}, {"GET", "/api/config/defaults", view}, {"GET", "/api/config/current", view},
        {"GET", "/api/config/presets", view}, {"GET", "/api/config/revisions", view}, {"GET", "/api/config/revisions/<string>", view},
        {"POST", "/api/config/validate", operate}, {"POST", "/api/config/save", operate}, {"POST", "/api/config/patch", operate},
        {"POST", "/api/config/presets/apply", operate}, {"POST", "/api/config/revisions/<string>/restore", operate},

        {"GET", "/api/runs", view}, {"POST", "/api/runs/start", operate}, {"GET", "/api/runs/<string>/status", view},
        {"GET", "/api/runs/<string>/config", view}, {"GET", "/api/runs/<string>/config-revisions", view},
        {"GET", "/api/runs/<string>/config-revisions/<string>", view}, {"POST", "/api/runs/<string>/config-revisions/<string>/restore", operate},
        {"GET", "/api/runs/<string>/logs", view}, {"GET", "/api/runs/<string>/artifacts", view}, {"GET", "/api/runs/<string>/artifacts/view", view},
        {"GET", "/api/runs/<string>/artifacts/raw/<path>", view}, {"GET", "/api/runs/<string>/image-preview", view},
        {"GET", "/api/runs/<string>/stats/status", view}, {"POST", "/api/runs/<string>/stats", operate},
        {"POST", "/api/runs/<string>/stop", operate}, {"POST", "/api/runs/<string>/resume", operate},
        {"POST", "/api/runs/<string>/hme-preview", operate}, {"POST", "/api/runs/<string>/bge-preview", operate},
        {"POST", "/api/runs/<string>/set-current", operate}, {"POST", "/api/runs/<string>/delete", local},

        {"POST", "/api/tools/astrometry/detect", operate}, {"POST", "/api/tools/astrometry/solve", operate},
        {"POST", "/api/tools/astrometry/save-solved", operate}, {"POST", "/api/tools/astrometry/install-cli", local},
        {"POST", "/api/tools/astrometry/install-cli/retry", local}, {"POST", "/api/tools/astrometry/catalog/download", local},
        {"POST", "/api/tools/astrometry/catalog/download/retry", local}, {"POST", "/api/tools/astrometry/catalog/cancel", local},
        {"GET", "/api/tools/pcc/siril/status", operate}, {"POST", "/api/tools/pcc/siril/download-missing", local},
        {"POST", "/api/tools/pcc/siril/download-missing/retry", local}, {"POST", "/api/tools/pcc/siril/cancel", local},
        {"POST", "/api/tools/pcc/check-online", operate}, {"POST", "/api/tools/pcc/run", operate}, {"POST", "/api/tools/pcc/save-corrected", operate},
        {"GET", "/api/tools/preprocessing/defaults", view}, {"GET", "/api/tools/preprocessing/parameters", view},
        {"PATCH", "/api/tools/preprocessing/parameters", operate}, {"POST", "/api/tools/preprocessing/scan", operate},
        {"POST", "/api/tools/preprocessing/check", operate}, {"POST", "/api/tools/preprocessing/run", operate},
        {"POST", "/api/tools/preprocessing/cancel", operate}, {"GET", "/api/tools/preprocessing/status", view},
        {"GET", "/api/tools/preprocessing/report", view},

        // The live editor.
        {"POST", "/api/pi/live-image-chat/create", operate}, {"POST", "/api/pi/live-image-chat", operate},
        {"POST", "/api/pi/live-image-chat/repeat", operate}, {"POST", "/api/pi/live-image-chat/reapply", operate},
        {"POST", "/api/pi/live-image-chat/preview-operation", operate}, {"POST", "/api/pi/live-image-chat/adjust", operate},
        {"POST", "/api/pi/live-image-chat/undo", operate}, {"POST", "/api/pi/live-image-chat/redo", operate},
        {"POST", "/api/pi/live-image-chat/reset", operate}, {"POST", "/api/pi/live-image-chat/export", operate},
        {"POST", "/api/pi/live-image-chat/close", operate}, {"GET", "/api/pi/live-image-chat/presets", view},
        {"POST", "/api/pi/live-image-chat/presets/save-as", operate}, {"POST", "/api/pi/live-image-chat/presets/save", operate},
        {"POST", "/api/pi/live-image-chat/presets/apply", operate}, {"GET", "/api/pi/live-image-chat/old-copies", view},
        {"POST", "/api/pi/live-image-chat/old-copies/delete", local}, {"GET", "/api/pi/live-image-chat/history", view},
        {"GET", "/api/pi/live-image-chat/state", view}, {"GET", "/api/pi/live-image-chat/image", view},

        // The archive of finished runs, and what was learned from them.
        {"GET", "/api/pi/context", view}, {"GET", "/api/pi/active-context", view}, {"GET", "/api/pi/reason-codes", view},
        {"GET", "/api/pi/run-learning/capabilities", view}, {"GET", "/api/pi/run-learning", view}, {"GET", "/api/pi/run-learning/<string>", view},
        {"GET", "/api/pi/run-learning/<string>/history", view}, {"GET", "/api/pi/run-learning/<string>/snapshots/<string>", view},
        {"GET", "/api/pi/run-learning/<string>/preview", view}, {"GET", "/api/pi/run-contexts/<string>", view},
        {"POST", "/api/pi/run-learning/<string>/exclusion", local}, {"POST", "/api/pi/run-contexts/<string>/relink", local},
        {"GET", "/api/pi/tools", local}, {"POST", "/api/pi/tools/call", local}, {"GET", "/api/pi/retention", local},
        {"POST", "/api/pi/retention/maintenance", local}, {"POST", "/api/pi/retention/backup", local}, {"POST", "/api/pi/retention/restore", local},
        {"POST", "/api/pi/retention/reset", local}, {"POST", "/api/pi/retention/run/<string>/forget", local}, {"GET POST", "/api/pi/storage", local},
        {"GET", "/api/pi/assistant/capabilities", local}, {"GET", "/api/pi/assistant/run-context", local}, {"POST", "/api/pi/assistant/select-context", local},
        {"GET", "/api/pi/memories", local}, {"GET", "/api/pi/memories/export", local}, {"GET", "/api/pi/memories/index", local},
        {"GET", "/api/pi/memories/auto-promotion-shadow", local}, {"GET", "/api/pi/param-model/shadow-predictions", local},
        {"POST", "/api/pi/memories/import", local}, {"POST", "/api/pi/memories/dedupe", local}, {"POST", "/api/pi/memories/<string>/review", local},
        {"POST", "/api/pi/memories/<string>/outcome", local}, {"POST", "/api/pi/memories/<string>/promote", local},
        {"POST", "/api/pi/memories/evaluate-run", local}, {"POST", "/api/pi/memories/resume-feedback", local}, {"POST", "/api/pi/memories/retrieve", local},
        {"GET", "/api/pi/audit", local}, {"POST", "/api/pi/action-plans/validate", local}, {"POST", "/api/pi/action-plans/preview", local},
        {"GET", "/api/pi/action-plans/previews/<string>", local}, {"POST", "/api/pi/action-plans/previews/<string>/dismiss", local},
        {"POST", "/api/pi/action-plans/apply", local},

        // The built-in KI: /api/ki/<path> is one route, its parts are told here. Cards: see access_routes.cpp.
        {"GET", "/ws/ki", operate, true}, {"GET", "/api/ki/gespraeche", operate, true}, {"GET", "/api/ki/gespraeche/<string>", operate, true},
        {"GET", "/api/ki/verbrauch", operate, true}, {"POST", "/api/ki/bezug", operate, true}, {"GET", "/api/ki/karten/<string>", operate, true},
        {"POST", "/api/ki/karten/<string>/anwenden", operate, true}, {"POST", "/api/ki/karten/<string>/verwerfen", operate, true},
        {"GET", "/api/ki/ereignisse", local}, {"GET POST PUT DELETE", "/api/ki/<path>", local},
        {"GET POST DELETE PUT PATCH OPTIONS HEAD", "/mcp", local},
    };
    return table;
}

inline bool has_method(std::string_view methods, std::string_view method) {
    for (std::size_t at = 0; at < methods.size();) {
        const auto end = std::min(methods.find(' ', at), methods.size());
        if (methods.substr(at, end - at) == method) return true;
        at = end + 1;
    }
    return false;
}

/// True if `url` (without a query) is one of `pattern`. <string> stands for one part, <path> for all that follows.
inline bool matches(std::string_view pattern, std::string_view url) {
    while (true) {
        if (pattern == "<path>") return !url.empty();
        const auto a = pattern.find('/'), b = url.find('/');
        const auto part = pattern.substr(0, a), given = url.substr(0, b);
        if (part == "<string>" ? given.empty() : part != given) return false;
        if (a == std::string_view::npos || b == std::string_view::npos) return a == b;
        pattern.remove_prefix(a + 1);
        url.remove_prefix(b + 1);
    }
}

struct Needed {
    Level level{Level::local};
    bool ki{false};
};

/// What a request needs. Of several lines that fit the strictest counts; one with <path> only where no other fits.
inline Needed needed(std::string method, const std::string& url) {
    if (method == "HEAD") method = "GET";
    const Route* found = nullptr;
    bool found_open = false;
    for (const auto& route : routes()) {
        if (!has_method(route.methods, method) || !matches(route.path, url)) continue;
        const bool open = std::string_view(route.path).find("<path>") != std::string_view::npos;
        const bool better = !found || (found_open && !open) ||
                            (open == found_open && (open ? std::string_view(route.path).size() > std::string_view(found->path).size() : route.level > found->level));
        if (!better) continue;
        found = &route;
        found_open = open;
    }
    return found ? Needed{found->level, found->ki} : Needed{};
}

}  // namespace access_control
