#include "base64url.hpp"
#include "mounts.hpp"
#include "proc_scan.hpp"
#include "routes/runs_routes.hpp"
#include "run_id.hpp"
#include "sha256_hex.hpp"
#include "time_utils.hpp"
#include "routes/route_utils.hpp"
#include "services/report_generator.hpp"
#include "services/run_activity.hpp"
#include "tile_compile/core/run_space.hpp"
#include "services/run_inspector.hpp"
#include "subprocess_manager.hpp"
#include "services/config_revisions.hpp"
#include "services/scan_summary.hpp"
#include "services/hme_preview_service.hpp"
#include "services/bge_preview_service.hpp"
#include "services/preview_images.hpp"
#include "services/pi/pi_outcome_recorder.hpp"
#include "services/pi/pi_resume_scope.hpp"
#include "services/pi/pi_json_io.hpp"
#include "services/pi/pi_run_index.hpp"
#include "services/pi/pi_run_learning_store.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>
#include <fitsio.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <regex>
#include <thread>
#include <chrono>
#include <ctime>
#include <map>
#include <set>
#include <unordered_map>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static constexpr int kPreviewEdge = 1400;  ///< longest edge of a preview nobody gave a size for
static std::vector<unsigned char> render_fits_preview_png(const fs::path& path, int max_edge);

/// What a preview service made, in the wished size.
template <class Result>
static tile_compile::web::PreviewImage sized_preview(const Result& made, const std::string& code, int edge) {
    if (!made.ok) throw tile_compile::web::PreviewFailed(made.status, code, made.error);
    return tile_compile::web::make_preview_image(cv::imdecode(made.png, cv::IMREAD_COLOR), edge);
}

static crow::response bad_edge() {
    return tile_compile::routes::err_resp("BAD_REQUEST", "edge must be the longest edge in pixels, from 1 on", 400, nlohmann::json::object());
}

static void capture_pi_learning(const std::shared_ptr<AppState>& state, const std::string& run_id,
                                const fs::path& run_dir, const std::string& stage, const std::string& status) {
    tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
    const auto snapshot = store.capture(run_dir, run_id, stage, status);
    const char* keep_preview = std::getenv("TILE_COMPILE_PI_KEEP_RESULT_PREVIEW");
    if (status != "completed" || !keep_preview || std::string(keep_preview) != "1") return;
    for (const char* relative : {"outputs/stacked_rgb_hms.fits", "outputs/stacked_rgb_pcc.fits", "outputs/stacked_rgb_bge.fits",
                                  "outputs/stacked_rgb.fits", "outputs/stacked.fits", "outputs/stacked_luminance.fits"}) {
        const auto path = run_dir / relative;
        if (!fs::is_regular_file(path) || !state->runtime.is_path_allowed(path)) continue;
        try {
            store.save_preview(snapshot["run_uid"], snapshot["snapshot_id"], render_fits_preview_png(path, 512), relative);
        } catch (const std::exception&) {} // Optional visual aid cannot invalidate the metadata archive.
        break;
    }
}

static bool raw_sources_inside_run(const nlohmann::json& snapshot, const fs::path& run_dir) {
    std::vector<std::string> paths;
    const auto& source = snapshot["source"];
    if (source["original_input_dir"].is_string()) paths.push_back(source["original_input_dir"].get<std::string>());
    auto entries = [&](const nlohmann::json& manifest) {
        if (!manifest.is_object() || !manifest.contains("entries") || !manifest["entries"].is_array()) return;
        for (const auto& entry : manifest["entries"])
            if (entry.is_object() && entry.contains("path") && entry["path"].is_string())
                paths.push_back(entry["path"].get<std::string>());
    };
    entries(source["light_manifest"]);
    if (source["calibration"].is_object() && source["calibration"].contains("steps") && source["calibration"]["steps"].is_object()) {
        for (const auto& step : source["calibration"]["steps"].items()) {
            if (step.value().is_object() && step.value().contains("input_manifest")) entries(step.value()["input_manifest"]);
            if (step.value().is_object() && step.value().contains("path") && step.value()["path"].is_string())
                paths.push_back(step.value()["path"].get<std::string>());
        }
    }
    const auto base = fs::weakly_canonical(run_dir);
    for (const auto& text : paths) {
        if (text.empty() || !fs::path(text).is_absolute()) continue;
        const auto path = fs::weakly_canonical(fs::path(text));
        if (!fs::exists(path) || (fs::is_directory(path) && fs::is_empty(path))) continue;
        auto a = base.begin(), b = path.begin();
        for (; a != base.end() && b != path.end() && *a == *b; ++a, ++b) {}
        if (a == base.end()) return true;
    }
    return false;
}

static void record_completed_pi_outcomes(const std::shared_ptr<AppState>& state,
                                         const std::string& run_id, const fs::path& run_dir,
                                         const std::string& terminal_status = "completed") {
    try {
        const auto provenance = tile_compile::pi::read_json_file_opt(run_dir / "artifacts" / "pi_run_provenance.json").value_or(nlohmann::json::object());
        tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
        const auto identity = index.resolve(run_dir, provenance.value("run_uid", std::string()));
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        const auto previous = store.get(identity["run_uid"]);
        if (!previous || previous->value("status", std::string()) != terminal_status)
            capture_pi_learning(state, run_id, run_dir, "completion", terminal_status);
    } catch (const std::exception& e) {
        std::cerr << "PI run learning snapshot failed: " << e.what() << '\n';
    }
    if (terminal_status != "completed") return;
    try { tile_compile::pi::record_run_outcome_if_needed(state, run_id, run_dir); }
    catch (const std::exception&) {}
}

static crow::response json_resp(const nlohmann::json& j, int status = 200) {
    crow::response res(status, j.dump());
    res.set_header("Content-Type", "application/json");
    return res;
}
static crow::response err_resp(const std::string& msg, int status = 400) {
    std::string code = "BAD_REQUEST";
    if (status == 404) code = "NOT_FOUND";
    else if (status == 403) code = "FORBIDDEN";
    else if (status >= 500) code = "INTERNAL_ERROR";
    return json_resp({{"error", {{"code", code}, {"message", msg}, {"details", nlohmann::json::object()}}}}, status);
}
static crow::response err_resp(const std::string& code,
                               const std::string& msg,
                               int status,
                               const nlohmann::json& details) {
    return json_resp({{"error", {{"code", code}, {"message", msg}, {"details", details}}}}, status);
}

// There is exactly one reconstruction method; configs no longer carry a
// `method:` key (the runner rejects it fail-closed).
static constexpr const char* kSingleReconstructionMethod = "cfa_forward_drizzle_multiband";

/// @brief Resume section-scope check, mirroring the runner's own gates in
/// apps/runner_forward_drizzle.cpp: `resume_downstream_command` for
/// ASTROMETRY/BGE/PCC/HYPERMETRIC_STRETCH, and (since the config-scope
/// relaxation for the reconstruction resume points)
/// `validate_provenance`'s section-scoped path for GLOBAL_QUALITY/
/// FORWARD_DRIZZLE. Duplicated here deliberately: the backend previously
/// wrote a new config revision AND launched the resume subprocess
/// unconditionally, only to have the runner reject the exact same mismatch
/// a moment later after the write already happened -- e.g. the HMS config
/// dialog's "Apply & start resume" saved the edited config but the actual
/// re-stretch never visibly ran, because the runner's own gate rejected
/// changes outside {hypermetric_stretch, runtime_limits} (such as stale
/// chroma_denoise/pcc drift from an earlier resume) without the backend
/// ever surfacing that as an error. Checking it here, before any write or
/// subprocess launch, turns that silent no-op into an immediate, visible
/// 409 the existing resume-error toast already knows how to show.
/// GLOBAL_QUALITY/FORWARD_DRIZZLE additionally still require the
/// normalized-source/quality caches to exist (checked separately, not by
/// this function) since those are provenance/cache-based, not section-based.
/// Returns std::nullopt when the phase has no scope restriction (its own
/// separate provenance/cache-based checks apply instead) or when the check
/// cannot be evaluated (missing run_start revision) -- in both cases the
/// runner remains the fail-closed authority.
std::optional<std::string> downstream_resume_scope_violation(
        const fs::path& run_dir, const std::string& phase_upper,
        const std::string& new_yaml, const nlohmann::json& provenance) {
    // GLOBAL_QUALITY/FORWARD_DRIZZLE: the reused reconstruction predecessors
    // (NORMALIZED_CACHE, SAMPLING_GEOMETRY, COMMON_OVERLAP, SOURCE_QUALITY_
    // MAPS) are validated against their own recorded checkpoint hashes, not
    // against these config sections, so a change confined to them cannot
    // desync cache from config -- mirrors
    // allowed_reconstruction_resume_sections in the runner exactly.
    // `reconstruction` is deliberately excluded for both: its
    // `quality.pyramid` sub-key is only consumed while SOURCE_QUALITY_MAPS
    // is (re)built, which this path skips and reuses unvalidated, so an
    // edit there would otherwise be silently ignored instead of failing
    // loud or applying.
    // One copy of the phase -> allowed-section table (services/pi/pi_resume_scope.cpp), shared with the PI post-run advisor.
    const std::set<std::string>* allowed_ptr = tile_compile::pi::resume_allowed_sections(phase_upper);
    if (allowed_ptr == nullptr) return std::nullopt;
    const auto& allowed = *allowed_ptr;

    std::string orig_yaml;
    // Downstream resumes: the runner records in artifacts/downstream_state.json which config the persisted downstream
    // files were made with and from which phase on they may be reused (DownstreamState in runner_forward_drizzle.cpp).
    const auto& order = tile_compile::pi::resume_phases_latest_first();
    const auto position = [&order](const std::string& phase) { return std::find(order.begin(), order.end(), phase); };
    const bool reconstruction_resume = phase_upper == "GLOBAL_QUALITY" || phase_upper == "FORWARD_DRIZZLE";
    const fs::path state_path = run_dir / "artifacts" / "downstream_state.json";
    std::error_code state_ec;
    if (!reconstruction_resume && fs::is_regular_file(state_path, state_ec)) {
        std::string latest = "ASTROMETRY";  // unreadable: only a full downstream resume is safe
        try {
            const auto state_json = nlohmann::json::parse(tile_compile::routes::read_file_str(state_path));
            const auto yaml_text = state_json.at("config_yaml").get<std::string>();
            const auto phase = state_json.at("latest_resume_phase").get<std::string>();
            if (!yaml_text.empty() && position(phase) <= position("ASTROMETRY")) {
                orig_yaml = yaml_text;
                latest = phase;
            }
        } catch (...) {
        }
        if (position(phase_upper) < position(latest)) {
            return "FORWARD_STAGE_DOWNSTREAM_STATE_INCOMPLETE: " + phase_upper +
                   " cannot reuse the files of the previous resume (it did not finish or produced no new PCC result); "
                   "resume from " + latest + " or earlier";
        }
    }
    for (const auto& rev : list_run_config_revisions(run_dir)) {
        if (!orig_yaml.empty()) break;
        // Resumed before the runner kept that record: the run-start config may no longer be the right reference. The
        // runner derives it from the event log and decides.
        if (!reconstruction_resume && rev.source == "resume_selected_config") return std::nullopt;
        // list_run_config_revisions only populates path/source/created_at,
        // not yaml_text (that is read lazily elsewhere) -- read the file.
        if (rev.source == "run_start") {
            try {
                orig_yaml = tile_compile::routes::read_file_str(rev.path);
            } catch (...) {
            }
            break;
        }
    }
    if (orig_yaml.empty()) {
        // No recorded run-start config text to diff section-by-section
        // against (e.g. no artifacts/config_revisions/index.json at all --
        // older or lightly-instrumented runs). For GLOBAL_QUALITY/
        // FORWARD_DRIZZLE this used to be the ONLY check (a whole-file
        // sha256 compare against run_provenance.json's recorded hash, which
        // is always present once run_scope_ok passed); preserve that
        // stricter fallback here instead of silently accepting an
        // unverifiable config, since the runner's own validate_provenance
        // has the identical fallback (fails closed via
        // FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH when it can't resolve an
        // original config either) -- keeps the dry-run preflight honest
        // about what the resume subprocess will actually do.
        if (phase_upper == "GLOBAL_QUALITY" || phase_upper == "FORWARD_DRIZZLE") {
            const std::string expected_sha = provenance.contains("config") &&
                    provenance["config"].is_object()
                ? provenance["config"].value("sha256", std::string())
                : std::string();
            if (expected_sha.empty() ||
                sha256_hex(new_yaml) != expected_sha) {
                return "FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH: " + phase_upper +
                       " resume requires the run-start config unchanged when "
                       "no config revision history is available to verify a "
                       "scoped change against.";
            }
        }
        return std::nullopt;
    }

    auto section_map = [](const std::string& yaml_text) {
        std::map<std::string, std::string> out;
        try {
            const YAML::Node root = YAML::Load(yaml_text);
            for (const auto& kv : root) {
                YAML::Emitter e;
                e << kv.second;
                out[kv.first.as<std::string>()] = e.c_str();
            }
        } catch (...) {
        }
        return out;
    };
    const auto before = section_map(orig_yaml);
    const auto after = section_map(new_yaml);

    std::set<std::string> keys;
    for (const auto& [k, v] : before) keys.insert(k);
    for (const auto& [k, v] : after) keys.insert(k);
    std::string bad;
    for (const auto& k : keys) {
        if (allowed.count(k)) continue;
        const auto ia = before.find(k), ib = after.find(k);
        const std::string va = ia == before.end() ? std::string("<absent>") : ia->second;
        const std::string vb = ib == after.end() ? std::string("<absent>") : ib->second;
        if (va != vb) { if (!bad.empty()) bad += ", "; bad += k; }
    }
    if (bad.empty()) return std::nullopt;
    return "FORWARD_STAGE_CONFIG_SCOPE_MISMATCH: " + phase_upper +
           " resume allows changes only in the downstream sections, compared "
           "with the config the reused files were made with; changed outside scope: " + bad;
}

/// @brief Implements sanitize run id.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string sanitize_run_id(std::string value) {
    for (char& ch : value) {
        bool ok = (ch >= 'a' && ch <= 'z') ||
                  (ch >= 'A' && ch <= 'Z') ||
                  (ch >= '0' && ch <= '9') ||
                  ch == '.' || ch == '_' || ch == '-';
        if (!ok) ch = '_';
    }
    while (!value.empty() && value.front() == '_') value.erase(value.begin());
    while (!value.empty() && value.back() == '_') value.pop_back();
    if (value.empty()) value = "run";
    return value;
}

/// @brief A sanitized run id that is also a safe directory name.
/// @details sanitize_run_id keeps dots, so "." and ".." would name the runs
/// directory itself or its parent; they become "run".
static std::string sanitize_run_dir_name(const std::string& value) {
    std::string id = sanitize_run_id(value);
    if (id == "." || id == "..") id = "run";
    return id;
}

/// @brief Implements url decode component.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string url_decode_component(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        const char ch = value[i];
        if (ch == '%' && i + 2 < value.size() &&
            std::isxdigit(static_cast<unsigned char>(value[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(value[i + 2]))) {
            const std::string hex = value.substr(i + 1, 2);
            out.push_back(static_cast<char>(std::stoi(hex, nullptr, 16)));
            i += 2;
            continue;
        }
        if (ch == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(ch);
    }
    return out;
}

/// @brief Implements decode run id param.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string decode_run_id_param(std::string run_id) {
    if (run_id.rfind("b64_", 0) == 0) return decode_b64_run_id(run_id);
    if (run_id.find('%') == std::string::npos && run_id.find('+') == std::string::npos) return run_id;
    return url_decode_component(run_id);
}

/// @brief Implements current run timestamp.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string current_run_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto time_t_now = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &time_t_now);
#else
    localtime_r(&time_t_now, &tm_buf);
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

/// @brief Implements current run date minutes.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string current_run_date_minutes() {
    const auto now = std::chrono::system_clock::now();
    const auto time_t_now = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &time_t_now);
#else
    localtime_r(&time_t_now, &tm_buf);
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M");
    return oss.str();
}

/// @brief Builds effective run id.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string make_effective_run_id(const nlohmann::json& body) {
    const std::string raw_run_id = body.value("run_id", "");
    if (!raw_run_id.empty()) return sanitize_run_dir_name(raw_run_id);

    const std::string raw_run_name = body.value("run_name", "");
    const std::string base_name = raw_run_name.empty() ? std::string("run")
                                                       : sanitize_run_dir_name(raw_run_name);
    return base_name + "_" + current_run_timestamp();
}

/// @brief Builds queue root run id.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string make_queue_root_run_id(const nlohmann::json& body) {
    const std::string raw_run_id = body.value("run_id", "");
    if (!raw_run_id.empty()) return sanitize_run_dir_name(raw_run_id);

    const std::string raw_run_name = body.value("run_name", "");
    if (!raw_run_name.empty()) {
        return sanitize_run_dir_name(raw_run_name) + "_" + current_run_timestamp();
    }

    return current_run_date_minutes();
}

/// @brief Implements wildcard to regex.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string wildcard_to_regex(const std::string& pattern) {
    std::string out;
    out.reserve(pattern.size() * 2 + 4);
    out += '^';
    for (char ch : pattern) {
        switch (ch) {
            case '*': out += ".*"; break;
            case '?': out += '.'; break;
            case '.': case '+': case '(': case ')': case '[': case ']':
            case '{': case '}': case '^': case '$': case '|': case '\\':
                out += '\\';
                out += ch;
                break;
            default:
                out += ch;
                break;
        }
    }
    out += '$';
    return out;
}

/// @brief Implements wildcard match.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static bool wildcard_match(const std::string& pattern, const std::string& value) {
    if (pattern.empty()) return true;
    try {
        return std::regex_match(value, std::regex(wildcard_to_regex(pattern), std::regex::icase));
    } catch (...) {
        return value == pattern;
    }
}

static std::optional<ConfigRevision> resolve_config_revision(const std::shared_ptr<AppState>& state,
                                                             const fs::path& run_dir,
                                                             const std::string& revision_id) {
    if (revision_id.empty()) return std::nullopt;
    if (auto run_revision = get_run_config_revision(run_dir, revision_id)) return run_revision;
    return state->revision_store.get(revision_id);
}

static std::optional<crow::response> resolve_request_run_dir(const std::shared_ptr<AppState>& state,
                                                             const std::string& run_id,
                                                             const std::string& run_dir_str,
                                                             fs::path& run_dir) {
    if (run_dir_str.empty()) {
        try {
            run_dir = state->runtime.resolve_run_dir(run_id);
        } catch (const std::exception& e) {
            return tile_compile::routes::run_dir_error(e);
        }
        return std::nullopt;
    }

    auto resolved = state->runtime.resolve_input_path(fs::path(run_dir_str), true);
    run_dir = resolved.path;
    if (resolved.status == PathStatus::not_allowed) {
        return err_resp("PATH_NOT_ALLOWED", "Path not allowed: " + run_dir.string(), 403, {{"path", run_dir.string()}});
    }
    if (resolved.status == PathStatus::not_found || !fs::is_directory(run_dir)) {
        return err_resp("PATH_NOT_FOUND", "run_dir does not exist: " + run_dir.string(), 404, {{"path", run_dir.string()}});
    }
    if (!state->runtime.register_run_dir(run_id, run_dir))
        return err_resp("RUN_ID_ALIAS_CONFLICT", "Run id does not identify this allowed directory", 409, nlohmann::json::object());
    return std::nullopt;
}

/// @brief The path a request names its run by, when that is a link itself; empty otherwise. `run_dir` is the
/// resolved directory, in which a given `hint` can no longer be told as a link.
static fs::path link_named_as_run(const std::shared_ptr<AppState>& state, const fs::path& run_dir, const std::string& hint) {
    fs::path named = hint.empty() ? run_dir : fs::path(hint);
    if (named.is_relative()) named = state->runtime.project_root / named;
    named = named.lexically_normal();
    if (!named.has_filename()) named = named.parent_path();
    std::error_code ec;
    return fs::is_symlink(named, ec) ? named : fs::path();
}

static std::string persist_required_run_config_revision(
    const fs::path& run_dir, const std::string& yaml_text,
    const std::string& source,
    const std::optional<std::string>& run_id = std::nullopt) {
    const std::string revision_id =
        add_run_config_revision(run_dir, yaml_text, source, run_id);
    if (revision_id.empty()) {
        throw std::runtime_error("Cannot persist per-run config revision for: " +
                                 (run_dir / "config.yaml").string());
    }
    return revision_id;
}

static std::string replace_run_config_with_revisions(
    const fs::path& run_dir, const std::string& yaml_text,
    const std::string& previous_source, const std::string& selected_source,
    const std::optional<std::string>& run_id = std::nullopt) {
    if (yaml_text.empty()) {
        throw std::runtime_error("Cannot select an empty per-run config");
    }

    const fs::path config_path = run_dir / "config.yaml";
    std::error_code ec;
    const bool previous_existed = fs::is_regular_file(config_path, ec);
    const std::string previous_yaml =
        tile_compile::routes::read_file_str(config_path);
    if (!previous_yaml.empty() && previous_yaml != yaml_text) {
        persist_required_run_config_revision(
            run_dir, previous_yaml, previous_source, run_id);
    }
    if (!tile_compile::routes::write_file_str(config_path, yaml_text)) {
        throw std::runtime_error("Cannot write: " + config_path.string());
    }

    try {
        return persist_required_run_config_revision(
            run_dir, yaml_text, selected_source, run_id);
    } catch (...) {
        bool rollback_ok = false;
        if (previous_existed) {
            rollback_ok = tile_compile::routes::write_file_str(
                config_path, previous_yaml);
        } else {
            rollback_ok = fs::remove(config_path, ec) || !fs::exists(config_path);
        }
        if (!rollback_ok) {
            throw std::runtime_error(
                "Cannot persist selected config revision or roll back: " +
                config_path.string());
        }
        throw;
    }
}

static void release_run_start_config_claim(const fs::path& run_dir) {
    std::error_code ec;
    fs::remove(run_dir / "artifacts" / "run_start_config_claim.json", ec);
}

// PI local-learning provenance (docs/PI/pi_local_learning_plan_de.md, Abschnitt 0.1 / Schritt 1a):
// durable, restart-safe link between the config a run actually used and the AI-apply memory
// candidate that produced it, so the outcome recorder (Schritt 1c) can join them by content hash
// instead of relying on the in-memory ConfigRevisionStore id space.

static void write_run_start_provenance(const std::shared_ptr<AppState>& state,
                                       const fs::path& run_dir,
                                       const std::string& run_id,
                                       const std::string& config_revision_id,
                                       const std::string& config_yaml,
                                       const std::string& prior_active_config_revision_id,
                                       const std::string& effective_input_dir = "",
                                       const std::string& original_input_dir = "") {
    std::error_code ec;
    fs::create_directories(run_dir / "artifacts", ec);
    nlohmann::json provenance = {
        {"schema_version", "pi.run-provenance.v1"},
        {"run_id", run_id},
        {"config_revision_id", config_revision_id},
        // Join key for memory candidates that recorded the revision they were applied as, if this
        // run started from that config without an intervening apply/save. config_sha256 below is only a
        // secondary confirmation — content hashes across the apply-time and run-start YAML
        // serializers are not guaranteed to match byte-for-byte (different serializers, and
        // effective_config_yaml() injects color_mode/astap paths), so it cannot be the primary key.
        {"prior_active_config_revision_id", prior_active_config_revision_id},
        {"config_sha256", sha256_hex(config_yaml)},
        {"started_at", utc_now_iso()},
        {"effective_input_dir", effective_input_dir},
        {"original_input_dir", original_input_dir}
    };
    provenance["run_uid"] = tile_compile::pi::PiRunIndex::generate_uid();
    try {
        tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
        index.resolve(run_dir, provenance["run_uid"], provenance["config_sha256"], provenance["started_at"]);
    } catch (const std::exception&) {
        // Optional AI metadata must not prevent an otherwise valid processing run.
        provenance["pi_context_warning"] = "index_registration_unavailable";
    }
    std::ofstream out(run_dir / "artifacts" / "pi_run_provenance.json", std::ios::out | std::ios::trunc);
    if (out) { out << provenance.dump(2); out.close(); }
    try { capture_pi_learning(state, run_id, run_dir, "start", "running"); }
    catch (const std::exception& e) { std::cerr << "PI start snapshot failed: " << e.what() << '\n'; }
}

static fs::path claim_run_start_config_snapshot(
    const fs::path& run_dir, const std::string& yaml_text,
    const std::string& source,
    const std::optional<std::string>& run_id = std::nullopt) {
    if (yaml_text.empty()) {
        throw std::runtime_error("Cannot create an empty per-run config snapshot");
    }
    static std::mutex snapshot_mutex;
    std::lock_guard<std::mutex> process_lock(snapshot_mutex);

    std::error_code ec;
    fs::create_directories(run_dir / "artifacts", ec);
    if (ec) {
        throw std::runtime_error("Cannot create run directory for config snapshot: " +
                                 run_dir.string() + ": " + ec.message());
    }

    const fs::path snapshot_path = run_dir / "config.yaml";
    const fs::path pending_snapshot_path = run_dir / ".config.yaml.pending";
    const fs::path claim_path = run_dir / "artifacts" / "run_start_config_claim.json";
    const fs::path pending_claim_path = run_dir / "artifacts" / ".run_start_config_claim.json.pending";
    const fs::path lock_path = run_dir / ".run_start_config_claim.lock";
    if (fs::exists(claim_path)) {
        throw std::runtime_error(
            "Run ID collision: run start config is already claimed: " +
            claim_path.string());
    }

    bool lock_acquired = fs::create_directory(lock_path, ec);
    if (!lock_acquired) {
        std::error_code time_ec;
        const auto modified = fs::last_write_time(lock_path, time_ec);
        const bool stale = !time_ec &&
            fs::file_time_type::clock::now() - modified > std::chrono::minutes(5);
        if (stale) {
            std::error_code cleanup_ec;
            fs::remove_all(lock_path, cleanup_ec);
            ec.clear();
            lock_acquired = fs::create_directory(lock_path, ec);
        }
    }
    if (!lock_acquired) {
        const std::string reason = ec ? ec.message() : "run start claim already in progress";
        throw std::runtime_error("Cannot lock per-run start config claim: " +
                                 lock_path.string() + ": " + reason);
    }
    auto release_lock = [&]() {
        std::error_code cleanup_ec;
        fs::remove_all(lock_path, cleanup_ec);
    };

    bool claim_published = false;
    try {
        if (fs::exists(claim_path)) {
            throw std::runtime_error(
                "Run ID collision: run start config is already claimed: " +
                claim_path.string());
        }

        const std::string previous_yaml =
            tile_compile::routes::read_file_str(snapshot_path);
        if (!previous_yaml.empty()) {
            persist_required_run_config_revision(
                run_dir, previous_yaml, "run_start_previous_config", run_id);
        }
        const std::string selected_revision_id =
            persist_required_run_config_revision(run_dir, yaml_text, source, run_id);

        fs::remove(pending_snapshot_path, ec);
        ec.clear();
        std::ofstream snapshot(pending_snapshot_path, std::ios::out | std::ios::trunc);
        if (!snapshot) {
            throw std::runtime_error("Cannot write per-run config snapshot: " +
                                     pending_snapshot_path.string());
        }
        snapshot << yaml_text;
        snapshot.close();
        if (!snapshot) {
            throw std::runtime_error("Cannot finalize per-run config snapshot: " +
                                     pending_snapshot_path.string());
        }

        fs::remove(pending_claim_path, ec);
        ec.clear();
        std::ofstream claim(pending_claim_path, std::ios::out | std::ios::trunc);
        if (!claim) {
            throw std::runtime_error("Cannot write per-run start config claim: " +
                                     pending_claim_path.string());
        }
        claim << nlohmann::json({
            {"run_id", run_id.has_value() ? nlohmann::json(*run_id) : nlohmann::json(nullptr)},
            {"config_revision_id", selected_revision_id},
            {"source", source},
        }).dump(2);
        claim.close();
        if (!claim) {
            throw std::runtime_error("Cannot finalize per-run start config claim: " +
                                     pending_claim_path.string());
        }

        fs::rename(pending_snapshot_path, snapshot_path, ec);
        if (ec) {
            throw std::runtime_error("Cannot publish immutable per-run config snapshot: " +
                                     snapshot_path.string() + ": " + ec.message());
        }

        fs::rename(pending_claim_path, claim_path, ec);
        if (ec) {
            throw std::runtime_error("Cannot publish per-run start config claim: " +
                                     claim_path.string() + ": " + ec.message());
        }
        claim_published = true;
    } catch (...) {
        std::error_code cleanup_ec;
        fs::remove(pending_snapshot_path, cleanup_ec);
        fs::remove(pending_claim_path, cleanup_ec);
        if (claim_published) fs::remove(claim_path, cleanup_ec);
        release_lock();
        throw;
    }
    release_lock();
    return snapshot_path;
}

/// @brief Resolves artifact path.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::optional<fs::path> resolve_artifact_path(const fs::path& run_dir, const std::string& raw_path) {
    const std::string trimmed = raw_path;
    if (trimmed.empty()) return std::nullopt;

    std::error_code ec;
    const fs::path run_dir_resolved = fs::weakly_canonical(run_dir, ec);
    if (ec) return std::nullopt;

    fs::path candidate = fs::path(trimmed);
    if (!candidate.is_absolute()) candidate = run_dir_resolved / candidate;
    candidate = fs::weakly_canonical(candidate, ec);
    if (ec) return std::nullopt;

    if (candidate != run_dir_resolved) {
        const fs::path rel = candidate.lexically_relative(run_dir_resolved);
        if (rel.empty()) return std::nullopt;
        for (const auto& part : rel) {
            if (part == "..") return std::nullopt;
        }
    }
    return candidate;
}

static size_t count_run_event_lines_for_resume(const fs::path& run_dir) {
    const std::vector<fs::path> candidates = {
        run_dir / "logs" / "run_events.jsonl",
        run_dir / "events.jsonl",
        run_dir / "logs" / "events.jsonl"
    };
    for (const auto& path : candidates) {
        if (!fs::exists(path)) continue;
        std::ifstream in(path);
        size_t count = 0;
        std::string line;
        while (std::getline(in, line)) ++count;
        return count;
    }
    return 0;
}

static std::string fits_status_text(int status) {
    char text[FLEN_STATUS]{};
    fits_get_errstatus(status, text);
    return text;
}

static std::vector<float> read_fits_plane_preview(const fs::path& path, long plane,
                                                  long& width, long& height, long& planes) {
    fitsfile* file = nullptr;
    int status = 0;
    if (fits_open_file(&file, path.string().c_str(), READONLY, &status))
        throw std::runtime_error("Cannot open FITS: " + fits_status_text(status));
    int naxis = 0;
    long axes[3]{1, 1, 1};
    if (fits_get_img_dim(file, &naxis, &status) ||
        fits_get_img_size(file, 3, axes, &status) || naxis < 2) {
        fits_close_file(file, &status);
        throw std::runtime_error("Invalid FITS image");
    }
    width = axes[0];
    height = axes[1];
    planes = naxis >= 3 ? axes[2] : 1;
    if (plane < 1 || plane > planes) {
        fits_close_file(file, &status);
        throw std::runtime_error("Missing FITS plane");
    }
    std::vector<float> pixels(static_cast<size_t>(width * height));
    long first[3]{1, 1, plane};
    int any_null = 0;
    if (fits_read_pix(file, TFLOAT, first, width * height, nullptr, pixels.data(), &any_null, &status)) {
        const auto message = fits_status_text(status);
        fits_close_file(file, &status);
        throw std::runtime_error("Cannot read FITS: " + message);
    }
    fits_close_file(file, &status);
    return pixels;
}

static cv::Mat plane_to_mat(const std::vector<float>& values, long width, long height) {
    cv::Mat mat(static_cast<int>(height), static_cast<int>(width), CV_32F);
    for (long y = 0; y < height; ++y)
        for (long x = 0; x < width; ++x)
            mat.at<float>(static_cast<int>(y), static_cast<int>(x)) = values[static_cast<size_t>(y * width + x)];
    return mat;
}

static std::pair<float, float> robust_range(const std::vector<cv::Mat>& planes) {
    std::vector<float> sample;
    for (const auto& mat : planes) {
        const int stride = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(mat.rows * mat.cols) / 250000.0)));
        for (int y = 0; y < mat.rows; y += stride) {
            for (int x = 0; x < mat.cols; x += stride) {
                const float v = mat.at<float>(y, x);
                if (std::isfinite(v)) sample.push_back(v);
            }
        }
    }
    if (sample.empty()) return {0.0f, 1.0f};
    std::sort(sample.begin(), sample.end());
    auto at = [&](double q) {
        const size_t idx = std::min(sample.size() - 1, static_cast<size_t>(std::llround(q * static_cast<double>(sample.size() - 1))));
        return sample[idx];
    };
    float lo = at(0.01);
    float hi = at(0.995);
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo) {
        lo = sample.front();
        hi = sample.back();
    }
    if (hi <= lo) hi = lo + 1.0f;
    return {lo, hi};
}

/// The picture of a FITS file, 8 bit. `same_tone`: brightness and contrast as in the usual size, whatever `max_edge` is.
/// `full` gets the size of the file's picture.
static cv::Mat render_fits_preview(const fs::path& path, int max_edge, bool same_tone = false, cv::Size* full = nullptr) {
    long w = 0, h = 0, p = 0;
    auto rv = read_fits_plane_preview(path, 1, w, h, p);
    cv::Mat r = plane_to_mat(rv, w, h);
    cv::Mat g = r;
    cv::Mat b = r;
    if (p >= 3) {
        long wg = 0, hg = 0, pg = 0;
        auto gv = read_fits_plane_preview(path, 2, wg, hg, pg);
        g = plane_to_mat(gv, wg, hg);
        long wb = 0, hb = 0, pb = 0;
        auto bv = read_fits_plane_preview(path, 3, wb, hb, pb);
        b = plane_to_mat(bv, wb, hb);
        if (g.cols != r.cols || g.rows != r.rows || b.cols != r.cols || b.rows != r.rows)
            throw std::runtime_error("RGB FITS planes have different dimensions");
    }
    if (full) *full = r.size();
    std::optional<std::pair<float, float>> tone;
    if (same_tone) tone = robust_range({tile_compile::web::shrink_to(r, kPreviewEdge), tile_compile::web::shrink_to(g, kPreviewEdge), tile_compile::web::shrink_to(b, kPreviewEdge)});
    const int edge = std::max(r.rows, r.cols);
    if (edge > max_edge) {
        const double scale = static_cast<double>(max_edge) / static_cast<double>(edge);
        const cv::Size size(std::max(1, static_cast<int>(std::lround(r.cols * scale))),
                            std::max(1, static_cast<int>(std::lround(r.rows * scale))));
        cv::resize(r, r, size, 0, 0, cv::INTER_AREA);
        cv::resize(g, g, size, 0, 0, cv::INTER_AREA);
        cv::resize(b, b, size, 0, 0, cv::INTER_AREA);
    }

    // HMS and PCC FITS files are already display-stretched to [0,1].
    // Render them directly without robust_range or gamma.
    std::string fname = path.filename().string();
    std::transform(fname.begin(), fname.end(), fname.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    const bool already_stretched =
        fname.find("hms") != std::string::npos ||
        fname.find("pcc") != std::string::npos ||
        fname.find("live_edit") != std::string::npos;

    cv::Mat out(r.rows, r.cols, CV_8UC3);
    if (already_stretched) {
        for (int y = 0; y < r.rows; ++y) {
            for (int x = 0; x < r.cols; ++x) {
                auto convert = [&](float v) -> unsigned char {
                    if (!std::isfinite(v)) v = 0.0f;
                    return cv::saturate_cast<unsigned char>(std::clamp(v, 0.0f, 1.0f) * 255.0f);
                };
                auto& px = out.at<cv::Vec3b>(y, x);
                px[2] = convert(r.at<float>(y, x));
                px[1] = convert(g.at<float>(y, x));
                px[0] = convert(b.at<float>(y, x));
            }
        }
    } else {
        const auto [lo, hi] = tone ? *tone : robust_range({r, g, b});
        const float denom = std::max(hi - lo, 1e-9f);
        for (int y = 0; y < r.rows; ++y) {
            for (int x = 0; x < r.cols; ++x) {
                auto convert = [&](float v) -> unsigned char {
                    if (!std::isfinite(v)) v = lo;
                    float n = std::clamp((v - lo) / denom, 0.0f, 1.0f);
                    n = std::pow(n, 0.6f);
                    return cv::saturate_cast<unsigned char>(n * 255.0f);
                };
                auto& px = out.at<cv::Vec3b>(y, x);
                px[2] = convert(r.at<float>(y, x));
                px[1] = convert(g.at<float>(y, x));
                px[0] = convert(b.at<float>(y, x));
            }
        }
    }
    return out;
}

static std::vector<unsigned char> render_fits_preview_png(const fs::path& path, int max_edge = kPreviewEdge) {
    std::vector<unsigned char> png;
    if (!cv::imencode(".png", render_fits_preview(path, max_edge), png)) throw std::runtime_error("PNG encoding failed");
    return png;
}

/// @brief Applies color mode to yaml.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string apply_color_mode_to_yaml(const std::string& base_yaml, const std::string& color_mode) {
    if (base_yaml.empty() || color_mode.empty()) return base_yaml;
    try {
        YAML::Node root = YAML::Load(base_yaml);
        if (!root["data"] || !root["data"].IsMap()) root["data"] = YAML::Node(YAML::NodeType::Map);
        root["data"]["color_mode"] = color_mode;
        std::ostringstream oss;
        oss << root;
        return oss.str();
    } catch (...) {
        return base_yaml;
    }
}

static std::string normalize_path_separators(const std::string& p) {
    std::string out = p;
    std::replace(out.begin(), out.end(), '\\', '/');
    return out;
}

static std::string apply_astrometry_paths_to_yaml(const std::string& base_yaml, 
                                                   const std::string& astap_bin,
                                                   const std::string& astap_data_dir) {
    if (base_yaml.empty() || (astap_bin.empty() && astap_data_dir.empty())) return base_yaml;
    try {
        YAML::Node root = YAML::Load(base_yaml);
        if (!root["astrometry"] || !root["astrometry"].IsMap()) root["astrometry"] = YAML::Node(YAML::NodeType::Map);
        if (!astap_bin.empty()) root["astrometry"]["astap_bin"] = normalize_path_separators(astap_bin);
        if (!astap_data_dir.empty()) root["astrometry"]["astap_data_dir"] = normalize_path_separators(astap_data_dir);
        std::ostringstream oss;
        oss << root;
        return oss.str();
    } catch (...) {
        return base_yaml;
    }
}


static std::string effective_config_yaml(const std::shared_ptr<AppState>& state,
                                         const std::string& config_yaml,
                                         const std::string& color_mode,
                                         const std::string& astap_bin = "",
                                         const std::string& astap_data_dir = "") {
    std::string yaml = config_yaml.empty() ? tile_compile::routes::read_file_str(state->runtime.default_config_path) : config_yaml;
    yaml = apply_color_mode_to_yaml(yaml, color_mode);
    yaml = apply_astrometry_paths_to_yaml(yaml, astap_bin, astap_data_dir);
    return yaml;
}

static fs::path materialize_queue_input(const fs::path& input_dir,
                                        const std::string& pattern,
                                        const fs::path& staging_root,
                                        int item_index) {
    if (pattern.empty()) return input_dir;
    fs::path staging_dir = staging_root / ("item_" + std::to_string(item_index + 1));
    std::error_code ec;
    fs::remove_all(staging_dir, ec);
    fs::create_directories(staging_dir, ec);
    nlohmann::json input_origins = nlohmann::json::object();
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        if (!wildcard_match(pattern, name)) continue;
        fs::path target = staging_dir / entry.path().filename();
        std::error_code source_ec;
        fs::path source_path = fs::weakly_canonical(entry.path(), source_ec);
        if (source_ec) source_path = fs::absolute(entry.path());
        input_origins[name] = source_path.string();
        std::error_code link_ec;
        fs::create_symlink(source_path, target, link_ec);
        if (link_ec) {
            std::error_code copy_ec;
            fs::copy_file(source_path, target,
                          fs::copy_options::overwrite_existing, copy_ec);
            if (copy_ec) {
                throw std::runtime_error("Cannot materialize queue input " +
                                         source_path.string() + ": " +
                                         copy_ec.message());
            }
        }
    }
    std::ofstream origins_out(staging_dir / ".tile_compile_input_origins.json",
                              std::ios::out | std::ios::trunc);
    if (!origins_out) {
        throw std::runtime_error("Cannot write queue input origin manifest: " +
                                 staging_dir.string());
    }
    origins_out << input_origins.dump(2);
    return staging_dir;
}

/// @brief Normalizes queue filter name.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::string normalize_queue_filter_name(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        if (std::isspace(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-') continue;
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
    if (out == "HALPHA") return "HA";
    return out;
}

/// @brief Why a queue is not started; nothing has been written then.
struct QueueRefusal {
    std::string code;
    std::string message;
    int status{400};  // Crow knows no 422 and would answer 500.
    nlohmann::json details = nlohmann::json::object();
};

static std::string queue_item_name(const nlohmann::json& item) {
    const std::string filter = item.value("filter", "");
    return filter.empty() ? item.value("run_id", std::string()) : filter;
}

/// @brief The FITS files right in `dir` that `patterns` (several separated by ; or ,) take, by name.
static std::vector<fs::path> folder_matches(const fs::path& dir, const std::string& patterns) {
    static const std::regex fits(R"(.*\.(fit|fits|fts)(\.fz)?$)", std::regex::icase);
    std::vector<fs::path> found;
    std::vector<std::string> wanted;
    for (size_t begin = 0; begin <= patterns.size();) {
        const size_t end = std::min(patterns.find_first_of(";,", begin), patterns.size());
        std::string one = patterns.substr(begin, end - begin);
        one.erase(0, one.find_first_not_of(' '));
        one.erase(one.find_last_not_of(' ') + 1);
        if (!one.empty()) wanted.push_back(one);
        begin = end + 1;
    }
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (!entry.is_regular_file(ec) || !std::regex_match(name, fits)) continue;
        if (std::any_of(wanted.begin(), wanted.end(), [&](const auto& pattern) { return wildcard_match(pattern, name); }))
            found.push_back(entry.path());
    }
    std::sort(found.begin(), found.end());
    return found;
}

static bool folder_has_match(const fs::path& dir, const std::string& patterns) {
    return !folder_matches(dir, patterns).empty();
}

/// @brief Whether the config has the runner write a calibrated copy of every light, before it looks for free space.
static bool writes_calibrated_frames(const std::string& config_yaml) {
    try {
        const YAML::Node calibration = YAML::Load(config_yaml)["calibration"];
        if (!calibration || !calibration.IsMap()) return false;
        for (const char* key : {"use_bias", "use_dark", "use_flat"})
            if (calibration[key] && calibration[key].as<bool>()) return true;
        const YAML::Node pattern = calibration["sensor_pattern"];
        return pattern && pattern.IsMap() && pattern["enabled"] && pattern["enabled"].as<bool>();
    } catch (const YAML::Exception&) {
        return false;  // validate-config names what is wrong with the text.
    }
}

/// @brief Width and height of a raw frame; nothing for a colour cube, which is not calibrated, or an unreadable file.
static std::optional<std::pair<uint64_t, uint64_t>> raw_frame_size(const fs::path& path) {
    fitsfile* file = nullptr;
    int status = 0, closing = 0, axes = 0;
    long size[3] = {0, 0, 0};
    if (fits_open_image(&file, path.string().c_str(), READONLY, &status)) return std::nullopt;
    fits_get_img_dim(file, &axes, &status);
    fits_get_img_size(file, 3, size, &status);
    fits_close_file(file, &closing);
    if (status || axes != 2 || size[0] <= 0 || size[1] <= 0) return std::nullopt;
    return std::pair{static_cast<uint64_t>(size[0]), static_cast<uint64_t>(size[1])};
}

/// @brief What one run over the lights `pattern` takes in `dir` wants free where it writes.
static nlohmann::json run_space_of(const fs::path& dir, const std::string& pattern, bool calibrates, int max_frames) {
    namespace core = tile_compile::core;
    auto frames = folder_matches(dir, pattern.empty() ? "*" : pattern);
    if (max_frames > 0 && frames.size() > static_cast<size_t>(max_frames)) frames.resize(static_cast<size_t>(max_frames));
    const uint64_t input = core::total_file_bytes(frames);
    uint64_t calibrated = 0;
    if (calibrates && !frames.empty())
        if (const auto size = raw_frame_size(frames.front()))
            calibrated = core::calibrated_frames_bytes(frames.size(), size->first, size->second);
    // The calibrated frames are written before the runner looks, and then count in the place of the lights.
    const uint64_t rest = core::run_space_required_bytes(calibrated > 0 ? calibrated : input);
    const uint64_t most = std::numeric_limits<uint64_t>::max();
    return {{"input_dir", dir.string()}, {"pattern", pattern}, {"frames", frames.size()}, {"input_bytes", input},
            {"calibrated_bytes", calibrated}, {"required_bytes", rest > most - calibrated ? most : rest + calibrated}};
}

/// @brief Puts each entry's flats into the config of its run, and looks before anything is written whether every entry
/// finds its files.
/// @details Without flats of their own, the runs of several filters would all be divided by the average of every flat.
/// `yamls` gets one config per entry.
static std::optional<QueueRefusal> prepare_queue_configs(const std::shared_ptr<AppState>& state,
                                                         nlohmann::json& queue,
                                                         const std::string& config_yaml,
                                                         std::vector<std::string>& yamls) {
    bool use_flat = false;
    std::string shared_flats_dir;
    try {
        const YAML::Node calibration = YAML::Load(config_yaml)["calibration"];
        if (calibration && calibration.IsMap()) {
            if (calibration["use_flat"]) use_flat = calibration["use_flat"].as<bool>();
            if (calibration["flats_dir"] && !calibration["flats_dir"].IsNull())
                shared_flats_dir = calibration["flats_dir"].as<std::string>();
        }
    } catch (const YAML::Exception&) {
        // validate-config names what is wrong with the text.
    }
    const auto resolved = [&](const std::string& path) {
        const fs::path p(path);
        return p.is_absolute() ? p : state->runtime.project_root / p;
    };

    std::set<std::string> filters;
    std::vector<std::string> without;
    for (const auto& item : queue) {
        filters.insert(normalize_queue_filter_name(queue_item_name(item)));
        if (item.value("flats_dir", "").empty() && item.value("flat_master", "").empty() &&
            item.value("flat_pattern", "").empty())
            without.push_back(queue_item_name(item));
    }
    if (use_flat && filters.size() > 1 && !without.empty()) {
        std::string names;
        for (const auto& name : without) names += (names.empty() ? "" : ", ") + name;
        return QueueRefusal{"FLAT_PER_FILTER_REQUIRED",
            "calibration.use_flat with several filters needs flats for each of them (flats_dir, flat_master or "
            "flat_pattern of the queue entry); missing for: " + names, 400, {{"filters", without}}};
    }

    for (auto& item : queue) {
        const std::string name = queue_item_name(item);
        const std::string dir = item.value("flats_dir", ""), master = item.value("flat_master", ""),
                          pattern = item.value("flat_pattern", "");
        const auto invalid = [&](const std::string& why) {
            return QueueRefusal{"FLAT_SPEC_INVALID", "flats of queue entry " + name + ": " + why, 400,
                                {{"filter", name}}};
        };
        const bool own = !dir.empty() || !master.empty() || !pattern.empty();
        if (own && !use_flat) return invalid("calibration.use_flat is off");
        if (!master.empty() && (!dir.empty() || !pattern.empty()))
            return invalid("give flat_master alone, or flats_dir and flat_pattern");
        if (!pattern.empty() && dir.empty() && shared_flats_dir.empty())
            return invalid("flat_pattern needs flats_dir, of the entry or of the config");
        for (const char* key : {"flats_dir", "flat_master"}) {
            const std::string path = item.value(key, "");
            if (path.empty()) continue;
            fs::path p = resolved(path);
            if (tile_compile::routes::validate_path(state, p, false))
                return invalid(std::string(key) + " is missing or not allowed: " + path);
            const bool there = std::string(key) == "flats_dir" ? fs::is_directory(p) : fs::is_regular_file(p);
            if (!there) return invalid(std::string(key) + " not found: " + path);
            item[key] = p.string();
        }
        if (!pattern.empty()) {
            const fs::path in = resolved(item.value("flats_dir", "").empty() ? shared_flats_dir
                                                                            : item.value("flats_dir", ""));
            if (!folder_has_match(in, pattern))
                return QueueRefusal{"QUEUE_PATTERN_NO_MATCH",
                    "flat_pattern " + pattern + " of queue entry " + name + " matches no flat in " + in.string(), 400,
                    {{"filter", name}, {"pattern", pattern}, {"input_dir", in.string()}}};
        }
        const std::string lights = item.value("pattern", "");
        const fs::path input = resolved(item.value("input_dir", ""));
        if (!lights.empty() && !folder_has_match(input, lights))
            return QueueRefusal{"QUEUE_PATTERN_NO_MATCH",
                "pattern " + lights + " of queue entry " + name + " matches no light in " + input.string(), 400,
                {{"filter", name}, {"pattern", lights}, {"input_dir", input.string()}}};

        if (!own) {
            yamls.push_back(config_yaml);
            continue;
        }
        // All three together: the runner falls back from a master to a folder and back.
        YAML::Node root = YAML::Load(config_yaml);
        YAML::Node calibration = root["calibration"];
        calibration["flat_use_master"] = !master.empty();
        calibration["flat_master"] = item.value("flat_master", "");
        if (!master.empty()) calibration["flats_dir"] = "";
        else if (!dir.empty()) calibration["flats_dir"] = item.value("flats_dir", "");
        calibration["flat_pattern"] = pattern;
        std::ostringstream out;
        out << root;
        yamls.push_back(out.str());
    }
    return std::nullopt;
}

/// @brief Whether the queue `root_id` may write below `root`: it is new, or holds the backend's own files and runs of a
/// queue of this name alone.
/// @details Anything else is somebody's run or folder: deleting it later would take the queue's runs with it.
static bool queue_directory_is_free(const fs::path& root, const std::string& root_id) {
    std::error_code ec;
    const auto status = fs::symlink_status(root, ec);
    if (status.type() == fs::file_type::not_found) return true;
    if (status.type() != fs::file_type::directory) return false;
    for (const auto& entry : fs::directory_iterator(root)) {
        const std::string name = entry.path().filename().string();
        if (entry.is_symlink()) return false;
        if (name == "config.yaml" && entry.is_regular_file()) continue;
        if (!entry.is_directory()) return false;
        if (name == "artifacts") {
            for (const auto& artifact : fs::directory_iterator(entry.path()))
                if (artifact.path().filename() != "config_revisions") return false;
        } else if (name == "logs" || name == "outputs" || name == "cache" ||
                   tile_compile::run_id_of_directory(entry.path()) != root_id + "/" + name) {
            return false;
        }
    }
    return true;
}

/// @brief Whether a single run may begin in `dir`: it is new, or holds only what a start that did not come to a run left
/// behind, as the runner takes it (`run_dir_contains_only_backend_claim`).
static bool run_directory_is_free(const fs::path& dir) {
    std::error_code ec;
    const auto status = fs::symlink_status(dir, ec);
    if (status.type() == fs::file_type::not_found) return true;
    if (status.type() != fs::file_type::directory) return false;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name == "config.yaml" || name == ".config.yaml.pending" || name == ".run_start_config_claim.lock") continue;
        if (name != "artifacts" || !entry.is_directory()) return false;
        for (const auto& artifact : fs::directory_iterator(entry.path())) {
            const std::string file = artifact.path().filename().string();
            if (file != ".run_start_config_claim.json.pending" && file != "pi_run_provenance.json" &&
                file != "config_revisions")
                return false;
        }
    }
    return true;
}

static std::string derive_queue_run_id(const std::string& base_run_id,
                                       const nlohmann::json& item,
                                       int index,
                                       std::unordered_map<std::string, int>& filter_counts) {
    // The leaf is a directory of its own: "." and ".." would name the queue's directory or the one above it.
    std::string filter = sanitize_run_dir_name(item.value("filter", ""));
    if (filter.empty() || filter == "run") {
        std::ostringstream fallback;
        fallback << "item-" << (index + 1);
        filter = fallback.str();
    }

    int& count = filter_counts[filter];
    count += 1;
    std::string leaf = filter;
    if (count > 1) {
        leaf += "-" + std::to_string(count);
    }

    if (base_run_id.empty()) return leaf;
    return (fs::path(base_run_id) / leaf).generic_string();
}

/// @brief Implements collect queue items.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static nlohmann::json collect_queue_items(const nlohmann::json& body, const std::string& base_run_id) {
    nlohmann::json queue = nlohmann::json::array();
    if (!body.contains("queue") || !body["queue"].is_array()) return queue;
    int index = 0;
    std::unordered_map<std::string, int> filter_counts;
    for (const auto& raw : body["queue"]) {
        if (!raw.is_object()) continue;
        if (raw.contains("enabled") && raw["enabled"] == false) continue;
        std::string input_dir = raw.value("input_dir", raw.value("input_path", ""));
        if (input_dir.empty()) continue;
        nlohmann::json item = {
            {"filter", raw.value("filter", "")},
            {"input_dir", input_dir},
            {"pattern", raw.value("pattern", "")},
            {"run_id", derive_queue_run_id(base_run_id, raw, index, filter_counts)},
            {"state", "pending"}
        };
        for (const char* key : {"flats_dir", "flat_master", "flat_pattern"})
            if (!raw.value(key, "").empty()) item[key] = raw.value(key, "");
        queue.push_back(item);
        ++index;
    }
    if (!queue.empty()) return queue;
    if (!body.contains("input_dirs") || !body["input_dirs"].is_array()) return queue;
    filter_counts.clear();
    for (const auto& raw : body["input_dirs"]) {
        std::string input_dir;
        if (raw.is_string()) {
            input_dir = raw.get<std::string>();
        } else if (raw.is_object()) {
            input_dir = raw.value("input_dir", raw.value("input_path", ""));
        }
        if (input_dir.empty()) continue;
        nlohmann::json item = {
            {"filter", raw.is_object() ? raw.value("filter", "") : ""},
            {"input_dir", input_dir},
            {"pattern", raw.is_object() ? raw.value("pattern", "") : ""},
            {"run_id", derive_queue_run_id(base_run_id, raw.is_object() ? raw : nlohmann::json::object(), index, filter_counts)},
            {"state", "pending"}
        };
        queue.push_back(item);
        ++index;
    }
    return queue;
}

/// @brief Builds queue cancel requested.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static bool queue_cancel_requested(InMemoryJobStore& store, const std::string& job_id) {
    auto job = store.get(job_id);
    return job && job->state == JobState::cancelled;
}

/// @brief Checks whether terminal job state.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static bool is_terminal_job_state(const std::string& state) {
    return state == "ok" || state == "error" || state == "cancelled";
}

static nlohmann::json queue_job_payload(const nlohmann::json& queue,
                                        int current_index,
                                        const std::string& current_run_id,
                                        const std::string& runs_dir) {
    int done = 0;
    for (const auto& item : queue) {
        std::string state = item.value("state", "pending");
        if (state == "ok") ++done;
    }
    return {
        {"run_id", current_run_id},
        {"runs_dir", runs_dir},
        {"current_index", current_index},
        {"done", done},
        {"total", static_cast<int>(queue.size())},
        {"queue", queue}
    };
}


/// @brief Builds queue items for run.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
using JobFilter = std::function<bool(const Job&)>;

static nlohmann::json queue_items_for_run(InMemoryJobStore& store, const std::string& run_id, const JobFilter& accept = nullptr) {
    for (const auto& job : store.list(200)) {
        if (job.type != "run_queue") continue;
        if (!job.data.is_object()) continue;
        const auto queue = job.data.value("queue", nlohmann::json::array());
        if (job.data.value("run_id", std::string()) != run_id && !queue_contains_run_id(queue, run_id)) continue;
        if (accept && !accept(job)) continue;
        if (!queue.is_array()) return nlohmann::json::array();
        return queue;
    }
    return nlohmann::json::array();
}

/// @brief Builds queue filters for run.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static nlohmann::json queue_filters_for_run(InMemoryJobStore& store, const std::string& run_id, const JobFilter& accept = nullptr) {
    const auto queue = queue_items_for_run(store, run_id, accept);
    if (!queue.is_array()) return nlohmann::json::array();
    if (queue.empty()) return nlohmann::json::array();

    struct FilterAggregate {
        std::string label;
        int total{0};
        int ok{0};
        int running{0};
        int pending{0};
        int error{0};
        int cancelled{0};
    };

    nlohmann::json filters = nlohmann::json::array();
    std::vector<std::string> order;
    std::unordered_map<std::string, FilterAggregate> grouped;
    for (const auto& item : queue) {
        if (!item.is_object()) continue;
        std::string filter = normalize_queue_filter_name(item.value("filter", std::string()));
        if (filter.empty()) continue;
        if (grouped.find(filter) == grouped.end()) {
            order.push_back(filter);
            grouped.emplace(filter, FilterAggregate{filter});
        }
        auto& agg = grouped[filter];
        agg.total += 1;
        const std::string state = item.value("state", std::string("pending"));
        if (state == "ok") agg.ok += 1;
        else if (state == "running") agg.running += 1;
        else if (state == "error") agg.error += 1;
        else if (state == "cancelled") agg.cancelled += 1;
        else agg.pending += 1;
    }

    for (const auto& filter : order) {
        const auto& agg = grouped.at(filter);
        std::string state = "pending";
        if (agg.error > 0) state = "error";
        else if (agg.cancelled > 0) state = "cancelled";
        else if (agg.running > 0 || (agg.ok > 0 && agg.ok < agg.total)) state = "running";
        else if (agg.ok > 0 && agg.ok == agg.total) state = "ok";
        filters.push_back({
            {"filter", agg.label},
            {"state", state},
            {"done", agg.ok},
            {"total", agg.total}
        });
    }
    return filters;
}

static std::optional<nlohmann::json> pending_run_status(const std::shared_ptr<AppState>& state,
                                                        const std::string& run_id) {
    const auto latest_job = latest_run_job(state->job_store, run_id);
    if (!latest_job.has_value()) return std::nullopt;

    const std::string runs_dir = latest_job->data.is_object()
        ? latest_job->data.value("runs_dir", state->runtime.runs_dir.string())
        : state->runtime.runs_dir.string();
    const fs::path predicted_run_dir = fs::path(runs_dir) / run_id;
    nlohmann::json result{
        {"run_id", run_id},
        {"run_dir", predicted_run_dir.string()},
        {"status", "unknown"},
        {"color_mode", "UNKNOWN"},
        {"queue", queue_items_for_run(state->job_store, run_id)},
        {"queue_filters", queue_filters_for_run(state->job_store, run_id)},
        {"current_phase", nullptr},
        {"progress", 0.0},
        {"phases", nlohmann::json::array()},
        {"events", nlohmann::json::array()},
    };
    apply_job_state_to_run_status(result, latest_job);
    if (result.value("status", std::string()) == "unknown") return std::nullopt;
    if (result["progress"].is_number()) {
        try {
            result["progress"] = std::clamp(latest_job->progress / 100.0, 0.0, 1.0);
        } catch (...) {}
    }
    return result;
}

/// @brief Ends the selected runner processes: runs of a backend that is gone, or whose job was already cancelled.
static std::vector<int> terminate_runner_processes(const std::vector<RunnerProcess>& processes) {
    std::vector<int> killed;
#ifndef _WIN32
    for (const auto& process : processes) {
        if (terminate_process_group(process.identity)) killed.push_back(process.pid);
    }
#else
    (void)processes;
#endif
    return killed;
}

/// @brief A stop that ended nothing. Keeps the fields of a stop next to the reason.
static crow::response nothing_stopped_resp(const std::string& run_id, int status, const std::string& code,
                                           const std::string& message,
                                           const nlohmann::json& details = nlohmann::json::object()) {
    nlohmann::json body = {{"ok", false}, {"run_id", run_id}, {"cancelled_jobs", nlohmann::json::array()},
                           {"killed_pids", nlohmann::json::array()}, {"reason", code}, {"message", message}};
    if (status >= 400) body["error"] = {{"code", code}, {"message", message}, {"details", details}};
    return had_no_effect(json_resp(body, status));
}

static std::vector<std::string> runner_run_args(const std::shared_ptr<AppState>& state,
                                                const std::string& config_path,
                                                const std::string& input_dir,
                                                const std::string& runs_dir,
                                                const std::string& run_id,
                                                int max_frames) {
    std::vector<std::string> args = {state->runtime.runner_exe, "reconstruct"};
    args.push_back("--config"); args.push_back(config_path);
    args.push_back("--input-dir"); args.push_back(input_dir);
    args.push_back("--runs-dir"); args.push_back(runs_dir);
    args.push_back("--project-root"); args.push_back(state->runtime.project_root.string());
    if (!run_id.empty()) { args.push_back("--run-id"); args.push_back(run_id); }
    if (max_frames > 0) { args.push_back("--max-frames"); args.push_back(std::to_string(max_frames)); }
    return args;
}

/// @brief Implements collect input dirs.
/// @details This implementation serves run listing, status, queue, resume, artifact, and report endpoints; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
static std::vector<std::string> collect_input_dirs(const nlohmann::json& body) {
    std::vector<std::string> input_dirs;

    std::string single = body.value("input_dir", body.value("input_path", ""));
    if (!single.empty()) input_dirs.push_back(single);

    if (body.contains("input_dirs") && body["input_dirs"].is_array()) {
        for (const auto& item : body["input_dirs"]) {
            if (item.is_string()) {
                std::string value = item.get<std::string>();
                if (!value.empty()) input_dirs.push_back(value);
            } else if (item.is_object() && item.contains("input_dir") && item["input_dir"].is_string()) {
                std::string value = item["input_dir"].get<std::string>();
                if (!value.empty()) input_dirs.push_back(value);
            } else if (item.is_object() && item.contains("input_path") && item["input_path"].is_string()) {
                std::string value = item["input_path"].get<std::string>();
                if (!value.empty()) input_dirs.push_back(value);
            }
        }
    }

    return input_dirs;
}

/// @brief Registers run endpoints for discovery, launch, resume, stop, artifacts, logs, reports, and queue state.
/// @details This is the route-group entry point called from main during Crow setup.
void register_runs_routes(CrowApp& app,
                           std::shared_ptr<AppState> state) {
 
    CROW_ROUTE(app, "/api/runs").methods("GET"_method)
    ([state]() {
        auto runs = discover_runs(state->runtime.runs_dir, 100,
            [&](const std::string& run_id, const fs::path& run_dir) { return live_run_status(*state, run_id, run_dir); });
        return json_resp({{"items", runs}, {"total", runs.size()}});
    });

    // Reads alone: what a start with this body would want free, by the rule the runner ends by.
    CROW_ROUTE(app, "/api/runs/space").methods("POST"_method)
    ([state](const crow::request& req) {
        const auto body = tile_compile::routes::parse_body(req);
        if (!body || !body->is_object()) return err_resp("BAD_REQUEST", "the body must be a JSON object", 400, nlohmann::json::object());
        try {
            std::string runs_dir = body->value("runs_dir", state->runtime.runs_dir.string());
            if (runs_dir.empty()) runs_dir = state->runtime.runs_dir.string();
            if (!fs::path(runs_dir).is_absolute())
                runs_dir = (state->runtime.project_root / runs_dir).lexically_normal().string();
            if (!state->runtime.is_path_allowed(fs::path(runs_dir)))
                return err_resp("PATH_NOT_ALLOWED", "Path not allowed: " + runs_dir, 403, {{"path", runs_dir}});
            auto wanted = collect_queue_items(*body, "space");
            if (wanted.empty())
                for (const auto& dir : collect_input_dirs(*body)) wanted.push_back({{"input_dir", dir}, {"pattern", ""}});
            if (wanted.empty()) return err_resp("BAD_REQUEST", "input_dir is required", 400, nlohmann::json::object());
            const bool calibrates = writes_calibrated_frames(
                effective_config_yaml(state, body->value("config_yaml", ""), body->value("color_mode", "")));
            const int max_frames = std::max(0, body->value("max_frames", 0));
            nlohmann::json items = nlohmann::json::array();
            for (const auto& item : wanted) {
                fs::path dir(item.value("input_dir", ""));
                if (auto err = tile_compile::routes::validate_path(state, dir, !dir.is_absolute())) return std::move(*err);
                items.push_back(run_space_of(dir, item.value("pattern", ""), calibrates, max_frames));
            }
            // The runner makes the folder: until then the nearest one above it tells.
            fs::path at = runs_dir;
            std::error_code ec;
            while (!fs::exists(at, ec) && at.has_relative_path()) at = at.parent_path();
            const auto space = fs::space(at, ec);
            nlohmann::json available = nullptr;
            if (!ec) available = static_cast<uint64_t>(space.available);
            return json_resp({{"runs_dir", runs_dir}, {"measured_at", at.string()}, {"available_bytes", available}, {"items", items}});
        } catch (const nlohmann::json::exception& e) {
            return err_resp("BAD_REQUEST", e.what(), 400, nlohmann::json::object());
        }
    });

    CROW_ROUTE(app, "/api/runs/start").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body_opt = tile_compile::routes::parse_body(req);
        if (!body_opt) return err_resp("Invalid JSON");
        auto& body = *body_opt;

        auto input_dirs = collect_input_dirs(body);
        std::string runs_dir    = body.value("runs_dir", state->runtime.runs_dir.string());
        // The runner starts in the project root and reads a relative path from there. The backend may
        // have been started elsewhere, so both get the same absolute one.
        if (!runs_dir.empty() && !fs::path(runs_dir).is_absolute())
            runs_dir = (state->runtime.project_root / runs_dir).lexically_normal().string();
        std::string run_id      = make_effective_run_id(body);
        std::string color_mode  = body.value("color_mode", "");
        std::string config_yaml = body.value("config_yaml", "");
        std::string astap_bin   = body.value("astap_bin", "");
        std::string astap_data_dir = body.value("astap_data_dir", "");
        // The runner's own limit: the first frames by name, of each run of a queue. 0 takes all.
        int max_frames = 0;
        if (const auto it = body.find("max_frames"); it != body.end() && !it->is_null()) {
            if (!it->is_number_integer() || *it < 0 || *it > std::numeric_limits<int>::max())
                return err_resp("BAD_REQUEST", "max_frames must be a whole number from 0 on", 400, nlohmann::json::object());
            max_frames = it->get<int>();
        }
        std::string base_run_id = sanitize_run_id(run_id.empty() ? "run" : run_id);
        if ((body.contains("queue") && body["queue"].is_array()) ||
            (body.contains("input_dirs") && body["input_dirs"].is_array() && !body["input_dirs"].empty())) {
            base_run_id = make_queue_root_run_id(body);
        }
        auto queue_items = collect_queue_items(body, base_run_id);

        if (queue_items.empty() && body.contains("queue") && body["queue"].is_array() && !body["queue"].empty() &&
            std::all_of(body["queue"].begin(), body["queue"].end(), [](const nlohmann::json& raw) {
                return raw.is_object() && raw.contains("enabled") && raw["enabled"] == false;
            }))
            return err_resp("QUEUE_ALL_DISABLED", "every queue entry is switched off", 400, nlohmann::json::object());
        if (input_dirs.empty() && queue_items.empty())
            return err_resp("BAD_REQUEST", "input_dir is required", 400, nlohmann::json::object());

        if (queue_items.empty() &&
            std::set<std::string>(input_dirs.begin(), input_dirs.end()).size() > 1)
            return err_resp("MULTIPLE_INPUT_DIRS",
                "one run reads one input folder; several folders need a queue entry each", 400,
                {{"input_dirs", input_dirs}});
        for (auto& dir : input_dirs) {
            fs::path p(dir);
            if (auto err = tile_compile::routes::validate_path(state, p, !p.is_absolute())) return std::move(*err);
            dir = p.string();
        }
        if (queue_items.is_array()) {
            for (auto& item : queue_items) {
                if (!item.is_object()) continue;
                std::string raw_input_dir = item.value("input_dir", "");
                if (raw_input_dir.empty()) continue;
                fs::path p(raw_input_dir);
                if (auto err = tile_compile::routes::validate_path(state, p, !p.is_absolute())) return std::move(*err);
                item["input_dir"] = p.string();
            }
        }

        if (!state->runtime.is_path_allowed(fs::path(runs_dir))) {
            return err_resp("PATH_NOT_ALLOWED", "Path not allowed: " + runs_dir, 403, {{"path", runs_dir}});
        }

        std::string prepared_config_yaml = effective_config_yaml(state, config_yaml, color_mode, astap_bin, astap_data_dir);
        if (prepared_config_yaml.empty()) {
            return err_resp("CONFIG_EMPTY", "effective run config is empty", 400,
                            nlohmann::json::object());
        }
        std::vector<std::string> queue_yaml;
        if (!queue_items.empty()) {
            std::set<std::string> ids;
            for (const auto& item : queue_items) {
                const std::string id = item.value("run_id", std::string());
                if (!ids.insert(id).second)
                    return err_resp("QUEUE_DUPLICATE_ID", "two queue entries would be the run " + id, 400,
                                    {{"run_id", id}});
            }
            if (const auto refused = prepare_queue_configs(state, queue_items, prepared_config_yaml, queue_yaml))
                return err_resp(refused->code, refused->message, refused->status, refused->details);
        }
        // Fail closed before snapshotting/launching: validate-config applies the
        // legacy migration, so a stale `method:` draft is rejected here instead
        // of starting a runner that exits immediately with no events.
        // A queue's runs have each their own config; the shared one alone may lack their flats.
        std::set<std::string> to_check(queue_yaml.begin(), queue_yaml.end());
        if (to_check.empty()) to_check.insert(prepared_config_yaml);
        for (const std::string& checked_yaml : to_check) {
        const SubprocessResult cfg_check = run_subprocess(
            {state->runtime.cli_exe, "validate-config", "--stdin"},
            state->runtime.project_root.string(), checked_yaml);
        const auto cfg_parsed = tile_compile::routes::parse_json_string(cfg_check.stdout_str);
        const bool cfg_valid = cfg_check.exit_code == 0 && cfg_parsed &&
                               cfg_parsed->is_object() && cfg_parsed->value("valid", false);
        if (!cfg_valid) {
            nlohmann::json details = (cfg_parsed && cfg_parsed->is_object())
                ? cfg_parsed->value("errors", nlohmann::json::array())
                : nlohmann::json::array({cfg_check.stderr_str.empty()
                                             ? std::string("config validation backend unavailable")
                                             : cfg_check.stderr_str});
            return err_resp("CONFIG_INVALID", "run config failed validation", 400,
                            {{"errors", details}});
        }
        }
        // Held until the job is registered: a second start or a resume of the same directory waits
        // here and then finds it. Checked before anything is written into the directory.
        std::unique_lock<std::mutex> activity_lock(state->run_activity_mutex);
        {
            std::vector<std::string> target_ids;
            for (const auto& item : queue_items) target_ids.push_back(item.value("run_id", std::string()));
            if (target_ids.empty()) target_ids.push_back(base_run_id);
            for (const auto& target_id : target_ids) {
                const fs::path target_dir = fs::path(runs_dir) / target_id;
                if (const auto activity = find_run_activity(*state, target_dir))
                    return tile_compile::routes::run_active_resp(*activity, target_id, target_dir);
            }
            // From now on the id alone may mean a run in another runs directory as well.
            for (const auto& target_id : target_ids) state->runtime.remember_run_dir(target_id, fs::path(runs_dir) / target_id);
        }
        if (!queue_items.empty()) {
            const fs::path root = fs::path(runs_dir) / base_run_id;
            bool free = queue_directory_is_free(root, base_run_id);
            for (const auto& item : queue_items)
                free = free && !fs::exists(fs::symlink_status(fs::path(runs_dir) / item.value("run_id", std::string())));
            if (!free)
                return err_resp("QUEUE_TARGET_EXISTS",
                    "the queue would write into an existing run or folder; choose another run name: " + root.string(), 409,
                    {{"run_id", base_run_id}, {"run_dir", root.string()}});
        }
        // A single run: before the first write, as the revision and the config below would replace somebody's.
        if (queue_items.empty()) {
            for (const std::string& id : {base_run_id, sanitize_run_id(run_id.empty() ? "run" : run_id)}) {
                const fs::path dir = fs::path(runs_dir) / id;
                const nlohmann::json details = {{"run_id", id}, {"run_dir", dir.string()}};
                if (fs::exists(dir / "artifacts" / "run_start_config_claim.json"))
                    return err_resp("RUN_CONFIG_SNAPSHOT_CONFLICT",
                        "Run ID collision: run start config is already claimed in " + dir.string(), 409, details);
                if (!run_directory_is_free(dir))
                    return err_resp("RUN_TARGET_EXISTS",
                        "a run or folder of this name exists already; choose another run name: " + dir.string(), 409,
                        details);
            }
        }
        // Captured before revision_store.add()/the branches below overwrite
        // state->active_config_revision_id: whichever revision was last applied (AI-apply or
        // manual save) when this run-start request came in. Best-effort correlation, not a
        // guaranteed unique join — see pi_outcome_recorder.cpp for why this, not config_sha256, is
        // the primary Schritt 1c join key.
        std::string prior_active_config_revision_id;
        {
            std::lock_guard<std::mutex> lk(state->state_mutex);
            prior_active_config_revision_id = state->active_config_revision_id;
        }

        const fs::path revision_path =
            fs::path(runs_dir) / base_run_id / "config.yaml";
        std::string revision_id = state->revision_store.add(
            revision_path, prepared_config_yaml, "run_start", base_run_id);

        if (!queue_items.empty()) {
            std::string effective_run_id = queue_items.front().value("run_id", base_run_id);
            auto queue_payload = queue_job_payload(queue_items, 0, effective_run_id, runs_dir);
            queue_payload["config_revision_id"] = revision_id;
            auto run_queue =
                [queue_items, runs_dir, queue_yaml, revision_id, prior_active_config_revision_id, max_frames](std::shared_ptr<AppState> state, const std::string& job_id) mutable {
                fs::path staging_root = fs::path(runs_dir) / ".queue_staging" / job_id;
                std::error_code ec;
                fs::create_directories(staging_root, ec);
                nlohmann::json queue = queue_items;
                for (size_t i = 0; i < queue.size(); ++i) {
                    if (queue_cancel_requested(state->job_store, job_id)) {
                        std::string cancelled_run_id = (i < queue.size() && queue[i].is_object()) ? queue[i].value("run_id", "") : std::string();
                        state->job_store.update_state(job_id, JobState::cancelled,
                            queue_job_payload(queue, static_cast<int>(i), cancelled_run_id, runs_dir));
                        fs::remove_all(staging_root, ec);
                        return;
                    }

                    for (size_t j = 0; j < queue.size(); ++j) {
                        std::string s = queue[j].value("state", "pending");
                        if (j < i && s != "ok") queue[j]["state"] = "ok";
                        else if (j == i) queue[j]["state"] = "running";
                        else if (s != "ok") queue[j]["state"] = "pending";
                    }

                    std::string current_run_id = queue[i].value("run_id", "");
                    {
                        std::lock_guard<std::mutex> lk(state->state_mutex);
                        state->current_run_id = current_run_id;
                        state->current_run_dir.clear();
                    }

                    fs::path input_dir = fs::path(queue[i].value("input_dir", ""));
                    std::string pattern = queue[i].value("pattern", "");
                    fs::path effective_input_dir;
                    try {
                        effective_input_dir = materialize_queue_input(
                            input_dir, pattern, staging_root,
                            static_cast<int>(i));
                    } catch (const std::exception& e) {
                        queue[i]["state"] = "error";
                        queue[i]["error"] = e.what();
                        state->job_store.update_state(
                            job_id, JobState::error,
                            queue_job_payload(queue, static_cast<int>(i),
                                              current_run_id, runs_dir),
                            e.what());
                        fs::remove_all(staging_root, ec);
                        return;
                    }

                    // As in the start route: from the check to the registered child job.
                    std::unique_lock<std::mutex> activity_lock(state->run_activity_mutex);
                    if (queue_cancel_requested(state->job_store, job_id)) {
                        state->job_store.update_state(job_id, JobState::cancelled,
                            queue_job_payload(queue, static_cast<int>(i), current_run_id, runs_dir));
                        fs::remove_all(staging_root, ec);
                        return;
                    }
                    if (const auto activity = find_run_activity(*state, fs::path(runs_dir) / current_run_id, job_id)) {
                        const std::string error = "RUN_ACTIVE: " + current_run_id + " is already being computed";
                        queue[i]["state"] = "error";
                        queue[i]["error"] = error;
                        state->job_store.update_state(
                            job_id, JobState::error,
                            queue_job_payload(queue, static_cast<int>(i),
                                              current_run_id, runs_dir),
                            error);
                        fs::remove_all(staging_root, ec);
                        return;
                    }

                    fs::path config_snapshot_path;
                    try {
                        config_snapshot_path = claim_run_start_config_snapshot(
                            fs::path(runs_dir) / current_run_id,
                            queue_yaml[i],
                            "run_start",
                            current_run_id);
                    } catch (const std::exception& e) {
                        queue[i]["state"] = "error";
                        queue[i]["error"] = e.what();
                        state->job_store.update_state(
                            job_id, JobState::error,
                            queue_job_payload(queue, static_cast<int>(i),
                                              current_run_id, runs_dir),
                            e.what());
                        fs::remove_all(staging_root, ec);
                        return;
                    }

                    write_run_start_provenance(state, fs::path(runs_dir) / current_run_id, current_run_id,
                                               revision_id, queue_yaml[i],
                                               prior_active_config_revision_id,
                                               effective_input_dir.string(), input_dir.string());
                    state->job_store.update_state(job_id, JobState::running,
                        queue_job_payload(queue, static_cast<int>(i), current_run_id, runs_dir));
                    state->job_store.update_progress(job_id, queue.empty() ? 100.0 : (100.0 * i / queue.size()));

                    auto args = runner_run_args(state, config_snapshot_path.string(), effective_input_dir.string(), runs_dir, current_run_id, max_frames);
                    std::string child_job_id;
                    try {
                        // Schritt 1c (docs/PI/pi_local_learning_plan_de.md): record the outcome as
                        // soon as the run itself finishes, not only when someone next polls status
                        // — narrows the window in which a run deleted right after completion could
                        // lose its unattached outcome. Does not depend on this specific queue item
                        // still existing on disk afterwards; run_dir is captured now.
                        const fs::path child_run_dir = fs::path(runs_dir) / current_run_id;
                        child_job_id = state->subprocess_manager.launch(
                            "run", args, state->runtime.project_root.string(),
                            current_run_id, {{"run_id", current_run_id}, {"runs_dir", runs_dir}}, "",
                            [state, current_run_id, child_run_dir](const std::string&, JobState final_state) {
                                record_completed_pi_outcomes(state, current_run_id, child_run_dir,
                                    final_state == JobState::ok ? "completed" : final_state == JobState::cancelled ? "cancelled" : "failed");
                            });
                    } catch (const std::exception& e) {
                        release_run_start_config_claim(
                            fs::path(runs_dir) / current_run_id);
                        queue[i]["state"] = "error";
                        queue[i]["error"] = e.what();
                        state->job_store.update_state(
                            job_id, JobState::error,
                            queue_job_payload(queue, static_cast<int>(i),
                                              current_run_id, runs_dir),
                            e.what());
                        fs::remove_all(staging_root, ec);
                        return;
                    } catch (...) {
                        release_run_start_config_claim(
                            fs::path(runs_dir) / current_run_id);
                        const std::string error = "unknown subprocess launch error";
                        queue[i]["state"] = "error";
                        queue[i]["error"] = error;
                        state->job_store.update_state(
                            job_id, JobState::error,
                            queue_job_payload(queue, static_cast<int>(i),
                                              current_run_id, runs_dir),
                            error);
                        fs::remove_all(staging_root, ec);
                        return;
                    }
                    activity_lock.unlock();
                    {
                        std::lock_guard<std::mutex> lk(state->state_mutex);
                        state->active_config_revision_id = revision_id;
                    }
                    while (true) {
                        auto child_job = state->job_store.get(child_job_id);
                        if (!child_job) break;
                        std::string child_state = job_state_str(child_job->state);
                        queue[i]["result"] = child_job->data;
                        queue[i]["job_id"] = child_job_id;
                        queue[i]["state"] = child_state;
                        state->job_store.update_state(job_id, JobState::running,
                            queue_job_payload(queue, static_cast<int>(i), current_run_id, runs_dir));
                        state->job_store.update_progress(job_id, queue.empty() ? 100.0 : (100.0 * i / queue.size()));
                        if (queue_cancel_requested(state->job_store, job_id) && !is_terminal_job_state(child_state)) {
                            state->subprocess_manager.cancel(child_job_id);
                        }
                        if (is_terminal_job_state(child_state)) {
                            if (child_state == "ok") {
                                queue[i]["state"] = "ok";
                                break;
                            }
                            JobState final_state = child_state == "cancelled" ? JobState::cancelled : JobState::error;
                            state->job_store.update_state(job_id, final_state,
                                queue_job_payload(queue, static_cast<int>(i), current_run_id, runs_dir),
                                child_job->error_message);
                            fs::remove_all(staging_root, ec);
                            return;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    }
                }

                std::string final_run_id = queue.empty() ? "" : queue.back().value("run_id", "");
                state->job_store.update_progress(job_id, 100.0);
                state->job_store.update_state(job_id, JobState::ok,
                    queue_job_payload(queue, static_cast<int>(queue.size()) - 1, final_run_id, runs_dir));
                fs::remove_all(staging_root, ec);
            };
            std::string job_id;
            try {
                job_id = tile_compile::routes::spawn_job_thread(state, "run_queue", effective_run_id, queue_payload, std::move(run_queue));
            } catch (const std::exception& e) {
                return err_resp("RUN_LAUNCH_FAILED", e.what(), 500,
                                {{"run_id", effective_run_id}, {"runs_dir", runs_dir}});
            }
            state->ui_event_store.push(
                "run.start.queue",
                "runs.run_start",
                {{"revision_id", revision_id}, {"queue_size", static_cast<int>(queue_items.size())}},
                effective_run_id,
                job_id);
            return json_resp({{"job_id", job_id}, {"run_id", effective_run_id},
                              {"run_dir", canonical_run_dir(fs::path(runs_dir) / effective_run_id).string()}}, 202);
        }

        std::string effective_run_id = sanitize_run_id(run_id.empty() ? "run" : run_id);
        fs::path config_snapshot_path;
        try {
            config_snapshot_path = claim_run_start_config_snapshot(
                fs::path(runs_dir) / effective_run_id,
                prepared_config_yaml,
                "run_start",
                effective_run_id);
        } catch (const std::exception& e) {
            return err_resp("RUN_CONFIG_SNAPSHOT_CONFLICT", e.what(), 409,
                            {{"run_id", effective_run_id},
                             {"runs_dir", runs_dir}});
        }
        write_run_start_provenance(state, fs::path(runs_dir) / effective_run_id, effective_run_id,
                                   revision_id, prepared_config_yaml,
                                   prior_active_config_revision_id,
                                   input_dirs.front(), input_dirs.front());
        auto args = runner_run_args(state, config_snapshot_path.string(), input_dirs.front(), runs_dir, effective_run_id, max_frames);
        // Known from the first moment on: the job's directory is what a second start, a resume and a stop look for.
        const nlohmann::json run_job_data = {
            {"input_dir", input_dirs.front()},
            {"runs_dir", runs_dir},
            {"run_id", effective_run_id},
            {"command", args},
            {"config_revision_id", revision_id}
        };
        std::string job_id;
        try {
            // Schritt 1c (docs/PI/pi_local_learning_plan_de.md): see the queue-path comment above —
            // record on completion, not only on next status poll.
            const fs::path run_dir_for_completion = fs::path(runs_dir) / effective_run_id;
            job_id = state->subprocess_manager.launch(
                "run", args, state->runtime.project_root.string(),
                effective_run_id, run_job_data, "",
                [state, effective_run_id, run_dir_for_completion](const std::string&, JobState final_state) {
                    record_completed_pi_outcomes(state, effective_run_id, run_dir_for_completion,
                        final_state == JobState::ok ? "completed" : final_state == JobState::cancelled ? "cancelled" : "failed");
                });
        } catch (const std::exception& e) {
            release_run_start_config_claim(fs::path(runs_dir) / effective_run_id);
            return err_resp("RUN_LAUNCH_FAILED", e.what(), 500,
                            {{"run_id", effective_run_id}, {"runs_dir", runs_dir}});
        } catch (...) {
            release_run_start_config_claim(fs::path(runs_dir) / effective_run_id);
            return err_resp("RUN_LAUNCH_FAILED", "unknown subprocess launch error", 500,
                            {{"run_id", effective_run_id}, {"runs_dir", runs_dir}});
        }
        activity_lock.unlock();
        {
            std::lock_guard<std::mutex> lk(state->state_mutex);
            state->current_run_id = effective_run_id;
            // A run dir of an earlier set-current/resume must not stand for this run.
            state->current_run_dir.clear();
            state->active_config_revision_id = revision_id;
        }
        state->ui_event_store.push(
            "run.start",
            "runs.run_start",
            {{"input_dir", input_dirs.front()}, {"runs_dir", runs_dir}, {"revision_id", revision_id}},
            effective_run_id,
            job_id);
        return json_resp({{"job_id", job_id}, {"run_id", effective_run_id},
                          {"run_dir", canonical_run_dir(fs::path(runs_dir) / effective_run_id).string()}}, 202);
    });

    CROW_ROUTE(app, "/api/runs/<string>/status").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        // Optional: the run's directory. After a restart nothing else tells where a run outside runs_dir lies.
        // A directory that isn't there yet (a waiting run of a queue) is left to the job below.
        fs::path hinted_dir;
        if (const char* hint = req.url_params.get("run_dir"); hint && *hint) {
            const auto hinted = state->runtime.resolve_input_path(fs::path(hint));
            if (hinted.status == PathStatus::not_allowed)
                return err_resp("PATH_NOT_ALLOWED", "Path not allowed: " + hinted.path.string(), 403, {{"path", hinted.path.string()}});
            std::error_code ec;
            if (fs::is_directory(hinted.path, ec)) hinted_dir = hinted.path;
        }
        std::string alt_runs_dir;
        if (const auto newest = latest_run_job(state->job_store, run_id); newest && newest->data.is_object()) {
            alt_runs_dir = newest->data.value("runs_dir", "");
        }
        try {
            auto run_dir = !hinted_dir.empty() ? hinted_dir : state->runtime.resolve_run_dir(run_id, alt_runs_dir);
            // Only what works in this directory: another run may have the same id elsewhere.
            const JobFilter here = [&](const Job& candidate) { return job_works_in(state->runtime, candidate, run_dir); };
            const auto status = live_run_status(*state, run_id, run_dir);
            if (status.value("status", std::string()) == "completed") {
                // Schritt 1c (docs/PI/pi_local_learning_plan_de.md): cheap no-op after the first
                // successful/resolved call, see pi_outcome_recorder's own marker-file fast path.
                record_completed_pi_outcomes(state, run_id, run_dir);
            }
            return json_resp({
                {"run_id", run_id},
                {"run_dir", run_dir.string()},
                {"status", status.value("status", "unknown")},
                {"has_result_image", status.value("has_result_image", false)},
                {"activity", status.contains("activity") ? status["activity"] : nlohmann::json(nullptr)},
                {"color_mode", status.value("color_mode", "UNKNOWN")},
                {"method", kSingleReconstructionMethod},
                {"ki_herkunft", status.contains("ki_herkunft") ? status["ki_herkunft"] : nlohmann::json(nullptr)},
                {"queue", queue_items_for_run(state->job_store, run_id, here)},
                {"queue_filters", queue_filters_for_run(state->job_store, run_id, here)},
                {"current_phase", status.contains("current_phase") ? status["current_phase"] : nlohmann::json(nullptr)},
                {"progress", status.value("progress", 0.0)},
                {"phases", status.value("phases", nlohmann::json::array())},
                {"events", status.value("events", nlohmann::json::array())},
                {"resume_attempt", status.contains("resume_attempt") ? status["resume_attempt"] : nlohmann::json(nullptr)},
            });
        } catch (const RunIdAmbiguous& e) {
            return tile_compile::routes::run_dir_error(e);
        } catch (const std::exception& e) {
            if (auto pending = pending_run_status(state, run_id)) {
                return json_resp(*pending);
            }
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/config").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        const std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
        try {
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            const fs::path config_path = run_dir / "config.yaml";
            return json_resp({
                {"run_id", run_id},
                {"run_dir", run_dir.string()},
                {"path", config_path.string()},
                {"config", tile_compile::routes::read_file_str(config_path)},
            });
        } catch (const std::exception& e) {
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/config-revisions").methods("GET"_method)
    ([state](const crow::request&, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        try {
            auto run_dir = state->runtime.resolve_run_dir(run_id);
            auto revisions = list_run_config_revisions(run_dir);
            nlohmann::json items = nlohmann::json::array();
            for (const auto& revision : revisions) items.push_back(config_revision_to_json(revision));
            return json_resp({
                {"run_id", run_id},
                {"run_dir", run_dir.string()},
                {"dir", run_config_revisions_dir(run_dir).string()},
                {"items", items},
            });
        } catch (const std::exception& e) {
            return tile_compile::routes::run_dir_error(e);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/config-revisions/<string>").methods("GET"_method)
    ([state](const crow::request&, std::string run_id, std::string rev_id) {
        run_id = decode_run_id_param(run_id);
        try {
            auto run_dir = state->runtime.resolve_run_dir(run_id);
            auto revision = get_run_config_revision(run_dir, rev_id);
            if (!revision) return err_resp("NOT_FOUND", "revision '" + rev_id + "' not found", 404, nlohmann::json::object());
            return json_resp({
                {"run_id", run_id},
                {"revision_id", rev_id},
                {"path", revision->path},
                {"source", revision->source},
                {"created_at", revision->created_at},
                {"config", revision->yaml_text},
            });
        } catch (const std::exception& e) {
            return tile_compile::routes::run_dir_error(e);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/stop").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        if (run_id.find_first_not_of(" \t/\\") == std::string::npos)
            return nothing_stopped_resp(run_id, 400, "BAD_REQUEST", "run_id is empty");
        // Optional: the run's directory (`run_dir` in the body) or its runs directory (`runs_dir` in the
        // query). With either, the directory alone decides; the same id may exist in two of them.
        const auto body = tile_compile::routes::parse_body(req);
        const std::string run_dir_hint = body && body->contains("run_dir") && (*body)["run_dir"].is_string()
            ? (*body)["run_dir"].get<std::string>() : std::string();
        const std::string runs_dir_hint = req.url_params.get("runs_dir") ? req.url_params.get("runs_dir") : "";

        fs::path resolved_run_dir;
        if (!run_dir_hint.empty()) resolved_run_dir = fs::path(run_dir_hint);
        else if (fs::path(run_id).is_absolute()) resolved_run_dir = fs::path(run_id);
        else if (!runs_dir_hint.empty() && run_id != "pending") resolved_run_dir = fs::path(runs_dir_hint) / run_id;
        if (!resolved_run_dir.empty()) {
            const auto resolved = state->runtime.resolve_input_path(resolved_run_dir);
            if (resolved.status == PathStatus::not_allowed) {
                return nothing_stopped_resp(run_id, 403, "PATH_NOT_ALLOWED", "Path not allowed: " + resolved.path.string(),
                                            {{"path", resolved.path.string()}});
            }
            resolved_run_dir = resolved.path;
        }
        const fs::path requested_dir = resolved_run_dir;
        StopSelection selection = select_run_to_stop(*state, run_id, requested_dir);
        if (run_id == "pending" && selection.run_dirs.empty() && requested_dir.empty())
            selection = select_pending_run_to_stop(*state, fs::path(runs_dir_hint));

        if (selection.ambiguous()) {
            return nothing_stopped_resp(run_id, 409, "RUN_STOP_AMBIGUOUS",
                "More than one active run matches; nothing was stopped. Name the run by its run_dir.",
                {{"run_id", run_id}, {"run_dirs", selection.run_dirs}});
        }
        if (resolved_run_dir.empty()) {
            try {
                resolved_run_dir = state->runtime.resolve_run_dir(run_id);
            } catch (const RunIdAmbiguous& e) {
                // The only active job of this id is clear all the same; without one nobody can tell what is meant.
                if (selection.jobs.empty())
                    return nothing_stopped_resp(run_id, 409, "RUN_ID_AMBIGUOUS", e.what(), {{"run_id", run_id}, {"run_dirs", e.run_dirs}});
            } catch (const std::exception&) {}
        }

        const std::string stopped_dir = !resolved_run_dir.empty() ? resolved_run_dir.string()
            : selection.run_dirs.empty() ? std::string() : selection.run_dirs.front();
        nlohmann::json cancelled_jobs = nlohmann::json::array();
        nlohmann::json killed_pids = nlohmann::json::array();
        bool cancelled = false;
        for (const auto& job : selection.jobs) {
            if (!state->subprocess_manager.cancel(job.job_id)) continue;
            if (job.pid.has_value()) killed_pids.push_back(*job.pid);
            cancelled_jobs.push_back(job.job_id);
            cancelled = true;
        }
        if (!cancelled) {
            const auto orphan_pids = terminate_runner_processes(selection.processes);
            for (int pid : orphan_pids) killed_pids.push_back(pid);
            if (!orphan_pids.empty()) {
                cancelled = true;
                state->ui_event_store.push("run.stop.orphan", "runs.run_stop", {{"run_dir", stopped_dir}, {"killed_pids", orphan_pids}}, run_id);
            }
        }
        if (!cancelled) {
            std::error_code ec;
            const bool known = run_id == "pending" || fs::is_directory(resolved_run_dir, ec) ||
                               latest_run_job(state->job_store, run_id).has_value();
            if (!known) return nothing_stopped_resp(run_id, 404, "NOT_FOUND", "run not found: " + run_id);
            return nothing_stopped_resp(run_id, 200, "RUN_NOT_ACTIVE", "No active job or process belongs to this run; nothing was stopped.");
        }
        state->ui_event_store.push("run.stop", "runs.run_stop", {{"run_dir", stopped_dir}, {"cancelled_jobs", cancelled_jobs}, {"killed_pids", killed_pids}}, run_id);
        return json_resp({{"ok", true}, {"run_id", run_id}, {"cancelled_jobs", cancelled_jobs}, {"killed_pids", killed_pids}});
    });

    CROW_ROUTE(app, "/api/runs/<string>/hme-preview").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        auto body_opt = tile_compile::routes::parse_body(req);
        if (!body_opt) return err_resp("Invalid JSON");
        const auto& body = *body_opt;
        const std::string run_dir_str = body.value("run_dir", std::string());
        fs::path run_dir;
        if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
        const auto edge = tile_compile::web::preview_step_of(body);
        if (!edge) return bad_edge();
        if (*edge > 0) {
            try {
                const auto params = body.value("params", nlohmann::json::object());
                return state->previews->respond(req, run_dir, "hms\n" + tile_compile::web::hme_preview_sources(run_dir) + params.dump() + "\n" + std::to_string(*edge), true, [&] {
                    const auto made = tile_compile::web::create_hme_preview(run_dir, params);
                    auto image = sized_preview(made, "HMS_PREVIEW_FAILED", *edge);
                    image.about["diagnostics"] = made.diagnostics;
                    return image;
                });
            } catch (const tile_compile::web::PreviewFailed& e) {
                return err_resp(e.code, e.what(), e.status, nlohmann::json::object());
            } catch (const std::exception& e) {
                return err_resp("HMS_PREVIEW_FAILED", e.what(), 404, nlohmann::json::object());
            }
        }
        const auto preview = tile_compile::web::create_hme_preview(
            run_dir, body.value("params", nlohmann::json::object()));
        if (!preview.ok) return err_resp("HMS_PREVIEW_FAILED", preview.error,
                                         preview.status, nlohmann::json::object());
        crow::response response(200);
        response.set_header("Content-Type", "image/png");
        response.set_header("Cache-Control", "no-store");
        response.set_header("Access-Control-Expose-Headers", "X-HMS-Diagnostics");
        response.set_header("X-HMS-Diagnostics", preview.diagnostics.dump());
        response.body.assign(reinterpret_cast<const char*>(preview.png.data()), preview.png.size());
        return response;
    });

    CROW_ROUTE(app, "/api/runs/<string>/bge-preview").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        auto body_opt = tile_compile::routes::parse_body(req);
        if (!body_opt) return err_resp("Invalid JSON");
        const auto& body = *body_opt;
        fs::path run_dir;
        if (auto err = resolve_request_run_dir(state, run_id,
                body.value("run_dir", std::string()), run_dir)) return std::move(*err);
        const std::string view = body.value("view", std::string("corrected"));
        const auto edge = tile_compile::web::preview_step_of(body);
        if (!edge) return bad_edge();
        if (*edge > 0 && view != "diagnostics") {
            try {
                const auto params = body.value("params", nlohmann::json::object()), polygons = body.value("exclusion_polygons", nlohmann::json::array()),
                           points = body.value("manual_sample_points", nlohmann::json::array());
                const std::string key = "bge\n" + tile_compile::web::bge_preview_sources(run_dir) + "\n" + params.dump() + polygons.dump() + points.dump() + "\n" + view + "\n" + std::to_string(*edge);
                return state->previews->respond(req, run_dir, key, true, [&] {
                    return sized_preview(tile_compile::web::create_bge_preview(run_dir, params, polygons, points, view), "BGE_PREVIEW_FAILED", *edge);
                });
            } catch (const tile_compile::web::PreviewFailed& e) {
                return err_resp(e.code, e.what(), e.status, nlohmann::json::object());
            } catch (const std::exception& e) {
                return err_resp("BGE_PREVIEW_FAILED", e.what(), 400, nlohmann::json::object());
            }
        }
        const auto preview = tile_compile::web::create_bge_preview(
            run_dir, body.value("params", nlohmann::json::object()),
            body.value("exclusion_polygons", nlohmann::json::array()),
            body.value("manual_sample_points", nlohmann::json::array()), view);
        if (!preview.ok) return err_resp("BGE_PREVIEW_FAILED", preview.error,
                                         preview.status, nlohmann::json::object());
        if (view == "diagnostics") return json_resp(preview.diagnostics);
        crow::response response(200);
        response.set_header("Content-Type", "image/png");
        response.set_header("Cache-Control", "no-store");
        response.body.assign(reinterpret_cast<const char*>(preview.png.data()), preview.png.size());
        return response;
    });

    CROW_ROUTE(app, "/api/runs/<string>/resume").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        auto body_opt = tile_compile::routes::parse_body(req);
        if (!body_opt) return err_resp("Invalid JSON");
        auto& body = *body_opt;

        std::string from_phase   = body.value("from_phase",   "");
        std::string run_dir_str  = body.value("run_dir",      "");
        std::string rev_id       = body.value("config_revision_id", "");
        std::string config_yaml  = body.value("config_yaml",  "");
        std::string filter_ctx   = body.value("filter_context", "");
        const bool dry_run       = body.value("dry_run", false);

        if (from_phase.empty()) return err_resp("RESUME_PHASE_REQUIRED", "from_phase is required for resume", 409, nlohmann::json::object());

        fs::path run_dir;
        if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);

        // Held until the resume job is registered, so two requests give one job. Checked before anything
        // else: what the other checks read is changing while the run is computed.
        std::unique_lock<std::mutex> activity_lock(state->run_activity_mutex, std::defer_lock);
        if (!dry_run) activity_lock.lock();
        if (const auto activity = find_run_activity(*state, run_dir))
            return tile_compile::routes::run_active_resp(*activity, run_id, run_dir);

        const fs::path run_config_path = run_dir / "config.yaml";
        std::string requested_yaml = config_yaml;
        if (requested_yaml.empty() && !rev_id.empty()) {
            auto rev = resolve_config_revision(state, run_dir, rev_id);
            if (!rev) return err_resp("NOT_FOUND", "revision '" + rev_id + "' not found", 404, nlohmann::json::object());
            requested_yaml = rev->yaml_text;
        }

        // Validate that the requested resume phase is feasible given the
        // run's provenance. This mirrors the runner's resume-reconstruction
        // contract: reconstruction resume points are GLOBAL_QUALITY and
        // FORWARD_DRIZZLE; downstream resume points (ASTROMETRY, BGE, PCC,
        // HYPERMETRIC_STRETCH) re-run only the downstream chain and require
        // the persisted reconstruction outputs. The runner additionally
        // validates artifacts/run_provenance.json (execution_scope + scoped
        // config comparison) and predecessor artifacts fail-closed.
        {
            static const std::set<std::string> supported_resume_phases = {
                "GLOBAL_QUALITY", "FORWARD_DRIZZLE", "ASTROMETRY", "BGE",
                "PCC", "HYPERMETRIC_STRETCH"
            };
            if (!supported_resume_phases.count(from_phase)) {
                return err_resp("RESUME_PHASE_NOT_FEASIBLE",
                    "Cannot resume from phase '" + from_phase + "': resume-reconstruction supports GLOBAL_QUALITY, FORWARD_DRIZZLE, ASTROMETRY, BGE, PCC and HYPERMETRIC_STRETCH; MULTIBAND always re-runs with FORWARD_DRIZZLE.",
                    409, {{"from_phase", from_phase}, {"reason", "unsupported_resume_phase"},
                          {"feasible_phases", nlohmann::json::array({"GLOBAL_QUALITY", "FORWARD_DRIZZLE", "ASTROMETRY", "BGE", "PCC", "HYPERMETRIC_STRETCH"})}});
            }
            std::error_code ec;
            const fs::path provenance_path = run_dir / "artifacts" / "run_provenance.json";
            bool scope_ok = false;
            nlohmann::json provenance;
            if (fs::is_regular_file(provenance_path, ec)) {
                try {
                    provenance = nlohmann::json::parse(
                        tile_compile::routes::read_file_str(provenance_path));
                    scope_ok = provenance.value("execution_scope", std::string()) ==
                               "forward_drizzle_m1_m3";
                } catch (...) {
                    scope_ok = false;
                }
            }
            if (!scope_ok) {
                return err_resp("RESUME_PHASE_NOT_FEASIBLE",
                    "Cannot resume from phase '" + from_phase + "': artifacts/run_provenance.json is missing or was not produced by the forward-drizzle pipeline. Legacy runs cannot be resumed; start a new reconstruction.",
                    409, {{"from_phase", from_phase}, {"reason", "run_scope_unsupported"}});
            }

            if (from_phase == "GLOBAL_QUALITY" || from_phase == "FORWARD_DRIZZLE") {
                const fs::path checkpoint_path =
                    run_dir / "artifacts" / "forward_drizzle_checkpoint.json";
                bool source_cache_retained = false;
                if (fs::is_regular_file(checkpoint_path, ec)) {
                    try {
                        const auto checkpoint = nlohmann::json::parse(
                            tile_compile::routes::read_file_str(checkpoint_path));
                        source_cache_retained = checkpoint.value("source_cache_retained", false);
                    } catch (...) {
                        source_cache_retained = false;
                    }
                }
                const bool normalized_cache_present = fs::is_directory(
                    run_dir / "cache" / "normalized_frames", ec);
                ec.clear();
                const bool quality_cache_present = fs::is_directory(
                    run_dir / "cache" / "source_quality_maps", ec);
                if (!source_cache_retained || !normalized_cache_present || !quality_cache_present) {
                    return err_resp("RESUME_PHASE_NOT_FEASIBLE",
                        "Cannot resume from phase '" + from_phase +
                        "': the normalized source cache or source-quality cache was deleted after the run. Start a new reconstruction.",
                        409, {{"from_phase", from_phase},
                              {"reason", "normalized_source_cache_missing"},
                              {"source_cache_retained", source_cache_retained},
                              {"normalized_cache_present", normalized_cache_present},
                              {"source_quality_cache_present", quality_cache_present}});
                }
                // Config-content validation is no longer a blanket exact-hash
                // requirement here: it falls through to the same section-
                // scoped downstream_resume_scope_violation check below, which
                // now also covers GLOBAL_QUALITY/FORWARD_DRIZZLE (mirroring
                // the runner's own allowed_reconstruction_resume_sections).
            }

            // Same section-scope gate the runner itself enforces for the
            // downstream-only AND (since the relaxation above) the
            // GLOBAL_QUALITY/FORWARD_DRIZZLE reconstruction-resume points,
            // checked here BEFORE writing any config revision or launching a
            // subprocess -- see downstream_resume_scope_violation's own
            // comment for why.
            const std::string yaml_to_check = !requested_yaml.empty()
                ? requested_yaml
                : tile_compile::routes::read_file_str(run_config_path);
            if (auto violation = downstream_resume_scope_violation(run_dir, from_phase, yaml_to_check, provenance)) {
                return err_resp("RESUME_PHASE_NOT_FEASIBLE", *violation, 409,
                    {{"from_phase", from_phase}, {"reason", "config_scope_mismatch"}});
            }
        }

        const size_t event_cursor_before_resume = count_run_event_lines_for_resume(run_dir);

        if (dry_run) {
            return json_resp({
                {"run_id", run_id},
                {"run_dir", run_dir.string()},
                {"from_phase", from_phase},
                {"feasible", true},
                {"dry_run", true},
                {"message", "Resume from phase '" + from_phase + "' is feasible."}
            });
        }

        if (!requested_yaml.empty()) {
            try {
                replace_run_config_with_revisions(
                    run_dir, requested_yaml,
                    "resume_previous_config", "resume_selected_config", run_id);
            } catch (const std::exception& e) {
                return err_resp("RUN_CONFIG_REVISION_FAILED", e.what(), 500,
                                {{"run_id", run_id}, {"path", run_config_path.string()}});
            }
            const std::string active_revision_id =
                state->revision_store.add(run_config_path, requested_yaml, "resume_config", run_id);
            {
                std::lock_guard<std::mutex> lk(state->state_mutex);
                state->active_config_revision_id = active_revision_id;
            }
        }

        std::vector<std::string> args = {state->runtime.runner_exe, "resume-reconstruction"};
        args.push_back("--run-dir"); args.push_back(run_dir.string());
        args.push_back("--from-phase"); args.push_back(from_phase);

        nlohmann::json resume_job_data = {
            {"run_id", run_id},
            {"run_dir", run_dir.string()},
            // Of "<queue>/<filter>" the runs directory lies two levels up.
            {"runs_dir", runs_dir_of(run_dir, run_id).string()},
            {"from_phase", from_phase},
            {"event_cursor_before_resume", event_cursor_before_resume},
            {"config_revision_id", rev_id},
            {"filter_context", filter_ctx.empty() ? nlohmann::json(nullptr) : nlohmann::json(filter_ctx)},
            {"command", args}
        };
        try { capture_pi_learning(state, run_id, run_dir, "resume_start", "running"); }
        catch (const std::exception& e) { std::cerr << "PI resume snapshot failed: " << e.what() << '\n'; }
        std::string job_id;
        try {
            job_id = state->subprocess_manager.launch("resume", args,
                                                      state->runtime.project_root.string(),
                                                      run_id, resume_job_data, "",
                                                      [state, run_id, run_dir](const std::string&, JobState final_state) {
                record_completed_pi_outcomes(state, run_id, run_dir,
                    final_state == JobState::ok ? "completed" : final_state == JobState::cancelled ? "cancelled" : "failed");
            });
        } catch (const std::exception& e) {
            return err_resp("RUN_LAUNCH_FAILED", e.what(), 500, {{"run_id", run_id}, {"run_dir", run_dir.string()}});
        }
        activity_lock.unlock();
        {
            std::lock_guard<std::mutex> lk(state->state_mutex);
            state->current_run_id = run_id;
            state->current_run_dir = run_dir.string();
        }
        state->ui_event_store.push(
            "run.resume",
            "runs.run_resume",
            {{"from_phase", from_phase}, {"config_revision_id", rev_id}, {"filter_context", filter_ctx.empty() ? nlohmann::json(nullptr) : nlohmann::json(filter_ctx)}},
            run_id,
            job_id);
        return json_resp({{"job_id", job_id}, {"run_id", run_id}}, 202);
    });

    CROW_ROUTE(app, "/api/runs/<string>/logs").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        int tail = 250;
        if (req.url_params.get("tail"))
            try { tail = std::stoi(req.url_params.get("tail")); } catch (...) {}
        // head=N: the first N lines instead of the last (run_start and the
        // scan summary sit at the top of a log that can be very long).
        int head = 0;
        if (req.url_params.get("head"))
            try { head = std::stoi(req.url_params.get("head")); } catch (...) {}
        try {
            std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            std::string text = head > 0 ? read_run_logs_head(run_dir, head) : read_run_logs(run_dir, tail);
            nlohmann::json lines = nlohmann::json::array();
            std::istringstream iss(text);
            std::string line;
            while (std::getline(iss, line)) lines.push_back(line);
            return json_resp({{"lines", lines}, {"cursor", nullptr}, {"run_dir", run_dir.string()}});
        } catch (const std::exception& e) {
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/artifacts").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        try {
            std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            auto items   = list_run_artifacts(run_dir);
            return json_resp({{"items", items}, {"run_id", run_id}, {"run_dir", run_dir.string()}});
        } catch (const std::exception& e) {
            if (pending_run_status(state, run_id)) {
                return json_resp({{"items", nlohmann::json::array()}, {"run_id", run_id}});
            }
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/artifacts/view").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        std::string rel_path = req.url_params.get("path") ? req.url_params.get("path") : "";
        if (rel_path.empty()) {
            return err_resp("BAD_REQUEST", "path is required", 400, nlohmann::json::object());
        }
        try {
            std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            auto full = resolve_artifact_path(run_dir, rel_path);
            if (!full) {
                return err_resp("ARTIFACT_PATH_INVALID", "artifact path must stay inside run directory", 400, nlohmann::json::object());
            }
            if (!fs::exists(*full) || !fs::is_regular_file(*full)) {
                return err_resp("ARTIFACT_NOT_FILE", "artifact path is not a file", 400, nlohmann::json::object());
            }
            constexpr std::uintmax_t kMaxArtifactViewBytes = 64ULL * 1024ULL * 1024ULL;
            std::error_code sz_ec;
            const auto fsize = fs::file_size(*full, sz_ec);
            if (!sz_ec && fsize > kMaxArtifactViewBytes) {
                return err_resp("ARTIFACT_TOO_LARGE", "artifact exceeds 64 MiB view limit", 413, nlohmann::json::object());
            }
            std::ifstream f(*full);
            std::string content((std::istreambuf_iterator<char>(f)),
                                  std::istreambuf_iterator<char>());
            std::string ext = full->extension().string();
            if (ext == ".json" || ext == ".jsonl") {
                try {
                    auto j = nlohmann::json::parse(content);
                    return json_resp({{"json", j}, {"is_json", true}, {"text", content}, {"filename", full->filename().string()}, {"path", full->string()}});
                } catch (...) {}
            }
            return json_resp({{"text", content}, {"is_json", false}, {"filename", full->filename().string()}, {"path", full->string()}});
        } catch (const std::exception& e) {
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/image-preview").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        std::string rel_path = req.url_params.get("path") ? req.url_params.get("path") : "";
        if (rel_path.empty()) {
            return err_resp("BAD_REQUEST", "path is required", 400, nlohmann::json::object());
        }
        try {
            std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            auto full = resolve_artifact_path(run_dir, rel_path);
            if (!full) return err_resp("ARTIFACT_PATH_INVALID", "artifact path must stay inside run directory", 400, nlohmann::json::object());
            if (!fs::exists(*full) || !fs::is_regular_file(*full)) return err_resp("ARTIFACT_NOT_FILE", "artifact path is not a file", 400, nlohmann::json::object());
            const std::string ext = full->extension().string();
            const bool fits = ext == ".fits" || ext == ".fit" || ext == ".fts";
            const auto edge = tile_compile::web::preview_step_of(req);
            if (!edge) return bad_edge();
            if (*edge > 0 && (fits || ext == ".png" || ext == ".jpg" || ext == ".jpeg")) {
                return state->previews->respond(req, run_dir, "file\n" + tile_compile::web::file_mark(*full) + std::to_string(*edge), true, [&] {
                    if (!fits) return tile_compile::web::make_preview_image(cv::imread(full->string(), cv::IMREAD_COLOR), *edge);
                    cv::Size size;
                    auto image = tile_compile::web::make_preview_image(render_fits_preview(*full, *edge, true, &size), *edge);
                    image.about["full_width"] = size.width;
                    image.about["full_height"] = size.height;
                    return image;
                });
            }
            if (!fits) {
                return err_resp("UNSUPPORTED_PREVIEW_FORMAT", "image-preview currently supports FITS files", 415, nlohmann::json::object());
            }
            const auto png = render_fits_preview_png(*full);
            crow::response res(200);
            res.set_header("Content-Type", "image/png");
            res.set_header("Cache-Control", "no-store");
            res.body.assign(reinterpret_cast<const char*>(png.data()), png.size());
            return res;
        } catch (const std::exception& e) {
            // Crow knows no 422 and would answer 500.
            return err_resp("PREVIEW_RENDER_FAILED", e.what(), 400, nlohmann::json::object());
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/artifacts/raw/<path>").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id, std::string rel_path) {
        run_id = decode_run_id_param(run_id);
        try {
            std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            auto full = resolve_artifact_path(run_dir, rel_path);
            if (!full) return err_resp("ARTIFACT_PATH_INVALID", "artifact path must stay inside run directory", 400, nlohmann::json::object());
            if (!fs::exists(*full) || !fs::is_regular_file(*full)) return err_resp("ARTIFACT_NOT_FILE", "artifact path is not a file", 400, nlohmann::json::object());
            constexpr std::uintmax_t kMaxArtifactRawBytes = 512ULL * 1024ULL * 1024ULL;
            std::error_code sz_ec;
            const auto fsize = fs::file_size(*full, sz_ec);
            if (!sz_ec && fsize > kMaxArtifactRawBytes) {
                return err_resp("ARTIFACT_TOO_LARGE", "artifact exceeds 512 MiB raw download limit", 413, nlohmann::json::object());
            }
            const std::string etag = tile_compile::web::PreviewCache::etag_of("raw\n" + tile_compile::web::file_mark(*full));
            if (req.get_header_value("If-None-Match").find(etag) != std::string::npos) {
                crow::response same(304);
                same.set_header("ETag", etag);
                same.set_header("Cache-Control", "private, no-cache");
                return same;
            }
            std::ifstream f(*full, std::ios::binary);
            std::string body((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
            crow::response res(200, body);
            res.set_header("ETag", etag);
            res.set_header("Cache-Control", "private, no-cache");
            std::string ext = full->extension().string();
            if      (ext == ".html") res.set_header("Content-Type", "text/html");
            else if (ext == ".json") res.set_header("Content-Type", "application/json");
            else if (ext == ".png")  res.set_header("Content-Type", "image/png");
            else                     res.set_header("Content-Type", "application/octet-stream");
            return res;
        } catch (const std::exception& e) {
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/delete").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        const auto body = tile_compile::routes::parse_body(req);
        if (!body) return err_resp("Invalid JSON", 400);
        if (body->contains("allow_incomplete_snapshot") && !(*body)["allow_incomplete_snapshot"].is_boolean())
            return err_resp("allow_incomplete_snapshot must be boolean", 400);
        bool deleting_began = false;
        try {
            fs::path run_dir;
            if (auto error = resolve_request_run_dir(state, run_id, body->value("run_dir", std::string()), run_dir))
                return std::move(*error);
            // The run would only seem to be deleted: with the link gone, its files stay where they are.
            if (const auto link = link_named_as_run(state, run_dir, body->value("run_dir", std::string())); !link.empty()) {
                const std::string target = canonical_run_dir(link).string();
                return err_resp("RUN_DIR_IS_LINK", "Nothing was deleted: the run directory is a link to " + target + ". Name that directory to delete it.",
                                409, {{"run_dir", link.string()}, {"target", target}});
            }
            // Marked to the end, also when this throws: no run may begin in a directory that is being
            // removed. The lock itself is only held for the check, other runs don't wait for the removal.
            std::unique_lock<std::mutex> activity_lock(state->run_activity_mutex);
            if (const auto activity = find_run_activity(*state, run_dir, "", true))
                return tile_compile::routes::run_active_resp(*activity, run_id, run_dir);
            const RunDirsInDeletion::Mark deleting(state->run_dirs_in_deletion, canonical_run_dir(run_dir));
            activity_lock.unlock();
            const auto mounts = mounts_below(canonical_run_dir(run_dir));
            if (!mounts.empty()) {
                nlohmann::json names = nlohmann::json::array();
                std::string listed;
                for (const auto& mount : mounts) {
                    names.push_back(mount.string());
                    listed += (listed.empty() ? "" : ", ") + mount.string();
                }
                return err_resp("MOUNT_INSIDE_RUN", "Nothing was deleted: a drive or folder is mounted in the run directory. Unmount it first: " + listed,
                                409, {{"run_dir", run_dir.string()}, {"mount_points", names}});
            }
            auto jobs = state->job_store.list(500);
            for (const auto& job : jobs) {
                if (job.state != JobState::running || is_run_writing_job_type(job.type)) continue;
                std::string job_run_id = job.data.is_object() ? job.data.value("run_id", job.run_id) : job.run_id;
                std::string job_run_dir = job.data.is_object() ? job.data.value("run_dir", std::string()) : std::string();
                bool same_path = false;
                bool job_dir_known = false;  // the id decides only where the job's directory can't be told
                try {
                    const auto active_dir = !job_run_dir.empty() ? fs::path(job_run_dir)
                        : state->runtime.resolve_run_dir(job_run_id, job.data.is_object() ? job.data.value("runs_dir", std::string()) : std::string());
                    same_path = tile_compile::pi::PiRunIndex::run_key(active_dir) == tile_compile::pi::PiRunIndex::run_key(run_dir);
                    job_dir_known = true;
                } catch (const std::exception&) {}
                if (same_path || (!job_dir_known && job_run_id == run_id)) {
                    return err_resp("RUN_ACTIVE", "cannot delete active run", 409, nlohmann::json::object());
                }
            }
            // File deletion is not a learning rejection. Persist metadata first; never remove
            // the run if central storage failed. This does not promote a memory or infer quality.
            tile_compile::pi::PiRunLearningStore learning(tile_compile::pi::pi_storage_dir(state));
            nlohmann::json snapshot;
            try {
                snapshot = learning.capture(run_dir, run_id, "before_delete", live_run_status(*state, run_id, run_dir).value("status", std::string("unknown")));
            } catch (const tile_compile::pi::PiRunIdentityConflict&) {
                return err_resp("RUN_IDENTITY_CONFLICT", "Run must be relinked before deletion", 409, nlohmann::json::object());
            } catch (const std::exception& e) {
                return had_no_effect(err_resp("LEARNING_SNAPSHOT_FAILED", "Run files were not deleted: " + std::string(e.what()), 503, nlohmann::json::object()));
            }
            if (raw_sources_inside_run(snapshot, run_dir))
                return err_resp("RAW_SOURCE_INSIDE_RUN", "Original lights or calibration sources are inside the run directory; move them before deleting run files", 409, nlohmann::json::object());
            if (!snapshot["capture_issues"].empty() && !body->value("allow_incomplete_snapshot", false))
                return err_resp("LEARNING_SNAPSHOT_INCOMPLETE", "Run files were not deleted: confirm incomplete archive explicitly", 409,
                                {{"capture_issues", snapshot["capture_issues"]}, {"run_uid", snapshot["run_uid"]}});
            const std::string run_uid = snapshot["run_uid"];
            learning.mark_artifacts_state(run_uid, "deletion_pending");
            deleting_began = true;
            try { remove_tree_here(run_dir); }
            catch (const MountFound& e) {
                learning.mark_artifacts_state(run_uid, "delete_failed");
                return may_have_had_effect(err_resp("MOUNT_INSIDE_RUN", "Deleting was broken off: a drive or folder was mounted in the run directory meanwhile. It was not touched; other files of the run are gone: " + e.mount_point.string(),
                                409, {{"run_dir", run_dir.string()}, {"mount_points", nlohmann::json::array({e.mount_point.string()})}}));
            }
            catch (const std::exception&) { learning.mark_artifacts_state(run_uid, "delete_failed"); throw; }
            learning.mark_artifacts_deleted(run_uid);
            state->previews->forget(run_dir);
            auto context = tile_compile::pi::pi_active_context(state);
            const std::string deleted_key = snapshot["run_key"];
            const std::string context_key = context.is_object() ? context.value("run_key", std::string()) : std::string();
            {
                std::lock_guard<std::mutex> lk(state->state_mutex);
                const bool matches = !state->current_run_dir.empty()
                    ? tile_compile::pi::PiRunIndex::run_key(state->current_run_dir) == deleted_key
                    : state->current_run_id == run_id && (context_key.empty() || context_key == deleted_key);
                if (matches) {
                    state->current_run_id = "";
                    state->current_run_dir = "";
                }
            }
            if (context.is_object() && context.value("run_uid", std::string()) == run_uid && context_key == deleted_key) {
                context["artifacts_state"] = "deleted";
                tile_compile::pi::set_pi_active_context(state, context);
            }
            state->ui_event_store.push("run.delete", "runs.run_delete", {{"run_dir", run_dir.string()}, {"run_uid", run_uid}, {"learning_retained", true}}, run_id);
            return json_resp({{"ok", true}, {"run_id", run_id}, {"run_uid", run_uid}, {"learning_retained", true},
                              {"snapshot_id", snapshot["snapshot_id"]}, {"capture_issues", snapshot["capture_issues"]}});
        } catch (const std::exception& e) {
            return deleting_began ? may_have_had_effect(err_resp(e.what(), 404)) : err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/set-current").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        std::string run_dir_hint;
        if (auto body_opt = tile_compile::routes::parse_body(req))
            run_dir_hint = body_opt->value("run_dir", "");
        // If run_id itself looks like an absolute path, use it as the dir hint
        if (run_dir_hint.empty()) {
            fs::path as_path(run_id);
            if (as_path.is_absolute()) run_dir_hint = run_id;
        }
        if (!run_dir_hint.empty()) {
            fs::path checked_dir;
            if (auto error = resolve_request_run_dir(state, run_id, run_dir_hint, checked_dir)) {
                if (error->code == 403 || error->code == 409) return std::move(*error);
            }
        }
        {
            std::lock_guard<std::mutex> lk(state->state_mutex);
            state->current_run_id  = run_id;
            state->current_run_dir = run_dir_hint;
        }
        nlohmann::json result = {{"ok", true}, {"run_id", run_id}};
        try {
            fs::path run_dir;
            if (auto error = resolve_request_run_dir(state, run_id, run_dir_hint, run_dir)) {
                result["pi_context_warning"] = "run_directory_unavailable";
            } else {
                const auto provenance = tile_compile::pi::read_json_file_opt(run_dir / "artifacts" / "pi_run_provenance.json")
                    .value_or(nlohmann::json::object());
                tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
                const auto identity = index.resolve(run_dir, provenance.value("run_uid", std::string()),
                    provenance.value("config_sha256", std::string()), provenance.value("started_at", std::string()));
                result["run_uid"] = identity["run_uid"];
                result["pi_context"] = {{"context_id", "run:" + identity["run_uid"].get<std::string>()},
                    {"run_uid", identity["run_uid"]}, {"run_key", identity["run_key"]}, {"kind", "run"}};
                if (!tile_compile::pi::set_pi_active_context(state, result["pi_context"]))
                    result["pi_context_warning"] = "context_persistence_failed";
            }
        } catch (const std::exception&) {
            result["pi_context_warning"] = "run_identity_unavailable";
        }
        state->ui_event_store.push("run.set_current", "runs.run_set_current", {{"run_id", run_id}}, run_id);
        return json_resp(result);
    });

    CROW_ROUTE(app, "/api/runs/<string>/stats").methods("POST"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        auto body_opt = tile_compile::routes::parse_body(req);
        std::string run_dir_str = body_opt ? body_opt->value("run_dir", "") : "";

        fs::path run_dir;
        if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);

        std::string job_id = tile_compile::routes::spawn_job(state, "stats", run_id,
            nlohmann::json({{"run_id", run_id}, {"run_dir", run_dir.string()}}),
            [state, run_id, run_dir]() {
                nlohmann::json result = nullptr;
                const auto status = live_run_status(*state, run_id, run_dir);
                result = generate_run_report(run_dir, status);
                try { capture_pi_learning(state, run_id, run_dir, "stats_refresh", status.value("status", std::string("unknown"))); }
                catch (const std::exception& e) { result["learning_snapshot_warning"] = e.what(); }
                result["run_id"] = run_id;
                result["run_dir"] = run_dir.string();
                return result;
            });
        return json_resp({{"job_id", job_id}, {"state", "running"}}, 202);
    });

    CROW_ROUTE(app, "/api/runs/<string>/stats/status").methods("GET"_method)
    ([state](const crow::request& req, std::string run_id) {
        run_id = decode_run_id_param(run_id);
        try {
            std::string run_dir_str = req.url_params.get("run_dir") ? req.url_params.get("run_dir") : "";
            fs::path run_dir;
            if (auto err = resolve_request_run_dir(state, run_id, run_dir_str, run_dir)) return std::move(*err);
            fs::path stats_dir  = run_dir / "artifacts";
            fs::path report_path = stats_dir / "report.html";
            fs::path summary_path = stats_dir / "stats.json";
            std::string state_str = "unknown";
            if (fs::exists(report_path) || fs::exists(summary_path)) state_str = "ok";

            auto jobs = state->job_store.list(200);
            std::string job_id;
            for (auto& j : jobs) {
                if (j.type == "stats" && j.run_id == run_id) {
                    state_str = job_state_str(j.state);
                    job_id = j.job_id;
                    break;
                }
            }
            return json_resp({
                {"state",       state_str},
                {"output_dir",  stats_dir.string()},
                {"report_path", fs::exists(report_path) ? report_path.string() : ""},
                {"summary_path", fs::exists(summary_path) ? summary_path.string() : ""},
                {"job_id",      job_id},
            });
        } catch (const std::exception& e) {
            return err_resp(e.what(), 404);
        }
    });

    CROW_ROUTE(app, "/api/runs/<string>/config-revisions/<string>/restore").methods("POST"_method)
    ([state](const crow::request&, std::string run_id, std::string rev_id) {
        run_id = decode_run_id_param(run_id);
        fs::path run_dir;
        try {
            run_dir = state->runtime.resolve_run_dir(run_id);
        } catch (const std::exception& e) {
            return tile_compile::routes::run_dir_error(e);
        }
        // Held until the config is written: no run may begin with it halfway.
        std::lock_guard<std::mutex> activity_lock(state->run_activity_mutex);
        if (const auto activity = find_run_activity(*state, run_dir))
            return tile_compile::routes::run_active_resp(*activity, run_id, run_dir);
        auto rev = resolve_config_revision(state, run_dir, rev_id);
        if (!rev) return err_resp("Revision not found: " + rev_id, 404);
        fs::path target = run_dir / "config.yaml";
        if (!state->runtime.is_path_allowed(target)) {
            return err_resp("PATH_NOT_ALLOWED", "Path not allowed: " + target.string(), 403, {{"path", target.string()}});
        }
        try {
            replace_run_config_with_revisions(
                run_dir, rev->yaml_text,
                "restore_previous_config", "restore_selected_config", run_id);
        } catch (const std::exception& e) {
            return err_resp("RUN_CONFIG_REVISION_FAILED", e.what(), 500,
                            {{"run_id", run_id}, {"path", target.string()}});
        }
        {
            std::lock_guard<std::mutex> lk(state->state_mutex);
            state->active_config_revision_id = rev_id;
        }
        state->ui_event_store.push("run.revision.restore", "runs.run_revision_restore", {{"revision_id", rev_id}, {"path", target.string()}}, run_id);
        return json_resp({{"ok", true}, {"run_id", run_id}, {"active_revision_id", rev_id}});
    });
}
