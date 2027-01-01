#include "routes/pi_routes.hpp"

#include "app_state.hpp"
#include "routes/route_utils.hpp"
#include "services/preview_images.hpp"
#include "services/pi/pi_context_builder.hpp"
#include "services/pi/pi_action_validator.hpp"
#include "services/pi/pi_memory_store.hpp"
#include "services/pi/pi_param_model.hpp"
#include "services/pi/pi_storage_paths.hpp"
#include "services/pi/pi_user_reason_catalog.hpp"
#include "services/pi/pi_preview_store.hpp"
#include "services/pi/pi_run_index.hpp"
#include "services/pi/pi_decision_state.hpp"
#include "services/pi/pi_run_learning_store.hpp"
#include "services/pi/pi_retention_store.hpp"
#include "services/pi/pi_json_io.hpp"
#include "services/pi/pi_tool_registry.hpp"
#include "services/pi/pi_image_ops.hpp"
#include "services/pi/pi_live_edit_recorder.hpp"
#include "services/pi/pi_live_image_files.hpp"
#include "services/pi/pi_live_image_session.hpp"
#include "services/run_activity.hpp"
#include "services/run_inspector.hpp"
#include "sha256_hex.hpp"
#include "subprocess_manager.hpp"
#include "time_utils.hpp"

#include "fits_plane_io.hpp"
#include <fitsio.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <regex>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <mutex>
#include <memory>
#include <map>
#include <vector>
#include <yaml-cpp/yaml.h>

using namespace tile_compile::routes;
namespace fs = std::filesystem;

namespace {

std::int64_t preview_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::int64_t preview_ttl() {
    if (const char* raw = std::getenv("TILE_COMPILE_PI_PREVIEW_TTL_SECONDS")) {
        try {
            std::size_t consumed = 0;
            const std::string text(raw);
            const auto value = std::stoll(text, &consumed);
            if (consumed == text.size() && value >= 1 && value <= 86400) return value;
        } catch (const std::exception&) {}
    }
    return 1800;
}

nlohmann::json review_user_rationale(const std::shared_ptr<AppState>& state,
                                    const nlohmann::json& body) {
    nlohmann::json user = {{"reason_codes", nlohmann::json::array()}, {"catalog_version", ""},
                           {"text", ""}, {"no_reason_given", true}};
    if (!body.contains("rationale")) return user;
    if (!body["rationale"].is_object() || !body["rationale"].contains("user") ||
        !body["rationale"]["user"].is_object()) {
        throw std::invalid_argument("rationale.user must be an object");
    }
    const auto& input = body["rationale"]["user"];
    user["no_reason_given"] = false;
    for (const char* key : {"reason_codes", "catalog_version", "text", "no_reason_given"}) {
        if (input.contains(key)) user[key] = input[key];
    }
    if (!user["reason_codes"].is_array() || !user["catalog_version"].is_string() ||
        !user["text"].is_string() || !user["no_reason_given"].is_boolean()) {
        throw std::invalid_argument("invalid rationale.user field type");
    }
    if (!user["reason_codes"].empty()) {
        const auto catalog = tile_compile::pi::load_user_reason_catalog(
            state->runtime.project_root / "web_backend_cpp" / "config" / "pi_user_reason_codes_v1.json");
        if (!tile_compile::pi::user_reason_codes_valid(catalog, user["catalog_version"],
                                                       "config", user["reason_codes"])) {
            throw std::invalid_argument("unknown or incompatible user reason code");
        }
    }
    return user;
}

std::optional<nlohmann::json> parse_body(const crow::request& req) {
    if (req.body.empty()) return nlohmann::json::object();
    auto parsed = nlohmann::json::parse(req.body, nullptr, false);
    if (parsed.is_discarded()) return std::nullopt;
    if (!parsed.is_object()) return nlohmann::json::object();
    return parsed;
}

int int_query_param(const crow::request& req, const char* name, int fallback) {
    const char* raw = req.url_params.get(name);
    if (!raw) return fallback;
    try {
        return std::stoi(raw);
    } catch (...) {
    }
    return fallback;
}

long count_jsonl_records(const fs::path& path) {
    std::ifstream in(path);
    if (!in) return 0;
    long count = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) ++count;
    }
    return count;
}

std::string base64_encode(const std::vector<unsigned char>& bytes) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    int val = 0;
    int valb = -6;
    for (unsigned char c : bytes) {
        val = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            out.push_back(alphabet[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) out.push_back(alphabet[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

std::string fits_status_text(int status) {
    char text[FLEN_STATUS]{};
    fits_get_errstatus(status, text);
    return text;
}

nlohmann::json evaluate_memory_outcome_payload(const nlohmann::json& body) {
    nlohmann::json outcome = body.contains("outcome") && body["outcome"].is_object()
        ? body["outcome"]
        : nlohmann::json::object();
    const std::string user_result = body.value("result", std::string());
    const std::string feedback = body.value("feedback", std::string());
    const nlohmann::json before = body.contains("before") && body["before"].is_object()
        ? body["before"]
        : nlohmann::json::object();
    const nlohmann::json after = body.contains("after") && body["after"].is_object()
        ? body["after"]
        : nlohmann::json::object();

    auto number_or_nan = [](const nlohmann::json& object, const char* key) {
        if (!object.is_object() || !object.contains(key) || !object[key].is_number()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return object[key].get<double>();
    };

    // --- Outcome-Delta: Vorher/Nachher fuer alle relevanten Metriken ---
    // quality_score (globaler Composite-Score)
    const double before_score = number_or_nan(before, "quality_score");
    const double after_score = number_or_nan(after, "quality_score");
    double delta = std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(before_score) && std::isfinite(after_score)) {
        delta = after_score - before_score;
        outcome["quality_score_before"] = before_score;
        outcome["quality_score_after"] = after_score;
        outcome["quality_score_delta"] = delta;
    }

    // fwhm_median: niedrigerer Wert = bessere Sternschärfe
    const double before_fwhm = number_or_nan(before, "fwhm_median");
    const double after_fwhm = number_or_nan(after, "fwhm_median");
    if (std::isfinite(before_fwhm) && std::isfinite(after_fwhm)) {
        outcome["fwhm_before"] = before_fwhm;
        outcome["fwhm_after"] = after_fwhm;
        outcome["fwhm_delta"] = after_fwhm - before_fwhm;
    }

    // background_gradient: niedrigerer Wert = flacherer Hintergrund
    const double before_grad = number_or_nan(before, "background_gradient");
    const double after_grad = number_or_nan(after, "background_gradient");
    if (std::isfinite(before_grad) && std::isfinite(after_grad)) {
        outcome["background_gradient_before"] = before_grad;
        outcome["background_gradient_after"] = after_grad;
        outcome["background_gradient_delta"] = after_grad - before_grad;
    }

    // star_count: zur Plausibilitaetsprüfung (grosse Aenderung = Analyse-Artefakt)
    const double before_stars = number_or_nan(before, "star_count");
    const double after_stars = number_or_nan(after, "star_count");
    if (std::isfinite(before_stars) && std::isfinite(after_stars)) {
        outcome["star_count_before"] = before_stars;
        outcome["star_count_after"] = after_stars;
        outcome["star_count_delta"] = after_stars - before_stars;
    }

    // report_warnings: Array-Vergleich — wurden Warnungen weniger?
    const bool has_before_warnings = before.contains("report_warnings") && before["report_warnings"].is_array();
    const bool has_after_warnings = after.contains("report_warnings") && after["report_warnings"].is_array();
    if (has_before_warnings || has_after_warnings) {
        const int before_warn_count = has_before_warnings
            ? static_cast<int>(before["report_warnings"].size()) : 0;
        const int after_warn_count = has_after_warnings
            ? static_cast<int>(after["report_warnings"].size()) : 0;
        outcome["report_warnings_before_count"] = before_warn_count;
        outcome["report_warnings_after_count"] = after_warn_count;
        outcome["report_warnings_delta"] = after_warn_count - before_warn_count;
        if (has_before_warnings) outcome["report_warnings_before"] = before["report_warnings"];
        if (has_after_warnings) outcome["report_warnings_after"] = after["report_warnings"];
    }

    // resume_phase: welche Phase wurde als Startpunkt gewaehlt?
    if (after.contains("resume_phase") && after["resume_phase"].is_string()) {
        outcome["resume_phase"] = after["resume_phase"];
    }

    // artifact_status: ok/error/missing fuer kritische Artefakte
    if (after.contains("artifact_status") && after["artifact_status"].is_object()) {
        outcome["artifact_status"] = after["artifact_status"];
    }

    // Nutzer-Bewertung (1..5 oder bool)
    if (body.contains("user_rating")) {
        outcome["user_rating"] = body["user_rating"];
    }

    // Verdict ableiten: zuerst aus user_result, dann aus quantitativen Deltas
    std::string verdict = "unknown";
    if (user_result == "improved" || user_result == "better") verdict = "improved";
    else if (user_result == "worse" || user_result == "regression") verdict = "worse";
    else if (user_result == "same" || user_result == "unchanged" || user_result == "no_improvement") verdict = "unchanged";
    else if (std::isfinite(delta)) {
        if (delta > 0.02) verdict = "improved";
        else if (delta < -0.02) verdict = "worse";
        else verdict = "unchanged";
    } else if (std::isfinite(before_fwhm) && std::isfinite(after_fwhm) && before_fwhm > 0) {
        // FWHM-Verbesserung als sekundaeres Signal (kleiner = besser)
        const double fwhm_rel = (before_fwhm - after_fwhm) / before_fwhm;
        if (fwhm_rel > 0.05) verdict = "improved";
        else if (fwhm_rel < -0.05) verdict = "worse";
        else verdict = "unchanged";
    } else if (has_before_warnings && has_after_warnings) {
        // Weniger Warnungen nach dem Run = Verbesserung
        const int dw = static_cast<int>(after["report_warnings"].size())
                     - static_cast<int>(before["report_warnings"].size());
        if (dw < 0) verdict = "improved";
        else if (dw > 0) verdict = "worse";
        else verdict = "unchanged";
    }

    // User-Rating ueberschreibt quantitative Ableitung
    if (body.contains("user_rating")) {
        const auto& ur = body["user_rating"];
        if (ur.is_boolean() && ur.get<bool>()) verdict = "improved";
        else if (ur.is_boolean() && !ur.get<bool>()) verdict = "worse";
        else if (ur.is_number()) {
            const double v = ur.get<double>();
            if (v >= 4.0) verdict = "improved";
            else if (v <= 2.0) verdict = "worse";
            else verdict = "unchanged";
        }
    }

    outcome["schema_version"] = "pi.memory-outcome.v1";
    outcome["verdict"] = verdict;
    outcome["verified"] = verdict != "unknown";
    outcome["human_feedback"] = feedback.empty() ? nlohmann::json(nullptr) : nlohmann::json(feedback);
    outcome["review_recommendation"] = verdict == "improved"
        ? "promotable"
        : (verdict == "worse" || verdict == "unchanged" ? "rejected" : "promotable");
    return outcome;
}

// Extrahiert Outcome-Metriken direkt aus Run-Artefakten fuer den Post-Run-Trigger.
// Liest stats.json und bge.json um FWHM, Warnungen und Artefaktstatus zu ermitteln.
nlohmann::json extract_run_outcome_metrics(const fs::path& run_dir) {
    nlohmann::json metrics = nlohmann::json::object();
    const fs::path artifacts_dir = run_dir / "artifacts";
    std::error_code ec;
    if (!fs::is_directory(artifacts_dir, ec)) return metrics;

    // stats.json: phase_issues, summary.status, quality metrics
    const fs::path stats_path = artifacts_dir / "stats.json";
    if (fs::is_regular_file(stats_path, ec)) {
        std::ifstream in(stats_path);
        if (in) {
            auto parsed = nlohmann::json::parse(in, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                nlohmann::json warnings = nlohmann::json::array();
                if (parsed.contains("phase_issues") && parsed["phase_issues"].is_array()) {
                    for (const auto& issue : parsed["phase_issues"]) {
                        if (issue.is_string()) warnings.push_back(issue);
                        else if (issue.is_object() && issue.contains("message")) warnings.push_back(issue["message"]);
                    }
                }
                metrics["report_warnings"] = warnings;
                if (parsed.contains("summary") && parsed["summary"].is_object()) {
                    metrics["report_status"] = parsed["summary"].value("status", std::string("unknown"));
                }
                // Qualitaetsmetriken aus stats
                for (const char* key : {"fwhm_median", "background_gradient", "star_count", "quality_score"}) {
                    if (parsed.contains(key) && parsed[key].is_number()) metrics[key] = parsed[key];
                }
                // Tiefere Metriken aus aggregate-Sektion
                if (parsed.contains("aggregate") && parsed["aggregate"].is_object()) {
                    const auto& agg = parsed["aggregate"];
                    if (agg.contains("fwhm") && agg["fwhm"].is_object() && agg["fwhm"].contains("median")) {
                        if (!metrics.contains("fwhm_median")) metrics["fwhm_median"] = agg["fwhm"]["median"];
                    }
                }
            }
        }
    }

    // Artefaktstatus: welche bekannten Ausgabedateien existieren?
    nlohmann::json artifact_status = nlohmann::json::object();
    for (const char* artifact : {"bge.json", "stacked.fits", "stacked_rgb.fits",
                                   "pcc.json", "hms_preview.jpg", "hms_preview.png"}) {
        artifact_status[artifact] = fs::is_regular_file(artifacts_dir / artifact, ec) ? "ok" : "missing";
    }
    metrics["artifact_status"] = artifact_status;

    return metrics;
}

cv::Mat plane_to_mat(const std::vector<float>& values, long width, long height) {
    cv::Mat mat(static_cast<int>(height), static_cast<int>(width), CV_32F);
    for (long y = 0; y < height; ++y)
        for (long x = 0; x < width; ++x)
            mat.at<float>(static_cast<int>(y), static_cast<int>(x)) = values[static_cast<size_t>(y * width + x)];
    return mat;
}

// FITS live-edit data is stored as linear float values in the [0, 1] range.
// Preview rendering must not apply an implicit stretch or gamma curve: those
// are display operations, not live-image edits, and make the preview disagree
// with the canonical live_edit.fits values.
unsigned char linear_float_to_u8(float value) {
    if (!std::isfinite(value)) value = 0.0f;
    return cv::saturate_cast<unsigned char>(std::clamp(value, 0.0f, 1.0f) * 255.0f);
}

cv::Mat render_float_planes_to_bgr8(const cv::Mat& r, const cv::Mat& g, const cv::Mat& b) {
    cv::Mat out(r.rows, r.cols, CV_8UC3);
    for (int y = 0; y < r.rows; ++y) {
        for (int x = 0; x < r.cols; ++x) {
            auto& px = out.at<cv::Vec3b>(y, x);
            px[2] = linear_float_to_u8(r.at<float>(y, x));
            px[1] = linear_float_to_u8(g.at<float>(y, x));
            px[0] = linear_float_to_u8(b.at<float>(y, x));
        }
    }
    return out;
}

cv::Mat render_float_bgr_to_bgr8(const cv::Mat& img) {
    if (img.channels() == 1) {
        std::vector<cv::Mat> planes;
        cv::split(img, planes);
        return render_float_planes_to_bgr8(planes[0], planes[0], planes[0]);
    }
    std::vector<cv::Mat> planes;
    cv::split(img, planes); // B, G, R
    return render_float_planes_to_bgr8(planes[2], planes[1], planes[0]);
}

cv::Mat read_fits_to_float_bgr(const fs::path& path) {
    long w = 0, h = 0, p = 0;
    auto rv = read_fits_plane(path, 1, w, h, p);
    cv::Mat r = plane_to_mat(rv, w, h);
    cv::Mat g = r;
    cv::Mat b = r;
    if (p >= 3) {
        long wg = 0, hg = 0, pg = 0;
        auto gv = read_fits_plane(path, 2, wg, hg, pg);
        g = plane_to_mat(gv, wg, hg);
        long wb = 0, hb = 0, pb = 0;
        auto bv = read_fits_plane(path, 3, wb, hb, pb);
        b = plane_to_mat(bv, wb, hb);
    }

    cv::Mat bgr(h, w, CV_32FC3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            auto value = [](float v) -> float {
                return std::isfinite(v) ? v : 0.0f;
            };
            cv::Vec3f& px = bgr.at<cv::Vec3f>(y, x);
            px[0] = value(b.at<float>(y, x)); // B
            px[1] = value(g.at<float>(y, x)); // G
            px[2] = value(r.at<float>(y, x)); // R
        }
    }
    return bgr;
}

std::string mat_to_jpeg_base64(const cv::Mat& full, int quality = 85, int edge = 0) {
    const cv::Mat img = tile_compile::web::shrink_to(full, edge);
    cv::Mat display;
    if (img.depth() == CV_32F) {
        display = render_float_bgr_to_bgr8(img);
    } else {
        display = img;
    }
    std::vector<unsigned char> jpeg;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, quality};
    if (!cv::imencode(".jpg", display, jpeg, params))
        throw std::runtime_error("JPEG encoding failed");
    return base64_encode(jpeg);
}

nlohmann::json fallback_parse_message(const std::string& msg, const cv::Mat& image) {
    std::string lower = msg;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    auto has = [&](const std::string& kw) {
        return lower.find(kw) != std::string::npos;
    };

    nlohmann::json operations = nlohmann::json::array();
    std::string summary;
    bool adjustable = false;
    bool repeatable = false;
    nlohmann::json adjust_step;

    // Derive conservative local parameters from the current image. The command
    // text selects the operation; these statistics only determine its strength.
    const auto stats = tile_compile::pi::compute_live_image_stats(image);
    const double median_luma = stats.median_luma;
    const double p10_luma = stats.p10_luma;
    const double p90_luma = stats.p90_luma;
    const double mean_saturation = stats.mean_saturation;
    const double brighten_amount = std::clamp((0.32 - median_luma) * 0.75, 0.04, 0.25);
    const double darken_amount = std::clamp((median_luma - 0.10) * 0.75, 0.04, 0.25);
    const double contrast_amount = std::clamp((0.45 - (p90_luma - p10_luma)) * 0.7, 0.04, 0.25);
    const double saturation_amount = std::clamp((0.55 - mean_saturation) * 0.7, 0.04, 0.25);

    if (has("heller") || has("aufhell") || has("hell das bild") || has("helle das bild") ||
        has("brighter") || has("brighten")) {
        operations.push_back({{"type", "brightness"}, {"params", {{"midtones", brighten_amount}, {"shadows", 0.0}, {"highlights", 0.0}}}});
        summary = "Helligkeit erhöht.";
        adjustable = true;
        adjust_step = {{"type", "brightness"}, {"params", {{"midtones", brighten_amount * 0.35}, {"shadows", 0.0}, {"highlights", 0.0}}}};
    } else if (has("dunkler") || has("dunkle das bild") || has("abdunkeln") ||
               has("darker") || has("darken")) {
        operations.push_back({{"type", "brightness"}, {"params", {{"midtones", -darken_amount}, {"shadows", 0.0}, {"highlights", 0.0}}}});
        summary = "Helligkeit reduziert.";
        adjustable = true;
        adjust_step = {{"type", "brightness"}, {"params", {{"midtones", -darken_amount * 0.35}, {"shadows", 0.0}, {"highlights", 0.0}}}};
    } else if ((has("kontrast") || has("contrast")) && !has("lokal") && !has("local") &&
               (has("mehr") || has("erhoeh") || has("erhöh") || has("more") || has("increase"))) {
        operations.push_back({{"type", "contrast"}, {"params", {{"amount", contrast_amount}}}});
        summary = "Kontrast erhöht.";
        adjustable = true;
        adjust_step = {{"type", "contrast"}, {"params", {{"amount", contrast_amount * 0.5}}}};
    } else if ((has("kontrast") || has("contrast")) && !has("lokal") && !has("local") &&
               (has("weniger") || has("verringer") || has("reduzier") || has("less") ||
                has("decrease") || has("reduce"))) {
        operations.push_back({{"type", "contrast"}, {"params", {{"amount", -contrast_amount}}}});
        summary = "Kontrast reduziert.";
        adjustable = true;
        adjust_step = {{"type", "contrast"}, {"params", {{"amount", -contrast_amount * 0.5}}}};
    } else if ((has("saettigung") || has("sättigung") || has("farbe") || has("saturation")) &&
               (has("mehr") || has("erhoeh") || has("erhöh") || has("more") || has("increase"))) {
        operations.push_back({{"type", "saturation"}, {"params", {{"amount", saturation_amount}}}});
        summary = "Sättigung erhöht.";
        adjustable = true;
        adjust_step = {{"type", "saturation"}, {"params", {{"amount", saturation_amount * 0.5}}}};
    } else if ((has("saettigung") || has("sättigung") || has("saturation")) &&
               (has("weniger") || has("verringer") || has("reduzier") || has("less") ||
                has("decrease") || has("reduce"))) {
        operations.push_back({{"type", "saturation"}, {"params", {{"amount", -saturation_amount}}}});
        summary = "Sättigung verringert.";
        adjustable = true;
        adjust_step = {{"type", "saturation"}, {"params", {{"amount", -saturation_amount * 0.5}}}};
    } else if (has("crop_rotated") || (has("crop") && lower.find("angle") != std::string::npos)) {
        int cx = 0, cy = 0, cw = 0, ch = 0;
        double angle = 0.0;
        std::smatch rmatch;
        if (std::regex_search(lower, rmatch,
                std::regex(R"(crop_rotated\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(-?\d+(?:[\.,]\d+)?))"))) {
            cx = std::stoi(rmatch[1].str());
            cy = std::stoi(rmatch[2].str());
            cw = std::stoi(rmatch[3].str());
            ch = std::stoi(rmatch[4].str());
            std::string a = rmatch[5].str();
            std::replace(a.begin(), a.end(), ',', '.');
            angle = std::stod(a);
        }
        cx = std::clamp(cx, 0, std::max(0, image.cols - 1));
        cy = std::clamp(cy, 0, std::max(0, image.rows - 1));
        cw = std::clamp(cw, 1, image.cols);
        ch = std::clamp(ch, 1, image.rows);
        angle = std::clamp(angle, -180.0, 180.0);
        operations.push_back({{"type", "crop_rotated"}, {"params", {{"cx", cx}, {"cy", cy}, {"w", cw}, {"h", ch}, {"angle", angle}}}});
        summary = "Bild gedreht zugeschnitten.";
    } else if (has("crop") || has("zuschneid") || has("beschneid") ||
               has("schneide") || has("rand abschneiden") || has("rand ab")) {
        int cx = 0, cy = 0, cw = 0, ch = 0;
        std::smatch pxmatch;
        if (std::regex_search(lower, pxmatch,
                std::regex(R"(crop\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+))"))) {
            cx = std::stoi(pxmatch[1].str());
            cy = std::stoi(pxmatch[2].str());
            cw = std::stoi(pxmatch[3].str());
            ch = std::stoi(pxmatch[4].str());
        } else {
            double border_fraction = 0.05;
            std::smatch match;
            if (std::regex_search(lower, match, std::regex(R"((\d+(?:[\.,]\d+)?)\s*%)"))) {
                try { border_fraction = std::stod(match[1].str()); } catch (...) {}
                if (match[1].str().find(',') != std::string::npos) {
                    std::string value = match[1].str();
                    std::replace(value.begin(), value.end(), ',', '.');
                    try { border_fraction = std::stod(value); } catch (...) {}
                }
                border_fraction /= 100.0;
            }
            border_fraction = std::clamp(border_fraction, 0.0, 0.40);
            cx = static_cast<int>(std::lround(image.cols * border_fraction));
            cy = static_cast<int>(std::lround(image.rows * border_fraction));
            cw = std::max(1, image.cols - 2 * cx);
            ch = std::max(1, image.rows - 2 * cy);
        }
        cx = std::clamp(cx, 0, std::max(0, image.cols - 1));
        cy = std::clamp(cy, 0, std::max(0, image.rows - 1));
        cw = std::clamp(cw, 1, image.cols - cx);
        ch = std::clamp(ch, 1, image.rows - cy);
        operations.push_back({{"type", "crop"}, {"params", {{"x", cx}, {"y", cy}, {"w", cw}, {"h", ch}}}});
        summary = "Bild zugeschnitten.";
    } else if (has("schae") || has("sharpen")) {
        operations.push_back({{"type", "sharpen"}, {"params", {{"amount", 0.3}, {"radius", 2.0}}}});
        summary = "Schärfe erhöht.";
        repeatable = true;
    } else if (has("bilateral") || has("ohne detailverlust") || has("detailerhalt")) {
        operations.push_back({{"type", "bilateral"}, {"params", {{"d", 7}, {"sigma_color", 40.0}, {"sigma_space", 40.0}}}});
        summary = "Rauschen detailerhaltend reduziert.";
    } else if ((has("rausch") || has("denoise") || has("noise")) &&
               !has("farbrausch") && !has("chroma")) {
        operations.push_back({{"type", "denoise"}, {"params", {{"strength", 0.5}, {"luminance", false}}}});
        summary = "Rauschen reduziert.";
    } else if (has("gruen") || has("grün") || has("green")) {
        operations.push_back({{"type", "rmgreen"}, {"params", {{"strength", 0.5}}}});
        summary = "Grünstich reduziert.";
    } else if (has("levels") || has("tonwerte") || has("tonwert")) {
        operations.push_back({{"type", "levels"},
                              {"params", tile_compile::pi::suggest_levels_params(image, "levels")}});
        summary = "Tonwerte angepasst.";
    } else if (has("schatten") || has("shadow")) {
        operations.push_back({{"type", "shadow_recovery"}, {"params", {{"strength", 0.45}}}});
        summary = "Schatten wiederhergestellt.";
    } else if (has("spitzlich") || has("highlight")) {
        operations.push_back({{"type", "highlight_recovery"}, {"params", {{"strength", 0.45}}}});
        summary = "Spitzlichter wiederhergestellt.";
    } else if (has("farbbalance") || has("color balance")) {
        operations.push_back({{"type", "color_balance"}, {"params", {{"red", 0.0}, {"green", 0.0}, {"blue", 0.0}}}});
        summary = "Farbbalance angepasst.";
    } else if (has("lokal kontrast") || has("lokalen kontrast") || has("lokaler kontrast") ||
               has("local contrast")) {
        operations.push_back({{"type", "local_contrast"}, {"params", {{"strength", 0.4}, {"radius", 3.0}}}});
        summary = "Lokaler Kontrast erhöht.";
    } else if (has("chrom") || has("farbrausch")) {
        operations.push_back({{"type", "chroma_denoise"}, {"params", {{"strength", 0.5}, {"protect", 0.5}, {"mode", "soft"}}}});
        summary = "Farbrauschen reduziert.";
    } else if (has("lebendig") || has("vibrance")) {
        operations.push_back({{"type", "vibrance"}, {"params", {{"amount", 0.1}}}});
        summary = "Lebendigkeit erhöht.";
        adjustable = true;
        adjust_step = {{"type", "vibrance"}, {"params", {{"amount", 0.05}}}};
    } else if (has("kuehl") || has("kühl") || has("cool")) {
        operations.push_back({{"type", "color_temperature"}, {"params", {{"amount", -0.1}}}});
        summary = "Farben kühler gemacht.";
        adjustable = true;
        adjust_step = {{"type", "color_temperature"}, {"params", {{"amount", -0.05}}}};
    } else if (has("warm") || has("waerm") || has("wärm") || has("temperatur")) {
        operations.push_back({{"type", "color_temperature"}, {"params", {{"amount", 0.1}}}});
        summary = "Farben erwärmt.";
        adjustable = true;
        adjust_step = {{"type", "color_temperature"}, {"params", {{"amount", 0.05}}}};
    } else if (has("lila") || has("purple")) {
        operations.push_back({{"type", "unpurple"}, {"params", {{"amount", 0.6}}}});
        summary = "Lila Farbsäume reduziert.";
    } else if (has("streifen") || has("banding")) {
        operations.push_back({{"type", "fixbanding"}, {"params", {{"amount", 0.5}, {"sigma", 2.0}}}});
        summary = "Streifenartefakte reduziert.";
    } else if (has("stern") && (has("saett") || has("entsaett"))) {
        operations.push_back({{"type", "star_desaturation"}, {"params", {{"amount", 0.5}}}});
        summary = "Übersteuerte Sterne entsättigt.";
    } else if (has("dunst") || has("dehaze")) {
        operations.push_back({{"type", "dehaze"}, {"params", {{"amount", 0.4}}}});
        summary = "Dunst reduziert.";
    } else if (has("detail") || has("lokal") || has("clahe")) {
        operations.push_back({{"type", "clahe"}, {"params", {{"cliplimit", 3.0}, {"tilesize", 8}}}});
        summary = "Lokaler Kontrast erhöht (CLAHE).";
    } else if (has("invert") || has("negativ") || has("negative")) {
        operations.push_back({{"type", "invert"}, {"params", nlohmann::json::object()}});
        summary = "Bild invertiert.";
    } else if (has("zurueck") || has("reset")) {
        operations.push_back({{"type", "reset"}, {"params", nlohmann::json::object()}});
        summary = "Bild zurückgesetzt.";
    } else {
        summary = "Keine passende Operation gefunden. Versuche z. B.: heller, dunkler, mehr Kontrast, mehr Sättigung, schärfen, Rauschen, Grünstich, Details.";
    }

    // summary_key/summary_params let the GUI show the summary in its own
    // language; summary stays as the German text for older clients.
    const bool matched = !operations.empty();
    return {
        {"operations", operations},
        {"summary", summary},
        {"summary_key", matched ? "liveImage.summary.applied" : "liveImage.summary.noMatch"},
        {"summary_params", nlohmann::json::object()},
        {"adjustable", adjustable},
        {"repeatable", repeatable},
        {"adjust_step", adjust_step},
        {"warnings", nlohmann::json::array()},
        {"mode", "local_fallback"}
    };
}

void trim_json_array_to_latest(nlohmann::json& items, int limit) {
    if (!items.is_array() || limit <= 0) return;
    while (static_cast<int>(items.size()) > limit) items.erase(items.begin());
}

nlohmann::json run_identity(const std::shared_ptr<AppState>& state, const std::string& run_id,
                                 const std::string& expected_uid = "") {
    tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
    if (run_id.empty()) {
        const auto known = index.get(expected_uid);
        if (!known) throw std::runtime_error("Unknown run UID");
        return *known;
    }
    const auto dir = state->runtime.resolve_run_dir(run_id);
    const auto provenance = tile_compile::pi::read_json_file_opt(dir / "artifacts/pi_run_provenance.json").value_or(nlohmann::json::object());
    const auto identity = index.resolve(dir, provenance.value("run_uid", std::string()));
    if (!expected_uid.empty() && identity["run_uid"] != expected_uid)
        throw tile_compile::pi::PiRunIdentityConflict("Run path does not match requested context UID");
    return identity;
}

std::filesystem::path pi_live_image_chat_history_path(const std::shared_ptr<AppState>& state,
                                                      const std::string& run_id) {
    std::string safe;
    safe.reserve(run_id.size());
    for (char c : run_id) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.')
            safe += c;
    }
    if (safe.empty()) safe = "run";
    const auto hash = std::hash<std::string>{}(run_id);
    return tile_compile::pi::pi_storage_dir(state) / "live_image_chat" /
        (safe + "_" + std::to_string(static_cast<unsigned long long>(hash)) + ".json");
}

nlohmann::json read_pi_live_image_chat_history(const std::shared_ptr<AppState>& state,
                                               const std::string& run_id) {
    auto path = pi_live_image_chat_history_path(state, run_id);
    if (!std::filesystem::exists(path))
        return {{"schema_version", "pi.live-image-chat-history.v1"},
                {"run_id", run_id},
                {"chat_history", nlohmann::json::array()},
                {"operation_history", nlohmann::json::array()},
                {"redo_history", nlohmann::json::array()},
                {"edit_history", nlohmann::json::array()}};
    std::ifstream in(path);
    auto data = nlohmann::json::parse(in, nullptr, false);
    if (data.is_discarded() || !data.is_object())
        return {{"schema_version", "pi.live-image-chat-history.v1"},
                {"run_id", run_id},
                {"chat_history", nlohmann::json::array()},
                {"operation_history", nlohmann::json::array()},
                {"redo_history", nlohmann::json::array()},
                {"edit_history", nlohmann::json::array()}};
    return data;
}

void write_pi_live_image_chat_history(const std::shared_ptr<AppState>& state,
                                      const std::string& run_id,
                                      nlohmann::json history) {
    auto path = pi_live_image_chat_history_path(state, run_id);
    std::filesystem::create_directories(path.parent_path());
    history["schema_version"] = "pi.live-image-chat-history.v1";
    history["run_id"] = run_id;
    if (!history.contains("chat_history") || !history["chat_history"].is_array())
        history["chat_history"] = nlohmann::json::array();
    if (!history.contains("operation_history") || !history["operation_history"].is_array())
        history["operation_history"] = nlohmann::json::array();
    if (!history.contains("redo_history") || !history["redo_history"].is_array())
        history["redo_history"] = nlohmann::json::array();
    if (!history.contains("edit_history") || !history["edit_history"].is_array())
        history["edit_history"] = nlohmann::json::array();
    history["last_updated"] = utc_now_iso();
    tile_compile::pi::replace_file(path, history.dump(2));
}

/// Saves the list of steps. `revision` and `id`: the version of the working copy it belongs to.
void persist_live_session(const std::shared_ptr<AppState>& state,
                          const tile_compile::pi::LiveImageSession& s,
                          long revision,
                          const std::string& id,
                          const tile_compile::pi::FileMark& source) {
    // Nothing was done yet, and nothing is there that belongs to a working copy.
    if (id.empty() && s.chat_history.empty() && s.operation_history.empty() && s.redo_stack.empty() && s.edit_history.empty()) {
        std::error_code ec;
        std::filesystem::remove(pi_live_image_chat_history_path(state, s.run_id), ec);
        if (ec) throw std::runtime_error("cannot remove the saved steps: " + ec.message());
        return;
    }
    nlohmann::json history = {
        {"chat_history", s.chat_history},
        {"operation_history", s.operation_history},
        {"redo_history", s.redo_stack},
        {"edit_history", s.edit_history},
        {"created_at", utc_now_iso()}
    };
    if (!id.empty()) {
        history["revision"] = revision;
        history["revision_id"] = id;
        // What the steps were made on, and that none of them is missing.
        history["source"] = source.to_json();
        history["steps_complete"] = true;
        history["run_dir"] = s.run_dir.string();
        history["kept"] = s.kept;
    }
    write_pi_live_image_chat_history(state, s.run_id, std::move(history));
}

std::filesystem::path pi_live_image_presets_dir(const std::shared_ptr<AppState>& state) {
    return tile_compile::pi::pi_storage_dir(state) / "presets";
}

std::string sanitize_live_preset_id(const std::string& name) {
    std::string safe;
    for (unsigned char ch : name) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.') safe.push_back(static_cast<char>(ch));
        else if (std::isspace(ch)) safe.push_back('_');
    }
    while (!safe.empty() && safe.front() == '.') safe.erase(safe.begin());
    if (safe.size() > 80) safe.resize(80);
    return safe;
}

nlohmann::json live_preset_summary(const nlohmann::json& preset) {
    return {
        {"id", preset.value("id", std::string())},
        {"name", preset.value("name", preset.value("id", std::string()))},
        {"updated_at", preset.value("updated_at", std::string())},
        {"operation_count", preset.value("operations", nlohmann::json::array()).size()}
    };
}

// Extract a short label from an operation stack entry for undo/redo tooltips.
// Returns null if the entry is empty or has no type.
nlohmann::json stack_top_label(const std::vector<nlohmann::json>& stack) {
    if (stack.empty()) return nullptr;
    const auto& top = stack.back();
    if (!top.is_object() || !top.contains("type")) return nullptr;
    return top;
}

/// What a request of the live editor wants to see of the picture: "edge" its size, "image": false nothing, because it
/// is loaded from /image. Without both the answer is as it always was.
struct PreviewWish {
    bool image{true};
    int edge{0};
    bool given{false};
};

std::optional<PreviewWish> preview_wish(const nlohmann::json& body) {
    const auto edge = tile_compile::web::preview_step_of(body);
    if (!edge || (body.contains("image") && !body["image"].is_boolean())) return std::nullopt;
    return PreviewWish{body.value("image", true), *edge, *edge > 0 || body.contains("image")};
}

crow::response bad_wish() { return err_resp("BAD_REQUEST", "edge must be the longest edge in pixels, image true or false", 400); }

/// Differs with each picture of a session: what it is made of, and the steps on it.
std::string live_image_key(const tile_compile::pi::LiveImageSession& s) {
    return "live\n" + s.session_id + "\n" + s.source.to_json().dump() + s.kept.dump() + s.operation_history.dump();
}

struct LiveImageStateSnapshot {
    bool found{false};
    cv::Mat image;
    std::string image_base64;
    std::string image_version;  ///< the ETag of /image, when a wish was given
    bool with_image{true};
    int width{0};
    int height{0};
    bool can_undo{false};
    bool can_redo{false};
    nlohmann::json next_undo{nullptr};
    nlohmann::json next_redo{nullptr};
    int adjust_count{0};
};

LiveImageStateSnapshot live_image_state_snapshot(
    const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
    const std::string& session_id,
    const PreviewWish& wish = {}) {
    LiveImageStateSnapshot snapshot;
    snapshot.with_image = wish.image;
    snapshot.found = store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
        snapshot.image = s.current_fits;
        snapshot.width = s.current_fits.cols;
        snapshot.height = s.current_fits.rows;
        snapshot.can_undo = !s.undo_stack.empty();
        snapshot.can_redo = !s.redo_stack.empty();
        snapshot.next_undo = stack_top_label(s.undo_stack);
        snapshot.next_redo = stack_top_label(s.redo_stack);
        snapshot.adjust_count = s.adjust_count;
        if (wish.given) snapshot.image_version = tile_compile::web::PreviewCache::etag_of(live_image_key(s));
    });
    if (snapshot.found && wish.image && !snapshot.image.empty()) {
        snapshot.image_base64 = mat_to_jpeg_base64(snapshot.image, 85, wish.edge);
    }
    return snapshot;
}

void add_live_image_state(nlohmann::json& response,
                          const LiveImageStateSnapshot& snapshot,
                          bool include_dimensions = false) {
    if (snapshot.with_image) {
        response["image_base64"] = snapshot.image_base64;
        response["image_mime"] = "image/jpeg";
    }
    if (!snapshot.image_version.empty()) response["image_version"] = snapshot.image_version;
    response["can_undo"] = snapshot.can_undo;
    response["can_redo"] = snapshot.can_redo;
    response["next_undo"] = snapshot.next_undo;
    response["next_redo"] = snapshot.next_redo;
    if (include_dimensions) {
        response["image_width"] = snapshot.width;
        response["image_height"] = snapshot.height;
    }
}

bool live_session_exists(const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
                         const std::string& session_id) {
    return !session_id.empty() &&
        store->with_session(session_id, [](tile_compile::pi::LiveImageSession&) {});
}

// Sessions are evicted after 30 minutes without activity or when more than
// five are open; the GUI recognizes this code and offers to reopen.
crow::response live_session_not_found() {
    return err_resp("SESSION_NOT_FOUND", "session not found", 404);
}

// Adds fields (message keys and their parameters) to the newest chat entry,
// so a reopened editor can show the history in the GUI's language.
void tag_last_live_chat_entry(const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
                              const std::string& session_id,
                              const nlohmann::json& fields) {
    if (!fields.is_object() || fields.empty()) return;
    store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
        if (!s.chat_history.is_array() || s.chat_history.empty()) return;
        auto& entry = s.chat_history.back();
        for (const auto& [key, value] : fields.items()) entry[key] = value;
    });
}

void append_live_assistant_chat(const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
                                const std::string& session_id,
                                const std::string& summary,
                                const std::string& summary_key,
                                const nlohmann::json& summary_params,
                                const nlohmann::json& operations) {
    store->append_chat(session_id, "assistant", summary, operations);
    if (!summary_key.empty()) {
        tag_last_live_chat_entry(store, session_id, {
            {"summary_key", summary_key},
            {"summary_params", summary_params.is_object() ? summary_params : nlohmann::json::object()}
        });
    }
}

/// What of a session could not be saved, and why.
struct LivePersistError {
    std::string code;
    std::string message;
};

fs::path live_edit_path(const fs::path& run_dir) { return run_dir / "outputs" / "live_edit.fits"; }

std::string random_id() {
    std::random_device device;
    std::ostringstream text;
    for (int i = 0; i < 4; ++i) text << std::hex << std::setfill('0') << std::setw(8) << device();
    return text.str();
}

/// Stands for the working copy that is there: its id, or something no id is.
std::string copy_id_of(const fs::path& path) {
    std::error_code ec;
    if (!fs::exists(path, ec)) return {};
    const auto mark = tile_compile::pi::read_copy_mark(path);
    return !mark ? "unreadable" : mark->id.empty() ? "unmarked" : mark->id;
}

std::string text_at(const nlohmann::json& value, const char* key) {
    if (!value.is_object()) return {};
    const auto it = value.find(key);
    return it != value.end() && it->is_string() ? it->get<std::string>() : std::string();
}

nlohmann::json array_at(const nlohmann::json& value, const char* key) {
    if (!value.is_object()) return nlohmann::json::array();
    const auto it = value.find(key);
    return it != value.end() && it->is_array() ? *it : nlohmann::json::array();
}

/// A run's working copy is shared by all ids of its folder, and a list of steps by all folders of an id.
tile_compile::pi::LiveEditLock lock_live_edit(const std::shared_ptr<AppState>& state, const std::string& run_id, const fs::path& run_dir) {
    return tile_compile::pi::LiveEditLock({"dir " + run_dir.string(), "list " + pi_live_image_chat_history_path(state, run_id).string()});
}

/// Saves the session: the steps, and the working copy outputs/live_edit.fits when the image changed since it was written
/// last. Both or neither: a reopened editor continues from the copy and takes its steps from the list, so one without
/// the other would be a wrong image. Both carry the same new id; a crash between the two exchanges shows by it. What
/// could not be saved is tried again with the next change and before closing. The caller holds the run's lock.
std::optional<LivePersistError> try_persist_live_session(
    const std::shared_ptr<AppState>& state,
    const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
    const std::string& session_id,
    bool image_changed = false) {
    const auto failed = [&](const char* code, const std::string& reason) {
        std::cerr << "[PI] Failed to persist live-image session " << session_id << ": " << reason << '\n';
        return LivePersistError{code, reason};
    };
    // Without the undo states, which would be copied for nothing.
    tile_compile::pi::LiveImageSession now;
    if (!store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            s.copy_outdated = s.copy_outdated || image_changed;
            now.run_id = s.run_id;
            now.run_dir = s.run_dir;
            now.source = s.source;
            now.kept = s.kept;
            now.chat_history = s.chat_history;
            now.operation_history = s.operation_history;
            now.edit_history = s.edit_history;
            now.redo_stack = s.redo_stack;
            now.revision = s.revision;
            now.list_id = s.list_id;
            now.keep_old_copy = s.keep_old_copy;
            now.copy_outdated = s.copy_outdated.load();
            if (s.copy_outdated) now.current_fits = s.current_fits;
        }))
        return failed("LIVE_SESSION_PERSIST_FAILED", "the session is gone");

    if (!now.copy_outdated) {
        try {
            persist_live_session(state, now, now.revision, now.list_id, now.source);
        } catch (const std::exception& e) {
            return failed("LIVE_SESSION_PERSIST_FAILED", e.what());
        }
        return std::nullopt;
    }

    const fs::path target = live_edit_path(now.run_dir);
    const tile_compile::pi::CopyMark mark{now.revision + 1, random_id(), now.source.sha256};
    std::string aside;
    const auto undo_aside = [&] {
        std::error_code ec;
        if (!aside.empty()) fs::remove(target.parent_path() / aside, ec);
    };
    std::unique_ptr<tile_compile::pi::ReplacementFile> copy;
    try {
        // A run whose folder went while it was edited isn't made anew.
        if (!fs::is_directory(now.run_dir)) throw std::runtime_error("The run's directory is gone");
        copy = std::make_unique<tile_compile::pi::ReplacementFile>(target);
        tile_compile::pi::write_verified_fits(now.current_fits, copy->path(), &mark);
        std::error_code ec;
        if (now.keep_old_copy && fs::exists(target, ec)) aside = tile_compile::pi::set_aside(target);
    } catch (const std::exception& e) {
        return failed("LIVE_EDIT_WRITE_FAILED", e.what());
    }
    // The steps go on from the older copy: from now on it has its other name.
    if (now.kept.is_object() && !aside.empty()) now.source.file = "outputs/" + aside;
    try {
        const auto history = pi_live_image_chat_history_path(state, now.run_id);
        std::optional<std::string> before;
        if (fs::exists(history)) {
            std::ifstream in(history, std::ios::binary);
            before.emplace(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        persist_live_session(state, now, mark.revision, mark.id, now.source);
        try {
            copy->commit();
        } catch (const std::exception& e) {
            std::error_code ec;
            if (before) tile_compile::pi::replace_file(history, *before);
            else fs::remove(history, ec);
            undo_aside();
            return failed("LIVE_EDIT_WRITE_FAILED", e.what());
        }
    } catch (const std::exception& e) {
        undo_aside();
        return failed("LIVE_SESSION_PERSIST_FAILED", e.what());
    }
    store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
        s.copy_outdated = false;
        s.keep_old_copy = false;
        s.revision = mark.revision;
        s.list_id = s.copy_id = mark.id;
        s.source = now.source;
    });
    return std::nullopt;
}

/// The right to change a session: its run is locked, and nobody else has changed the run's working copy or steps since the
/// session read or wrote them. Else `refusal` says why not, and nothing may be done.
class LiveSessionWrite {
public:
    LiveSessionWrite(const std::shared_ptr<AppState>& state,
                     const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
                     const std::string& session_id) {
        std::string run_id, list_id, copy_id;
        fs::path run_dir;
        const auto read = [&](tile_compile::pi::LiveImageSession& s) {
            run_id = s.run_id;
            run_dir = s.run_dir;
            list_id = s.list_id;
            copy_id = s.copy_id;
        };
        if (session_id.empty() || !store->with_session(session_id, read)) return;
        m_lock.emplace(lock_live_edit(state, run_id, run_dir));
        // Once more: it may have been closed or have saved while the lock was waited for.
        m_found = store->with_session(session_id, read);
        if (!m_found) return;
        m_outdated = text_at(read_pi_live_image_chat_history(state, run_id), "revision_id") != list_id ||
            copy_id_of(live_edit_path(run_dir)) != copy_id;
    }
    bool found() const { return m_found; }
    bool outdated() const { return m_outdated; }
    std::optional<crow::response> refusal() const {
        if (!m_found) return live_session_not_found();
        if (!m_outdated) return std::nullopt;
        return err_resp("LIVE_SESSION_OUTDATED",
                        "Another editor has changed the working copy of this run since. Nothing was changed; open the editor again.", 409);
    }

private:
    std::optional<tile_compile::pi::LiveEditLock> m_lock;
    bool m_found = false;
    bool m_outdated = false;
};

/// Warns when the run's result was written again while it is being edited: what is shown is still of the earlier one.
bool is_live_source_changed(const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store, const std::string& session_id) {
    fs::path run_dir;
    tile_compile::pi::FileMark result;
    if (!store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) { run_dir = s.run_dir; result = s.result; })) return false;
    return !tile_compile::pi::is_unchanged(run_dir, result);
}

void add_source_warning(nlohmann::json& response,
                        const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
                        const std::string& session_id) {
    if (!is_live_source_changed(store, session_id)) return;
    response["warnings"].push_back({
        {"code", "LIVE_EDIT_SOURCE_CHANGED"},
        {"message", "The run's result was written again since it was opened: the picture edited here is of the earlier one"}
    });
}

/// Tries once more to save what could not be saved: the disk may have room again. What it still can't is told.
struct UnsavedSession {
    std::string session_id, run_id;
    fs::path run_dir;
    size_t steps = 0;
    bool outdated = false;
    std::string reason;
};
std::vector<UnsavedSession> save_unsaved_sessions(const std::shared_ptr<AppState>& state,
                                                  const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store) {
    std::vector<UnsavedSession> left;
    for (const auto& id : store->unsaved()) {
        const LiveSessionWrite writing(state, store, id);
        if (!writing.found()) continue;
        UnsavedSession one;
        one.session_id = id;
        one.outdated = writing.outdated();
        if (one.outdated) one.reason = "another editor has saved since";
        else if (const auto error = try_persist_live_session(state, store, id)) one.reason = error->message;
        else continue;
        store->with_session(id, [&](tile_compile::pi::LiveImageSession& s) {
            one.run_id = s.run_id;
            one.run_dir = s.run_dir;
            one.steps = s.operation_history.size();
        });
        left.push_back(std::move(one));
    }
    return left;
}

nlohmann::json to_json(const UnsavedSession& one) {
    return {{"session_id", one.session_id}, {"run_id", one.run_id}, {"steps", one.steps}, {"outdated", one.outdated}, {"reason", one.reason}};
}

/// The earlier working copies kept in the run's outputs, and which of them is what steps are made on. The run is locked.
nlohmann::json old_live_copies(const std::shared_ptr<AppState>& state,
                               const std::shared_ptr<tile_compile::pi::LiveImageSessionStore>& store,
                               const std::string& run_id, const fs::path& run_dir) {
    std::set<std::string> used;
    const auto saved = read_pi_live_image_chat_history(state, run_id);
    if (const auto source = saved.find("source"); source != saved.end()) used.insert(text_at(*source, "file"));
    for (const auto& id : store->sessions_of(run_dir))
        store->with_session(id, [&](tile_compile::pi::LiveImageSession& s) { used.insert(s.source.file); });
    nlohmann::json copies = nlohmann::json::array();
    for (const auto& one : tile_compile::pi::kept_copies(run_dir / "outputs")) {
        const std::string file = "outputs/" + one.name;
        copies.push_back({{"file", file}, {"bytes", one.bytes}, {"modified", one.modified}, {"in_use", used.count(file) > 0}});
    }
    return copies;
}

/// What is found of an earlier editing session, and how it fits the run's result of now.
struct LiveEditFound {
    /// Empty when it can be gone on with. Else why it can't without being asked: source_changed (made on another file than
    /// the result of now), unknown_origin (nothing tells what it was made on), copy_and_steps_differ (of two different
    /// states) or other_folder (the steps belong to another run of this id).
    std::string reason;
    /// The copy is to be made anew from the steps, which are of the result of now: unreadable, missing or interrupted.
    std::string renew;
    bool has_copy = false;
    cv::Mat copy;            ///< Empty when there is none or it can't be read.
    std::string copy_error;
    tile_compile::pi::CopyMark mark;
    std::string list_id;
    std::string copy_id;
    nlohmann::json saved;
    nlohmann::json steps;    ///< All of them from the result on, also those before an older copy was gone on with.
    bool steps_complete = false;
    tile_compile::pi::FileMark source;
    nlohmann::json kept = nullptr;
};

LiveEditFound find_live_edit(const std::shared_ptr<AppState>& state, const std::string& run_id, const fs::path& run_dir,
                             const tile_compile::pi::FileMark& result) {
    using tile_compile::pi::FileMark;
    LiveEditFound found;
    const fs::path path = live_edit_path(run_dir);
    found.saved = read_pi_live_image_chat_history(state, run_id);
    found.list_id = text_at(found.saved, "revision_id");
    found.copy_id = copy_id_of(path);
    found.has_copy = !found.copy_id.empty();
    if (found.has_copy) {
        try {
            if (const auto mark = tile_compile::pi::read_copy_mark(path)) found.mark = *mark;
            found.copy = read_fits_to_float_bgr(path);
        } catch (const std::exception& e) {
            found.copy.release();
            found.copy_error = e.what();
        }
    }
    const nlohmann::json own = array_at(found.saved, "operation_history");
    found.source = FileMark::from_json(found.saved.value("source", nlohmann::json()));
    found.kept = found.saved.value("kept", nlohmann::json());
    if (!found.kept.is_object()) found.kept = nullptr;
    found.steps = found.kept.is_object() ? array_at(found.kept, "operations") : nlohmann::json::array();
    for (const auto& step : own) found.steps.push_back(step);
    // Versions without the mark kept the last 100 steps only, and didn't say so.
    found.steps_complete = found.saved.value("steps_complete", false) || own.size() < tile_compile::pi::kMaxHistorySnapshots;
    if (found.kept.is_object()) found.steps_complete = found.steps_complete && found.kept.value("complete", false);

    const bool has_list = !found.list_id.empty() || !found.steps.empty() || !array_at(found.saved, "redo_history").empty();
    if (!found.has_copy && !has_list) return found;
    std::error_code ec;
    const std::string listed_dir = text_at(found.saved, "run_dir");
    if (has_list && !listed_dir.empty() && fs::path(listed_dir) != run_dir && fs::is_directory(listed_dir, ec) &&
        (found.copy.empty() || found.mark.id != found.list_id)) {
        found.reason = "other_folder";
        return found;
    }
    const bool copy_marked = !found.copy.empty() && !found.mark.id.empty();
    if (found.list_id.empty() || (!found.copy.empty() && !copy_marked)) {
        found.reason = copy_marked ? "copy_and_steps_differ" : "unknown_origin";
        return found;
    }
    // Where an older copy was gone on with, that was decided for the result of then.
    const FileMark made_on = found.kept.is_object() ? FileMark::from_json(found.kept.value("result", nlohmann::json())) : found.source;
    if (!made_on.same_content(result)) {
        found.reason = "source_changed";
        return found;
    }
    if (found.kept.is_object()) {
        bool there = false;
        try {
            there = tile_compile::pi::mark_file(run_dir, found.source.file).same_content(found.source);
        } catch (const std::exception&) {
            // The older copy was removed or can't be read: what the picture is made of is not there any more.
        }
        if (!there) {
            found.reason = "unknown_origin";
            return found;
        }
    }
    if (copy_marked && found.mark.id == found.list_id) return found;
    // The list is written first: one that is ahead of its copy has all steps, and the copy can be made of them.
    if (copy_marked && found.mark.revision >= found.saved.value("revision", 0L)) found.reason = "copy_and_steps_differ";
    else found.renew = copy_marked ? "interrupted" : found.has_copy ? "unreadable" : "missing";
    return found;
}

void add_persistence_status(nlohmann::json& response,
                            const std::optional<LivePersistError>& error) {
    response["persisted"] = !error.has_value();
    if (error) {
        response["warnings"].push_back({
            {"code", error->code},
            {"message", error->message}
        });
    }
}

nlohmann::json read_live_preset(const std::shared_ptr<AppState>& state,
                                const std::string& id) {
    const auto safe = sanitize_live_preset_id(id);
    if (safe.empty() || safe != id) return nlohmann::json();
    const auto path = pi_live_image_presets_dir(state) / (safe + ".json");
    if (!std::filesystem::exists(path)) return nlohmann::json();
    std::ifstream in(path);
    auto parsed = nlohmann::json::parse(in, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) return nlohmann::json();
    if (!parsed.value("operations", nlohmann::json::array()).is_array()) return nlohmann::json();
    return parsed;
}

void write_live_preset(const std::shared_ptr<AppState>& state, nlohmann::json preset) {
    const auto id = preset.value("id", std::string());
    const auto safe = sanitize_live_preset_id(id);
    if (safe.empty() || safe != id) throw std::runtime_error("invalid preset id");
    auto dir = pi_live_image_presets_dir(state);
    tile_compile::pi::replace_file(dir / (safe + ".json"), preset.dump(2));
}

nlohmann::json pi_audit_log(const std::shared_ptr<AppState>& state, int limit) {
    nlohmann::json items = nlohmann::json::array();
    const int event_scan_limit = std::max(limit, std::min(10000, limit * 10));
    for (const auto& event : state->ui_event_store.list(0, std::max(1, event_scan_limit))) {
        if (event.event.rfind("pi.", 0) != 0) continue;
        nlohmann::json item = ui_event_to_json(event);
        item["audit_type"] = event.event.rfind("pi.", 0) == 0 ? "pi_event" : "config_ai_event";
        items.push_back(std::move(item));
    }

    tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
    for (const auto& memory : store.list(100000)) {
        items.push_back({
            {"audit_type", "memory_candidate"},
            {"memory_id", memory.value("memory_id", std::string())},
            {"type", memory.value("type", std::string())},
            {"status", memory.value("status", std::string("candidate"))},
            {"created_at", memory.value("created_at", std::string())},
            {"source", memory.value("source", std::string())},
            {"analysis_id", memory.value("analysis_id", std::string())},
            {"summary", memory.value("summary", std::string())}
        });
        if (!memory.contains("review") || !memory["review"].is_object()) continue;
        nlohmann::json item = {
            {"audit_type", "memory_review"},
            {"memory_id", memory.value("memory_id", std::string())},
            {"type", memory.value("type", std::string())},
            {"status", memory.value("status", std::string())},
            {"created_at", memory.value("created_at", std::string())},
            {"review", memory["review"]},
            {"summary", memory.value("summary", std::string())}
        };
        items.push_back(std::move(item));
    }
    trim_json_array_to_latest(items, limit);

    return {
        {"schema_version", "pi.audit.v1"},
        {"privacy_class", "metadata_only"},
        {"items", items},
        {"count", items.size()},
        {"latest_event_seq", state->ui_event_store.latest_seq()}
    };
}

} // namespace

namespace {

nlohmann::json preview_action_plan(const nlohmann::json& plan) {
    nlohmann::json updates = nlohmann::json::array();
    nlohmann::json actions = plan.contains("actions") && plan["actions"].is_array()
        ? plan["actions"]
        : nlohmann::json::array();
    for (const auto& action : actions) {
        if (!action.is_object()) continue;
        const std::string type = action.value("type", std::string());
        if (type == "config.set" && action.contains("path") && action["path"].is_string() && action.contains("value")) {
            updates.push_back({
                {"path", action["path"]},
                {"value", action["value"]},
                {"action_id", action.value("id", std::string())},
                {"rationale", action.value("rationale", std::string())}
            });
        } else if (type == "config.patch" && action.contains("updates") && action["updates"].is_array()) {
            for (const auto& update : action["updates"]) {
                if (!update.is_object()) continue;
                nlohmann::json item = update;
                item["action_id"] = action.value("id", std::string());
                updates.push_back(std::move(item));
            }
        }
    }
    return {
        {"schema_version", "pi.action-preview.v1"},
        {"mutation_free", true},
        {"action_count", actions.size()},
        {"config_updates", updates},
        {"config_update_count", updates.size()}
    };
}

nlohmann::json yaml_to_json(const YAML::Node& node) {
    if (!node || node.IsNull()) return nullptr;
    if (node.IsMap()) {
        nlohmann::json out = nlohmann::json::object();
        for (auto it = node.begin(); it != node.end(); ++it) out[it->first.as<std::string>()] = yaml_to_json(it->second);
        return out;
    }
    if (node.IsSequence()) {
        nlohmann::json out = nlohmann::json::array();
        for (auto it = node.begin(); it != node.end(); ++it) out.push_back(yaml_to_json(*it));
        return out;
    }
    try { return node.as<bool>(); } catch (...) {}
    try { return node.as<long long>(); } catch (...) {}
    try { return node.as<double>(); } catch (...) {}
    try { return node.as<std::string>(); } catch (...) {}
    return nullptr;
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
    if (value.is_number_float()) return YAML::Node(value.get<double>());
    if (value.is_null()) return YAML::Node();
    return YAML::Node(value.get<std::string>());
}

std::string yaml_dump(const nlohmann::json& value) {
    YAML::Node node = json_to_yaml_node(value);
    std::ostringstream out;
    out << node;
    return out.str();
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

nlohmann::json load_preview_base_config(const nlohmann::json& body, const std::shared_ptr<AppState>& state) {
    if (body.contains("base_config") && body["base_config"].is_object()) return body["base_config"];
    if (body.contains("config") && body["config"].is_object()) return body["config"];
    if (body.contains("yaml") && body["yaml"].is_string()) {
        return yaml_to_json(YAML::Load(body["yaml"].get<std::string>()));
    }
    std::ifstream in(state->runtime.default_config_path);
    if (!in) return nlohmann::json::object();
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.empty()) return nlohmann::json::object();
    return yaml_to_json(YAML::Load(text));
}

nlohmann::json build_validated_preview(const nlohmann::json& plan,
                                       const nlohmann::json& body,
                                       const std::shared_ptr<AppState>& state) {
    nlohmann::json preview = preview_action_plan(plan);
    nlohmann::json base = load_preview_base_config(body, state);
    if (!base.is_object()) base = nlohmann::json::object();
    nlohmann::json patched = base;
    for (const auto& update : preview["config_updates"]) {
        if (!update.is_object() || !update.contains("path") || !update["path"].is_string() || !update.contains("value")) continue;
        set_dotted(patched, update["path"].get<std::string>(), update["value"]);
    }
    const std::string base_yaml = yaml_dump(base);
    const std::string patched_yaml = yaml_dump(patched);
    SubprocessResult validate_res = run_subprocess({state->runtime.cli_exe, "validate-config", "--stdin"},
                                                   state->runtime.project_root.string(),
                                                   patched_yaml);
    auto validation = nlohmann::json::parse(validate_res.stdout_str, nullptr, false);
    if (validation.is_discarded() || !validation.is_object()) {
        validation = {
            {"valid", false},
            {"errors", nlohmann::json::array({"validate-config returned non-json output"})},
            {"warnings", nlohmann::json::array()}
        };
    }
    preview["base_config"] = base;
    preview["patched_config"] = patched;
    preview["base_yaml"] = base_yaml;
    preview["patched_yaml"] = patched_yaml;
    preview["yaml_changed"] = base_yaml != patched_yaml;
    preview["validation"] = validation;
    preview["config_valid"] = validate_res.exit_code == 0 && validation.value("valid", false);
    return preview;
}

std::string read_file_bytes(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read config: " + path.string());
    std::ostringstream content;
    content << input.rdbuf();
    return content.str();
}

// Hash of the config on disk, or "absent" when there is none. Used to decide whether an interrupted apply wrote anything.
std::string config_file_sha256(const fs::path& path) {
    std::error_code ec;
    if (!fs::exists(path, ec)) return "absent";
    return tile_compile::pi::sha256_prefixed(read_file_bytes(path));
}

enum class ApplyRecovery { Pending, Completed, Required };

// Reconciles a preview left in "applying" by an interrupted apply with the config on disk. Fails closed: a config
// that matches neither the hash before the write nor the saved hash is left untouched for manual inspection.
std::pair<ApplyRecovery, nlohmann::json> reconcile_apply_intent(const nlohmann::json& object, const std::string& preview_id,
                                                                tile_compile::pi::PiPreviewStore& store,
                                                                const std::shared_ptr<AppState>& state) {
    if (!object.contains("apply_intent") || !object["apply_intent"].is_object() || !object["apply_intent"].contains("preview"))
        return {ApplyRecovery::Required, {}};
    const auto& intent = object["apply_intent"];
    const auto base = intent.value("base_sha256", std::string());
    const auto saved = intent.value("saved_sha256", std::string());
    const fs::path target = state->runtime.default_config_path;
    if (saved.empty()) {
        // No saved config was recorded: the config must still be the pre-write content, then the preview is retryable.
        if (config_file_sha256(target) == base && store.release_apply(preview_id)) return {ApplyRecovery::Pending, {}};
        return {ApplyRecovery::Required, {}};
    }
    const fs::path saved_path = intent.value("saved_path", target.string());
    std::error_code ec;
    if (!fs::exists(saved_path, ec)) return {ApplyRecovery::Required, {}};
    const std::string saved_content = read_file_bytes(saved_path);
    if (tile_compile::pi::sha256_prefixed(saved_content) != saved) return {ApplyRecovery::Required, {}};
    // The saved config is on disk but completion was lost: finish the apply once, with the saved content as revision.
    const std::string rev_id = state->revision_store.add(saved_path, saved_content, "pi_action_plan");
    {
        std::lock_guard<std::mutex> lk(state->state_mutex);
        state->active_config_revision_id = rev_id;
    }
    state->ui_event_store.push("pi.action_plan.apply", "pi.action_plan_apply", {
        {"path", saved_path.string()},
        {"revision_id", rev_id},
        {"config_update_count", intent["preview"].value("config_update_count", 0)}
    });
    nlohmann::json result = {
        {"ok", true}, {"preview", intent["preview"]}, {"preview_id", preview_id},
        {"action_plan_id", object.value("action_plan_id", std::string())}, {"already_applied", false},
        {"recovered", true}, {"revision_id", rev_id}, {"path", saved_path.string()}, {"saved", true}
    };
    if (!store.complete(preview_id, result)) return {ApplyRecovery::Required, {}};
    return {ApplyRecovery::Completed, result};
}

nlohmann::json apply_validated_preview(const nlohmann::json& preview,
                                       const std::shared_ptr<AppState>& state,
                                       const std::function<void(const fs::path&)>& on_saved = nullptr) {
    const std::string patched_yaml = preview.value("patched_yaml", std::string());
    fs::path target = state->runtime.default_config_path;
    // Caller holds config_write_mutex across revalidation and save.
    state->revision_store.keep_current(target);
    SubprocessResult save_res = run_subprocess({state->runtime.cli_exe, "save-config", target.string(), "--stdin"},
                                               state->runtime.project_root.string(),
                                               patched_yaml);
    auto save_payload = nlohmann::json::parse(save_res.stdout_str, nullptr, false);
    if (save_payload.is_discarded() || !save_payload.is_object()) {
        save_payload = nlohmann::json::object();
    }
    if (save_res.exit_code != 0) {
        return {
            {"ok", false},
            {"error", {
                {"code", "BACKEND_COMMAND_FAILED"},
                {"message", "save-config failed"},
                {"exit_code", save_res.exit_code},
                {"stderr", save_res.stderr_str},
                {"stdout", save_res.stdout_str}
            }}
        };
    }
    fs::path saved_path = save_payload.contains("path") && save_payload["path"].is_string()
        ? fs::path(save_payload["path"].get<std::string>())
        : target;
    if (on_saved) on_saved(saved_path);
    std::string rev_id = state->revision_store.add(saved_path, patched_yaml, "pi_action_plan");
    {
        std::lock_guard<std::mutex> lk(state->state_mutex);
        state->active_config_revision_id = rev_id;
    }
    state->ui_event_store.push("pi.action_plan.apply", "pi.action_plan_apply", {
        {"path", saved_path.string()},
        {"revision_id", rev_id},
        {"config_update_count", preview.value("config_update_count", 0)}
    });
    return {
        {"ok", true},
        {"saved", save_payload.value("saved", true)},
        {"path", saved_path.string()},
        {"revision_id", rev_id}
    };
}

} // namespace

void tile_compile::routes::register_pi_routes(CrowApp& app, std::shared_ptr<AppState> state) {
    CROW_ROUTE(app, "/api/pi/context").methods("GET"_method)
    ([state]() {
        tile_compile::pi::PiContextBuilder builder(state);
        return json_resp(builder.build_overview_context());
    });

    CROW_ROUTE(app, "/api/pi/tools").methods("GET"_method)
    ([state]() {
        tile_compile::pi::PiToolRegistry registry(state);
        return json_resp(registry.list_tools());
    });

    CROW_ROUTE(app, "/api/pi/tools/call").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string name = body->value("name", std::string());
        if (name.empty()) return err_resp("BAD_REQUEST", "tool name is required", 400);
        const nlohmann::json input = body->contains("input") && (*body)["input"].is_object()
            ? (*body)["input"]
            : nlohmann::json::object();
        tile_compile::pi::PiToolRegistry registry(state);
        const auto result = registry.call_tool(name, input);
        return json_resp(result, result.value("ok", false) ? 200 : 404);
    });

    CROW_ROUTE(app, "/api/pi/retention").methods("GET"_method)
    ([state](const crow::request&) {
        try {
            tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp(store.status());
        } catch (const std::exception& e) {
            return err_resp("RETENTION_STATUS_FAILED", e.what(), 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/retention/maintenance").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body || !body->is_object() || !body->value("confirmed", false))
            return err_resp("CONFIRMATION_REQUIRED", "confirmed=true is required", 400);
        try {
            const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp(store.maintain(now));
        } catch (const std::exception& e) {
            return err_resp("RETENTION_MAINTENANCE_FAILED", e.what(), 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/retention/backup").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body || !body->is_object() || !body->value("confirmed", false))
            return err_resp("CONFIRMATION_REQUIRED", "confirmed=true is required", 400);
        try {
            const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp(store.create_backup(now));
        } catch (const std::exception& e) {
            return err_resp("PI_BACKUP_FAILED", e.what(), 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/retention/restore").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body || !body->is_object() || !body->value("confirmed", false) ||
            !body->contains("backup_id") || !(*body)["backup_id"].is_string())
            return err_resp("RESTORE_SELECTION_REQUIRED", "confirmed=true and backup_id are required", 400);
        try {
            const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
            const auto result = store.restore_backup((*body)["backup_id"].get<std::string>(), true, now);
            tile_compile::pi::set_pi_active_context(state, nullptr);
            return json_resp(result);
        } catch (const std::invalid_argument& e) {
            return err_resp("RESTORE_SELECTION_INVALID", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("PI_RESTORE_FAILED", e.what(), 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/retention/reset").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body || !body->is_object() || !body->value("confirmed", false) ||
            !body->contains("categories") || !(*body)["categories"].is_array())
            return err_resp("RESET_SELECTION_REQUIRED", "confirmed=true and an explicit categories array are required", 400);
        std::vector<std::string> categories;
        for (const auto& item : (*body)["categories"]) {
            if (!item.is_string()) return err_resp("RESET_SELECTION_INVALID", "categories must contain strings", 400);
            categories.push_back(item.get<std::string>());
        }
        try {
            const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
            const auto result = store.reset(categories, true, now);
            if (std::find(categories.begin(), categories.end(), "run_learning") != categories.end() ||
                std::find(categories.begin(), categories.end(), "conversations") != categories.end())
                tile_compile::pi::set_pi_active_context(state, nullptr);
            return json_resp(result);
        } catch (const std::invalid_argument& e) {
            return err_resp("RESET_SELECTION_INVALID", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("PI_RESET_FAILED", e.what(), 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/retention/run/<string>/forget").methods("POST"_method)
    ([state](const crow::request& req, const std::string& run_uid) {
        auto body = parse_body(req);
        if (!body || !body->is_object() || !body->value("confirmed", false))
            return err_resp("CONFIRMATION_REQUIRED", "confirmed=true is required", 400);
        try {
            const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            tile_compile::pi::PiRetentionStore store(tile_compile::pi::pi_storage_dir(state));
            const auto result = store.forget_run(run_uid, true, now);
            const auto active = tile_compile::pi::pi_active_context(state);
            if (active.is_object() && active.value("run_uid", std::string()) == run_uid)
                tile_compile::pi::set_pi_active_context(state, nullptr);
            return json_resp(result);
        } catch (const std::invalid_argument& e) {
            return err_resp("RUN_CONTEXT_NOT_FOUND", e.what(), 404);
        } catch (const std::exception& e) {
            return err_resp("RUN_CONTEXT_FORGET_FAILED", e.what(), 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/storage").methods("GET"_method)
    ([state](const crow::request&) {
        return json_resp(tile_compile::pi::pi_storage_status(state));
    });

    CROW_ROUTE(app, "/api/pi/storage").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string storage_dir = body->value("storage_dir", std::string());
        std::filesystem::path resolved;
        std::string error_code;
        std::string error_message;
        if (!tile_compile::pi::set_pi_storage_dir(state, storage_dir, resolved, error_code, error_message)) {
            return err_resp(error_code.empty() ? "BAD_REQUEST" : error_code,
                            error_message.empty() ? "failed to save PI storage directory" : error_message,
                            error_code == "PATH_NOT_ALLOWED" ? 403 : 400);
        }
        state->ui_event_store.push("pi.storage.save", "pi.storage", {{"storage_dir", resolved.string()}});
        return json_resp(tile_compile::pi::pi_storage_status(state));
    });

    CROW_ROUTE(app, "/api/pi/assistant/capabilities").methods("GET"_method)
    ([]() { return json_resp({{"schema_version", "pi.assistant-capabilities.v1"}, {"run_uid_threads", true},
                             {"analysis_chat", false}, {"image_chat", false}, {"decision_writes", false},
                             {"thread_history", false}}); });


    CROW_ROUTE(app, "/api/pi/assistant/run-context").methods("GET"_method)
    ([state](const crow::request& req) {
        const std::string ref = req.url_params.get("run_id") ? req.url_params.get("run_id") : "";
        if (ref.empty()) return err_resp("BAD_REQUEST", "run_id is required", 400);
        try {
            auto identity = run_identity(state, ref);
            identity["kind"] = "run"; identity["run_id"] = ref;
            identity["context_id"] = "run:" + identity["run_uid"].get<std::string>();
            return json_resp(identity);
        } catch (const std::exception& e) { return err_resp("RUN_CONTEXT_UNAVAILABLE", e.what(), 400); }
    });

    CROW_ROUTE(app, "/api/pi/assistant/select-context").methods("POST"_method)
    ([state](const crow::request& req) {
        const auto body = parse_body(req);
        if (!body || !body->is_object() || !body->contains("run_uid") || !(*body)["run_uid"].is_string())
            return err_resp("BAD_REQUEST", "run_uid is required", 400);
        tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
        const auto identity = index.get((*body)["run_uid"]);
        if (!identity) return err_resp("NOT_FOUND", "Unknown run UID", 404);
        const std::string uid = (*identity)["run_uid"];
        std::string key;
        bool reachable = false;
        for (const auto& alias : (*identity)["run_keys"]) {
            if (key.empty()) key = alias.get<std::string>();
            std::error_code error;
            if (fs::is_directory(fs::path(alias.get<std::string>()), error)) { key = alias.get<std::string>(); reachable = true; break; }
        }
        nlohmann::json context = {{"context_id", "run:" + uid}, {"run_uid", uid}, {"run_key", key}, {"kind", "run"}, {"artifacts_reachable", reachable}};
        if (!tile_compile::pi::set_pi_active_context(state, context))
            return err_resp("CONTEXT_SAVE_FAILED", "Active context could not be persisted", 503);
        return json_resp(context);
    });

    CROW_ROUTE(app, "/api/pi/memories").methods("GET"_method)
    ([state](const crow::request& req) {
        const int limit = std::max(1, std::min(500, int_query_param(req, "limit", 100)));
        const std::string status_filter = req.url_params.get("status") ? std::string(req.url_params.get("status")) : "";
        tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
        const bool filtered = !status_filter.empty() && status_filter != "all";
        nlohmann::json items = store.list(filtered ? 100000 : limit);
        if (filtered) {
            nlohmann::json filtered_items = nlohmann::json::array();
            for (const auto& item : items) {
                if (item.value("status", std::string()) == status_filter) filtered_items.push_back(item);
            }
            items = std::move(filtered_items);
            trim_json_array_to_latest(items, limit);
        }
        const fs::path memory_file = store.database_path();
        const fs::path legacy_memory_file = store.legacy_memories_path();
        const long legacy_count = count_jsonl_records(legacy_memory_file);
        return json_resp({
            {"schema_version", "pi.memories-list.v1"},
            {"memory_dir", store.memory_dir().string()},
            {"storage", "sqlite"},
            {"memory_file", memory_file.string()},
            {"memory_file_exists", fs::exists(memory_file)},
            {"legacy_memory_file", legacy_memory_file.string()},
            {"legacy_memory_file_exists", fs::exists(legacy_memory_file)},
            {"legacy_ignored_count", legacy_count},
            {"items", items},
            {"count", items.size()}
        });
    });

    CROW_ROUTE(app, "/api/pi/memories/export").methods("GET"_method)
    ([state](const crow::request& req) {
        const std::string privacy = req.url_params.get("privacy")
            ? std::string(req.url_params.get("privacy"))
            : std::string("metadata_only");
        const bool include_reviews = !req.url_params.get("include_reviews") ||
            std::string(req.url_params.get("include_reviews")) != "0";
        tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
        return json_resp(store.export_bundle(privacy, include_reviews));
    });

    CROW_ROUTE(app, "/api/pi/memories/index").methods("GET"_method)
    ([state](const crow::request&) {
        try {
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp(store.indices());
        } catch (const std::exception& e) {
            return err_resp("MEMORY_INDEX_FAILED", e.what(), 502);
        }
    });

    // Schritt 2 shadow-mode (docs/PI/pi_local_learning_plan_de.md, Abschnitt 5/7): read-only view
    // into what auto-promotion WOULD have decided per memory_id. Nothing here has been applied —
    // this exists so the shadow decisions can be spot-checked before the rule is ever scharfgeschaltet.
    CROW_ROUTE(app, "/api/pi/memories/auto-promotion-shadow").methods("GET"_method)
    ([state](const crow::request& req) {
        try {
            const int limit = req.url_params.get("limit") ? std::atoi(req.url_params.get("limit")) : 100;
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp({{"items", store.auto_promotion_shadow_log(limit)}});
        } catch (const std::exception& e) {
            return err_resp("AUTO_PROMOTION_SHADOW_LOG_FAILED", e.what(), 502);
        }
    });

    // Schritt 3 shadow logging (docs/PI/pi_local_learning_plan_de.md, Abschnitt 4/7): read-only view
    // into the local nearest-neighbor model's predictions vs. what the LLM actually recommended for
    // the same scan and target path. target_path must be one of the PoC paths currently logged
    // (bge.method, normalization.mode — see log_scan_param_shadow_predictions()).
    CROW_ROUTE(app, "/api/pi/param-model/shadow-predictions").methods("GET"_method)
    ([state](const crow::request& req) {
        try {
            const std::string target_path = req.url_params.get("target_path") ? req.url_params.get("target_path") : "";
            if (target_path.empty()) return err_resp("BAD_REQUEST", "target_path is required", 400);
            const int limit = req.url_params.get("limit") ? std::atoi(req.url_params.get("limit")) : 100;
            const fs::path log_path = tile_compile::pi::pi_models_dir(state) / "scan" / target_path / "shadow_predictions.jsonl";
            nlohmann::json items = nlohmann::json::array();
            std::ifstream in(log_path);
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty()) continue;
                auto parsed = nlohmann::json::parse(line, nullptr, false);
                if (!parsed.is_discarded()) items.push_back(std::move(parsed));
            }
            while (static_cast<int>(items.size()) > limit) items.erase(items.begin());
            return json_resp({{"target_path", target_path}, {"items", items}});
        } catch (const std::exception& e) {
            return err_resp("PARAM_MODEL_SHADOW_LOG_FAILED", e.what(), 502);
        }
    });

    CROW_ROUTE(app, "/api/pi/memories/import").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const bool dry_run = body->value("dry_run", false);
        const nlohmann::json bundle = body->contains("bundle") && (*body)["bundle"].is_object()
            ? (*body)["bundle"]
            : *body;
        try {
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp(store.import_bundle(bundle, dry_run));
        } catch (const std::invalid_argument& e) {
            return err_resp("BAD_REQUEST", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    CROW_ROUTE(app, "/api/pi/memories/dedupe").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const bool dry_run = body->value("dry_run", false);
        try {
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            return json_resp(store.dedupe(dry_run));
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    CROW_ROUTE(app, "/api/pi/memories/<string>/review").methods("POST"_method)
    ([state](const crow::request& req, const std::string& memory_id) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string status = body->value("status", std::string());
        const std::string reviewer = body->value("reviewer", std::string("user"));
        const std::string note = body->value("note", std::string());
        const nlohmann::json outcome = body->contains("outcome") && (*body)["outcome"].is_object()
            ? (*body)["outcome"]
            : nlohmann::json::object();
        const nlohmann::json scope = body->contains("scope") && (*body)["scope"].is_object()
            ? (*body)["scope"]
            : nlohmann::json::object();
        if (status.empty()) return err_resp("BAD_REQUEST", "status is required", 400);
        try {
            const auto user = review_user_rationale(state, *body);
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            const auto review = store.review(memory_id, status, reviewer, note, outcome, scope);
            return json_resp({{"ok", true}, {"review", review}, {"user", user}});
        } catch (const std::invalid_argument& e) {
            return err_resp("BAD_REQUEST", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    CROW_ROUTE(app, "/api/pi/memories/<string>/outcome").methods("POST"_method)
    ([state](const crow::request& req, const std::string& memory_id) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        try {
            const nlohmann::json outcome = evaluate_memory_outcome_payload(*body);
            const std::string status = body->value(
                "status",
                outcome.value("review_recommendation", std::string("promotable")));
            const std::string reviewer = body->value("reviewer", std::string("pi_outcome_evaluator"));
            const std::string note = body->value("note", std::string("outcome evaluator"));
            const nlohmann::json scope = body->contains("scope") && (*body)["scope"].is_object()
                ? (*body)["scope"]
                : nlohmann::json::object();
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            const auto review = store.review(memory_id, status, reviewer, note, outcome, scope);

            // Negative Learning: bei verschlechtertem oder unveraendertem Outcome
            // automatisch einen counterexample-Kandidaten erzeugen, damit die KI
            // dieselbe erfolglose Strategie nicht wiederholt.
            const std::string verdict = outcome.value("verdict", std::string("unknown"));
            nlohmann::json counterexample = nlohmann::json(nullptr);
            const bool create_counterexample = body->value("negative_learning", true)
                && (verdict == "worse" || verdict == "unchanged");
            if (create_counterexample) {
                // Original-Memory finden um Kontext zu uebernehmen
                nlohmann::json original_ctx = nlohmann::json::object({
                    {"schema_version", "pi.context_signature.v1"},
                    {"target", nlohmann::json::object()},
                    {"acquisition", nlohmann::json::object()},
                    {"pipeline", nlohmann::json::object()}
                });
                nlohmann::json original_config_updates = nlohmann::json::array();
                nlohmann::json original_scope = {
                    {"applies_when", nlohmann::json::array({"same_context_and_config_paths"})},
                    {"does_not_apply_when", nlohmann::json::array({"materially_different_acquisition_or_outcome"})},
                    {"confidence", 0.6}
                };
                for (const auto& mem : store.list(10000)) {
                    if (mem.value("memory_id", std::string()) == memory_id) {
                        if (mem.contains("context_signature") && mem["context_signature"].is_object())
                            original_ctx = mem["context_signature"];
                        if (mem.contains("config_updates") && mem["config_updates"].is_array())
                            original_config_updates = mem["config_updates"];
                        if (mem.contains("scope") && mem["scope"].is_object())
                            original_scope = mem["scope"];
                        break;
                    }
                }
                try {
                    counterexample = store.append_candidate({
                        {"type", "counterexample"},
                        {"source", "outcome_evaluator"},
                        {"privacy_class", "metadata_only"},
                        {"summary", "Outcome verdict '" + verdict + "' for memory " + memory_id + ": config change did not improve result."},
                        {"context_signature", original_ctx},
                        {"scope", original_scope},
                        {"config_updates", original_config_updates},
                        {"recommendation", {
                            {"avoid_repeating", original_config_updates},
                            {"explanation", "Outcome evaluator recorded verdict=" + verdict + ". This config change did not produce a measurable improvement."}
                        }},
                        {"evidence", {
                            {"original_memory_id", memory_id},
                            {"outcome_verdict", verdict},
                            {"human_feedback", outcome.value("human_feedback", nlohmann::json(nullptr))}
                        }},
                        {"outcome", outcome},
                        {"retrieval", {
                            {"keywords", nlohmann::json::array({verdict, "counterexample"})},
                            {"negative", true}
                        }}
                    });
                    const std::string ce_id = counterexample.value("memory_id", std::string());
                    if (!ce_id.empty() && counterexample.value("created", true)) {
                        store.review(ce_id, "rejected", "pi_outcome_evaluator",
                                     "auto-rejected counterexample: verdict=" + verdict,
                                     outcome, nlohmann::json::object());
                    }
                } catch (const std::exception&) {
                    // Counterexample-Erzeugung ist best-effort; Fehler nicht nach oben werfen
                }
            }
            nlohmann::json resp = {{"ok", true}, {"outcome", outcome}, {"review", review}};
            if (!counterexample.is_null()) resp["counterexample"] = counterexample;
            return json_resp(resp);
        } catch (const std::invalid_argument& e) {
            return err_resp("BAD_REQUEST", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    // Promotable → accepted: wenn ein Memory als promotable markiert ist und der Nutzer
    // oder ein automatischer Prozess es bestaetigt, wird es zu accepted.
    CROW_ROUTE(app, "/api/pi/memories/<string>/promote").methods("POST"_method)
    ([state](const crow::request& req, const std::string& memory_id) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        try {
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            // Pruefen ob Memory tatsaechlich promotable ist
            bool is_promotable = false;
            for (const auto& mem : store.list(10000)) {
                if (mem.value("memory_id", std::string()) == memory_id) {
                    is_promotable = (mem.value("status", std::string()) == "promotable");
                    break;
                }
            }
            if (!is_promotable) {
                return err_resp("BAD_REQUEST",
                    "memory is not in promotable status; only promotable memories can be accepted via promote", 400);
            }
            const std::string reviewer = body->value("reviewer", std::string("user"));
            const std::string note = body->value("note", std::string("promoted to accepted"));
            const nlohmann::json outcome = body->contains("outcome") && (*body)["outcome"].is_object()
                ? (*body)["outcome"] : nlohmann::json::object();
            const nlohmann::json scope = body->contains("scope") && (*body)["scope"].is_object()
                ? (*body)["scope"] : nlohmann::json::object();
            const auto review = store.review(memory_id, "accepted", reviewer, note, outcome, scope);
            return json_resp({{"ok", true}, {"memory_id", memory_id}, {"review", review}});
        } catch (const std::invalid_argument& e) {
            return err_resp("BAD_REQUEST", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    // Post-Run-Trigger: liest Run-Artefakte und schreibt Outcome-Daten in alle offenen
    // Memory-Kandidaten, die zu diesem Run passen (source = scan_ai_apply).
    // Kann nach Run-Ende manuell oder automatisch vom GUI3-Client aufgerufen werden.
    CROW_ROUTE(app, "/api/pi/memories/evaluate-run").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string run_id = body->value("run_id", std::string());
        if (run_id.empty()) return err_resp("BAD_REQUEST", "run_id is required", 400);
        const std::string run_dir_hint = body->contains("run_dir") && (*body)["run_dir"].is_string()
            ? (*body)["run_dir"].get<std::string>() : std::string();
        fs::path run_dir;
        if (auto err = resolve_hinted_run_dir(state, run_id, run_dir_hint, run_dir)) return std::move(*err);
        try {
            if (!fs::is_directory(run_dir)) {
                return err_resp("NOT_FOUND", "run directory not found", 404);
            }
            // Metriken aus Run-Artefakten extrahieren
            const nlohmann::json after_metrics = extract_run_outcome_metrics(run_dir);

            // Optionale "before"-Metriken aus Request (vom Caller mitgegeben)
            const nlohmann::json before_metrics = body->contains("before") && (*body)["before"].is_object()
                ? (*body)["before"]
                : nlohmann::json::object();

            // Alle candidate-Memories pruefen, die source=scan_ai_apply haben
            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            int updated = 0;
            int skipped = 0;
            nlohmann::json updated_ids = nlohmann::json::array();

            for (const auto& memory : store.list(10000)) {
                const std::string status = memory.value("status", std::string());
                // Nur Kandidaten ohne abgeschlossenes Outcome
                if (status != "candidate" && status != "promotable") { ++skipped; continue; }
                const std::string source = memory.value("source", std::string());
                if (source != "scan_ai_apply" && source != "run_chat" && source != "resume_feedback") {
                    ++skipped; continue;
                }
                // Pruefe ob Provenance auf diesen Run zeigt
                bool matches_run = false;
                if (memory.contains("evidence") && memory["evidence"].is_object()) {
                    const auto& ev = memory["evidence"];
                    if (ev.value("run_id", std::string()) == run_id) matches_run = true;
                    if (ev.contains("run_id_hash")) matches_run = true; // gehashte Referenz akzeptiert
                }
                if (memory.contains("provenance") && memory["provenance"].is_object()) {
                    if (memory["provenance"].value("run_id", std::string()) == run_id) matches_run = true;
                }
                // Ohne explizite Run-Verknuepfung: neueste Kandidaten einschliessen
                // wenn kein run_id angegeben ist (Fallback fuer aeltere Memories)
                if (!matches_run && body->value("all_candidates", false)) matches_run = true;
                if (!matches_run) { ++skipped; continue; }

                const std::string memory_id = memory.value("memory_id", std::string());
                if (memory_id.empty()) { ++skipped; continue; }

                // Outcome-Payload bauen
                nlohmann::json eval_body = {
                    {"before", before_metrics},
                    {"after", after_metrics},
                    {"feedback", body->value("feedback", std::string())},
                    {"result", body->value("result", std::string())}
                };
                if (body->contains("user_rating")) eval_body["user_rating"] = (*body)["user_rating"];

                const nlohmann::json outcome = evaluate_memory_outcome_payload(eval_body);
                const std::string rec_status = outcome.value("review_recommendation", std::string("promotable"));
                try {
                    store.review(memory_id, rec_status, "pi_run_outcome_evaluator",
                                 "post-run outcome evaluation for run " + run_id,
                                 outcome, nlohmann::json::object());
                    updated_ids.push_back(memory_id);
                    ++updated;
                } catch (const std::exception&) {
                    ++skipped;
                }
            }
            return json_resp({
                {"ok", true},
                {"run_id", run_id},
                {"updated", updated},
                {"skipped", skipped},
                {"updated_memory_ids", updated_ids},
                {"run_metrics", after_metrics}
            });
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    // Dedizierter Resume-Feedback-Endpoint: setzt source=resume_feedback explizit.
    // Erzeugt einen Memory-Kandidaten aus dem Resume-Ergebnis und markiert ihn
    // als resume_strategy mit dem gegebenen Feedback.
    CROW_ROUTE(app, "/api/pi/memories/resume-feedback").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string run_id = body->value("run_id", std::string());
        const std::string from_phase = body->value("from_phase", std::string());
        const std::string feedback = body->value("feedback", std::string());
        const std::string result = body->value("result", std::string());
        if (run_id.empty()) return err_resp("BAD_REQUEST", "run_id is required", 400);
        if (from_phase.empty()) return err_resp("BAD_REQUEST", "from_phase is required", 400);
        if (feedback.empty() && result.empty()) {
            return err_resp("BAD_REQUEST", "feedback or result is required", 400);
        }
        const std::string run_dir_hint = body->contains("run_dir") && (*body)["run_dir"].is_string()
            ? (*body)["run_dir"].get<std::string>() : std::string();
        fs::path run_dir;
        if (auto err = resolve_hinted_run_dir(state, run_id, run_dir_hint, run_dir)) return std::move(*err);
        try {
            // Kontext aus dem Run lesen
            const nlohmann::json context_signature = body->contains("context_signature") &&
                                                      (*body)["context_signature"].is_object()
                ? (*body)["context_signature"]
                : nlohmann::json::object({
                    {"schema_version", "pi.context_signature.v1"},
                    {"target", nlohmann::json::object()},
                    {"acquisition", nlohmann::json::object()},
                    {"pipeline", {{"resume_phase", from_phase}, {"phases", nlohmann::json::array({from_phase})}}}
                });

            nlohmann::json after_metrics = nlohmann::json::object();
            if (fs::is_directory(run_dir)) {
                after_metrics = extract_run_outcome_metrics(run_dir);
            }
            after_metrics["resume_phase"] = from_phase;

            nlohmann::json eval_body = {
                {"before", body->contains("before") ? (*body)["before"] : nlohmann::json::object()},
                {"after", after_metrics},
                {"result", result},
                {"feedback", feedback}
            };
            if (body->contains("user_rating")) eval_body["user_rating"] = (*body)["user_rating"];
            const nlohmann::json outcome = evaluate_memory_outcome_payload(eval_body);

            const std::string verdict = outcome.value("verdict", std::string("unknown"));
            const std::string memory_type = verdict == "improved" ? "resume_strategy" : "counterexample";
            nlohmann::json summary_parts = nlohmann::json::array();
            summary_parts.push_back("Resume from " + from_phase);
            if (!result.empty()) summary_parts.push_back(result);
            if (!feedback.empty()) summary_parts.push_back(feedback);
            std::string summary;
            for (size_t i = 0; i < summary_parts.size(); ++i) {
                if (i > 0) summary += ": ";
                summary += summary_parts[i].get<std::string>();
            }

            tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
            nlohmann::json memory = store.append_candidate({
                {"type", memory_type},
                {"source", "resume_feedback"},
                {"privacy_class", "metadata_only"},
                {"summary", summary},
                {"context_signature", context_signature},
                {"scope", {
                    {"applies_when", nlohmann::json::array({"resume from " + from_phase + " with similar acquisition context"})},
                    {"does_not_apply_when", nlohmann::json::array({"materially different pipeline or acquisition setup"})},
                    {"confidence", outcome.value("verified", false) ? 0.7 : 0.4}
                }},
                {"recommendation", {
                    {"resume_phase", from_phase},
                    {"verdict", verdict},
                    {"explanation", feedback.empty() ? result : feedback}
                }},
                {"evidence", {
                    {"run_id", run_id},
                    {"human_feedback", feedback.empty() ? nlohmann::json(nullptr) : nlohmann::json(feedback)},
                    {"source", "resume_feedback"}
                }},
                {"outcome", outcome},
                {"retrieval", {
                    {"keywords", nlohmann::json::array({from_phase, verdict})},
                    {"negative", verdict != "improved"}
                }}
            });
            const std::string memory_id = memory.value("memory_id", std::string());
            if (!memory_id.empty() && memory.value("created", true)) {
                const std::string rec_status = outcome.value("review_recommendation", std::string("promotable"));
                store.review(memory_id, rec_status, "pi_resume_feedback",
                             "resume feedback: " + (feedback.empty() ? result : feedback),
                             outcome, nlohmann::json::object());
            }
            return json_resp({
                {"ok", true},
                {"memory", memory},
                {"outcome", outcome},
                {"run_id", run_id},
                {"from_phase", from_phase}
            });
        } catch (const std::invalid_argument& e) {
            return err_resp("BAD_REQUEST", e.what(), 400);
        } catch (const std::exception& e) {
            return err_resp("BACKEND_COMMAND_FAILED", e.what(), 502);
        }
    });

    CROW_ROUTE(app, "/api/pi/memories/retrieve").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const int limit = std::max(1, std::min(100, body->value("limit", 10)));
        const nlohmann::json query = body->contains("query") && (*body)["query"].is_object()
            ? (*body)["query"]
            : *body;
        tile_compile::pi::PiMemoryStore store(tile_compile::pi::pi_storage_dir(state));
        const auto matches = store.retrieve(query, limit);
        const auto warnings = store.retrieve_negative(query, limit);
        return json_resp({
            {"schema_version", tile_compile::pi::kMemoryRetrievalSchemaVersion},
            {"matches", matches},
            {"warnings", warnings},
            {"count", matches.size()},
            {"warning_count", warnings.size()}
        });
    });

    CROW_ROUTE(app, "/api/pi/audit").methods("GET"_method)
    ([state](const crow::request& req) {
        const int limit = std::max(1, std::min(1000, int_query_param(req, "limit", 200)));
        return json_resp(pi_audit_log(state, limit));
    });

    CROW_ROUTE(app, "/api/pi/run-learning/capabilities").methods("GET"_method)
    ([]() {
        return json_resp({{"schema_version", "pi.run-learning-capabilities.v1"},
                          {"history_summaries", true}, {"snapshot_lookup", true}, {"delete_preserves_learning", true}});
    });

    CROW_ROUTE(app, "/api/pi/run-learning").methods("GET"_method)
    ([state](const crow::request& req) {
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        return json_resp({{"schema_version", "pi.run-learning-list.v1"},
                          {"items", store.list(int_query_param(req, "limit", 100))}});
    });

    CROW_ROUTE(app, "/api/pi/run-learning/<string>").methods("GET"_method)
    ([state](const std::string& uid) {
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        const auto snapshot = store.get(uid);
        if (!snapshot) return err_resp("NOT_FOUND", "Run learning snapshot not found", 404);
        return json_resp(*snapshot);
    });

    CROW_ROUTE(app, "/api/pi/run-learning/<string>/history").methods("GET"_method)
    ([state](const crow::request& req, const std::string& uid) {
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        const bool summaries = req.url_params.get("summary") && std::string(req.url_params.get("summary")) == "true";
        return json_resp({{"items", summaries ? store.history_summaries(uid, int_query_param(req, "limit", 50))
                                              : store.history(uid, int_query_param(req, "limit", 50))}});
    });

    CROW_ROUTE(app, "/api/pi/run-learning/<string>/snapshots/<string>").methods("GET"_method)
    ([state](const std::string& uid, const std::string& id) {
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        const auto snapshot = store.snapshot(uid, id);
        if (!snapshot) return err_resp("NOT_FOUND", "Run learning snapshot not found", 404);
        return json_resp(*snapshot);
    });

    CROW_ROUTE(app, "/api/pi/run-learning/<string>/preview").methods("GET"_method)
    ([state](const std::string& uid) {
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        const auto png = store.preview(uid);
        if (!png) return err_resp("NOT_FOUND", "No archived PNG preview", 404);
        crow::response response(200);
        response.set_header("Content-Type", "image/png");
        response.set_header("X-Content-Type-Options", "nosniff");
        response.body.assign(reinterpret_cast<const char*>(png->data()), png->size());
        return response;
    });

    CROW_ROUTE(app, "/api/pi/run-learning/<string>/exclusion").methods("POST"_method)
    ([state](const crow::request& req, const std::string& uid) {
        const auto body = parse_body(req);
        if (!body || !body->contains("confirmed") || (*body)["confirmed"] != true)
            return err_resp("CONFIRMATION_REQUIRED", "confirmed=true is required", 409);
        if (!body->contains("excluded") || !(*body)["excluded"].is_boolean() ||
            (body->contains("reason_code") && !(*body)["reason_code"].is_string()))
            return err_resp("BAD_REQUEST", "excluded must be a boolean and reason_code a string", 400);
        tile_compile::pi::PiRunLearningStore store(tile_compile::pi::pi_storage_dir(state));
        try {
            if (!store.set_excluded(uid, (*body)["excluded"].get<bool>(), body->value("reason_code", std::string())))
                return err_resp("NOT_FOUND", "Run learning snapshot not found", 404);
        } catch (const std::invalid_argument&) {
            return err_resp("BAD_REQUEST", "Unknown learning exclusion code", 400);
        }
        return json_resp({{"ok", true}, {"run_uid", uid}, {"excluded", (*body)["excluded"]}});
    });

    CROW_ROUTE(app, "/api/pi/run-contexts/<string>").methods("GET"_method)
    ([state](const std::string& uid) {
        tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
        const auto identity = index.get(uid);
        if (!identity) return err_resp("NOT_FOUND", "Run identity not found", 404);
        return json_resp(*identity);
    });

    CROW_ROUTE(app, "/api/pi/run-contexts/<string>/relink").methods("POST"_method)
    ([state](const crow::request& req, const std::string& uid) {
        const auto body = parse_body(req);
        if (!body || !body->contains("confirmed") || (*body)["confirmed"] != true)
            return err_resp("CONFIRMATION_REQUIRED", "confirmed=true is required for run relinking", 409);
        if (!body->contains("run_dir") || !(*body)["run_dir"].is_string() || (*body)["run_dir"].get<std::string>().empty())
            return err_resp("BAD_REQUEST", "run_dir must be a nonempty string", 400);
        const auto target = state->runtime.resolve_input_path((*body)["run_dir"].get<std::string>(), true);
        if (target.status == PathStatus::not_allowed)
            return err_resp("PATH_NOT_ALLOWED", "Run directory is outside allowed roots", 403);
        if (target.status == PathStatus::not_found || !fs::is_directory(target.path))
            return err_resp("NOT_FOUND", "Run directory not found", 404);
        const auto config_path = target.path / "config.yaml";
        if (!state->runtime.is_path_allowed(config_path))
            return err_resp("PATH_NOT_ALLOWED", "Run config is outside allowed roots", 403);
        if (!fs::is_regular_file(config_path))
            return err_resp("RUN_DIRECTORY_INVALID", "Target is not a run directory with config.yaml", 400);
        const auto provenance_path = target.path / "artifacts" / "pi_run_provenance.json";
        nlohmann::json provenance = nlohmann::json::object();
        if (fs::exists(provenance_path)) {
            if (!state->runtime.is_path_allowed(provenance_path))
                return err_resp("PATH_NOT_ALLOWED", "Provenance is outside allowed roots", 403);
            const auto loaded = tile_compile::pi::read_json_file_opt(provenance_path);
            if (!loaded || !loaded->is_object() || (loaded->contains("run_uid") && !(*loaded)["run_uid"].is_string()))
                return err_resp("PROVENANCE_INVALID", "Run provenance is invalid", 409);
            provenance = *loaded;
        }
        try {
            tile_compile::pi::PiRunIndex index(tile_compile::pi::pi_storage_dir(state));
            const auto identity = index.relink(uid, target.path, provenance.value("run_uid", std::string()));
            nlohmann::json result = {{"ok", true}, {"identity", identity}};
            auto context = tile_compile::pi::pi_active_context(state);
            if (context.is_object() && context.value("run_uid", std::string()) == uid) {
                const auto previous_key = context.value("run_key", std::string());
                context["run_key"] = identity["run_key"];
                if (!tile_compile::pi::set_pi_active_context(state, context))
                    result["warning"] = "context_persistence_failed";
                std::lock_guard<std::mutex> lock(state->state_mutex);
                try {
                    const auto current = state->current_run_dir.empty()
                        ? state->runtime.resolve_run_dir(state->current_run_id)
                        : fs::path(state->current_run_dir);
                    if (tile_compile::pi::PiRunIndex::run_key(current) == previous_key)
                        state->current_run_dir = target.path.string();
                } catch (const std::exception&) {
                    result["warning"] = "current_run_path_not_updated";
                }
            }
            return json_resp(result);
        } catch (const tile_compile::pi::PiRunIdentityConflict&) {
            return err_resp("RUN_IDENTITY_CONFLICT", "Target path or provenance belongs to another run identity", 409);
        } catch (const std::out_of_range&) {
            return err_resp("NOT_FOUND", "Run identity not found", 404);
        } catch (const std::invalid_argument&) {
            return err_resp("BAD_REQUEST", "Invalid run identity or target", 400);
        }
    });

    CROW_ROUTE(app, "/api/pi/active-context").methods("GET"_method)
    ([state]() {
        return json_resp({{"schema_version", "pi.active-context.v1"},
                          {"context", tile_compile::pi::pi_active_context(state)}});
    });

    CROW_ROUTE(app, "/api/pi/reason-codes").methods("GET"_method)
    ([state]() {
        try {
            return json_resp(tile_compile::pi::load_user_reason_catalog(
                state->runtime.project_root / "web_backend_cpp" / "config" / "pi_user_reason_codes_v1.json"));
        } catch (const std::exception&) {
            return err_resp("CATALOG_UNAVAILABLE", "User reason catalog unavailable", 503);
        }
    });

    CROW_ROUTE(app, "/api/pi/action-plans/validate").methods("POST"_method)
    ([](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const nlohmann::json plan = body->contains("plan") && (*body)["plan"].is_object()
            ? (*body)["plan"]
            : *body;
        return json_resp(tile_compile::pi::validate_action_plan_shape(plan));
    });

    CROW_ROUTE(app, "/api/pi/action-plans/preview").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const nlohmann::json plan = body->contains("plan") && (*body)["plan"].is_object()
            ? (*body)["plan"]
            : *body;
        const auto validation = tile_compile::pi::validate_action_plan_shape(plan);
        if (!validation.value("valid", false)) {
            return json_resp({
                {"ok", false},
                {"validation", validation}
            }, 400);
        }
        auto preview = build_validated_preview(plan, *body, state);
        tile_compile::pi::PiPreviewStore store(tile_compile::pi::pi_storage_dir(state));
        const auto object = store.create(plan, preview["base_config"], preview_now(), preview_ttl());
        for (const char* key : {"preview_id", "action_plan_id", "plan_sha256", "config_sha256", "created_at_epoch", "expires_at_epoch"})
            preview[key] = object[key];
        return json_resp({
            {"ok", true},
            {"validation", validation},
            {"preview", preview}
        });
    });

    CROW_ROUTE(app, "/api/pi/action-plans/previews/<string>").methods("GET"_method)
    ([state](const std::string& id) {
        tile_compile::pi::PiPreviewStore store(tile_compile::pi::pi_storage_dir(state));
        const auto object = store.get(id, preview_now());
        if (!object) return err_resp("NOT_FOUND", "Preview not found", 404);
        return json_resp(*object);
    });

    CROW_ROUTE(app, "/api/pi/action-plans/previews/<string>/dismiss").methods("POST"_method)
    ([state](const std::string& id) {
        std::lock_guard<std::mutex> config_lock(state->config_write_mutex);
        tile_compile::pi::PiPreviewStore store(tile_compile::pi::pi_storage_dir(state));
        const auto object = store.get(id, preview_now());
        if (!object) return err_resp("NOT_FOUND", "Preview not found", 404);
        if (object->value("state", "") == "applying")
            return err_resp("PREVIEW_APPLYING", "Preview apply is awaiting recovery and cannot be dismissed", 409);
        if (!store.transition(id, "dismissed")) return err_resp("PREVIEW_APPLIED", "Applied preview cannot be dismissed", 409);
        return json_resp({{"ok", true}, {"preview_id", id}, {"state", "dismissed"}});
    });

    CROW_ROUTE(app, "/api/pi/action-plans/apply").methods("POST"_method)
    ([state](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const bool confirmed = body->value("confirmed", false) || body->value("reviewed", false);
        if (!confirmed) {
            return err_resp("REVIEW_REQUIRED", "confirmed=true is required before applying a PI action plan", 409);
        }
        const nlohmann::json plan = body->contains("plan") && (*body)["plan"].is_object()
            ? (*body)["plan"]
            : *body;
        const auto validation = tile_compile::pi::validate_action_plan_shape(plan);
        if (!validation.value("valid", false)) {
            return json_resp({
                {"ok", false},
                {"validation", validation}
            }, 400);
        }
        if (body->contains("preview_id") && (!(*body)["preview_id"].is_string() || (*body)["preview_id"].get<std::string>().empty()))
            return err_resp("BAD_REQUEST", "preview_id must be a nonempty string", 400);
        const std::string preview_id = body->value("preview_id", std::string());
        const auto action_plan_id = tile_compile::pi::PiPreviewStore::action_plan_id(plan);
        std::lock_guard<std::mutex> config_lock(state->config_write_mutex);
        tile_compile::pi::PiPreviewStore store(tile_compile::pi::pi_storage_dir(state));
        std::optional<nlohmann::json> object;
        if (!preview_id.empty()) {
            object = store.get(preview_id, preview_now());
            if (!object) return err_resp("NOT_FOUND", "Preview not found", 404);
            if (object->at("action_plan_id").get<std::string>() != action_plan_id)
                return err_resp("PREVIEW_PLAN_MISMATCH", "Preview belongs to a different plan", 409);
            if (object->value("state", "") == "dismissed")
                return err_resp("PREVIEW_DISMISSED", "Preview was dismissed", 409);
            if (object->value("state", "") == "applying") {
                // An earlier apply was interrupted: reconcile with the config on disk before doing anything else.
                const auto [outcome, recovered] = reconcile_apply_intent(*object, preview_id, store, state);
                if (outcome == ApplyRecovery::Completed) {
                    auto repeated = recovered;
                    repeated["already_applied"] = true;
                    return json_resp(repeated);
                }
                if (outcome == ApplyRecovery::Required)
                    return err_resp("PREVIEW_RECOVERY_REQUIRED",
                                    "An interrupted apply needs manual inspection of the config before retrying", 409);
                object = store.get(preview_id, preview_now());
            }
            if (object->value("state", "") == "applied") {
                if (!object->contains("apply_result")) return err_resp("PREVIEW_APPLIED", "Preview already applied", 409);
                const auto& result = (*object)["apply_result"];
                if (load_preview_base_config(nlohmann::json::object(), state) != result["preview"]["patched_config"])
                    return err_resp("CONFIG_CHANGED", "Config changed after preview apply", 409);
                auto repeated = result;
                repeated["already_applied"] = true;
                return json_resp(repeated);
            }
        }
        auto apply_body = *body;
        if (!preview_id.empty()) {
            apply_body.erase("base_config");
            apply_body.erase("config");
            apply_body.erase("yaml");
        }
        auto preview = build_validated_preview(plan, apply_body, state);
        preview["action_plan_id"] = action_plan_id;
        if (!preview_id.empty()) preview["preview_id"] = preview_id;
        if (!preview.value("config_valid", false)) {
            return json_resp({
                {"ok", false},
                {"validation", validation},
                {"preview", preview},
                {"error", {{"code", "CONFIG_INVALID"}, {"message", "preview config validation failed"}}}
            }, 400);
        }
        if (body->contains("expected_patched_yaml") && (*body)["expected_patched_yaml"].is_string()
            && (*body)["expected_patched_yaml"].get<std::string>() != preview.value("patched_yaml", std::string())) {
            return json_resp({
                {"ok", false},
                {"validation", validation},
                {"preview", preview},
                {"error", {{"code", "STALE_PREVIEW"}, {"message", "expected_patched_yaml does not match current preview"}}}
            }, 409);
        }
        if (!preview_id.empty() && !store.begin_apply(preview_id, config_file_sha256(state->runtime.default_config_path), preview))
            return err_resp("PREVIEW_STATE_CHANGED", "Preview is no longer pending", 409);
        std::function<void(const fs::path&)> on_saved;
        if (!preview_id.empty()) {
            on_saved = [&store, &preview_id](const fs::path& saved_path) {
                // A throw here leaves the intent in "applying" with an unrecorded save: the next apply fails closed.
                if (!store.record_saved(preview_id, config_file_sha256(saved_path), saved_path.string()))
                    throw std::runtime_error("cannot record saved config for preview");
            };
        }
        auto applied = apply_validated_preview(preview, state, on_saved);
        if (!applied.value("ok", false)) {
            if (!preview_id.empty()) {
                const auto fresh = store.get(preview_id, preview_now());
                if (fresh && fresh->value("state", "") == "applying" &&
                    reconcile_apply_intent(*fresh, preview_id, store, state).first == ApplyRecovery::Required)
                    return err_resp("PREVIEW_RECOVERY_REQUIRED",
                                    "A failed apply left the config in an unknown state; inspect it before retrying", 409);
            }
            return json_resp(applied, 502);
        }
        nlohmann::json result = {
            {"ok", true}, {"validation", validation}, {"preview", preview},
            {"action_plan_id", action_plan_id}, {"already_applied", false},
            {"revision_id", applied["revision_id"]}, {"path", applied["path"]}, {"saved", applied["saved"]}
        };
        if (!preview_id.empty()) {
            result["preview_id"] = preview_id;
            if (!store.complete(preview_id, result))
                return err_resp("PREVIEW_STATE_CHANGED", "Config saved but preview completion failed; inspect config before retry", 409);
        }
        return json_resp(result);
    });

    // ===== Live Image Chat Routes =====

    auto live_store = std::make_shared<tile_compile::pi::LiveImageSessionStore>();

    // 1. POST /api/pi/live-image-chat/create
    CROW_ROUTE(app, "/api/pi/live-image-chat/create").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string run_id = body->value("run_id", std::string());
        if (run_id.empty()) return err_resp("BAD_REQUEST", "run_id is required", 400);
        const std::string run_dir_hint = body->contains("run_dir") && (*body)["run_dir"].is_string()
            ? (*body)["run_dir"].get<std::string>() : std::string();

        fs::path run_dir;
        if (auto err = resolve_hinted_run_dir(state, run_id, run_dir_hint, run_dir)) return std::move(*err);

        // How to go on with what an earlier session left, where that can't be told: only for exactly what was shown.
        const std::string choice = body->contains("choice") && (*body)["choice"].is_string() ? (*body)["choice"].get<std::string>() : std::string();
        const std::string choice_token = body->contains("choice_token") && (*body)["choice_token"].is_string()
            ? (*body)["choice_token"].get<std::string>() : std::string();
        if (!choice.empty() && choice != "rebuild" && choice != "keep" && choice != "fresh")
            return err_resp("BAD_REQUEST", "choice must be 'rebuild', 'keep' or 'fresh'", 400);

        // Before anything is dropped, and before the run is locked: each of them locks its own.
        const auto unsaved = save_unsaved_sessions(state, live_store);
        live_store->evict_expired(1800, 5);

        std::error_code dir_ec;
        if (const auto canonical = fs::weakly_canonical(run_dir, dir_ec); !dir_ec) run_dir = canonical;
        const auto lock = lock_live_edit(state, run_id, run_dir);

        const auto result = tile_compile::pi::find_run_result(run_dir);
        if (!result.path) {
            // 409 only where files are there and none may be picked: Crow answers codes it doesn't know, such as 422, as 500.
            const int status = result.code == "RESULT_AMBIGUOUS" ? 409 : 404;
            return err_resp(result.code, result.message, status, {{"candidates", result.candidates}});
        }

        // Steps that could not be saved are in memory alone. When it gets short, nothing more is opened beside them.
        if (!unsaved.empty()) {
            std::error_code size_ec;
            // The pictures of a new session, and what reading and showing them takes for a moment.
            const auto needed = 6 * fs::file_size(*result.path, size_ec);
            const auto free = tile_compile::pi::available_memory();
            if (free ? *free < needed : unsaved.size() >= 5) {
                nlohmann::json sessions = nlohmann::json::array();
                for (const auto& one : unsaved) sessions.push_back(to_json(one));
                return err_resp("LIVE_EDIT_MEMORY",
                                "There is not enough memory beside sessions whose last steps could not be saved. Make room on the disk, or close them.",
                                503, {{"unsaved", sessions}});
            }
        }

        // What a crash left half written. Never while someone may be writing here.
        if (!live_store->has_session_of(run_dir) && !find_run_activity(*state, run_dir)) {
            tile_compile::pi::remove_leftovers(run_dir / "outputs", "live_edit.fits.", true);
            tile_compile::pi::remove_leftovers(run_dir / "outputs", "live_image_export_", true);
            const auto list = pi_live_image_chat_history_path(state, run_id);
            tile_compile::pi::remove_leftovers(list.parent_path(), list.filename().string() + ".", true);
            // Presets are written by every session.
            tile_compile::pi::remove_leftovers(pi_live_image_presets_dir(state), "", false);
        }

        try {
            // The source FITS is immutable. live_edit.fits, when present, is the canonical current working image from a
            // previous session, as far as it is of this source.
            const auto result_mark = tile_compile::pi::mark_file(run_dir, result.file);
            cv::Mat original = read_fits_to_float_bgr(*result.path);
            if (original.empty()) return err_resp("RENDER_FAILED", "Failed to read FITS data", 500);
            if (!tile_compile::pi::is_unchanged(run_dir, result_mark))
                return err_resp("RENDER_FAILED", result.file + " is being written", 500);
            // Only a file that can be opened may be called damaged: any other is left alone.
            if (std::error_code ec; fs::exists(live_edit_path(run_dir), ec) && !std::ifstream(live_edit_path(run_dir), std::ios::binary))
                return err_resp("LIVE_EDIT_UNREADABLE", "outputs/live_edit.fits cannot be opened", 500);
            auto found = find_live_edit(state, run_id, run_dir, result_mark);

            cv::Mat current = found.copy.empty() ? original : found.copy;
            nlohmann::json op_history = array_at(found.saved, "operation_history");
            nlohmann::json redo_history = array_at(found.saved, "redo_history");
            nlohmann::json edit_history = array_at(found.saved, "edit_history");
            nlohmann::json chat_history = array_at(found.saved, "chat_history");
            nlohmann::json kept = found.kept;
            tile_compile::pi::FileMark source = result_mark;
            if (kept.is_object() && found.reason.empty()) {
                source = found.source;
                original = read_fits_to_float_bgr(run_dir / fs::path(source.file));
                if (found.copy.empty()) current = original;
            }

            // Applies the steps to the source; a step it can't take is told, and none is left out.
            const auto replayed = [&](const cv::Mat& from, const nlohmann::json& steps, cv::Mat& into) -> nlohmann::json {
                cv::Mat image = from;
                for (size_t i = 0; i < steps.size(); ++i) {
                    auto step = tile_compile::pi::apply_image_op_fits(image, steps[i]);
                    if (!step.success) return {{"step", i + 1}, {"operation", steps[i]}, {"error", step.error}};
                    image = std::move(step.image);
                }
                into = image;
                return nullptr;
            };
            const auto ask = [&](const std::string& reason, const nlohmann::json& failed) {
                std::error_code ec;
                nlohmann::json details = {
                    {"reason", reason},
                    {"result_file", result.file},
                    {"operations", found.steps},
                    {"can_rebuild", failed.is_null() && reason != "other_folder" && !found.steps.empty() && found.steps_complete},
                    {"can_keep", !found.copy.empty()},
                    {"steps_complete", found.steps_complete},
                    {"failed_step", failed}
                };
                const auto copy_modified = found.has_copy ? fs::last_write_time(live_edit_path(run_dir), ec) : fs::file_time_type{};
                if (found.has_copy && !ec) {
                    const auto time = std::chrono::file_clock::to_sys(copy_modified);
                    details["copy_modified"] = std::chrono::duration_cast<std::chrono::seconds>(time.time_since_epoch()).count();
                }
                details["choice_token"] = sha256_hex(nlohmann::json({
                    result_mark.sha256, found.list_id, found.copy_id, found.saved, copy_modified.time_since_epoch().count(), run_dir.string()}).dump());
                return details;
            };

            nlohmann::json warnings = nlohmann::json::array();
            bool image_changed = false, keep_old_copy = false;
            nlohmann::json failed = nullptr;
            if (!found.renew.empty()) {
                failed = replayed(original, op_history, current);
                if (!failed.is_null()) found.reason = "copy_and_steps_differ";
            }
            if (!found.renew.empty() && failed.is_null()) {
                image_changed = true;
                // A read that failed once may work the next time.
                keep_old_copy = found.renew == "unreadable";
                warnings.push_back({
                    {"code", "LIVE_EDIT_REBUILT"},
                    {"reason", found.renew},
                    {"message", found.renew == "unreadable" ? "outputs/live_edit.fits could not be read and was made anew: " + found.copy_error
                        : found.renew == "missing" ? "outputs/live_edit.fits was not there and was made anew"
                        : "Saving was interrupted: outputs/live_edit.fits was made anew from the steps"}
                });
            } else if (!found.reason.empty()) {
                auto details = ask(found.reason, failed);
                const bool possible = choice == "fresh" || (choice == "keep" && details["can_keep"] == true) ||
                    (choice == "rebuild" && details["can_rebuild"] == true);
                if (!possible || choice_token != details["choice_token"].get<std::string>()) {
                    return err_resp("LIVE_EDIT_CHOICE_REQUIRED",
                                    "This run has been edited before, and the working copy can't be said to be of its result: choose how to go on", 409, details);
                }
                image_changed = true;
                keep_old_copy = found.has_copy;
                redo_history = nlohmann::json::array();
                if (choice == "rebuild") {
                    kept = nullptr;
                    op_history = found.steps;
                    failed = replayed(original, op_history, current);
                    if (!failed.is_null()) {
                        return err_resp("LIVE_EDIT_CHOICE_REQUIRED", "The run's result does not take all of the earlier steps", 409,
                                        ask(found.reason, failed));
                    }
                } else if (choice == "keep") {
                    // The older copy is what the coming steps are made on. Its file gets another name as this is saved.
                    source = tile_compile::pi::mark_file(run_dir, "outputs/live_edit.fits");
                    kept = {{"result", result_mark.to_json()}, {"operations", found.steps}, {"reason", found.reason},
                            {"complete", found.steps_complete && found.mark.id == found.list_id && !found.list_id.empty()}, {"at", utc_now_iso()}};
                    original = current = found.copy;
                    op_history = nlohmann::json::array();
                } else {
                    kept = nullptr;
                    current = original;
                    op_history = edit_history = chat_history = nlohmann::json::array();
                }
            }

            const bool resumed = found.has_copy || !op_history.empty() || !chat_history.empty();
            // The saved copy is the picture of all steps: they aren't computed again to show it, but when one is taken back.
            const std::string session_id = live_store->create(run_id, original, current, [&](tile_compile::pi::LiveImageSession& s) {
                s.run_dir = run_dir;
                s.result = result_mark;
                s.source = source;
                s.kept = kept;
                s.revision = std::max(found.mark.revision, found.saved.value("revision", 0L));
                s.list_id = found.list_id;
                s.copy_id = found.copy_id;
                s.keep_old_copy = keep_old_copy;
                s.chat_history = chat_history;
                s.operation_history = op_history;
                s.edit_history = edit_history;
                const size_t first = op_history.size() - std::min(op_history.size(), tile_compile::pi::kMaxHistorySnapshots);
                for (size_t i = first; i < op_history.size(); ++i) s.undo_stack.push_back(op_history[i]);
                s.undo_snapshots.resize(s.undo_stack.size());
                for (const auto& step : redo_history)
                    if (step.is_object()) s.redo_stack.push_back(step);
                s.redo_snapshots.resize(s.redo_stack.size());
            });
            live_store->evict_expired(1800, 5);

            const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);

            nlohmann::json resp = {
                {"session_id", session_id},
                {"run_id", run_id},
                {"resumed", resumed},
                // The file of the run that is edited, and what named it (events, checkpoint or name).
                {"result_file", result.file},
                {"result_source", result.source},
                // An older working copy is gone on with, not the result; its steps from before are part of the picture.
                {"kept_copy", kept.is_object()}
            };
            add_live_image_state(resp, snapshot, true);
            for (const auto& one : unsaved) {
                if (one.run_dir != run_dir) continue;
                auto warning = to_json(one);
                warning["code"] = "LIVE_SESSION_UNSAVED";
                warning["message"] = "An earlier session of this run is still open, with steps that could not be saved: " + one.reason;
                warnings.push_back(std::move(warning));
            }
            if (!warnings.empty()) resp["warnings"] = warnings;
            if (image_changed) add_persistence_status(resp, try_persist_live_session(state, live_store, session_id, true));
            resp["old_copies"] = old_live_copies(state, live_store, run_id, run_dir);
            if (!chat_history.empty()) {
                resp["chat_history"] = chat_history;
                resp["operation_history"] = op_history;
            }

            return json_resp(resp);
        } catch (const std::exception& e) {
            return err_resp("RENDER_FAILED", e.what(), 500);
        }
    });

    // 2. POST /api/pi/live-image-chat
    CROW_ROUTE(app, "/api/pi/live-image-chat").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string session_id = body->value("session_id", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);
        // A structured request (a GUI command from the dropdown or the crop
        // tool) carries the operation itself and bypasses the text parser.
        const bool structured = body->contains("operation") && (*body)["operation"].is_object();
        const std::string label_key = body->value("label_key", std::string());
        std::string message = body->value("message", std::string());
        if (!structured && message.empty()) return err_resp("BAD_REQUEST", "message is required", 400);
        if (structured && message.empty()) message = label_key.empty()
            ? (*body)["operation"].value("type", std::string("operation")) : label_key;

        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);

        cv::Mat analysis_image;
        bool found = live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            analysis_image = s.current_fits;
        });
        if (!found) return live_session_not_found();

        // Append user message to chat history
        live_store->append_chat(session_id, "user", message);
        if (structured && !label_key.empty())
            tag_last_live_chat_entry(live_store, session_id, {{"label_key", label_key}});


        const std::string lower_message = [&]() {
            std::string value = message;
            std::transform(value.begin(), value.end(), value.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            return value;
        }();
        nlohmann::json ai_result;
        if (structured) {
            nlohmann::json op = (*body)["operation"];
            const std::string op_type = op.value("type", std::string());
            if (!op.contains("params") || !op["params"].is_object())
                op["params"] = nlohmann::json::object();
            // Image-dependent starting values for the levels dialog.
            const std::string suggest = body->value("suggest", std::string());
            if (op_type == "levels" && (suggest == "levels" || suggest == "black_point"))
                op["params"] = tile_compile::pi::suggest_levels_params(analysis_image, suggest);
            nlohmann::json adjust_step = body->contains("adjust_step") && (*body)["adjust_step"].is_object()
                ? (*body)["adjust_step"] : nlohmann::json();
            if (!adjust_step.is_null() && (!adjust_step.contains("params") || !adjust_step["params"].is_object() ||
                    adjust_step.value("type", std::string()) != op_type))
                adjust_step = nlohmann::json();
            ai_result = {
                {"operations", nlohmann::json::array({op})},
                {"summary", "Angewendet: " + op_type},
                {"summary_key", "liveImage.summary.applied"},
                {"summary_params", nlohmann::json::object()},
                {"adjustable", !adjust_step.is_null()},
                {"adjust_step", adjust_step},
                {"repeatable", body->value("repeatable", false)},
                {"warnings", nlohmann::json::array()},
                {"mode", "structured"}
            };
        }
        if (!structured) ai_result = fallback_parse_message(message, analysis_image);

        // Commands backed by a parameter dialog must resolve to their
        // dedicated operation type. Older model prompts may still answer
        // with generic contrast/denoise/brightness operations, which would
        // otherwise be applied immediately and bypass confirmation.
        auto contains_message = [&](const std::string& value) {
            return lower_message.find(value) != std::string::npos;
        };
        std::string requested_dialog_type;
        if (contains_message("tonwert") || contains_message("levels"))
            requested_dialog_type = "levels";
        else if (contains_message("schatten") || contains_message("shadow"))
            requested_dialog_type = "shadow_recovery";
        else if (contains_message("spitzlicht") || contains_message("highlight"))
            requested_dialog_type = "highlight_recovery";
        else if (contains_message("farbbalance") || contains_message("color balance"))
            requested_dialog_type = "color_balance";
        else if ((contains_message("lokal") || contains_message("local")) &&
                 contains_message("kontrast"))
            requested_dialog_type = "local_contrast";
        else if (contains_message("farbrausch") || contains_message("chroma"))
            requested_dialog_type = "chroma_denoise";

        if (structured) requested_dialog_type.clear();
        if (!requested_dialog_type.empty()) {
            const auto returned_ops = ai_result.value("operations", nlohmann::json::array());
            const bool correct_type = returned_ops.is_array() && returned_ops.size() == 1 &&
                returned_ops.front().is_object() &&
                returned_ops.front().value("type", std::string()) == requested_dialog_type &&
                tile_compile::pi::validate_op(returned_ops.front()).empty();
            if (!correct_type) {
                auto deterministic_suggestion = fallback_parse_message(message, analysis_image);
                const auto fallback_ops = deterministic_suggestion.value("operations", nlohmann::json::array());
                if (fallback_ops.is_array() && fallback_ops.size() == 1 &&
                    fallback_ops.front().value("type", std::string()) == requested_dialog_type) {
                    ai_result["operations"] = fallback_ops;
                    ai_result["summary"] = deterministic_suggestion.value(
                        "summary", std::string("Parameter vorgeschlagen."));
                    ai_result["summary_key"] = deterministic_suggestion.value("summary_key", std::string());
                    ai_result["summary_params"] = nlohmann::json::object();
                    ai_result["adjustable"] = false;
                    ai_result["repeatable"] = false;
                }
            }
        }

        // Apply operations
        nlohmann::json operations = ai_result.value("operations", nlohmann::json::array());
        nlohmann::json applied_ops = nlohmann::json::array();
        nlohmann::json proposed_ops = nlohmann::json::array();
        nlohmann::json warnings = ai_result.value("warnings", nlohmann::json::array());
        if (!warnings.is_array()) warnings = nlohmann::json::array();
        std::string last_error;

        const auto requires_parameter_dialog = [](const std::string& type) {
            return type == "levels" || type == "shadow_recovery" ||
                type == "highlight_recovery" || type == "color_balance" ||
                type == "local_contrast" || type == "chroma_denoise";
        };
        const bool requires_confirmation = operations.is_array() && operations.size() == 1 &&
            operations.front().is_object() &&
            requires_parameter_dialog(operations.front().value("type", std::string()));

        for (const auto& op : operations) {
            if (!op.is_object() || !op.contains("type")) continue;
            if (requires_confirmation) {
                const auto validation = tile_compile::pi::validate_op(op);
                if (validation.empty()) proposed_ops.push_back(op);
                else {
                    last_error = validation.value("error", std::string("invalid operation"));
                    warnings.push_back("invalid_operation: " + last_error);
                }
                continue;
            }
            auto res = live_store->apply_operation(session_id, op);
            if (res.success) {
                applied_ops.push_back(op);
            } else {
                last_error = res.error;
                warnings.push_back("invalid_operation: " + res.error);
            }
        }

        // Schritt 5 (docs/PI/pi_local_learning_plan_de.md, Abschnitt 7): shadow-log a param
        // prediction per applied, chat-sourced operation, using the feature vector of the image
        // BEFORE this turn's edits (analysis_image, captured above). Never influences the applied
        // operations — purely observational, same as Schritt 3's scan hook.
        if (applied_ops.is_array() && !applied_ops.empty()) {
            const nlohmann::json live_edit_feature_vector =
                tile_compile::pi::build_live_edit_feature_vector(analysis_image);
            for (const auto& applied_op : applied_ops) {
                if (!applied_op.is_object() || !applied_op.contains("type")) continue;
                tile_compile::pi::log_live_edit_param_shadow_predictions(
                    state, applied_op.value("type", std::string()), live_edit_feature_vector,
                    applied_op.value("params", nlohmann::json::object()));
            }
        }

        const bool sharpen_operation = !applied_ops.empty() &&
            applied_ops.front().value("type", std::string()) == "sharpen";
        const bool adjustable = !requires_confirmation &&
            ai_result.value("adjustable", false) && !sharpen_operation;

        // Set adjust step if provided, otherwise derive from the first applied operation
        nlohmann::json effective_adjust_step = nullptr;
        if (adjustable) {
            nlohmann::json adjust_step = ai_result.value("adjust_step", nlohmann::json());
            if (adjust_step.is_null() && !applied_ops.empty()) {
                adjust_step = applied_ops[0];
            }
            if (!adjust_step.is_null()) {
                effective_adjust_step = adjust_step;
                live_store->set_adjust_step(session_id, adjust_step);
            }
        } else {
            live_store->set_adjust_step(session_id, nullptr);
        }
        const bool has_repeatable_operation = !applied_ops.empty() &&
            applied_ops.front().value("type", std::string()) != "reset";
        const bool repeatable = has_repeatable_operation &&
            (sharpen_operation || ai_result.value("repeatable", false) || !adjustable);

        // Append assistant response to chat history. Model summaries are
        // free text in the UI language; the deterministic paths also carry a
        // message key for the GUI.
        std::string summary = ai_result.value("summary", std::string());
        std::string summary_key = ai_result.value("summary_key", std::string());
        nlohmann::json summary_params = ai_result.value("summary_params", nlohmann::json::object());
        if (!summary_params.is_object()) summary_params = nlohmann::json::object();
        if (requires_confirmation && !proposed_ops.empty() && !summary_key.empty()) {
            summary_key = "liveImage.summary.proposed";
            summary = "Werte im Dialog einstellen, dann „Anwenden“.";
        }
        const nlohmann::json& summary_ops = requires_confirmation ? proposed_ops : applied_ops;
        if (!summary_key.empty() && !summary_ops.empty())
            summary_params["operation_type"] = summary_ops.front().value("type", std::string());
        if (summary_key == "liveImage.summary.applied" && applied_ops.empty() && !last_error.empty()) {
            summary_key = "liveImage.summary.failed";
            summary = "Operation nicht angewendet: " + last_error;
            summary_params["error"] = last_error;
        }
        append_live_assistant_chat(live_store, session_id, summary, summary_key, summary_params,
                                   applied_ops.empty() ? nlohmann::json(nullptr) : applied_ops);

        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);

        nlohmann::json resp = {
            {"schema_version", "pi.live-image-chat.v1"},
            {"session_id", session_id},
            {"summary", summary},
            {"summary_key", summary_key},
            {"summary_params", summary_params},
            {"operations", requires_confirmation ? proposed_ops : applied_ops},
            {"requires_confirmation", requires_confirmation && !proposed_ops.empty()},
            {"adjustable", adjustable},
            {"repeatable", repeatable},
            {"mode", ai_result.value("mode", "local_fallback")}
        };
        add_live_image_state(resp, snapshot, true);
        resp["warnings"] = warnings;
        if (!effective_adjust_step.is_null())
            resp["adjust_step"] = effective_adjust_step;
        if (!last_error.empty())
            resp["last_error"] = last_error;

        add_persistence_status(resp, try_persist_live_session(state, live_store, session_id, !applied_ops.empty()));
        add_source_warning(resp, live_store, session_id);
        return json_resp(resp);
    });

    // Repeat the last non-adjustable operation with exactly the same params.
    CROW_ROUTE(app, "/api/pi/live-image-chat/repeat").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string session_id = body->value("session_id", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);
        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);
        auto result = live_store->repeat_operation(session_id);
        if (!result.success)
            return err_resp("REPEAT_FAILED", result.error, 400);
        nlohmann::json repeated_op = nlohmann::json(nullptr);
        live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            if (!s.undo_stack.empty()) repeated_op = s.undo_stack.back();
        });
        append_live_assistant_chat(live_store, session_id, "Operation erneut angewendet.",
                                   "liveImage.repeatDone", nlohmann::json::object(),
                                   repeated_op.is_null() ? nlohmann::json(nullptr) : nlohmann::json::array({repeated_op}));
        const auto persistence_error = try_persist_live_session(state, live_store, session_id, true);
        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);
        nlohmann::json response = {
            {"session_id", session_id},
            {"summary", "Operation erneut angewendet."},
            {"summary_key", "liveImage.repeatDone"},
            {"summary_params", nlohmann::json::object()},
            {"operations", repeated_op.is_null() ? nlohmann::json::array() : nlohmann::json::array({repeated_op})},
            {"repeatable", true}
        };
        add_live_image_state(response, snapshot);
        add_persistence_status(response, persistence_error);
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // Reapply an operation recorded in a chat message without invoking AI.
    CROW_ROUTE(app, "/api/pi/live-image-chat/reapply").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const auto session_id = body->value("session_id", std::string());
        nlohmann::json operations = body->value("operations", nlohmann::json::array());
        if (operations.is_object()) operations = nlohmann::json::array({operations});
        if (session_id.empty() || !operations.is_array() || operations.empty())
            return err_resp("BAD_REQUEST", "session_id and operations are required", 400);
        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);
        // origin "dialog": the parameter dialog or the curves editor applies
        // its operation for the first time; otherwise a chat entry is reused.
        const bool first_application = body->value("origin", std::string()) == "dialog";
        const std::string summary = first_application ? "Operation angewendet." : "Operation erneut angewendet.";
        const std::string summary_key = first_application ? "liveImage.operationApplied" : "liveImage.repeatDone";
        auto result = live_store->apply_preset(session_id, operations);
        if (!result.success) return err_resp("REAPPLY_FAILED", result.error, 400);
        append_live_assistant_chat(live_store, session_id, summary, summary_key,
                                   nlohmann::json::object(), operations);
        const auto persistence_error = try_persist_live_session(state, live_store, session_id, true);
        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);
        nlohmann::json response = {
            {"ok", true},
            {"summary", summary},
            {"summary_key", summary_key},
            {"summary_params", nlohmann::json::object()},
            {"operations", operations}
        };
        add_live_image_state(response, snapshot);
        add_persistence_status(response, persistence_error);
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    CROW_ROUTE(app, "/api/pi/live-image-chat/preview-operation").methods("POST"_method)
    ([live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const auto session_id = body->value("session_id", std::string());
        auto operation = body->value("operation", nlohmann::json::object());
        cv::Mat current;
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);
        if (!live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) { current = s.current_fits; }))
            return live_session_not_found();
        // Mehrere Schritte nacheinander: die Vorschau eines Vorschlags.
        const auto operations = body->value("operations", nlohmann::json::array());
        const bool several = operations.is_array() && !operations.empty();
        auto result = tile_compile::pi::apply_image_op_fits(current, several ? operations.front() : operation);
        for (std::size_t i = 1; several && result.success && i < operations.size(); ++i)
            result = tile_compile::pi::apply_image_op_fits(result.image.clone(), operations[i]);
        if (!result.success) return err_resp("PREVIEW_FAILED", result.error, 400);
        return json_resp({{"ok", true}, {"image_base64", mat_to_jpeg_base64(result.image, 85, wish->edge)},
                          {"image_mime", "image/jpeg"}});
    });

    // 3. POST /api/pi/live-image-chat/adjust
    CROW_ROUTE(app, "/api/pi/live-image-chat/adjust").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string session_id = body->value("session_id", std::string());
        const std::string direction = body->value("direction", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);
        if (direction != "increase" && direction != "decrease")
            return err_resp("BAD_REQUEST", "direction must be 'increase' or 'decrease'", 400);
        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);

        auto res = live_store->apply_adjust(session_id, direction);
        if (!res.success && !res.error.empty())
            return err_resp("ADJUST_FAILED", res.error, 400);

        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);
        nlohmann::json response = {
            {"adjust_count", snapshot.adjust_count},
            {"direction", direction}
        };
        add_live_image_state(response, snapshot);
        add_persistence_status(response, try_persist_live_session(state, live_store, session_id, true));
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // 4. POST /api/pi/live-image-chat/undo
    CROW_ROUTE(app, "/api/pi/live-image-chat/undo").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string session_id = body->value("session_id", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);

        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);
        auto res = live_store->undo(session_id);
        if (!res.error.empty()) return err_resp("UNDO_FAILED", res.error, 500);
        if (res.image.empty())
            return err_resp("NOTHING_TO_UNDO", "nothing to undo", 409);

        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);
        nlohmann::json response = {{"summary", res.summary}};
        add_live_image_state(response, snapshot);
        add_persistence_status(response, try_persist_live_session(state, live_store, session_id, true));
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // 5. POST /api/pi/live-image-chat/redo
    CROW_ROUTE(app, "/api/pi/live-image-chat/redo").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string session_id = body->value("session_id", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);

        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);
        auto res = live_store->redo(session_id);
        if (!res.error.empty()) return err_resp("REDO_FAILED", res.error, 500);
        if (res.image.empty())
            return err_resp("NOTHING_TO_REDO", "nothing to redo", 409);

        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);
        nlohmann::json response = {{"summary", res.summary}};
        add_live_image_state(response, snapshot);
        add_persistence_status(response, try_persist_live_session(state, live_store, session_id, true));
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // 6. POST /api/pi/live-image-chat/reset
    CROW_ROUTE(app, "/api/pi/live-image-chat/reset").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const std::string session_id = body->value("session_id", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);

        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);

        // Back to the run's result of now: it may have been written again, or an older copy was gone on with.
        fs::path run_dir;
        bool reload = false;
        live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) { run_dir = s.run_dir; reload = s.kept.is_object(); });
        if (reload || is_live_source_changed(live_store, session_id)) {
            const auto result = tile_compile::pi::find_run_result(run_dir);
            if (!result.path)
                return err_resp(result.code, result.message, result.code == "RESULT_AMBIGUOUS" ? 409 : 404, {{"candidates", result.candidates}});
            try {
                const auto mark = tile_compile::pi::mark_file(run_dir, result.file);
                cv::Mat original = read_fits_to_float_bgr(*result.path);
                if (original.empty() || !tile_compile::pi::is_unchanged(run_dir, mark)) throw std::runtime_error(result.file + " is being written");
                live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
                    s.original_fits = original;
                    s.result = s.source = mark;
                    s.kept = nullptr;
                });
            } catch (const std::exception& e) {
                return err_resp("RENDER_FAILED", e.what(), 500);
            }
        }
        auto img = live_store->reset(session_id);
        if (img.empty())
            return live_session_not_found();

        // Reset is a new editing session boundary: the working copy becomes a fresh copy of the immutable source, and
        // the list of steps is empty.
        const auto persistence_error = try_persist_live_session(state, live_store, session_id, true);
        if (!persistence_error) {
            // live_edit.fits is the only canonical reset result: stale derived PNG/JPEG files would make the run preview
            // disagree with it.
            std::error_code ec;
            for (const char* name : {"live_edit.png", "live_edit.jpg", "live_edit.jpeg"})
                std::filesystem::remove(run_dir / "outputs" / name, ec);
        }

        nlohmann::json response = {
            {"can_undo", false},
            {"can_redo", false}
        };
        if (wish->image) {
            response["image_base64"] = mat_to_jpeg_base64(img, 85, wish->edge);
            response["image_mime"] = "image/jpeg";
        }
        if (wish->given) live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            response["image_version"] = tile_compile::web::PreviewCache::etag_of(live_image_key(s));
        });
        add_persistence_status(response, persistence_error);
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // 7. POST /api/pi/live-image-chat/export
    CROW_ROUTE(app, "/api/pi/live-image-chat/export").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string session_id = body->value("session_id", std::string());
        const std::string format = body->value("format", std::string("png"));
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);

        // Only the lock: an export of what is shown stays possible when someone else has gone on with the run.
        const LiveSessionWrite writing(state, live_store, session_id);
        cv::Mat img;
        fs::path run_dir;
        bool found = live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            img = s.current_fits;
            run_dir = s.run_dir;
        });
        if (!found) return live_session_not_found();
        if (img.empty()) return err_resp("INTERNAL", "current image is empty", 500);
        if (!fs::is_directory(run_dir)) return err_resp("NOT_FOUND", "run directory not found", 404);

        const fs::path output_dir = run_dir / "outputs";

        std::string filename = "live_image_export_" + session_id.substr(0, 8);
        std::string ext = (format == "fits") ? ".fits" : ".png";
        fs::path output_path = output_dir / (filename + ext);

        // An export of the same session replaces its earlier one: only by a whole file.
        try {
            if (format == "fits") {
                tile_compile::pi::replace_fits(img, output_path);
            } else {
                // Render float data to an 8-bit sRGB PNG preview.
                std::vector<unsigned char> png;
                if (!cv::imencode(".png", render_float_bgr_to_bgr8(img), png))
                    throw std::runtime_error("PNG encoding failed");
                tile_compile::pi::replace_file(output_path, std::string(png.begin(), png.end()));
            }
        } catch (const std::exception& e) {
            return err_resp("EXPORT_FAILED", e.what(), 500);
        }

        nlohmann::json response = {
            {"ok", true},
            {"path", output_path.string()},
            {"format", format}
        };
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // Persistent timeline presets shared by all runs.
    CROW_ROUTE(app, "/api/pi/live-image-chat/presets").methods("GET"_method)
    ([state](const crow::request&) {
        nlohmann::json items = nlohmann::json::array();
        const auto dir = pi_live_image_presets_dir(state);
        std::error_code ec;
        if (std::filesystem::is_directory(dir, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                if (ec || !entry.is_regular_file() || entry.path().extension() != ".json") continue;
                std::ifstream in(entry.path());
                auto preset = nlohmann::json::parse(in, nullptr, false);
                if (!preset.is_discarded() && preset.is_object()) items.push_back(live_preset_summary(preset));
            }
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.value("name", std::string()) < b.value("name", std::string());
        });
        return json_resp({{"items", items}});
    });

    CROW_ROUTE(app, "/api/pi/live-image-chat/presets/save-as").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto session_id = body->value("session_id", std::string());
        const auto name = body->value("name", std::string());
        const auto id = sanitize_live_preset_id(name);
        if (session_id.empty() || name.empty() || id.empty()) return err_resp("BAD_REQUEST", "session_id and a valid name are required", 400);
        if (read_live_preset(state, id).is_object()) return err_resp("CONFLICT", "Preset already exists", 409);
        nlohmann::json operations, timeline;
        bool found = live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            operations = s.operation_history;
            timeline = s.edit_history;
        });
        if (!found) return live_session_not_found();
        auto now = utc_now_iso();
        nlohmann::json preset = {{"schema_version", "pi.live-image-preset.v1"}, {"id", id}, {"name", name},
                                 {"operations", operations.is_array() ? operations : nlohmann::json::array()},
                                 {"edit_history", timeline.is_array() ? timeline : nlohmann::json::array()},
                                 {"created_at", now}, {"updated_at", now}};
        try { write_live_preset(state, preset); }
        catch (const std::exception& e) { return err_resp("SAVE_FAILED", e.what(), 500); }
        return json_resp({{"ok", true}, {"preset", live_preset_summary(preset)}});
    });

    CROW_ROUTE(app, "/api/pi/live-image-chat/presets/save").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto session_id = body->value("session_id", std::string());
        const auto id = body->value("preset_id", std::string());
        auto preset = read_live_preset(state, id);
        if (session_id.empty() || id.empty()) return err_resp("BAD_REQUEST", "session_id and preset_id are required", 400);
        if (!preset.is_object()) return err_resp("PRESET_NOT_FOUND", "preset not found", 404);
        nlohmann::json operations, timeline;
        if (!live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            operations = s.operation_history; timeline = s.edit_history;
        })) return live_session_not_found();
        preset["operations"] = operations.is_array() ? operations : nlohmann::json::array();
        preset["edit_history"] = timeline.is_array() ? timeline : nlohmann::json::array();
        preset["updated_at"] = utc_now_iso();
        try { write_live_preset(state, preset); }
        catch (const std::exception& e) { return err_resp("SAVE_FAILED", e.what(), 500); }
        return json_resp({{"ok", true}, {"preset", live_preset_summary(preset)}});
    });

    CROW_ROUTE(app, "/api/pi/live-image-chat/presets/apply").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const auto wish = preview_wish(*body);
        if (!wish) return bad_wish();
        const auto session_id = body->value("session_id", std::string());
        const auto id = body->value("preset_id", std::string());
        if (session_id.empty() || id.empty()) return err_resp("BAD_REQUEST", "session_id and preset_id are required", 400);
        const LiveSessionWrite writing(state, live_store, session_id);
        if (auto refusal = writing.refusal()) return std::move(*refusal);
        auto preset = read_live_preset(state, id);
        if (!preset.is_object()) return err_resp("PRESET_NOT_FOUND", "preset not found", 404);
        auto result = live_store->apply_preset(session_id, preset.value("operations", nlohmann::json::array()));
        if (!result.success) return err_resp("PRESET_FAILED", result.error, 400);
        append_live_assistant_chat(live_store, session_id, "Preset angewendet: " + preset.value("name", id),
                                   "liveImage.summary.presetApplied", {{"name", preset.value("name", id)}},
                                   preset.value("operations", nlohmann::json::array()));
        const auto snapshot = live_image_state_snapshot(live_store, session_id, *wish);
        nlohmann::json response = {
            {"ok", true},
            {"preset", live_preset_summary(preset)}
        };
        add_live_image_state(response, snapshot);
        add_persistence_status(response, try_persist_live_session(state, live_store, session_id, true));
        add_source_warning(response, live_store, session_id);
        return json_resp(response);
    });

    // The earlier working copies the editor kept: listed, and deleted one by one when a person says so.
    CROW_ROUTE(app, "/api/pi/live-image-chat/old-copies").methods("GET"_method)
    ([state, live_store](const crow::request& req) {
        const char* run_id = req.url_params.get("run_id");
        const char* hint = req.url_params.get("run_dir");
        if (!run_id || !*run_id) return err_resp("BAD_REQUEST", "run_id is required", 400);
        fs::path run_dir;
        if (auto err = resolve_hinted_run_dir(state, run_id, hint ? hint : "", run_dir)) return std::move(*err);
        std::error_code ec;
        if (const auto canonical = fs::weakly_canonical(run_dir, ec); !ec) run_dir = canonical;
        return json_resp({{"old_copies", old_live_copies(state, live_store, run_id, run_dir)}});
    });

    CROW_ROUTE(app, "/api/pi/live-image-chat/old-copies/delete").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        const auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string run_id = text_at(*body, "run_id"), file = text_at(*body, "file");
        if (run_id.empty() || file.empty()) return err_resp("BAD_REQUEST", "run_id and file are required", 400);
        fs::path run_dir;
        if (auto err = resolve_hinted_run_dir(state, run_id, text_at(*body, "run_dir"), run_dir)) return std::move(*err);
        std::error_code ec;
        if (const auto canonical = fs::weakly_canonical(run_dir, ec); !ec) run_dir = canonical;
        const auto lock = lock_live_edit(state, run_id, run_dir);
        // Only what is in the list, by its whole name.
        for (const auto& one : old_live_copies(state, live_store, run_id, run_dir)) {
            if (one["file"] != file) continue;
            if (one["in_use"] == true)
                return err_resp("OLD_COPY_IN_USE", "The steps of this run are made on this copy", 409, {{"file", file}});
            if (!fs::remove(run_dir / fs::path(file), ec) || ec) return err_resp("DELETE_FAILED", ec ? ec.message() : "It is gone already", 500);
            return json_resp({{"ok", true}, {"old_copies", old_live_copies(state, live_store, run_id, run_dir)}});
        }
        return err_resp("NOT_FOUND", "No earlier copy of this name", 404);
    });

    // 8. GET /api/pi/live-image-chat/history
    CROW_ROUTE(app, "/api/pi/live-image-chat/history").methods("GET"_method)
    ([state](const crow::request& req) {
        const std::string run_id = req.url_params.get("run_id") ? std::string(req.url_params.get("run_id")) : "";
        if (run_id.empty()) return err_resp("BAD_REQUEST", "run_id is required", 400);

        return json_resp(read_pi_live_image_chat_history(state, run_id));
    });

    // GET /api/pi/live-image-chat/state: what a session holds, without the image. The KI write
    // tools read the step count from here (docs/api/ki_mcp_contract_de.md, 4.5 and 6.1).
    // With image=1 the preview comes along: the Live Editor reloads it after the KI worked on
    // the session.
    CROW_ROUTE(app, "/api/pi/live-image-chat/state").methods("GET"_method)
    ([live_store](const crow::request& req) {
        const std::string session_id = req.url_params.get("session_id") ? std::string(req.url_params.get("session_id")) : "";
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);
        if (!live_session_exists(live_store, session_id)) return live_session_not_found();
        const char* image_param = req.url_params.get("image");
        const bool with_image = image_param && std::string(image_param) == "1";
        const auto edge = tile_compile::web::preview_step_of(req);
        if (!edge) return bad_wish();
        const auto snapshot = live_image_state_snapshot(live_store, session_id, {with_image, *edge, image_param || *edge > 0});
        const nlohmann::json operations = live_store->get_operation_history(session_id);
        std::string result_file;
        bool kept = false;
        live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) { result_file = s.result.file; kept = s.kept.is_object(); });
        nlohmann::json resp = {{"session_id", session_id},
                          {"result_file", result_file},
                          {"kept_copy", kept},
                          {"source_changed", is_live_source_changed(live_store, session_id)},
                          {"operation_count", operations.is_array() ? operations.size() : 0},
                          {"operations", operations},
                          {"can_undo", snapshot.can_undo}, {"can_redo", snapshot.can_redo},
                          {"next_undo", snapshot.next_undo}, {"next_redo", snapshot.next_redo},
                          {"image_width", snapshot.width}, {"image_height", snapshot.height}};
        if (!snapshot.image_version.empty()) resp["image_version"] = snapshot.image_version;
        if (with_image) {
            resp["image_base64"] = snapshot.image_base64;
            resp["image_mime"] = "image/jpeg";
        }
        return json_resp(resp);
    });

    // The picture alone, as a file: the browser keeps it, and after an undo it is there already.
    CROW_ROUTE(app, "/api/pi/live-image-chat/image").methods("GET"_method)
    ([state, live_store](const crow::request& req) {
        const std::string session_id = req.url_params.get("session_id") ? std::string(req.url_params.get("session_id")) : "";
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);
        const auto edge = tile_compile::web::preview_step_of(req);
        if (!edge) return bad_wish();
        cv::Mat picture;
        fs::path run_dir;
        std::string key;
        const bool found = live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            picture = s.current_fits;
            run_dir = s.run_dir;
            key = live_image_key(s);
        });
        if (!found) return live_session_not_found();
        if (picture.empty()) return err_resp("INTERNAL", "current image is empty", 500);
        // Without edge the whole picture; its ETag is the image_version of the other answers.
        if (*edge > 0) key += "\n" + std::to_string(*edge);
        try {
            return state->previews->respond(req, run_dir, key, false, [&] {
                const cv::Mat small = tile_compile::web::shrink_to(picture, *edge);
                auto image = tile_compile::web::make_preview_image(small.depth() == CV_32F ? render_float_bgr_to_bgr8(small) : small, 0);
                image.about["full_width"] = picture.cols;
                image.about["full_height"] = picture.rows;
                return image;
            });
        } catch (const std::exception& e) {
            return err_resp("RENDER_FAILED", e.what(), 500);
        }
    });

    // 9. POST /api/pi/live-image-chat/close
    CROW_ROUTE(app, "/api/pi/live-image-chat/close").methods("POST"_method)
    ([state, live_store](const crow::request& req) {
        auto body = parse_body(req);
        if (!body) return err_resp("BAD_REQUEST", "Invalid JSON", 400);
        const std::string session_id = body->value("session_id", std::string());
        if (session_id.empty()) return err_resp("BAD_REQUEST", "session_id is required", 400);

        const LiveSessionWrite writing(state, live_store, session_id);
        if (!writing.found()) return json_resp({{"ok", true}});
        if (writing.outdated()) {
            // What another editor saved since stays. Only steps that could never be saved are lost by this: not unasked.
            bool unsaved = false;
            live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) { unsaved = s.copy_outdated; });
            if (unsaved && !body->value("discard", false)) {
                return err_resp("LIVE_SESSION_OUTDATED",
                                "Another editor has changed the working copy of this run, and the last steps of this one were never saved", 409,
                                {{"unsaved", true}});
            }
            live_store->close(session_id);
            return json_resp({{"ok", true}, {"outdated", true}});
        }

        // Do not discard the in-memory session if durable persistence failed.
        if (const auto error = try_persist_live_session(state, live_store, session_id)) {
            return err_resp(error->code, error->message, 500);
        }

        // Schritt 4 (docs/PI/pi_local_learning_plan_de.md, Abschnitt 0.4/7): recorded ONLY here, at
        // true session close — not from try_persist_live_session()'s other call sites (undo/redo/
        // adjust), which persist a durable copy defensively on every step but are not "the session
        // ended". Read while the session is still alive; close() below erases it.
        std::string run_id;
        cv::Mat original_fits;
        std::vector<nlohmann::json> final_undo_stack;
        nlohmann::json edit_history = nlohmann::json::array();
        live_store->with_session(session_id, [&](tile_compile::pi::LiveImageSession& s) {
            run_id = s.run_id;
            original_fits = s.original_fits;
            final_undo_stack.assign(s.operation_history.begin(), s.operation_history.end());
            edit_history = s.edit_history;
        });
        tile_compile::pi::record_live_edit_session_outcome(
            state, run_id, original_fits, final_undo_stack, edit_history);

        live_store->close(session_id);
        return json_resp({{"ok", true}});
    });
}
