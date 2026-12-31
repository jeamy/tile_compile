#include "tile_compile/astrometry/pcc_white_level.hpp"

#include "tile_compile/core/types.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/io/fits_io.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>

namespace fs = std::filesystem;

namespace tile_compile::astrometry {
namespace {

using json = nlohmann::json;

// A clip level shows itself by repetition: the same highest value in lights
// from the whole session, each time on several pixels. The brightest pixel of
// an unsaturated star is neither.
constexpr int kLights = 5;
constexpr int kMinLights = 3;
constexpr int kMinClippedPixels = 8;
constexpr double kMaxSpread = 0.002;
// More frames than this below the threshold: the stack has no single white level.
constexpr double kMaxLowFrames = 0.01;

struct Unknown {
    std::string reason;
};

json read_json(const fs::path &path, const char *reason) {
    std::ifstream in(path);
    json parsed = json::parse(in, nullptr, false);
    if (!in.is_open() || !parsed.is_object()) throw Unknown{reason};
    return parsed;
}

// The calibration as SCAN_INPUT recorded it, not as the config says now: a
// resume may come with another one.
json recorded_calibration(const fs::path &run_dir) {
    std::ifstream in(run_dir / "logs" / "run_events.jsonl");
    std::string line;
    while (std::getline(in, line)) {
        if (line.find("\"calibration\"") == std::string::npos) continue;
        const json event = json::parse(line, nullptr, false);
        if (event.is_object() && event.value("type", "") == "phase_end" &&
            event.contains("calibration") && event["calibration"].is_object())
            return event["calibration"];
    }
    throw Unknown{"calibration_not_recorded"};
}

bool is_unchanged(const json &entry) {
    if (!entry.is_object() || !entry.contains("path") || !entry["path"].is_string() ||
        !entry.contains("size_bytes") || !entry["size_bytes"].is_number())
        return false;
    std::error_code ec;
    const auto size = fs::file_size(entry["path"].get<std::string>(), ec);
    return !ec && size == entry["size_bytes"].get<std::uintmax_t>();
}

double median_of_image(const Matrix2Df &image) {
    std::vector<float> values;
    values.reserve(static_cast<size_t>(image.size()));
    for (Eigen::Index i = 0; i < image.size(); ++i)
        if (std::isfinite(image.data()[i])) values.push_back(image.data()[i]);
    return values.empty() ? std::numeric_limits<double>::quiet_NaN()
                          : static_cast<double>(core::median_of(std::move(values)));
}

void find_dark_level(const json &calibration, PccWhiteLevel &out) {
    if (!calibration.contains("applied") || !calibration["applied"].is_boolean())
        throw Unknown{"calibration_not_recorded"};
    if (!calibration["applied"].get<bool>()) return;
    const json steps = calibration.value("steps", json::object());
    const auto enabled = [&](const char *name) {
        return steps.contains(name) && steps[name].is_object() &&
               steps[name].value("enabled", false);
    };
    // A flat divides: the white level then differs from pixel to pixel.
    if (enabled("flat")) throw Unknown{"flat_field_applied"};
    if (!enabled("dark") && !enabled("bias")) return;

    bool recorded = true;
    double sum = 0.0;
    for (const char *name : {"bias", "dark"}) {
        if (!enabled(name)) continue;
        const json &step = steps[name];
        if (step.contains("median_subtracted") && step["median_subtracted"].is_number())
            sum += step["median_subtracted"].get<double>();
        else
            recorded = false;
    }
    if (recorded) {
        out.dark_level = sum;
        out.dark_source = "calibration_record";
        return;
    }
    // Runs from before the record: an explicit master dark is still there to be
    // read. dark_scale leaves its median as it is.
    if (enabled("bias") || steps["dark"].value("source", "") != "explicit_master")
        throw Unknown{"dark_level_not_recorded"};
    const json entries = steps["dark"].value("input_manifest", json::object())
                             .value("entries", json::array());
    if (entries.size() != 1 || !is_unchanged(entries[0]))
        throw Unknown{"dark_master_unavailable"};
    try {
        out.dark_level = median_of_image(
            io::read_fits_pixels_float(entries[0]["path"].get<std::string>()));
    } catch (const std::exception &) {
        throw Unknown{"dark_master_unavailable"};
    }
    out.dark_source = "dark_master";
}

void find_raw_clip(const fs::path &run_dir, PccWhiteLevel &out) {
    const json provenance =
        read_json(run_dir / "artifacts" / "run_provenance.json", "raw_lights_not_recorded");
    const json entries = provenance.value("input_manifest", json::object())
                             .value("entries", json::array());
    if (!entries.is_array() || entries.empty()) throw Unknown{"raw_lights_not_recorded"};
    const size_t n = entries.size();
    std::vector<double> maxima;
    size_t last = n;
    for (int k = 0; k < kLights; ++k) {
        const size_t i = static_cast<size_t>(
            std::llround(static_cast<double>(k) * static_cast<double>(n - 1) / (kLights - 1)));
        if (i == last) continue;
        last = i;
        if (!is_unchanged(entries[i])) continue;
        Matrix2Df light;
        try {
            light = io::read_fits_pixels_float(entries[i]["path"].get<std::string>());
        } catch (const std::exception &) {
            continue;
        }
        float top = -std::numeric_limits<float>::infinity();
        long long on_top = 0;
        for (Eigen::Index p = 0; p < light.size(); ++p) {
            const float value = light.data()[p];
            if (!std::isfinite(value) || value < top) continue;
            if (value > top) {
                top = value;
                on_top = 0;
            }
            ++on_top;
        }
        if (on_top < kMinClippedPixels || !(top > 0.0f)) throw Unknown{"raw_lights_not_clipped"};
        maxima.push_back(top);
    }
    out.raw_frames = static_cast<int>(maxima.size());
    if (out.raw_frames < kMinLights) throw Unknown{"raw_lights_unavailable"};
    std::sort(maxima.begin(), maxima.end());
    const double level = maxima[maxima.size() / 2];
    if (maxima.back() - maxima.front() > kMaxSpread * level)
        throw Unknown{"raw_clip_levels_differ"};
    out.raw_max = level;
}

double median_finite(const json &values, bool positive) {
    std::vector<float> finite;
    for (const auto &value : values) {
        if (!value.is_number()) continue;
        const float v = value.get<float>();
        if (std::isfinite(v) && (!positive || v > 0.0f)) finite.push_back(v);
    }
    return finite.empty() ? std::numeric_limits<double>::quiet_NaN()
                          : static_cast<double>(core::median_of(std::move(finite)));
}

// The stack is median(P) * mean((frame - B) / P) + median(B). A frame of
// P = 4 median(P), a longer exposure among short ones, clips at a quarter of W
// there: its saturated stars would pass a threshold taken from W.
void check_frame_scales(const fs::path &run_dir, double fraction, PccWhiteLevel &out) {
    const json norm = read_json(run_dir / "artifacts" / "normalization.json",
                                "normalization_not_recorded");
    if (norm.value("mode", "") != "OSC") throw Unknown{"color_mode_not_supported"};
    for (const char *channel : {"r", "g", "b"}) {
        const std::string scale_key = std::string("P_") + channel;
        const std::string background_key = std::string("B_") + channel;
        if (!norm.contains(scale_key) || !norm.contains(background_key) ||
            !norm[scale_key].is_array() || !norm[background_key].is_array() ||
            norm[scale_key].size() != norm[background_key].size())
            throw Unknown{"normalization_not_recorded"};
        const json &scales = norm[scale_key];
        const json &backgrounds = norm[background_key];
        const double scale = median_finite(scales, true);
        const double background = median_finite(backgrounds, false);
        if (!std::isfinite(scale) || !std::isfinite(background))
            throw Unknown{"normalization_not_recorded"};
        size_t frames = 0;
        size_t low = 0;
        for (size_t i = 0; i < scales.size(); ++i) {
            if (!scales[i].is_number() || !backgrounds[i].is_number()) continue;
            const double p = scales[i].get<double>();
            const double b = backgrounds[i].get<double>();
            if (!std::isfinite(p) || !(p > 0.0) || !std::isfinite(b)) continue;
            ++frames;
            if ((out.level - b) / p * scale + background < fraction * out.level) ++low;
        }
        if (frames == 0) throw Unknown{"normalization_not_recorded"};
        out.low_frame_fraction = std::max(
            out.low_frame_fraction, static_cast<double>(low) / static_cast<double>(frames));
    }
    if (out.low_frame_fraction > kMaxLowFrames) throw Unknown{"mixed_frame_scales"};
}

} // namespace

PccWhiteLevel resolve_pcc_white_level(const fs::path &run_dir, double fraction) {
    PccWhiteLevel out;
    try {
        find_dark_level(recorded_calibration(run_dir), out);
        if (!std::isfinite(out.dark_level)) throw Unknown{"dark_level_not_recorded"};
        find_raw_clip(run_dir, out);
        out.level = out.raw_max - out.dark_level;
        if (!(out.level > 0.0)) throw Unknown{"dark_level_above_clip"};
        check_frame_scales(run_dir, fraction, out);
        out.known = true;
    } catch (const Unknown &unknown) {
        out.reason = unknown.reason;
    } catch (const nlohmann::json::exception &) {
        out.reason = "run_record_unreadable";
    }
    return out;
}

double removed_background_level(const Matrix2Df &before, const Matrix2Df &after,
                                const std::vector<uint8_t> *mask) {
    constexpr size_t kMinPixels = 100;
    const double unknown = std::numeric_limits<double>::quiet_NaN();
    if (before.rows() != after.rows() || before.cols() != after.cols()) return unknown;
    const size_t n = static_cast<size_t>(before.size());
    const bool use_mask = mask != nullptr && mask->size() == n;
    std::vector<float> removed;
    removed.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (use_mask && (*mask)[i] == 0) continue;
        const float delta = before.data()[i] - after.data()[i];
        if (std::isfinite(delta)) removed.push_back(delta);
    }
    if (removed.size() < kMinPixels) return unknown;
    const auto at = removed.begin() +
                    static_cast<std::ptrdiff_t>(0.95 * static_cast<double>(removed.size() - 1));
    std::nth_element(removed.begin(), at, removed.end());
    return std::max(0.0, static_cast<double>(*at));
}

} // namespace tile_compile::astrometry
