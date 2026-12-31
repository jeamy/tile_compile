#include "tile_compile/astrometry/pcc_white_level.hpp"

#include "tile_compile/core/types.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/cfa_processing.hpp"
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

// A clip shows itself by repetition: the same highest value in lights from the
// whole session, and pixels piled up on it with next to none right below.
constexpr int kLights = 5;
constexpr int kMinLights = 3;
constexpr double kMaxSpread = 0.002;
// On the value: within 0.1 % of it (a raw converter's scaling wavers by a few
// counts); right below: the next 1 %.
constexpr double kOnBand = 0.001;
constexpr double kBelowBand = 0.011;
// On the highest value a converter can give, a few pixels do. Any other value
// has to be a pile no star field has by chance.
struct Pile {
    long long pixels;
    double over_below;
};
constexpr Pile kPileOnLimit{8, 4.0};
constexpr Pile kPileElsewhere{100, 10.0};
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

enum class Recorded { same, gone, changed, not_verifiable };

// Whether the file at the recorded path still is the recorded one. The size
// says little: FITS files of one camera all have the same.
Recorded compare_with_record(const json &entry, bool accept_mtime) {
    if (!entry.is_object() || !entry.contains("path") || !entry["path"].is_string())
        return Recorded::not_verifiable;
    const fs::path path = entry["path"].get<std::string>();
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) return Recorded::gone;
    if (entry.contains("size_bytes") && entry["size_bytes"].is_number()) {
        const auto size = fs::file_size(path, ec);
        if (ec) return Recorded::gone;
        if (size != entry["size_bytes"].get<std::uintmax_t>()) return Recorded::changed;
    }
    if (entry.contains("sha256") && entry["sha256"].is_string()) {
        try {
            return core::sha256_file(path) == entry["sha256"].get<std::string>()
                       ? Recorded::same
                       : Recorded::changed;
        } catch (const std::exception &) {
            return Recorded::gone;
        }
    }
    if (accept_mtime && entry.contains("size_bytes") && entry["size_bytes"].is_number() &&
        entry.contains("mtime_file_clock_ticks") && entry["mtime_file_clock_ticks"].is_number()) {
        const auto mtime = fs::last_write_time(path, ec);
        if (ec) return Recorded::gone;
        return mtime.time_since_epoch().count() ==
                       entry["mtime_file_clock_ticks"].get<fs::file_time_type::rep>()
                   ? Recorded::same
                   : Recorded::changed;
    }
    return Recorded::not_verifiable;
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
    if (entries.size() != 1) throw Unknown{"dark_level_not_recorded"};
    switch (compare_with_record(entries[0], true)) {
    case Recorded::same: break;
    case Recorded::gone: throw Unknown{"dark_master_unavailable"};
    case Recorded::changed: throw Unknown{"dark_master_changed"};
    case Recorded::not_verifiable: throw Unknown{"dark_master_not_verifiable"};
    }
    try {
        out.dark_level = median_of_image(
            io::read_fits_pixels_float(entries[0]["path"].get<std::string>()));
    } catch (const std::exception &) {
        throw Unknown{"dark_master_unavailable"};
    }
    out.dark_source = "dark_master";
}

// Five lights stand for all only when all were taken alike. A header without
// one of these keys says nothing about it; one that has it among others that
// do not is another kind of light.
void check_acquisition(const json &entries) {
    for (const auto &entry : entries) {
        const json acquisition = entry.value("acquisition", json::object());
        if (!acquisition.is_object() || !acquisition.value("header_available", false))
            throw Unknown{"acquisition_not_recorded"};
    }
    const json first = entries[0]["acquisition"];
    for (const char *key : {"INSTRUME", "GAIN", "OFFSET", "exposure_seconds", "BITPIX"}) {
        const json expected = first.value(key, json());
        for (const auto &entry : entries)
            if (entry["acquisition"].value(key, json()) != expected)
                throw Unknown{"mixed_acquisition"};
    }
}

// The highest value of a converter of 10 to 16 bits, also shifted up into a
// wider word (a 12-bit camera that writes 16 bits ends at 65520).
bool is_adu_limit(double value) {
    for (const int word : {10, 12, 14, 16})
        for (int shift = 0; word - shift >= 10; ++shift)
            if (std::abs(value - ((1 << word) - (1 << shift))) < 0.5) return true;
    return false;
}

// One light's highest value in one channel, and how the pixels lie around it.
struct Top {
    double value;
    long long on = 0;
    long long below = 0;
};
using ChannelTops = std::vector<Top>;

// Whether pixels pile up at the tops of those lights that end below `under`.
bool piles_up(const ChannelTops &tops, const Pile &needed,
              double under = std::numeric_limits<double>::infinity()) {
    long long on = 0;
    long long below = 0;
    for (const Top &top : tops) {
        if (!(top.value < under)) continue;
        on += top.on;
        below += top.below;
    }
    return on >= needed.pixels &&
           static_cast<double>(on) >= needed.over_below * static_cast<double>(below);
}

void add_light(const Matrix2Df &light, const std::array<std::array<int, 2>, 2> &channel_at,
               std::array<ChannelTops, 3> &tops) {
    std::array<float, 3> top;
    top.fill(-std::numeric_limits<float>::infinity());
    for (Eigen::Index y = 0; y < light.rows(); ++y)
        for (Eigen::Index x = 0; x < light.cols(); ++x) {
            const float value = light(y, x);
            float &highest = top[static_cast<size_t>(channel_at[y & 1][x & 1])];
            if (std::isfinite(value) && value > highest) highest = value;
        }
    for (size_t c = 0; c < 3; ++c) tops[c].push_back({top[c]});
    for (Eigen::Index y = 0; y < light.rows(); ++y)
        for (Eigen::Index x = 0; x < light.cols(); ++x) {
            const float value = light(y, x);
            const auto c = static_cast<size_t>(channel_at[y & 1][x & 1]);
            if (!std::isfinite(value) || !(top[c] > 0.0f)) continue;
            if (value >= (1.0 - kOnBand) * top[c]) ++tops[c].back().on;
            else if (value >= (1.0 - kBelowBand) * top[c]) ++tops[c].back().below;
        }
}

void find_raw_clip(const fs::path &run_dir, const std::string &bayer_pattern,
                   PccWhiteLevel &out) {
    if (bayer_pattern != "RGGB" && bayer_pattern != "BGGR" && bayer_pattern != "GRBG" &&
        bayer_pattern != "GBRG")
        throw Unknown{"bayer_pattern_not_recorded"};
    int r_row, r_col, b_row, b_col;
    image::bayer_offsets(bayer_pattern, r_row, r_col, b_row, b_col);
    std::array<std::array<int, 2>, 2> channel_at = {{{{1, 1}}, {{1, 1}}}};
    channel_at[static_cast<size_t>(r_row)][static_cast<size_t>(r_col)] = 0;
    channel_at[static_cast<size_t>(b_row)][static_cast<size_t>(b_col)] = 2;

    const json provenance =
        read_json(run_dir / "artifacts" / "run_provenance.json", "raw_lights_not_recorded");
    const json entries = provenance.value("input_manifest", json::object())
                             .value("entries", json::array());
    if (!entries.is_array() || entries.empty()) throw Unknown{"raw_lights_not_recorded"};
    check_acquisition(entries);
    const size_t n = entries.size();
    std::array<ChannelTops, 3> tops;
    size_t last = n;
    for (int k = 0; k < kLights; ++k) {
        const size_t i = static_cast<size_t>(
            std::llround(static_cast<double>(k) * static_cast<double>(n - 1) / (kLights - 1)));
        if (i == last) continue;
        last = i;
        const Recorded recorded = compare_with_record(entries[i], false);
        if (recorded == Recorded::changed) throw Unknown{"raw_lights_changed"};
        if (recorded == Recorded::not_verifiable) throw Unknown{"raw_lights_not_verifiable"};
        if (recorded == Recorded::gone) continue;
        Matrix2Df light;
        try {
            light = io::read_fits_pixels_float(entries[i]["path"].get<std::string>());
        } catch (const std::exception &) {
            continue;
        }
        add_light(light, channel_at, tops);
        ++out.raw_frames;
    }
    if (out.raw_frames < kMinLights) throw Unknown{"raw_lights_unavailable"};

    double limit = 0.0;
    std::array<bool, 3> agree{};
    for (size_t c = 0; c < 3; ++c) {
        std::sort(tops[c].begin(), tops[c].end(),
                  [](const Top &a, const Top &b) { return a.value < b.value; });
        const double level = tops[c][tops[c].size() / 2].value;
        agree[c] = tops[c].back().value - tops[c].front().value <= kMaxSpread * level;
        const bool on_limit = is_adu_limit(level);
        if (!agree[c] || !piles_up(tops[c], on_limit ? kPileOnLimit : kPileElsewhere)) continue;
        out.raw_max[c] = level;
        out.clip_evidence[c] = on_limit ? "adu_limit" : "pile_up";
        if (on_limit) limit = std::max(limit, level);
    }
    for (size_t c = 0; c < 3; ++c) {
        if (out.raw_max[c] > 0.0) continue;
        // Pixels piled up below the converter's end are a clip of this
        // channel's own, if not proven well enough to be taken for one. Even a
        // weak sign of it keeps the converter's end from standing in.
        const double end = limit > 0.0 ? (1.0 - kOnBand) * limit
                                       : std::numeric_limits<double>::infinity();
        if (piles_up(tops[c], kPileOnLimit, end))
            throw Unknown{agree[c] ? "raw_clip_not_proven" : "raw_clip_levels_differ"};
        // The converter ends at one value for all pixels. A channel whose stars
        // do not get there ends there too; no other pile says that.
        if (!(limit > 0.0) || tops[c].back().value > limit)
            throw Unknown{"raw_lights_not_clipped"};
        out.raw_max[c] = limit;
        out.clip_evidence[c] = "shared_adu_limit";
    }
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
void check_frame_scales(const json &norm, double fraction, PccWhiteLevel &out) {
    for (size_t c = 0; c < 3; ++c) {
        const std::string scale_key = std::string("P_") + "rgb"[c];
        const std::string background_key = std::string("B_") + "rgb"[c];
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
            if ((out.level[c] - b) / p * scale + background < fraction * out.level[c]) ++low;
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
        const json norm = read_json(run_dir / "artifacts" / "normalization.json",
                                    "normalization_not_recorded");
        if (norm.value("mode", "") != "OSC") throw Unknown{"color_mode_not_supported"};
        find_raw_clip(run_dir, norm.value("bayer_pattern", ""), out);
        for (size_t c = 0; c < 3; ++c) {
            out.level[c] = out.raw_max[c] - out.dark_level;
            if (!(out.level[c] > 0.0)) throw Unknown{"dark_level_above_clip"};
        }
        check_frame_scales(norm, fraction, out);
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
