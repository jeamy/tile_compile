#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "tile_compile/astrometry/pcc_white_level.hpp"
#include "tile_compile/astrometry/photometric_color_cal.hpp"
#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/io/fits_io.hpp"

#include "../apps/runner_shared.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <vector>

namespace fs = std::filesystem;
namespace astro = tile_compile::astrometry;
using nlohmann::json;
using tile_compile::Matrix2Df;

namespace {

constexpr int kSize = 400;

// 49 stars on a faint sky, brighter from one to the next: the peaks of the
// green channel run from 30 to 3900.
struct Field {
  Matrix2Df R = Matrix2Df(kSize, kSize);
  Matrix2Df G = Matrix2Df(kSize, kSize);
  Matrix2Df B = Matrix2Df(kSize, kSize);
  std::vector<astro::GaiaStar> stars;
  std::vector<double> peaks;
  astro::WCS wcs;

  Field() {
    wcs.crpix1 = wcs.crpix2 = kSize / 2;
    wcs.crval1 = 170.0;
    wcs.crval2 = 13.0;
    wcs.cd1_1 = -1.0 / 3600.0;
    wcs.cd2_2 = 1.0 / 3600.0;
    wcs.naxis1 = wcs.naxis2 = kSize;
    for (int y = 0; y < kSize; ++y)
      for (int x = 0; x < kSize; ++x) {
        const float noise = 0.05f * static_cast<float>((7 * x + 13 * y) % 11 - 5);
        R(y, x) = 9.0f + noise;
        G(y, x) = 10.0f - noise;
        B(y, x) = 8.0f + 0.5f * noise;
      }
    for (int i = 0; i < 49; ++i) {
      const int cx = 50 + 50 * (i % 7);
      const int cy = 50 + 50 * (i / 7);
      const double peak = 30.0 * std::pow(130.0, i / 48.0);
      const double warm = 0.15 * std::sin(1.7 * i);
      for (int y = cy - 9; y <= cy + 9; ++y)
        for (int x = cx - 9; x <= cx + 9; ++x) {
          const double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
          const double v = peak * std::exp(-r2 / 8.0);
          R(y, x) += static_cast<float>(v * (0.6 + warm));
          G(y, x) += static_cast<float>(v);
          B(y, x) += static_cast<float>(v * (0.5 - warm));
        }
      astro::GaiaStar star{};
      wcs.pixel_to_sky(cx, cy, star.ra, star.dec);
      star.mag = 12.0f;
      star.teff = static_cast<float>(5500.0 - 2500.0 * warm);
      stars.push_back(star);
      peaks.push_back(peak);
    }
  }

  astro::PCCConfig config() const {
    astro::PCCConfig cfg;
    cfg.radii_mode = "fixed";
    cfg.common_valid_mask.assign(static_cast<size_t>(kSize * kSize), 1);
    cfg.common_mask_rows = cfg.common_mask_cols = kSize;
    return cfg;
  }
};

bool same_bits(const Matrix2Df &a, const Matrix2Df &b) {
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         std::memcmp(a.data(), b.data(), sizeof(float) * static_cast<size_t>(a.size())) == 0;
}

struct Out {
  Matrix2Df R, G, B;
  astro::PCCResult result;
};
Out calibrated(const Field &field, const astro::PCCConfig &cfg) {
  Out out{field.R, field.G, field.B, {}};
  out.result = astro::run_pcc(out.R, out.G, out.B, field.wcs, field.stars, cfg);
  return out;
}

// A finished run as far as the white level needs it.
struct Run {
  fs::path dir = fs::temp_directory_path() /
                 ("tc_white_level_" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  json calibration = {{"applied", true},
                      {"steps",
                       {{"bias", {{"enabled", false}}},
                        {"flat", {{"enabled", false}}},
                        {"dark", {{"enabled", true}, {"median_subtracted", 200.0}}}}}};
  json normalization = {{"mode", "OSC"}, {"bayer_pattern", "RGGB"}};
  json acquisition = {{"header_available", true},
                      {"INSTRUME", "Made-up"},
                      {"GAIN", 60.0},
                      {"exposure_seconds", 10.0}};
  /// Changes the recorded lights, or the files themselves, once all is written.
  std::function<void(json &)> then;
  std::vector<float> tops = std::vector<float>(9, 4095.0f);
  int clipped = 20;

  Run() {
    fs::create_directories(dir / "logs");
    fs::create_directories(dir / "artifacts");
    for (const char *c : {"r", "g", "b"}) {
      normalization[std::string("P_") + c] = std::vector<double>(200, 1.0);
      normalization[std::string("B_") + c] = std::vector<double>(200, 12.0);
    }
  }
  ~Run() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  static json entry(const fs::path &path) {
    return {{"path", path.string()},
            {"size_bytes", fs::file_size(path)},
            {"sha256", tile_compile::core::sha256_file(path)}};
  }
  static fs::path image(const fs::path &path, float level, float top, int count) {
    Matrix2Df data = Matrix2Df::Constant(32, 32, level);
    for (int i = 0; i < count; ++i) data.data()[3 * i] = top;
    tile_compile::io::write_fits_float(path, data, {});
    return path;
  }
  astro::PccWhiteLevel resolve(double fraction = 0.70) const {
    json entries = json::array();
    for (size_t i = 0; i < tops.size(); ++i) {
      entries.push_back(
          entry(image(dir / ("light" + std::to_string(i) + ".fit"), 210.0f, tops[i], clipped)));
      entries.back()["acquisition"] = acquisition;
    }
    if (then) then(entries);
    std::ofstream(dir / "artifacts/run_provenance.json")
        << json{{"input_manifest", {{"entries", entries}}}}.dump();
    std::ofstream(dir / "artifacts/normalization.json") << normalization.dump();
    std::ofstream(dir / "logs/run_events.jsonl")
        << json{{"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}}.dump() << "\n"
        << json{{"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"calibration", calibration}}
               .dump()
        << "\n";
    return astro::resolve_pcc_white_level(dir, fraction);
  }
};

} // namespace

TEST_CASE("PCC saturation rule: the default is the percentile rule, bit for bit") {
  const Field field;
  const auto base = calibrated(field, field.config());
  REQUIRE(base.result.success);
  CHECK(base.result.saturation.rule == "percentile");
  CHECK(base.result.saturation.fallback_reason.empty());
  CHECK(base.result.saturation.stars_rejected > 5);

  // Through the run's config as well: nothing there switches the rule on.
  const auto mapped = tile_compile::runner::to_astrometry_pcc_config(tile_compile::config::PCCConfig{});
  CHECK(mapped.saturation_rule == "percentile");

  // A white level alone changes nothing either.
  auto known = field.config();
  known.saturation_white_level = {{3895.0, 3895.0, 3895.0}};
  const auto unasked = calibrated(field, known);
  CHECK(same_bits(base.R, unasked.R));
  CHECK(same_bits(base.G, unasked.G));
  CHECK(same_bits(base.B, unasked.B));
}

TEST_CASE("PCC saturation rule: an unproven white level keeps the percentile rule and says so") {
  const Field field;
  const auto base = calibrated(field, field.config());
  for (const std::array<double, 3> white :
       {std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{3895.0, 0.0, 3895.0},
        std::array<double, 3>{3895.0, std::nan(""), 3895.0}}) {
    auto cfg = field.config();
    cfg.saturation_rule = "white_level";
    cfg.saturation_white_level = white;
    cfg.saturation_unproven = "raw_lights_unavailable";
    const auto out = calibrated(field, cfg);
    CHECK(out.result.saturation.rule == "percentile");
    CHECK(out.result.saturation.fallback_reason == "raw_lights_unavailable");
    CHECK(out.result.saturation.stars_rejected == base.result.saturation.stars_rejected);
    CHECK(same_bits(base.R, out.R));
    CHECK(same_bits(base.G, out.G));
    CHECK(same_bits(base.B, out.B));
  }
}

TEST_CASE("PCC saturation rule: white_level rejects by the share of the white level in any channel") {
  const Field field;
  auto cfg = field.config();
  cfg.saturation_rule = "white_level";
  cfg.saturation_white_level = {{3895.0, 3895.0, 3895.0}};
  const auto expected = [&](double threshold) {
    int n = 0;
    for (size_t i = 0; i < field.stars.size(); ++i) {
      const int cx = 50 + 50 * (static_cast<int>(i) % 7);
      const int cy = 50 + 50 * (static_cast<int>(i) / 7);
      if (field.R(cy, cx) >= threshold || field.G(cy, cx) >= threshold ||
          field.B(cy, cx) >= threshold)
        ++n;
    }
    return n;
  };
  for (const double fraction : {0.30, 0.70, 0.95}) {
    cfg.saturation_white_fraction = fraction;
    astro::SaturationGuard guard;
    const auto stars =
        astro::measure_stars(field.R, field.G, field.B, field.wcs, field.stars, cfg, &guard);
    CHECK(guard.rule == "white_level");
    CHECK(guard.fallback_reason.empty());
    CHECK(guard.threshold[1] == Catch::Approx(fraction * 3895.0));
    CHECK(guard.stars_rejected == expected(fraction * 3895.0));
    CHECK(guard.stars_rejected > 0);
    CHECK(stars.size() + static_cast<size_t>(guard.stars_rejected) == field.stars.size());
  }
  // One channel is enough: red clips lower than the others here.
  cfg.saturation_white_fraction = 0.70;
  cfg.saturation_white_level = {{1000.0, 3895.0, 3895.0}};
  astro::SaturationGuard guard;
  (void)astro::measure_stars(field.R, field.G, field.B, field.wcs, field.stars, cfg, &guard);
  CHECK(guard.stars_rejected > expected(0.70 * 3895.0));

  const json told = tile_compile::runner::pcc_saturation_json(cfg, guard, nullptr);
  CHECK(told["rule"] == "white_level");
  CHECK(told["white_level"][0] == 1000.0);
  CHECK(told["stars_rejected"] == guard.stars_rejected);
}

TEST_CASE("PCC white level: raw clip level less the recorded calibration level") {
  Run run;
  const auto white = run.resolve();
  CHECK(white.reason == "");
  REQUIRE(white.known);
  CHECK(white.raw_max == std::array<double, 3>{4095.0, 4095.0, 4095.0});
  CHECK(white.clip_evidence[0] == "adu_limit");
  CHECK(white.raw_frames == 5);
  CHECK(white.dark_level == 200.0);
  CHECK(white.dark_source == "calibration_record");
  CHECK(white.level == std::array<double, 3>{3895.0, 3895.0, 3895.0});

  // Bias and dark are both taken off.
  run.calibration["steps"]["bias"] = {{"enabled", true}, {"median_subtracted", 150.0}};
  CHECK(run.resolve().level[1] == 3745.0);

  run.calibration = {{"requested", false}, {"applied", false}};
  const auto plain = run.resolve();
  REQUIRE(plain.known);
  CHECK(plain.level[1] == 4095.0);
  CHECK(plain.dark_source == "none");
}

TEST_CASE("PCC white level: a run from before the record is told by its unchanged master dark") {
  Run run;
  const auto dark = Run::image(run.dir / "dark.fit", 198.0f, 4000.0f, 4);
  json &step = run.calibration["steps"]["dark"];
  step = {{"enabled", true},
          {"source", "explicit_master"},
          {"input_manifest", {{"entries", json::array({Run::entry(dark)})}}}};
  const auto white = run.resolve();
  REQUIRE(white.known);
  CHECK(white.level[1] == 3897.0);
  CHECK(white.dark_source == "dark_master");

  // Another dark in its place, of the same size: by the checksum, and in a
  // record without one by the time it was written.
  json &recorded = step["input_manifest"]["entries"][0];
  const auto written = fs::last_write_time(dark);
  const auto replace = [&] {
    const auto size = fs::file_size(dark);
    fs::remove(dark);
    Run::image(dark, 1200.0f, 4000.0f, 4);
    REQUIRE(fs::file_size(dark) == size);
  };
  replace();
  fs::last_write_time(dark, written);
  CHECK(run.resolve().reason == "dark_master_changed");

  recorded.erase("sha256");
  CHECK(run.resolve().reason == "dark_master_not_verifiable");
  recorded["mtime_file_clock_ticks"] = written.time_since_epoch().count();
  CHECK(run.resolve().known);
  fs::last_write_time(dark, written + std::chrono::hours(1));
  CHECK(run.resolve().reason == "dark_master_changed");
  fs::remove(dark);
  CHECK(run.resolve().reason == "dark_master_unavailable");
  step["source"] = "directory_average";
  CHECK(run.resolve().reason == "dark_level_not_recorded");
}

TEST_CASE("PCC white level: nothing is guessed where the evidence ends") {
  Run run;
  const auto unknown = [&](const std::string &reason) {
    const auto white = run.resolve();
    CHECK_FALSE(white.known);
    CHECK(white.reason == reason);
  };
  SECTION("lights without a clip: their brightest pixels stand alone") {
    run.clipped = 2;
    unknown("raw_lights_not_clipped");
  }
  SECTION("lights that clip at different levels") {
    run.tops[4] = 3000.0f;
    unknown("raw_clip_levels_differ");
  }
  SECTION("lights replaced by others of the same size") {
    run.then = [&](json &entries) {
      const fs::path light = entries[4]["path"].get<std::string>();
      fs::remove(light);
      Run::image(light, 210.0f, 65535.0f, 20);
      REQUIRE(fs::file_size(light) == entries[4]["size_bytes"].get<std::uintmax_t>());
    };
    unknown("raw_lights_changed");
  }
  SECTION("lights nobody can compare with the record") {
    run.then = [](json &entries) { entries[4].erase("sha256"); };
    unknown("raw_lights_not_verifiable");
  }
  SECTION("a light taken otherwise, also one that is not read") {
    const auto [key, value] = GENERATE(table<std::string, json>(
        {{"GAIN", 80.0}, {"INSTRUME", "Other"}, {"exposure_seconds", 15.0}, {"BITPIX", 16}, {"GAIN", nullptr}}));
    run.then = [&](json &entries) { entries[3]["acquisition"][key] = value; };
    unknown("mixed_acquisition");
  }
  SECTION("how the lights were taken is not recorded") {
    run.acquisition = json::object();
    unknown("acquisition_not_recorded");
  }
  SECTION("a few equal pixels far from any converter's end are no clip") {
    run.tops.assign(9, 900.0f);
    run.clipped = 8;
    unknown("raw_clip_not_proven");
  }
  SECTION("a star field that ends by chance on the converter's highest value") {
    run.then = [&](json &entries) {
      for (json &entry : entries) {
        const fs::path light = entry["path"].get<std::string>();
        Matrix2Df data = Matrix2Df::Constant(32, 32, 210.0f);
        for (int i = 0; i < 300; ++i) data.data()[i] = 4095.0f - 0.14f * static_cast<float>(i);
        tile_compile::io::write_fits_float(light, data, {});
        entry["sha256"] = tile_compile::core::sha256_file(light);
      }
    };
    unknown("raw_lights_not_clipped");
  }
  SECTION("a pattern that is not recorded") {
    run.normalization.erase("bayer_pattern");
    unknown("bayer_pattern_not_recorded");
  }
  SECTION("a level that wavers by one count is one level") {
    run.clipped = 200;
    run.tops = {15306.0f, 15307.0f, 15307.0f, 15306.0f, 15306.0f,
                15307.0f, 15307.0f, 15306.0f, 15306.0f};
    CHECK(run.resolve().known);
  }
  SECTION("too few lights") {
    run.tops.resize(2);
    unknown("raw_lights_unavailable");
  }
  SECTION("a flat makes the level differ from pixel to pixel") {
    run.calibration["steps"]["flat"]["enabled"] = true;
    unknown("flat_field_applied");
  }
  SECTION("calibration not recorded") {
    run.calibration = nullptr;
    unknown("calibration_not_recorded");
  }
  SECTION("another colour mode") {
    run.normalization["mode"] = "MONO";
    unknown("color_mode_not_supported");
  }
  SECTION("long exposures among short ones clip lower in the stack") {
    // Most frames at scale 1, a tenth at 8: saturated at an eighth of W there.
    for (int i = 0; i < 20; ++i) run.normalization["P_g"][i] = 8.0;
    unknown("mixed_frame_scales");
  }
  SECTION("dim frames only raise the level") {
    for (int i = 0; i < 20; ++i) run.normalization["P_g"][i] = 0.2;
    CHECK(run.resolve().known);
  }
}

TEST_CASE("PCC white level: each colour channel has its own") {
  Run run;
  // RGGB: red ends at `red`, blue at `blue`, on `count` pixels each.
  float red = 0.0f, blue = 0.0f;
  int count = 0;
  run.then = [&](json &entries) {
    for (json &entry : entries) {
      const fs::path light = entry["path"].get<std::string>();
      Matrix2Df data = Matrix2Df::Constant(32, 32, 210.0f);
      for (int i = 0; i < 64; ++i) data(2 * (i / 16), 2 * (i % 16) + 1) = 16383.0f;
      for (int i = 0; i < count; ++i) {
        data(2 * (i / 16), 2 * (i % 16)) = red;
        data(2 * (i / 16) + 1, 2 * (i % 16) + 1) = blue;
      }
      tile_compile::io::write_fits_float(light, data, {});
      entry["sha256"] = tile_compile::core::sha256_file(light);
    }
  };
  SECTION("a channel that clips lower is taken at its own level") {
    red = 13000.0f, blue = 16383.0f, count = 40;
    const auto white = run.resolve();
    REQUIRE(white.known);
    CHECK(white.level == std::array<double, 3>{12800.0, 16183.0, 16183.0});
    CHECK(white.clip_evidence == std::array<std::string, 3>{"pile_up", "adu_limit", "adu_limit"});
  }
  SECTION("a channel with a weak clip of its own does not take the converter's end") {
    red = 10000.0f, blue = 16383.0f, count = 15; // 75 pixels in five lights
    const auto white = run.resolve();
    CHECK_FALSE(white.known);
    CHECK(white.reason == "raw_clip_not_proven");
  }
  SECTION("a channel that clips differently from light to light does not take it either") {
    blue = 16383.0f, count = 40;
    const auto write = run.then;
    run.then = [&, write](json &entries) {
      for (size_t i = 0; i < entries.size(); ++i) {
        red = i % 4 == 0 ? 8000.0f : 9000.0f;
        json one = json::array({entries[i]});
        write(one);
        entries[i] = one[0];
      }
    };
    const auto white = run.resolve();
    CHECK_FALSE(white.known);
    CHECK(white.reason == "raw_clip_levels_differ");
  }
  SECTION("a channel that gets there in some lights only does") {
    blue = 16383.0f, count = 1;
    const auto write = run.then;
    run.then = [&, write](json &entries) {
      for (size_t i = 0; i < entries.size(); ++i) {
        red = i % 4 == 0 ? 16383.0f : 12000.0f;
        json one = json::array({entries[i]});
        write(one);
        entries[i] = one[0];
      }
    };
    const auto white = run.resolve();
    REQUIRE(white.known);
    CHECK(white.level[0] == 16183.0);
  }
  SECTION("a channel that does not get there ends where the converter ends") {
    red = 9000.0f, blue = 5000.0f, count = 1;
    const auto white = run.resolve();
    REQUIRE(white.known);
    CHECK(white.level[0] == 16183.0);
    CHECK(white.clip_evidence[0] == "shared_adu_limit");
  }
}

TEST_CASE("PCC white level: background taken off by BGE is measured, never below 0") {
  const Matrix2Df before = Matrix2Df::Constant(20, 20, 1500.0f);
  Matrix2Df after = Matrix2Df::Constant(20, 20, 100.0f);
  CHECK(astro::removed_background_level(before, after, nullptr) == Catch::Approx(1400.0));
  CHECK(astro::removed_background_level(after, before, nullptr) == 0.0);
  std::vector<uint8_t> mask(400, 0);
  CHECK(std::isnan(astro::removed_background_level(before, after, &mask)));
  after = Matrix2Df::Zero(5, 5);
  CHECK(std::isnan(astro::removed_background_level(before, after, nullptr)));
}

TEST_CASE("pcc.saturation_rule and its fraction are read, written and held to their limits") {
  using tile_compile::config::Config;
  const auto defaults = Config::from_yaml_text("{}");
  CHECK(defaults.pcc.saturation_rule == "percentile");
  CHECK(defaults.pcc.saturation_white_fraction == 0.70f);

  auto cfg = Config::from_yaml_text(
      "pcc:\n  saturation_rule: white_level\n  saturation_white_fraction: 0.5\n");
  CHECK_NOTHROW(cfg.validate());
  const auto node = cfg.to_yaml();
  CHECK(node["pcc"]["saturation_rule"].as<std::string>() == "white_level");
  CHECK(node["pcc"]["saturation_white_fraction"].as<float>() == 0.5f);
  const auto mapped = tile_compile::runner::to_astrometry_pcc_config(cfg.pcc);
  CHECK(mapped.saturation_rule == "white_level");
  CHECK(mapped.saturation_white_fraction == 0.5);

  for (const float good : {0.30f, 0.95f}) {
    cfg.pcc.saturation_white_fraction = good;
    CHECK_NOTHROW(cfg.validate());
  }
  for (const float bad : {0.29f, 0.96f, std::nanf("")}) {
    cfg.pcc.saturation_white_fraction = bad;
    CHECK_THROWS(cfg.validate());
  }
  cfg.pcc.saturation_white_fraction = 0.70f;
  cfg.pcc.saturation_rule = "auto";
  CHECK_THROWS(cfg.validate());
}
