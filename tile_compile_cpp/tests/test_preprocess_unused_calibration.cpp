// A raw stack never drops a calibration that was filled in without a word: the check before the start, the event log and
// the calibration's own record name it. Three made-up frames of 48 x 48 pixels in a temporary folder.
#if __has_include(<catch2/catch_test_macros.hpp>) && !defined(_WIN32)
#include <catch2/catch_test_macros.hpp>

#include "tile_compile/io/fits_io.hpp"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::string slurp(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

void write_frame(const fs::path &path, int seed) {
  tile_compile::Matrix2Df image(48, 48);
  for (int y = 0; y < 48; ++y) {
    for (int x = 0; x < 48; ++x) image(y, x) = 100.0f + static_cast<float>((x * 7 + y * 13 + seed * 5) % 11);
  }
  tile_compile::io::write_fits_float(path, image, tile_compile::io::FitsHeader{});
}

} // namespace

TEST_CASE("a raw stack tells of a calibration it leaves aside", "[preprocess][calibration]") {
  const fs::path dir = fs::temp_directory_path() / ("tc_unused_calibration_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir / "lights");
  for (int i = 0; i < 3; ++i) write_frame(dir / "lights" / ("light_" + std::to_string(i) + ".fits"), i);
  write_frame(dir / "dark.fits", 9);
  write_frame(dir / "lights" / "test_shot.fits", 4); // not of the pattern
  const std::string master = (dir / "dark.fits").string();
  const json config = {
      {"lights_dir", (dir / "lights").string()},
      {"input_mode", "mono"},
      {"lights_pattern", "light_?.fits"},
      {"darks_dir", dir.string()},
      {"calibration", {{"dark_master", master}}},
      {"postprocess", {{"astrometry", false}, {"bge", false}, {"pcc", false}, {"hypermetric_stretch", false}}},
  };
  std::ofstream(dir / "config.json") << config.dump();
  const auto quoted = [](const fs::path &path) { return "'" + path.string() + "'"; };
  const std::string command = quoted(TILE_COMPILE_RUNNER_PATH) + " preprocess --config " + quoted(dir / "config.json") +
                              " --runs-dir " + quoted(dir / "runs") + " --run-id made_up";

  REQUIRE(std::system((command + " --check > " + quoted(dir / "check.json") + " 2> /dev/null").c_str()) == 0);
  const json check = json::parse(slurp(dir / "check.json"), nullptr, false);
  CHECK_FALSE(fs::exists(dir / "runs"));

  // How far such small frames get is not asked here.
  [[maybe_unused]] const int status = std::system((command + " > /dev/null 2>&1").c_str());
  std::istringstream lines(slurp(dir / "runs" / "made_up" / "artifacts" / "preprocess" / "events.jsonl"));
  fs::remove_all(dir);

  REQUIRE(check.is_object());
  REQUIRE(check["path_issues"].size() == 2);
  CHECK(check["path_issues"][0]["key"] == "calibration.dark_master");
  CHECK(check["path_issues"][1]["key"] == "darks_dir");
  for (const auto &issue : check["path_issues"]) CHECK(issue["status"] == "unused");

  bool warned = false;
  json calibration;
  json scan;
  for (std::string line; std::getline(lines, line);) {
    const json event = json::parse(line, nullptr, false);
    if (!event.is_object()) continue;
    if (event.value("type", "") == "warning" && line.find("calibration.dark_master") != std::string::npos) warned = true;
    if (event.value("type", "") == "phase_end" && event.value("phase_name", "") == "CALIBRATION") calibration = event;
    if (event.value("type", "") == "phase_end" && event.contains("lights_dir")) scan = event;
  }
  CHECK(warned);
  INFO(scan.dump());
  CHECK(scan.value("frames_found", 0) == 3); // not the fourth, of another name
  REQUIRE(calibration.is_object());
  CHECK(calibration.value("status", "") == "skipped");
  INFO(calibration.dump());
  REQUIRE(calibration["unused_sources"].size() == 2);
  CHECK(calibration["unused_sources"][0]["path"] == master);
  CHECK(calibration["reason"] == "every configured calibration source is switched off");
}

// The body the raw stack page sends (web_frontend_v3/tests/raw_stack_start.test.mjs checks that it sends just this).
TEST_CASE("every setting of the raw stack page reaches the runner's config", "[preprocess]") {
  const json sent = json::parse(slurp(fs::path(TILE_COMPILE_FRONTEND_TESTS) / "fixtures" / "raw_stack_start.json"));
  const fs::path dir = fs::temp_directory_path() / ("tc_raw_stack_page_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << sent.dump();
  const std::string command = "'" + std::string(TILE_COMPILE_RUNNER_PATH) + "' preprocess --check --config '" +
                              (dir / "config.json").string() + "' --runs-dir '" + dir.string() + "' > '" +
                              (dir / "check.json").string() + "'";
  const int status = std::system(command.c_str());
  const json check = json::parse(slurp(dir / "check.json"), nullptr, false);
  fs::remove_all(dir);
  REQUIRE(status == 0);
  json config = check["effective_config"];
  const json settings = sent.flatten();
  for (const auto &[path, value] : settings.items()) {
    if (path == "/runs_dir" || path == "/run_name") continue; // the backend's: where the run goes
    CAPTURE(path);
    CHECK(config.value(json::json_pointer(path), json("missing")) == value);
  }
}
#endif
