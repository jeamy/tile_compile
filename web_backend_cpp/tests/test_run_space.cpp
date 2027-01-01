// What a start would want free, before it: by the runner's own rule (tile_compile/core/run_space.hpp).
#include "backend_test_harness.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>

namespace {
/// A FITS file of `width` x `height` 16-bit pixels: one block of header, then the pixels in blocks of 2880 bytes.
std::string fits(int width, int height) {
    std::string header;
    const auto card = [&](std::string text) { text.resize(80, ' '); header += text; };
    const auto number = [](const std::string& key, int value) {
        std::string digits = std::to_string(value), name = key;
        name.resize(8, ' ');
        return name + "= " + std::string(20 - digits.size(), ' ') + digits;
    };
    card("SIMPLE  =                    T");
    card(number("BITPIX", 16));
    card(number("NAXIS", 2));
    card(number("NAXIS1", width));
    card(number("NAXIS2", height));
    card("END");
    header.resize(2880, ' ');
    const size_t pixels = static_cast<size_t>(width) * height * 2;
    return header + std::string((pixels + 2879) / 2880 * 2880, '\0');
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();
        const auto root = harness.fixture_root();
        const std::string frame = fits(120, 100);  // 24000 bytes of pixels: 9 blocks
        const long size = static_cast<long>(frame.size());
        expect_equal(size, 2880L * 10, "size of a made-up frame");
        for (int n = 0; n < 3; ++n) {
            harness.make_file("lights/Ha_" + std::to_string(n) + ".fit", frame);
            harness.make_file("lights/OIII_" + std::to_string(n) + ".fits", frame);
        }
        harness.make_file("lights/notes.txt", "no light");
        const std::string lights = (root / "lights").string();

        const auto plain = harness.post_json("/api/runs/space", {{"input_dir", lights}, {"config_yaml", "data:\n  color_mode: OSC\n"}});
        expect_equal(plain["_http_status"].get<long>(), 200L, "space status");
        expect_equal(plain["items"][0]["frames"].get<long>(), 6L, "frames");
        expect_equal(plain["items"][0]["input_bytes"].get<long>(), 6 * size, "input bytes");
        expect_equal(plain["items"][0]["required_bytes"].get<long>(), 4 * 6 * size, "four times the lights");
        expect_true(plain["available_bytes"].get<long>() > 0, "free space is told");

        // Calibrated frames are written first, as floats: they are there when the runner looks, and count then.
        const long floats = 6L * 120 * 100 * 4;
        for (const std::string calibration : {"use_dark: true", "sensor_pattern: {enabled: true}"}) {
            const auto told = harness.post_json("/api/runs/space", {{"input_dir", lights}, {"config_yaml", "calibration:\n  " + calibration + "\n"}});
            expect_equal(told["items"][0]["calibrated_bytes"].get<long>(), floats, "calibrated bytes");
            expect_equal(told["items"][0]["required_bytes"].get<long>(), 5 * floats, "with calibration");
        }

        // A queue: each run by itself, what is switched off not at all; the folder is made later.
        const std::string later = (root / "runs" / "not" / "there").string();
        const auto queue = harness.post_json("/api/runs/space", {
            {"runs_dir", later}, {"config_yaml", "data:\n  color_mode: MONO\n"},
            {"queue", {{{"filter", "Ha"}, {"input_dir", lights}, {"pattern", "Ha_*"}},
                       {{"filter", "S"}, {"input_dir", lights}, {"pattern", "S_*"}, {"enabled", false}},
                       {{"filter", "OIII"}, {"input_dir", lights}, {"pattern", "OIII_*"}}}}});
        expect_equal(static_cast<long>(queue["items"].size()), 2L, "queue items");
        expect_equal(queue["items"][1]["required_bytes"].get<long>(), 4 * 3 * size, "one filter's lights");
        expect_equal(queue["runs_dir"].get<std::string>(), later, "runs_dir");
        expect_equal(queue["measured_at"].get<std::string>(), (root / "runs").string(), "nearest folder there is");
        expect_true(!std::filesystem::exists(later), "nothing is written");

        expect_equal(harness.post_json("/api/runs/space", nlohmann::json::object())["_http_status"].get<long>(), 400L, "without lights");
        expect_equal(harness.post_json("/api/runs/space", {{"input_dir", "/proc"}})["_http_status"].get<long>(), 403L, "not allowed");
        const auto features = harness.get_json("/api/app/constants")["api_features"];
        expect_true(std::find(features.begin(), features.end(), "run_space") != features.end(), "run_space in api_features");
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
