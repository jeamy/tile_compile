// A queue of filters from one shared folder of lights, end to end with the stand-in runner: each filter runs under
// "<queue>/<filter>" in its own directory below the queue's, is given its files alone, and is listed by that id.
#include "backend_test_harness.hpp"

#include <algorithm>
#include <cstdio>

namespace {

std::string base64url(const std::string& text) {
    static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string out;
    unsigned value = 0;
    int bits = -6;
    for (unsigned char c : text) {
        value = (value << 8) | c;
        bits += 8;
        for (; bits >= 0; bits -= 6) out.push_back(table[(value >> bits) & 0x3F]);
    }
    if (bits > -6) out.push_back(table[((value << 8) >> (bits + 8)) & 0x3F]);
    return "b64_" + out;
}

bool has_feature(const nlohmann::json& constants) {
    const auto features = constants.value("features", nlohmann::json::array());
    return std::find(features.begin(), features.end(), "nested_run_id") != features.end();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.set_env("FAKE_TILE_COMPILE_RUNNER_WRITES", "1");
        harness.start();
        expect_true(has_feature(harness.get_json("/api/app/constants")), "a runner that takes the queue's ids says so");

        for (const char* name : {"a_L_1.fits", "a_L_2.fits", "a_R_1.fits", "a_G_1.fits"})
            harness.make_file(std::string("lights/") + name);
        const std::string lights = (harness.fixture_root() / "lights").string();
        nlohmann::json queue = nlohmann::json::array();
        for (const auto& [filter, pattern] : {std::pair{"L", "*_L_*"}, {"R", "*_R_*"}, {"..", "*_G_*"}})
            queue.push_back({{"filter", filter}, {"input_dir", lights}, {"pattern", pattern}});
        const auto started = harness.post_json(
            "/api/runs/start", {{"run_id", "M1_20260101"}, {"color_mode", "MONO"}, {"queue", queue}});
        expect_equal(started["_http_status"].get<long>(), 202L, "queue start: " + started.dump());
        expect_equal(started["run_id"].get<std::string>(), "M1_20260101/L", "the start names the first run");
        const auto job = harness.wait_for_job(started["job_id"].get<std::string>(), 30.0);
        expect_equal(job["state"].get<std::string>(), "ok", "queue state: " + job.dump());

        // ".." is no directory name: it would have left the queue's directory.
        const std::vector<std::pair<std::string, std::vector<std::string>>> expected = {
            {"M1_20260101/L", {"a_L_1.fits", "a_L_2.fits"}},
            {"M1_20260101/R", {"a_R_1.fits"}},
            {"M1_20260101/item-3", {"a_G_1.fits"}},
        };
        const auto listed = harness.get_json("/api/runs");
        for (const auto& [run_id, files] : expected) {
            const auto run_dir = harness.fixture_root() / "runs" / run_id;
            const auto given = nlohmann::json::parse(slurp_file(run_dir / "given.json"));
            expect_true(given["lights"].get<std::vector<std::string>>() == files, "lights of " + run_id);
            const auto args = given["args"].get<std::vector<std::string>>();
            const auto id = std::find(args.begin(), args.end(), "--run-id");
            expect_true(id != args.end() && *(id + 1) == run_id, "--run-id of " + run_id);
            expect_true(std::any_of(listed["items"].begin(), listed["items"].end(),
                                    [&](const auto& item) { return item.value("run_id", "") == run_id; }),
                        "listed: " + run_id + " in " + listed.dump());
            const auto status = harness.get_json("/api/runs/" + base64url(run_id) + "/status");
            expect_equal(status["_http_status"].get<long>(), 200L, "status of " + run_id);
            expect_equal(status["run_id"].get<std::string>(), run_id, "status id of " + run_id);
        }

        harness.set_env("FAKE_TILE_COMPILE_RUNNER_OLD", "1");
        harness.restart();
        expect_true(!has_feature(harness.get_json("/api/app/constants")), "an older runner beside the backend: not told");
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
