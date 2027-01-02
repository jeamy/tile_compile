// What a queue must not do: divide several filters by the same flats, write into somebody's run, begin what cannot end,
// or take a switched-off row along. All of it is refused before anything is written.
#include "backend_test_harness.hpp"

#include <yaml-cpp/yaml.h>

#include <cstdio>
#include <filesystem>

namespace fs = std::filesystem;
using nlohmann::json;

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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.set_env("FAKE_TILE_COMPILE_RUNNER_WRITES", "1");
        harness.start();
        const fs::path root = harness.fixture_root();
        for (const char* name : {"lights/a_L_1.fits", "lights/a_R_1.fits", "flats_l/flat_L.fits",
                                 "flats_r/master_R.fits", "flats/f_L_1.fits", "flats/f_R_1.fits"})
            harness.make_file(name);
        const std::string lights = (root / "lights").string();
        const std::string mono = "data:\n  color_mode: MONO\n";
        const std::string flat_config =
            mono + "calibration:\n  use_flat: true\n  flats_dir: " + (root / "flats").string() + "\n";
        const auto row = [&](const char* filter, json more = json::object()) {
            json item = {{"filter", filter}, {"input_dir", lights}, {"pattern", std::string("*_") + filter + "_*"}};
            item.update(more);
            return item;
        };
        const auto start = [&](const std::string& id, const json& queue, const std::string& config,
                               const std::string& runs_dir = "") {
            json body = {{"run_id", id}, {"queue", queue}, {"config_yaml", config}};
            if (!runs_dir.empty()) body["runs_dir"] = runs_dir;
            return harness.post_json("/api/runs/start", body);
        };
        const auto refused = [&](const json& answer, const std::string& code) {
            expect_equal(answer["error"].value("code", ""), code, "refusal: " + answer.dump());
            expect_equal(answer["_http_status"].get<long>(), code == "QUEUE_TARGET_EXISTS" || code == "RUN_TARGET_EXISTS" ? 409L : 400L,
                         "status of " + code + ": " + answer.dump());
        };
        const auto finished = [&](const json& answer) {
            expect_equal(answer["_http_status"].get<long>(), 202L, "start: " + answer.dump());
            const auto job = harness.wait_for_job(answer["job_id"].get<std::string>(), 30.0);
            expect_equal(job["state"].get<std::string>(), "ok", "queue: " + job.dump());
        };
        const auto calibration = [&](const std::string& run) {
            return YAML::LoadFile((root / "runs" / run / "config.yaml").string())["calibration"];
        };
        const fs::path runs = root / "runs";

        // Several filters with flats on, and no flats of their own.
        refused(start("shared", {row("L"), row("R")}, flat_config), "FLAT_PER_FILTER_REQUIRED");
        refused(start("half", {row("L", {{"flats_dir", (root / "flats_l").string()}}), row("R")}, flat_config),
                "FLAT_PER_FILTER_REQUIRED");
        refused(start("both", json::array({row("L", {{"flats_dir", (root / "flats_l").string()},
                                         {"flat_master", (root / "flats_r/master_R.fits").string()}})}),
                      flat_config),
                "FLAT_SPEC_INVALID");
        refused(start("off", json::array({row("L", {{"flat_pattern", "*_L_*"}})}), mono), "FLAT_SPEC_INVALID");
        refused(start("nothing", json::array({row("L", {{"flat_pattern", "*_G_*"}})}), flat_config), "QUEUE_PATTERN_NO_MATCH");
        refused(start("nolight", {row("L"), row("G")}, mono), "QUEUE_PATTERN_NO_MATCH");
        refused(start("twice", {row("L"), row("L"), {{"filter", "L-2"}, {"input_dir", lights}}}, mono),
                "QUEUE_DUPLICATE_ID");
        refused(start("asleep", json::array({row("L", {{"enabled", false}})}), mono), "QUEUE_ALL_DISABLED");
        for (const char* id : {"shared", "half", "both", "off", "nothing", "nolight", "twice", "asleep"})
            expect_true(!fs::exists(runs / id), std::string("nothing written for ") + id);

        // Each filter with its own.
        finished(start("own", {row("L", {{"flats_dir", (root / "flats_l").string()}}),
                               row("R", {{"flat_master", (root / "flats_r/master_R.fits").string()}})},
                       flat_config));
        expect_equal(calibration("own/L")["flats_dir"].as<std::string>(), (root / "flats_l").string(), "L's folder");
        expect_true(!calibration("own/L")["flat_use_master"].as<bool>(), "L averages its folder");
        expect_equal(calibration("own/L")["flat_master"].as<std::string>(), "", "no master left to fall back to");
        expect_true(calibration("own/R")["flat_use_master"].as<bool>(), "R takes its master");
        expect_equal(calibration("own/R")["flats_dir"].as<std::string>(), "", "no folder left to fall back to");
        finished(start("by_pattern", {row("L", {{"flat_pattern", "f_L_*"}}), row("R", {{"flat_pattern", "f_R_*"}})},
                       flat_config));
        expect_equal(calibration("by_pattern/R")["flat_pattern"].as<std::string>(), "f_R_*", "R's pattern");
        // One filter over two rows may share; a switched-off row stays away.
        finished(start("one", {row("L"), row("L"), row("R", {{"enabled", false}})}, flat_config));
        expect_true(fs::exists(runs / "one" / "L-2") && !fs::exists(runs / "one" / "R"), "rows taken");

        // Somebody's run or folder under the queue's name.
        harness.make_file("runs/single/logs/run_events.jsonl", "{\"run_id\":\"single\"}\n");
        harness.make_file("runs/stack/artifacts/preprocess/events.jsonl", "{}\n");
        harness.make_file("runs/old/events.jsonl", "{}\n");
        harness.make_file("elsewhere/kept");
        fs::create_directory_symlink(root / "elsewhere", runs / "link");
        for (const char* id : {"single", "stack", "old", "link", "own"}) {
            refused(start(id, json::array({row("L")}), mono), "QUEUE_TARGET_EXISTS");
            expect_true(!fs::exists(runs / id / "L" / "config.yaml") || std::string(id) == "own",
                        std::string("nothing written into ") + id);
            expect_true(!fs::exists(runs / id / "artifacts" / "config_revisions") || std::string(id) == "own",
                        std::string("no revision in ") + id);
        }
        expect_true(!fs::exists(root / "elsewhere" / "L"), "nothing behind the link");
        // A single run under the name of somebody's run: its config is not touched.
        for (const char* id : {"single", "stack", "old"}) harness.make_file(std::string("runs/") + id + "/config.yaml", "kept: true\n");
        for (const char* id : {"single", "stack", "old", "link"}) {
            refused(harness.post_json("/api/runs/start", {{"run_id", id}, {"input_dir", lights}, {"config_yaml", mono}}),
                    "RUN_TARGET_EXISTS");
            expect_true(!fs::exists(runs / id / "artifacts" / "config_revisions"), std::string("no revision in ") + id);
        }
        for (const char* id : {"single", "stack", "old"})
            expect_equal(slurp_file(runs / id / "config.yaml"), "kept: true\n", std::string("config of ") + id);
        // One run reads one folder.
        harness.make_file("more/b_L_1.fits");
        refused(harness.post_json("/api/runs/start", {{"run_id", "two"}, {"config_yaml", mono},
                                                      {"input_dirs", {lights, (root / "more").string()}}}),
                "MULTIPLE_INPUT_DIRS");
        expect_true(!fs::exists(runs / "two"), "nothing written for two folders");

        // The same queue name again with other filters is the queue's own folder.
        finished(start("own", json::array({{{"filter", "G"}, {"input_dir", lights}}}), mono));

        // A queue outside the default runs directory: a resume says the queue's runs directory, not the queue's folder.
        const std::string other = (root / "other_runs").string();
        fs::create_directories(other);
        finished(start("far", json::array({row("L")}), mono, other));
        harness.make_resumable("other_runs/far/L");
        harness.make_file("other_runs/far/L/artifacts/run_provenance.json",
                          "{\"execution_scope\":\"forward_drizzle_m1_m3\"}\n");
        // Opened once with its folder, the backend knows the run by its id, as after a look at it in the web page.
        harness.get_json("/api/runs/" + base64url("far/L") + "/config?run_dir=" + other + "/far/L");
        const auto resumed = harness.post_json("/api/runs/" + base64url("far/L") + "/resume",
                                               {{"from_phase", "HYPERMETRIC_STRETCH"}});
        expect_equal(resumed["_http_status"].get<long>(), 202L, "resume: " + resumed.dump());
        const auto job = harness.get_json("/api/jobs/" + resumed["job_id"].get<std::string>());
        expect_equal(job["data"]["runs_dir"].get<std::string>(), fs::weakly_canonical(other).string(), "runs_dir");
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
