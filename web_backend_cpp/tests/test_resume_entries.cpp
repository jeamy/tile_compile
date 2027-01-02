// Where a run can be entered: by what its phases left, file by file (tile_compile/core/resume_entries.hpp).
#include "backend_test_harness.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
const std::vector<std::string> kAll = {"NORMALIZATION", "REGISTRATION", "NORMALIZED_CACHE", "SAMPLING_GEOMETRY", "SOURCE_QUALITY_MAPS", "GLOBAL_QUALITY", "FORWARD_DRIZZLE",
                                       "ASTROMETRY", "BGE", "PCC", "HYPERMETRIC_STRETCH"};
const std::string kConfig = "data:\n  color_mode: OSC\n";

struct Case {
    std::string missing;  ///< The file taken away, below the run.
    std::string reason;
    std::vector<std::string> refused;
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();
        // From the third entry up to, but not with, the eighth, and the like.
        const auto part = [](size_t from, size_t to) { return std::vector<std::string>(kAll.begin() + from, kAll.begin() + to); };
        const auto early = part(0, 3), sealed = part(3, 7), downstream = part(7, 11);
        const std::vector<Case> cases = {
            {"", "", {}},
            {"artifacts/run_provenance.json", "run_scope_unsupported", kAll},
            {"logs/run_events.jsonl", "scan_missing", early},
            {"outputs/calibrated/cal_00001.fit", "calibrated_frames_missing", early},
            {"artifacts/global_metrics.json", "normalization_missing", part(1, 3)},
            {"artifacts/normalization.json", "normalization_missing", part(1, 7)},
            {"cache/normalized_frames/unscaled.json", "unscaled_frames_missing", part(1, 3)},
            {"artifacts/registration_sampling.json", "registration_missing", part(2, 7)},
            {"artifacts/global_registration.json", "registration_missing", part(2, 7)},
            {"cache/normalized_frames/normalized_source_manifest.json", "normalized_source_cache_missing", sealed},
            {"artifacts/sampling_geometry.json", "geometry_missing", part(4, 7)},
            {"artifacts/forward_drizzle_checkpoint.json", "geometry_missing", part(4, 7)},
            {"cache/source_quality_maps/metadata.json", "quality_maps_missing", part(5, 7)},
            {"artifacts/source_quality_plan.json", "quality_plan_missing", part(6, 7)},
            {"outputs/stacked_rgb.fits", "stacked_image_missing", downstream},
            {"outputs/stacked_rgb_pcc.fits", "pcc_image_missing", part(10, 11)},
        };
        int n = 0;
        for (const auto& one : cases) {
            const std::string id = "entries_" + std::to_string(n++);
            const auto dir = harness.create_run(id, {{{"ts", "2026-03-10T14:00:00Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"},
                                                   {"status", "ok"}, {"image_width", 1}, {"image_height", 1}, {"frames_scanned", 1},
                                                   {"color_mode", "OSC"}, {"bayer_pattern", "RGGB"}, {"calibration", {{"applied", true}}}}}, "OSC");
            harness.make_resumable("runs/" + id);
            harness.make_file("runs/" + id + "/artifacts/run_provenance.json", "{\"execution_scope\":\"forward_drizzle_m1_m3\"}\n");
            harness.make_file("runs/" + id + "/artifacts/config_revisions/orig.yaml", kConfig);
            harness.make_file("runs/" + id + "/artifacts/config_revisions/index.json",
                              json::array({{{"revision_id", "o"}, {"file_name", "orig.yaml"}, {"source", "run_start"},
                                            {"created_at", "2026-03-10T18:00:00Z"}, {"run_id", id}}}).dump());
            if (!one.missing.empty()) expect_true(fs::remove(dir / one.missing), "was there: " + one.missing);
            const auto told = harness.get_json("/api/runs/" + id + "/resume-entries");
            expect_equal(told["_http_status"].get<long>(), 200L, "entries status");
            expect_equal(static_cast<long>(told["entries"].size()), static_cast<long>(kAll.size()), "entries");
            for (size_t i = 0; i < kAll.size(); ++i) {
                const auto& entry = told["entries"][i];
                const bool refused = std::find(one.refused.begin(), one.refused.end(), kAll[i]) != one.refused.end();
                const std::string what = "without '" + one.missing + "': " + kAll[i];
                expect_equal(entry["phase"].get<std::string>(), kAll[i], "order");
                expect_true(entry["feasible"].get<bool>() == !refused, what);
                expect_equal(entry["reason"].get<std::string>(), refused ? one.reason : std::string(), what);
                // The resume decides by the same table.
                const auto probe = harness.post_json("/api/runs/" + id + "/resume", {{"from_phase", kAll[i]}, {"dry_run", true}});
                expect_equal(probe["_http_status"].get<long>(), refused ? 409L : 200L, what + ", dry run " + probe.dump());
                if (refused) expect_equal(probe["error"]["details"]["reason"].get<std::string>(), one.reason, what);
            }
        }
        // A frame cut short is no frame, and a run that says it deleted its caches is believed.
        harness.make_file("runs/entries_0/cache/normalized_frames/0.raw", "12");
        const auto cut = harness.get_json("/api/runs/entries_0/resume-entries")["entries"][3];
        expect_equal(cut["missing"].get<std::string>(), "cache/normalized_frames/0.raw", "a frame cut short");

        // Without calibration the lights themselves are needed, in the size they had.
        const std::string plain = "runs/entries_plain";
        const auto light = harness.make_file("lights/a.fits", "1234");
        harness.create_run("entries_plain", {{{"ts", "2026-03-10T14:00:00Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"},
                                              {"status", "ok"}, {"image_width", 1}, {"image_height", 1}, {"frames_scanned", 1},
                                              {"color_mode", "MONO"}, {"bayer_pattern", ""}}}, "MONO");
        harness.make_file(plain + "/artifacts/run_provenance.json",
                          json{{"execution_scope", "forward_drizzle_m1_m3"},
                               {"input_manifest", {{"entries", {{{"path", light.string()}, {"size_bytes", 4u}}}}}}}.dump());
        const auto first = [&] { return harness.get_json("/api/runs/entries_plain/resume-entries")["entries"][0]; };
        expect_true(first()["feasible"].get<bool>(), "from the lights: " + first().dump());
        fs::remove(light);
        expect_equal(first()["reason"].get<std::string>(), "lights_missing", "the lights are gone");

        // The config a resume computed with counts from then on, not that of the run's start.
        const std::string made = "data:\n  color_mode: OSC\nreconstruction:\n  drizzle:\n    pixfrac: 0.8\n";
        const auto from = [&](const std::string& phase, const std::string& yaml) {
            return harness.post_json("/api/runs/entries_1/resume", {{"from_phase", phase}, {"dry_run", true}, {"config_yaml", yaml}})["_http_status"].get<long>();
        };
        harness.make_file("runs/entries_1/artifacts/run_provenance.json", "{\"execution_scope\":\"forward_drizzle_m1_m3\"}\n");
        expect_equal(from("SAMPLING_GEOMETRY", made), 200L, "another reconstruction from the geometry on");
        expect_equal(from("GLOBAL_QUALITY", made), 409L, "and no later");
        harness.make_file("runs/entries_1/artifacts/reconstruction_state.json", json{{"config_yaml", made}}.dump());
        expect_equal(from("GLOBAL_QUALITY", made), 200L, "the geometry is of that config now");
        expect_equal(from("GLOBAL_QUALITY", kConfig), 409L, "and no longer of the first one");

        const auto constants = harness.get_json("/api/app/constants");
        expect_true(constants["resume_from"] == json(kAll), "the entries in the constants");
        const auto& features = constants["api_features"];
        expect_true(std::find(features.begin(), features.end(), "resume_entries") != features.end(), "resume_entries in api_features");
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
