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
const std::vector<std::string> kAll = {"SAMPLING_GEOMETRY", "SOURCE_QUALITY_MAPS", "GLOBAL_QUALITY", "FORWARD_DRIZZLE",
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
        const std::vector<std::string> reconstruction(kAll.begin(), kAll.begin() + 4), downstream(kAll.begin() + 4, kAll.end());
        const std::vector<Case> cases = {
            {"", "", {}},
            {"artifacts/run_provenance.json", "run_scope_unsupported", kAll},
            {"artifacts/registration_sampling.json", "registration_missing", reconstruction},
            {"artifacts/global_registration.json", "registration_missing", reconstruction},
            {"artifacts/normalization.json", "normalization_missing", reconstruction},
            {"cache/normalized_frames/normalized_source_manifest.json", "normalized_source_cache_missing", reconstruction},
            {"cache/normalized_frames/0.raw", "normalized_source_cache_missing", reconstruction},
            {"artifacts/sampling_geometry.json", "geometry_missing", {kAll[1], kAll[2], kAll[3]}},
            {"artifacts/forward_drizzle_checkpoint.json", "geometry_missing", {kAll[1], kAll[2], kAll[3]}},
            {"cache/source_quality_maps/metadata.json", "quality_maps_missing", {kAll[2], kAll[3]}},
            {"artifacts/source_quality_plan.json", "quality_plan_missing", {kAll[3]}},
            {"outputs/stacked_rgb.fits", "stacked_image_missing", downstream},
            {"outputs/stacked_rgb_pcc.fits", "pcc_image_missing", {"HYPERMETRIC_STRETCH"}},
        };
        int n = 0;
        for (const auto& one : cases) {
            const std::string id = "entries_" + std::to_string(n++);
            const auto dir = harness.create_run(id, {{{"ts", "2026-03-10T14:00:00Z"}, {"type", "phase_start"}, {"phase_name", "SAMPLING_GEOMETRY"}}}, "OSC");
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
        const auto cut = harness.get_json("/api/runs/entries_0/resume-entries")["entries"][0];
        expect_equal(cut["missing"].get<std::string>(), "cache/normalized_frames/0.raw", "a frame cut short");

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
