#include "backend_test_harness.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();

        harness.create_run("sample_run", {
            {{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}},
            {{"ts", "2026-03-10T10:00:01Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "ok"}},
            {{"ts", "2026-03-10T10:00:02Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T10:00:03Z"}, {"type", "phase_progress"}, {"phase_name", "ASTROMETRY"}, {"progress", 0.5}}
        }, "MONO");

        auto status = harness.get_json("/api/runs/sample_run/status");
        expect_equal(status["_http_status"].get<long>(), 200L, "run status code");
        expect_equal(status["run_id"].get<std::string>(), "sample_run", "run id");
        expect_equal(status["status"].get<std::string>(), "aborted", "stale incomplete run status");
        expect_equal(status["color_mode"].get<std::string>(), "MONO", "run color mode");
        expect_true(status["current_phase"].is_null(), "stale current phase cleared");
        expect_true(status["phases"].is_array(), "phases array");
        expect_true(status["events"].is_array(), "events array");
        expect_true(status["queue_filters"].is_array(), "queue filters array");
        bool found_astrometry = false;
        for (const auto& item : status["phases"]) {
            if (item.value("phase", "") == "ASTROMETRY") {
                found_astrometry = true;
                expect_equal(item["status"].get<std::string>(), "aborted", "astrometry status");
                expect_equal(item["pct"].get<double>(), 0.5, "astrometry pct", 1e-6);
            }
        }
        expect_true(found_astrometry, "astrometry phase present");

        harness.create_run("set_current_run", {
            {{"ts", "2026-03-10T10:10:00Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}}
        }, "OSC");
        const auto set_current = harness.post_json("/api/runs/set_current_run/set-current", nlohmann::json::object());
        expect_equal(set_current["_http_status"].get<long>(), 200L, "set current status");
        expect_true(set_current["ok"].get<bool>(), "set current ok");

        const auto app_state = harness.get_json("/api/app/state");
        expect_equal(app_state["_http_status"].get<long>(), 200L, "app state status");
        expect_equal(app_state["project"]["current_run_id"].get<std::string>(), "set_current_run", "project current run");
        expect_equal(app_state["run"]["current"]["run_id"].get<std::string>(), "set_current_run", "run current run");

        // A run outside runs_dir, made current with its run directory (the run
        // history does that; resume records it too). app/state must resolve
        // that directory itself -- it used to look for <run_dir>/<run_id>,
        // fail, and answer without run_dir and without the event-log status.
        // The events end like a resumed run's (run_end with resume_from and
        // status final_image_ready, no resume_end).
        const std::string ext_events =
            nlohmann::json({{"ts", "2026-12-19T21:09:48.457Z"}, {"type", "phase_start"}, {"phase_name", "HYPERMETRIC_STRETCH"}}).dump() + "\n" +
            nlohmann::json({{"ts", "2026-12-19T21:09:51.069Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"}}).dump() + "\n" +
            nlohmann::json({{"ts", "2026-12-19T21:09:51.069Z"}, {"type", "downstream_end"}, {"status", "ok"}, {"success", true}}).dump() + "\n" +
            nlohmann::json({{"ts", "2026-12-19T21:09:52.080Z"}, {"type", "run_end"}, {"resume_from", "BGE"},
                            {"status", "final_image_ready"}, {"success", true}}).dump() + "\n";
        harness.make_file("external_runs/ext_current_run/config.yaml", "data:\n  color_mode: OSC\n");
        const auto ext_log = harness.make_file("external_runs/ext_current_run/logs/run_events.jsonl", ext_events);
        const std::string ext_dir = ext_log.parent_path().parent_path().string();
        const auto ext_set = harness.post_json("/api/runs/ext_current_run/set-current", {{"run_dir", ext_dir}});
        expect_equal(ext_set["_http_status"].get<long>(), 200L, "external set current status");
        const auto ext_state = harness.get_json("/api/app/state");
        const auto& ext_current = ext_state["run"]["current"];
        expect_equal(ext_current["run_id"].get<std::string>(), "ext_current_run", "external current run id");
        expect_true(ext_current.contains("run_dir") && ext_current["run_dir"].is_string(), "external current run_dir present");
        // app/state answers the normalized (weakly canonical) path.
        expect_equal(ext_current["run_dir"].get<std::string>(),
                     std::filesystem::weakly_canonical(std::filesystem::path(ext_dir)).string(),
                     "external current run_dir");
        expect_equal(ext_current["status"].get<std::string>(), "completed", "external current status from run_end");
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
