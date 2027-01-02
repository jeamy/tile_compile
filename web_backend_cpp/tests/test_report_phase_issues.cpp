#include "backend_test_harness.hpp"

#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    setenv("TILE_COMPILE_BACKEND_REPORT_EVENTS_MAX", "512", 1);
    setenv("TILE_COMPILE_BACKEND_REPORT_JSON_FILE_BYTES", "1048576", 1);
    setenv("TILE_COMPILE_BACKEND_RETAINED_JOBS", "16", 1);

    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();

        const std::vector<nlohmann::json> events = {
            {{"ts", "2026-04-26T08:20:00Z"}, {"type", "run_start"}, {"run_id", "bge_skipped"}, {"frames_discovered", 10}},
            {{"ts", "2026-04-26T08:20:01Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}},
            {
                {"ts", "2026-04-26T08:20:20Z"},
                {"type", "phase_end"},
                {"phase_name", "BGE"},
                {"status", "skipped"},
                {"reason", "surface_fit_failed"},
                {"requested", true},
                {"attempted", true},
                {"success", false}
            },
            {{"ts", "2026-04-26T08:20:21Z"}, {"type", "run_end"}, {"status", "ok"}}
        };
        const fs::path run_dir = harness.create_run("bge_skipped", events);

        const nlohmann::json bge = {
            {"requested", true},
            {"attempted", true},
            {"success", false},
            {"failure_reason", "surface_fit_failed"},
            {"config", {
                {"min_valid_sample_fraction_for_apply", 0.30},
                {"min_valid_samples_for_apply", 96}
            }},
            {"summary", {
                {"channels_applied", 0},
                {"channels_total", 3},
                {"channels_fit_success", 0},
                {"tile_samples_valid", 444},
                {"tile_samples_total", 1980}
            }},
            {"channels", {
                {
                    {"channel", "R"},
                    {"applied", false},
                    {"fit_success", false},
                    {"tile_samples_valid", 149},
                    {"tile_samples_total", 660}
                },
                {
                    {"channel", "G"},
                    {"applied", false},
                    {"fit_success", false},
                    {"tile_samples_valid", 146},
                    {"tile_samples_total", 660}
                }
            }}
        };
        harness.make_file("runs/bge_skipped/artifacts/bge.json", bge.dump(2));

        const auto stats_job = harness.post_json("/api/runs/bge_skipped/stats", {{"run_dir", run_dir.string()}});
        expect_equal(stats_job["_http_status"].get<long>(), 202L, "stats job accepted");
        const auto done = harness.wait_for_job(stats_job["job_id"].get<std::string>(), 20.0);
        expect_equal(done["state"].get<std::string>(), "ok", "stats job completed");

        const std::string report = slurp_file(run_dir / "artifacts" / "report.html");
        expect_true(report.find("data-report-lang=\"de\"") != std::string::npos, "german language switch rendered");
        expect_true(report.find("data-report-lang=\"en\"") != std::string::npos, "english language switch rendered");
        expect_true(report.find("tileCompileReportSetLanguage") != std::string::npos, "language switch script rendered");
        expect_true(report.find("const templates=") != std::string::npos, "language switch embeds rendered language templates");
        expect_true(report.find("Übersprungene Schritte") != std::string::npos, "left-out steps rendered");
        expect_true(report.find("surface_fit_failed") != std::string::npos, "phase reason rendered");
        expect_true(report.find("Angewendet auf 0 von 3 Farbkanälen") != std::string::npos, "bge summary rendered");
        expect_true(report.find("149/660") != std::string::npos, "bge channel sample detail rendered");
        expect_true(report.find("30 %") != std::string::npos, "bge apply guard rendered");

        // A run that ended, and a resume of it that was stopped: broken off, not finished.
        const fs::path stopped_dir = harness.create_run("stopped_resume", {
            {{"ts", "2026-04-26T08:20:00Z"}, {"type", "run_start"}},
            {{"ts", "2026-04-26T08:20:01Z"}, {"type", "phase_start"}, {"phase_name", "PCC"}},
            {{"ts", "2026-04-26T08:20:02Z"}, {"type", "phase_end"}, {"phase_name", "PCC"}, {"status", "ok"}},
            {{"ts", "2026-04-26T08:20:03Z"}, {"type", "run_end"}, {"success", true}, {"status", "final_image_ready"}},
            {{"ts", "2026-04-26T09:00:00Z"}, {"type", "phase_start"}, {"phase_name", "PCC"}}});
        const auto stopped_job = harness.post_json("/api/runs/stopped_resume/stats", nlohmann::json::object());
        expect_equal(harness.wait_for_job(stopped_job["job_id"].get<std::string>(), 20.0)["state"].get<std::string>(), "ok", "report of a stopped resume");
        const auto stats = nlohmann::json::parse(slurp_file(stopped_dir / "artifacts" / "stats.json"));
        expect_equal(stats["status"].get<std::string>(), "aborted", "status in stats.json");
        const std::string stopped = slurp_file(stopped_dir / "artifacts" / "report.html");
        expect_true(stopped.find("abgebrochen") != std::string::npos, "status in the report");
        expect_true(stopped.find("Der Lauf ist fertig") == std::string::npos, "the earlier end is not its last word");
        expect_true(stopped.find("Der Lauf wurde beim Schritt „Farben an Sternen eichen“ abgebrochen") != std::string::npos,
                    "the phase it was in is named as broken off");

        // A finished, once resumed run with a frame left out, a scaled dark and a sensor pattern that was not applied.
        const nlohmann::json calibration = {{"steps", {
            {"bias", {{"enabled", false}}}, {"flat", {{"enabled", false}}},
            {"dark", {{"enabled", true}, {"scale", {{"status", "applied"}, {"scale", 0.277}}}}},
            {"sensor_pattern", {{"enabled", true}, {"status", "none_applied"}, {"segments", nlohmann::json::array({
                {{"status", "skipped_low_gain"}, {"first_frame", 0}, {"last_frame", 2}, {"gain", 4.1}}})}}}}}};
        const fs::path resumed_dir = harness.create_run("resumed", {
            {{"ts", "2027-01-01T02:00:00Z"}, {"type", "run_start"}, {"frames_discovered", 3}},
            {{"ts", "2027-01-01T02:00:01Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}},
            {{"ts", "2027-01-01T02:00:05Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "ok"},
             {"image_width", 100}, {"image_height", 80}, {"calibration", calibration}},
            {{"ts", "2027-01-01T02:00:06Z"}, {"type", "phase_start"}, {"phase_name", "HYPERMETRIC_STRETCH"}},
            {{"ts", "2027-01-01T02:10:00Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"}, {"target_bg", 0.14}},
            {{"ts", "2027-01-01T02:10:00Z"}, {"type", "run_end"}, {"success", true}, {"status", "final_image_ready"}},
            {{"ts", "2027-01-01T08:00:00Z"}, {"type", "phase_start"}, {"phase_name", "HYPERMETRIC_STRETCH"}},
            {{"ts", "2027-01-01T08:00:03Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"}, {"target_bg", 0.097}},
            {{"ts", "2027-01-01T08:00:04Z"}, {"type", "run_end"}, {"success", true}, {"status", "final_image_ready"}, {"resume_from", "HYPERMETRIC_STRETCH"}}});
        nlohmann::json entries = nlohmann::json::array();
        for (int i = 0; i < 3; ++i) {
            entries.push_back({{"path", "/in/light_" + std::to_string(i) + ".fits"},
                               {"acquisition", {{"OBJECT", "M 31"}, {"INSTRUME", "Cam"}, {"DATE-OBS", "2026-10-07T20:52:00"}, {"exposure_seconds", 10.0}}}});
        }
        harness.make_file("runs/resumed/artifacts/run_provenance.json", nlohmann::json{{"input_manifest", {{"entries", entries}}}}.dump());
        harness.make_file("runs/resumed/artifacts/registration_sampling.json", nlohmann::json{{"frames", {
            {{"frame_id", "a:0"}, {"source_index", 0}, {"valid", true}},
            {{"frame_id", "a:1"}, {"source_index", 1}, {"valid", false}},
            {{"frame_id", "a:2"}, {"source_index", 2}, {"valid", true}}}}}.dump());
        harness.make_file("runs/resumed/artifacts/global_registration.json", nlohmann::json{
            {"ref_frame", 0}, {"scale", 2.0}, {"num_frames", 3},
            {"warps", {{{"a00", 1}, {"a01", 0}, {"a10", 0}, {"a11", 1}, {"tx", 0}, {"ty", 0}},
                       {{"a00", 1}, {"a01", 0}, {"a10", 0}, {"a11", 1}, {"tx", 9}, {"ty", 0}},
                       {{"a00", -1}, {"a01", 0}, {"a10", 0}, {"a11", -1}, {"tx", 100}, {"ty", 80}}}},
            {"dithering", {{"enabled", true}, {"detected_count", 2}, {"total_frames", 3}, {"detected_fraction", 0.667}}},
            {"star_residuals", {{{"median_px", 0.1}, {"p90_px", 0.2}}, {{"median_px", 5.0}, {"p90_px", 6.0}}, {{"median_px", 0.1}, {"p90_px", 0.2}}}},
            {"extra", {{"diag", {{"reg_rejected_frames", {{{"frame_index", 1}, {"reasons", {"low_cc"}}}}}}}}}}.dump());
        const auto report_of = [&](const std::string& id, const fs::path& dir) {
            const auto job = harness.post_json("/api/runs/" + id + "/stats", nlohmann::json::object());
            expect_equal(harness.wait_for_job(job["job_id"].get<std::string>(), 20.0)["state"].get<std::string>(), "ok", "report of " + id);
            const std::string all = slurp_file(dir / "artifacts" / "report.html");
            return all.substr(0, all.find("const templates="));
        };
        const std::string resumed = report_of("resumed", resumed_dir);
        const auto has = [&](const std::string& text) { expect_true(resumed.find(text) != std::string::npos, "report says: " + text); };
        has("Der Lauf ist fertig, 2 von 3 Bildern wurden verwendet, einmal fortgesetzt, zuletzt mit Zielhelligkeit 0,097.");
        has("2 × 10 s = 20 s");
        has("10 min (erster Durchgang, ohne Fortsetzungen)");
        has("light_1.fits");
        has("passt zu schlecht zum Referenzbild");
        has("Ein von 3 Bildern (33,3 %) ist nicht ins Ergebnis eingegangen.");
        has("0,277");
        has("eingeschaltet, aber nicht angewendet: Muster zu schwach");
        has("ein Bild (etwa nach einem Meridian-Flip)");
        has("in der Mitte 0,20 px");
        has("2 von 3 Bildern versetzt");
        has("Fortsetzung ab „Helligkeit strecken“");
        // What no file of the run tells is said to be not measured, never 0.
        has("<th>Sternbreite im Ergebnis</th><td>nicht gemessen</td>");
        has("<th>Gerechnet auf</th><td>nicht gemessen</td>");
        expect_true(resumed.find('\x01') == std::string::npos, "every text mark is filled in");


        harness.stop();
        return 0;
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
