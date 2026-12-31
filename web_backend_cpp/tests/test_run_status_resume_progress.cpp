#include "backend_test_harness.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

static std::string test_phase_name(const nlohmann::json& item) {
    if (item.contains("phase") && item["phase"].is_string()) return item["phase"].get<std::string>();
    if (item.contains("phase_name") && item["phase_name"].is_string()) return item["phase_name"].get<std::string>();
    return "";
}

static std::string test_error_code(const nlohmann::json& payload) {
    if (payload.contains("code") && payload["code"].is_string()) return payload["code"].get<std::string>();
    if (payload.contains("error") && payload["error"].is_object() &&
        payload["error"].contains("code") && payload["error"]["code"].is_string()) {
        return payload["error"]["code"].get<std::string>();
    }
    return "";
}

static const nlohmann::json& test_error_details(const nlohmann::json& payload) {
    static const nlohmann::json empty = nlohmann::json::object();
    if (payload.contains("error") && payload["error"].is_object() &&
        payload["error"].contains("details") && payload["error"]["details"].is_object()) {
        return payload["error"]["details"];
    }
    if (payload.contains("details") && payload["details"].is_object()) return payload["details"];
    return empty;
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    ::setenv("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS", "1500", 1);
        BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();

        // logs?head=N returns the first N lines (run_start of a long log), tail=N the last.
        {
            std::vector<nlohmann::json> events = {
                {{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_start"}, {"frames_discovered", 645}}};
            for (int i = 0; i < 50; ++i)
                events.push_back({{"ts", "2026-03-10T10:00:01Z"}, {"type", "phase_progress"}, {"i", i}});
            events.push_back({{"ts", "2026-03-10T11:00:00Z"}, {"type", "run_end"}, {"status", "ok"}});
            harness.create_run("long_log_run", events, "OSC");
            const auto head = harness.get_json("/api/runs/long_log_run/logs?head=2");
            expect_equal(static_cast<long>(head["lines"].size()), 2L, "head=2 returns two lines");
            expect_true(head["lines"][0].get<std::string>().find("run_start") != std::string::npos, "head starts at run_start");
            const auto tail = harness.get_json("/api/runs/long_log_run/logs?tail=1");
            expect_equal(static_cast<long>(tail["lines"].size()), 1L, "tail=1 returns one line");
            expect_true(tail["lines"][0].get<std::string>().find("run_end") != std::string::npos, "tail ends at run_end");
        }

        // Phase durations come from the whole log, not from the capped events tail: many progress events must not hide them.
        {
            std::vector<nlohmann::json> events = {
                {{"ts", "2026-03-10T10:00:00.500Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}},
                {{"ts", "2026-03-10T10:00:12Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "ok"}},
                {{"ts", "2026-03-10T10:00:12Z"}, {"type", "phase_start"}, {"phase_name", "NORMALIZATION"}},
            };
            for (int i = 0; i < 300; ++i)
                events.push_back({{"ts", "2026-03-10T10:00:13Z"}, {"type", "phase_progress"}, {"phase_name", "NORMALIZATION"}, {"progress", 0.5}});
            events.push_back({{"ts", "2026-03-10T10:01:15Z"}, {"type", "phase_end"}, {"phase_name", "NORMALIZATION"}, {"status", "ok"}});
            harness.create_run("phase_duration_run", events, "OSC");
            const auto st = harness.get_json("/api/runs/phase_duration_run/status");
            bool scan_seen = false, norm_seen = false;
            for (const auto& item : st["phases"]) {
                if (test_phase_name(item) == "SCAN_INPUT") {
                    scan_seen = true;
                    expect_true(item.contains("duration_s"), "an early phase keeps its duration although its events left the tail");
                    if (item.contains("duration_s")) expect_equal(item["duration_s"].get<double>(), 11.5, "fractional seconds count", 1e-6);
                }
                if (test_phase_name(item) == "NORMALIZATION") {
                    norm_seen = true;
                    expect_true(item.contains("duration_s") && std::abs(item["duration_s"].get<double>() - 63.0) < 1e-6, "second phase duration");
                }
            }
            expect_true(scan_seen && norm_seen, "both phases reported");
            bool tail_has_scan_start = false;
            for (const auto& ev : st["events"]) tail_has_scan_start = tail_has_scan_start || (ev.value("type", "") == "phase_start" && ev.value("phase_name", "") == "SCAN_INPUT");
            expect_true(!tail_has_scan_start, "the events tail really no longer contains the early phase (the old client-side derivation would fail)");
        }

        harness.create_run("resume_progress_run", {
            {{"ts", "2026-03-10T10:00:00Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T10:00:10Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "ok"}},
            {{"ts", "2026-03-10T10:00:20Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}},
            {{"ts", "2026-03-10T10:00:30Z"}, {"type", "phase_end"}, {"phase_name", "BGE"}, {"status", "ok"}},
            {{"ts", "2026-03-10T10:01:00Z"}, {"type", "resume_start"}, {"from_phase", "BGE"}},
            {{"ts", "2026-03-10T10:01:01Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}}
        }, "OSC");

        const auto status = harness.get_json("/api/runs/resume_progress_run/status");
        expect_equal(status["_http_status"].get<long>(), 200L, "resume status code");
        expect_equal(status["status"].get<std::string>(), "aborted", "stale resume run without live job becomes aborted");
        expect_true(status["current_phase"].is_null(), "stale resume current phase cleared");
        bool found_bge = false;
        for (const auto& item : status["phases"]) {
            if (test_phase_name(item) == "BGE") {
                found_bge = true;
                expect_equal(item["status"].get<std::string>(), "aborted", "bge stale resumed status");
                expect_equal(item["pct"].get<double>(), 0.0, "bge resumed pct", 1e-9);
            }
        }
        expect_true(found_bge, "bge phase present");

        harness.create_run("skipped_phase_run", {
            {{"ts", "2026-03-10T11:00:00Z"}, {"type", "phase_start"}, {"phase_name", "MULTIBAND"}},
            {{"ts", "2026-03-10T11:00:01Z"}, {"type", "phase_end"}, {"phase_name", "MULTIBAND"}, {"status", "skipped"}},
            {{"ts", "2026-03-10T11:00:02Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");

        const auto skipped_status = harness.get_json("/api/runs/skipped_phase_run/status");
        expect_equal(skipped_status["_http_status"].get<long>(), 200L, "skipped status code");
        bool found_skipped = false;
        for (const auto& item : skipped_status["phases"]) {
            if (test_phase_name(item) == "MULTIBAND") {
                found_skipped = true;
                expect_equal(item["status"].get<std::string>(), "skipped", "multiband skipped status");
                expect_equal(item["pct"].get<double>(), 1.0, "multiband skipped pct", 1e-9);
            }
        }
        expect_true(found_skipped, "multiband phase present");

        // Runs without a stored method belong to the single-method
        // forward-drizzle pipeline: canonical phase order, no aqmh aliases.
        harness.create_run("default_method_forward_drizzle", {
            {{"ts", "2026-03-10T11:28:00Z"}, {"type", "phase_start"}, {"phase_name", "FORWARD_DRIZZLE"}},
            {{"ts", "2026-03-10T11:28:01Z"}, {"type", "phase_end"}, {"phase_name", "FORWARD_DRIZZLE"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:28:02Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");

        const auto default_method_status = harness.get_json("/api/runs/default_method_forward_drizzle/status");
        expect_equal(default_method_status["_http_status"].get<long>(), 200L, "default-method status code");
        expect_equal(default_method_status["method"].get<std::string>(), "cfa_forward_drizzle_multiband",
                     "missing method reports forward-drizzle pipeline");
        expect_true(!default_method_status.contains("aqmh_enabled"), "status has no aqmh flag");
        bool found_fd_phase = false;
        for (const auto& item : default_method_status["phases"]) {
            const std::string phase = test_phase_name(item);
            if (phase == "FORWARD_DRIZZLE") found_fd_phase = true;
            expect_true(phase != "AQMH_MAPS", "no aqmh phase aliases");
            expect_true(phase != "TILE_RECONSTRUCTION", "no classic tile reconstruction phase");
            expect_true(phase != "STATE_CLUSTERING", "no classic state clustering phase");
        }
        expect_true(found_fd_phase, "forward_drizzle phase present for default method");

        harness.create_run("completed_without_run_end", {
            {{"ts", "2026-03-10T11:30:00Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T11:30:01Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:30:02Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}},
            {{"ts", "2026-03-10T11:30:03Z"}, {"type", "phase_end"}, {"phase_name", "BGE"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:30:04Z"}, {"type", "phase_start"}, {"phase_name", "PCC"}},
            {{"ts", "2026-03-10T11:30:05Z"}, {"type", "phase_end"}, {"phase_name", "PCC"}, {"status", "ok"}}
        }, "OSC");

        const auto completed_without_run_end = harness.get_json("/api/runs/completed_without_run_end/status");
        expect_equal(completed_without_run_end["_http_status"].get<long>(), 200L, "completed without run_end status code");
        expect_equal(completed_without_run_end["status"].get<std::string>(), "completed", "pcc terminal phase implies completed");

        harness.create_run("rerun_resets_phase_status", {
            {{"ts", "2026-03-10T11:35:00Z"}, {"type", "run_start"}, {"run_id", "rerun_resets_phase_status"}},
            {{"ts", "2026-03-10T11:35:01Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}},
            {{"ts", "2026-03-10T11:35:02Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:35:03Z"}, {"type", "phase_start"}, {"phase_name", "REGISTRATION"}},
            {{"ts", "2026-03-10T11:35:04Z"}, {"type", "phase_end"}, {"phase_name", "REGISTRATION"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:35:05Z"}, {"type", "phase_start"}, {"phase_name", "NORMALIZATION"}},
            {{"ts", "2026-03-10T11:35:06Z"}, {"type", "phase_end"}, {"phase_name", "NORMALIZATION"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:35:07Z"}, {"type", "run_end"}, {"success", true}},
            {{"ts", "2026-03-10T11:40:00Z"}, {"type", "run_start"}, {"run_id", "rerun_resets_phase_status"}},
            {{"ts", "2026-03-10T11:40:01Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}},
            {{"ts", "2026-03-10T11:40:02Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:40:03Z"}, {"type", "phase_start"}, {"phase_name", "CHANNEL_SPLIT"}},
            {{"ts", "2026-03-10T11:40:04Z"}, {"type", "phase_end"}, {"phase_name", "CHANNEL_SPLIT"}, {"status", "ok"}},
            {{"ts", "2026-03-10T11:40:05Z"}, {"type", "phase_start"}, {"phase_name", "NORMALIZED_CACHE"}}
        }, "OSC");

        const auto rerun_status = harness.get_json("/api/runs/rerun_resets_phase_status/status");
        expect_equal(rerun_status["_http_status"].get<long>(), 200L, "rerun status code");
        int channel_split_index = -1;
        int registration_index = -1;
        bool found_pending_registration = false;
        bool found_pending_normalization = false;
        for (size_t i = 0; i < rerun_status["phases"].size(); ++i) {
            const auto& item = rerun_status["phases"][i];
            const std::string phase = test_phase_name(item);
            if (phase == "CHANNEL_SPLIT") channel_split_index = static_cast<int>(i);
            if (phase == "REGISTRATION") {
                registration_index = static_cast<int>(i);
                found_pending_registration = item["status"].get<std::string>() == "pending";
            }
            if (phase == "NORMALIZATION") {
                found_pending_normalization = item["status"].get<std::string>() == "pending";
            }
        }
        expect_true(channel_split_index >= 0 && registration_index >= 0 && channel_split_index < registration_index,
                    "phase list follows runner order before registration");
        expect_true(found_pending_registration, "new run_start resets stale registration status");
        expect_true(found_pending_normalization, "new run_start resets stale normalization status");

        harness.create_run("partial_without_run_end", {
            {{"ts", "2026-03-10T11:45:00Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T11:45:01Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "ok"}}
        }, "OSC");

        const auto partial_without_run_end = harness.get_json("/api/runs/partial_without_run_end/status");
        expect_equal(partial_without_run_end["_http_status"].get<long>(), 200L, "partial without run_end status code");
        expect_equal(partial_without_run_end["status"].get<std::string>(), "aborted", "partial run without active phase must not imply running");

        harness.create_run("skipped_then_resume_ok_run", {
            {{"ts", "2026-03-10T12:00:00Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T12:00:01Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "skipped"}},
            {{"ts", "2026-03-10T12:00:02Z"}, {"type", "run_end"}, {"success", true}},
            {{"ts", "2026-03-10T12:05:00Z"}, {"type", "resume_start"}, {"from_phase", "ASTROMETRY"}},
            {{"ts", "2026-03-10T12:05:05Z"}, {"type", "resume_end"}, {"success", true}, {"status", "ok"}}
        }, "OSC");

        const auto resumed_ok_status = harness.get_json("/api/runs/skipped_then_resume_ok_run/status");
        expect_equal(resumed_ok_status["_http_status"].get<long>(), 200L, "resumed skipped phase status code");
        expect_equal(resumed_ok_status["status"].get<std::string>(), "completed", "resumed skipped run completed status");
        bool found_resumed_phase = false;
        for (const auto& item : resumed_ok_status["phases"]) {
            if (test_phase_name(item) == "ASTROMETRY") {
                found_resumed_phase = true;
                expect_equal(item["status"].get<std::string>(), "ok", "astrometry status upgraded after successful resume");
                expect_equal(item["pct"].get<double>(), 1.0, "astrometry pct upgraded after successful resume", 1e-9);
            }
        }
        expect_true(found_resumed_phase, "astrometry phase present after successful resume");

        harness.create_run("pcc_resume_keeps_target_running", {
            {{"ts", "2026-03-10T13:00:00Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T13:00:01Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "ok"}},
            {{"ts", "2026-03-10T13:00:02Z"}, {"type", "phase_start"}, {"phase_name", "PCC"}},
            {{"ts", "2026-03-10T13:00:03Z"}, {"type", "phase_end"}, {"phase_name", "PCC"}, {"status", "ok"}},
            {{"ts", "2026-03-10T13:00:04Z"}, {"type", "run_end"}, {"success", true}},
            {{"ts", "2026-03-10T13:05:00Z"}, {"type", "resume_start"}, {"from_phase", "PCC"}},
            {{"ts", "2026-03-10T13:05:01Z"}, {"type", "phase_start"}, {"phase_name", "ASTROMETRY"}},
            {{"ts", "2026-03-10T13:05:02Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "skipped"}, {"reason", "existing_wcs"}}
        }, "OSC");

        const auto pcc_resume_status = harness.get_json("/api/runs/pcc_resume_keeps_target_running/status");
        expect_equal(pcc_resume_status["_http_status"].get<long>(), 200L, "pcc resume status code");
        expect_equal(pcc_resume_status["status"].get<std::string>(), "aborted", "stale pcc resume run becomes aborted");
        expect_true(pcc_resume_status["current_phase"].is_null(), "stale pcc resume current phase cleared");
        bool found_astrometry_after_pcc_resume = false;
        bool found_pcc_after_pcc_resume = false;
        for (const auto& item : pcc_resume_status["phases"]) {
            if (test_phase_name(item) == "ASTROMETRY") {
                found_astrometry_after_pcc_resume = true;
                expect_equal(item["status"].get<std::string>(), "ok", "astrometry keeps ok when existing wcs is reused for pcc resume");
            }
            if (test_phase_name(item) == "PCC") {
                found_pcc_after_pcc_resume = true;
                expect_equal(item["status"].get<std::string>(), "aborted", "stale pcc phase becomes aborted without live job");
                expect_equal(item["pct"].get<double>(), 0.0, "pcc remains at 0 pct before phase_start", 1e-9);
            }
        }
        expect_true(found_astrometry_after_pcc_resume, "astrometry phase present after pcc resume");
        expect_true(found_pcc_after_pcc_resume, "pcc phase present after pcc resume");

        {
            // Early phases must keep their duration even when later progress
            // events push their start/end out of the 200-event status tail.
            std::vector<nlohmann::json> events;
            events.push_back({{"ts", "2026-03-10T15:00:00Z"}, {"type", "run_start"}, {"run_id", "phase_durations_beyond_tail"}});
            events.push_back({{"ts", "2026-03-10T15:00:00.000Z"}, {"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}});
            events.push_back({{"ts", "2026-03-10T15:00:17.500Z"}, {"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "ok"}});
            events.push_back({{"ts", "2026-03-10T15:00:17.500Z"}, {"type", "phase_start"}, {"phase_name", "CHANNEL_SPLIT"}});
            events.push_back({{"ts", "2026-03-10T15:00:17.500Z"}, {"type", "phase_end"}, {"phase_name", "CHANNEL_SPLIT"}, {"status", "ok"}});
            events.push_back({{"ts", "2026-03-10T15:00:17.500Z"}, {"type", "phase_start"}, {"phase_name", "NORMALIZATION"}});
            for (int i = 0; i < 300; ++i) {
                events.push_back({{"ts", "2026-03-10T15:04:00Z"}, {"type", "phase_progress"},
                                  {"phase_name", "NORMALIZATION"}, {"progress", (i + 1) / 300.0}});
            }
            events.push_back({{"ts", "2026-03-10T15:04:17Z"}, {"type", "phase_end"}, {"phase_name", "NORMALIZATION"}, {"status", "ok"}});
            events.push_back({{"ts", "2026-03-10T15:04:18Z"}, {"type", "phase_start"}, {"phase_name", "REGISTRATION"}});
            harness.create_run("phase_durations_beyond_tail", events, "OSC");

            const auto durations_status = harness.get_json("/api/runs/phase_durations_beyond_tail/status");
            expect_equal(durations_status["_http_status"].get<long>(), 200L, "phase durations status code");
            expect_true(durations_status["events"].size() <= 200, "status events stay capped");
            bool found_scan = false, found_split = false, found_norm = false, running_has_duration = true;
            for (const auto& item : durations_status["phases"]) {
                const std::string phase = test_phase_name(item);
                if (phase == "SCAN_INPUT") {
                    found_scan = true;
                    expect_equal(item["duration_s"].get<double>(), 17.5, "scan input duration beyond event tail", 1e-9);
                }
                if (phase == "CHANNEL_SPLIT") {
                    found_split = true;
                    expect_equal(item["duration_s"].get<double>(), 0.0, "zero-length phase reports 0 duration", 1e-9);
                }
                if (phase == "NORMALIZATION") {
                    found_norm = true;
                    expect_equal(item["duration_s"].get<double>(), 239.5, "normalization duration beyond event tail", 1e-9);
                }
                if (phase == "REGISTRATION") running_has_duration = item.contains("duration_s");
            }
            expect_true(found_scan && found_split && found_norm, "early phases present in status");
            expect_true(!running_has_duration, "running phase has no duration yet");
        }

        harness.create_run("resume_overlay_without_events", {
            {{"ts", "2026-03-10T14:00:00Z"}, {"type", "phase_start"}, {"phase_name", "FORWARD_DRIZZLE"}},
            {{"ts", "2026-03-10T14:00:01Z"}, {"type", "phase_end"}, {"phase_name", "FORWARD_DRIZZLE"}, {"status", "ok"}},
            {{"ts", "2026-03-10T14:00:02Z"}, {"type", "phase_start"}, {"phase_name", "MULTIBAND"}},
            {{"ts", "2026-03-10T14:00:03Z"}, {"type", "phase_end"}, {"phase_name", "MULTIBAND"}, {"status", "ok"}},
            {{"ts", "2026-03-10T14:00:04Z"}, {"type", "phase_start"}, {"phase_name", "BGE"}},
            {{"ts", "2026-03-10T14:00:05Z"}, {"type", "phase_end"}, {"phase_name", "BGE"}, {"status", "ok"}},
            {{"ts", "2026-03-10T14:00:06Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");
        // Forward-drizzle provenance is required by the resume-reconstruction
        // contract (the backend mirrors the runner's scope gate).
        harness.make_file("runs/resume_overlay_without_events/artifacts/run_provenance.json",
                          "{\"execution_scope\":\"forward_drizzle_m1_m3\","
                          "\"config\":{\"sha256\":\"63658274d524a01f2a8389c8627580d2507c43533e6c97dcb37c5b3f2a9cffdb\"}}\n");
        harness.make_file("runs/resume_overlay_without_events/artifacts/forward_drizzle_checkpoint.json",
                          "{\"source_cache_retained\":true}\n");
        harness.make_file("runs/resume_overlay_without_events/cache/normalized_frames/manifest.json", "{}\n");
        harness.make_file("runs/resume_overlay_without_events/cache/source_quality_maps/manifest.json", "{}\n");

        // Phases outside the resume contract are rejected. MULTIBAND is not a
        // resume entry: it always re-runs together with FORWARD_DRIZZLE.
        const auto unsupported_phase = harness.post_json("/api/runs/resume_overlay_without_events/resume", {
            {"from_phase", "MULTIBAND"},
            {"run_dir", "runs/resume_overlay_without_events"},
            {"config_yaml", "data:\n  color_mode: OSC\n"},
            {"dry_run", true}
        });
        expect_equal(unsupported_phase["_http_status"].get<long>(), 409L,
                     "unsupported resume phase rejected");
        expect_equal(unsupported_phase["error"]["details"]["reason"].get<std::string>(),
                     "unsupported_resume_phase", "unsupported resume phase reason");

        // Downstream phases are resume entries: they reuse the persisted
        // reconstruction outputs and re-run only the downstream chain.
        for (const char* downstream_phase : {"BGE", "PCC", "HYPERMETRIC_STRETCH", "ASTROMETRY"}) {
            const auto downstream_resume = harness.post_json("/api/runs/resume_overlay_without_events/resume", {
                {"from_phase", downstream_phase},
                {"run_dir", "runs/resume_overlay_without_events"},
                {"config_yaml", "data:\n  color_mode: OSC\n"},
                {"dry_run", true}
            });
            expect_equal(downstream_resume["_http_status"].get<long>(), 200L,
                         std::string("downstream resume phase accepted: ") + downstream_phase);
            expect_true(downstream_resume.value("feasible", false),
                        std::string("downstream resume feasible: ") + downstream_phase);
        }

        const auto resumed = harness.post_json("/api/runs/resume_overlay_without_events/resume", {
            {"from_phase", "FORWARD_DRIZZLE"},
            {"run_dir", "runs/resume_overlay_without_events"},
            {"config_yaml", "data:\n  color_mode: OSC\n"}
        });
        expect_equal(resumed["_http_status"].get<long>(), 202L, "resume overlay launch status");

        const auto overlay_status = harness.get_json("/api/runs/resume_overlay_without_events/status");
        expect_equal(overlay_status["_http_status"].get<long>(), 200L, "resume overlay status code");
        expect_equal(overlay_status["status"].get<std::string>(), "running", "resume overlay run status");
        expect_equal(overlay_status["current_phase"].get<std::string>(), "FORWARD_DRIZZLE", "resume overlay current phase");
        bool found_overlay_fd = false;
        bool found_overlay_multiband = false;
        for (const auto& item : overlay_status["phases"]) {
            if (test_phase_name(item) == "FORWARD_DRIZZLE") {
                found_overlay_fd = true;
                expect_equal(item["status"].get<std::string>(), "running", "resume overlay forward_drizzle status");
                expect_equal(item["pct"].get<double>(), 0.0, "resume overlay forward_drizzle pct", 1e-9);
            }
            if (test_phase_name(item) == "MULTIBAND") {
                found_overlay_multiband = true;
                expect_equal(item["status"].get<std::string>(), "pending", "resume overlay resets later phases");
                expect_equal(item["pct"].get<double>(), 0.0, "resume overlay resets later phase pct", 1e-9);
            }
        }
        expect_true(found_overlay_fd, "resume overlay target phase present");
        expect_true(found_overlay_multiband, "resume overlay later phase present");

        harness.create_run("reconstruction_resume_without_cache", {
            {{"ts", "2026-03-10T15:00:00Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");
        harness.make_file("runs/reconstruction_resume_without_cache/artifacts/run_provenance.json",
                          "{\"execution_scope\":\"forward_drizzle_m1_m3\","
                          "\"config\":{\"sha256\":\"63658274d524a01f2a8389c8627580d2507c43533e6c97dcb37c5b3f2a9cffdb\"}}\n");
        harness.make_file("runs/reconstruction_resume_without_cache/artifacts/forward_drizzle_checkpoint.json",
                          "{\"source_cache_retained\":false}\n");
        const auto missing_cache_resume = harness.post_json(
            "/api/runs/reconstruction_resume_without_cache/resume", {
                {"from_phase", "GLOBAL_QUALITY"},
                {"run_dir", "runs/reconstruction_resume_without_cache"},
                {"config_yaml", "data:\n  color_mode: OSC\n"},
                {"dry_run", true}
            });
        expect_equal(missing_cache_resume["_http_status"].get<long>(), 409L,
                     "reconstruction resume without retained caches rejected");
        expect_equal(missing_cache_resume["error"]["details"]["reason"].get<std::string>(),
                     "normalized_source_cache_missing",
                     "missing reconstruction cache has an actionable reason");
        expect_true(!std::filesystem::exists(
                        harness.fixture_root() /
                        "runs/reconstruction_resume_without_cache/artifacts/config_revisions/index.json"),
                    "failed dry-run does not create config revisions");
        expect_equal(slurp_file(harness.fixture_root() /
                                   "runs/reconstruction_resume_without_cache/config.yaml"),
                     "data:\n  color_mode: OSC\n",
                     "failed dry-run leaves the run config unchanged");

        // While that resume runs, every other one is refused (RUN_ACTIVE).
        const auto resumed_job = harness.wait_for_job(resumed["job_id"].get<std::string>(), 5.0);

        // `reconstruction` stays out of scope even for the reconstruction
        // resume points themselves: reconstruction.quality.pyramid is only
        // consumed while SOURCE_QUALITY_MAPS is (re)built, which a
        // GLOBAL_QUALITY/FORWARD_DRIZZLE resume skips and reuses
        // unvalidated -- an edit there would otherwise be silently ignored.
        const auto changed_reconstruction_config = harness.post_json(
            "/api/runs/resume_overlay_without_events/resume", {
                {"from_phase", "GLOBAL_QUALITY"},
                {"run_dir", "runs/resume_overlay_without_events"},
                {"config_yaml", "data:\n  color_mode: OSC\nreconstruction:\n  common_overlap_required_fraction: 0.9\n"},
                {"dry_run", true}
            });
        expect_equal(changed_reconstruction_config["_http_status"].get<long>(), 409L,
                     "changed reconstruction config rejected before resume");
        expect_equal(changed_reconstruction_config["error"]["details"]["reason"].get<std::string>(),
                     "config_scope_mismatch",
                     "changed reconstruction config has an actionable reason");

        const auto overlay_logs = harness.get_json(
            "/api/runs/resume_overlay_without_events/logs?tail=20&run_dir=runs%2Fresume_overlay_without_events");
        expect_equal(overlay_logs["_http_status"].get<long>(), 200L, "resume logs with run_dir status code");
        expect_true(!overlay_logs["lines"].empty(), "resume logs with run_dir returns event lines");

        // fake_tile_compile_runner may not implement resume-reconstruction; accept ok or error
        expect_true(resumed_job["state"].get<std::string>() == "ok" || resumed_job["state"].get<std::string>() == "error",
                    "resume overlay job terminates");
        if (resumed_job["state"].get<std::string>() == "ok") {
            expect_equal(resumed_job["data"]["run_dir"].get<std::string>(),
                         (harness.fixture_root() / "runs" / "resume_overlay_without_events").string(),
                         "relative resume run_dir is normalized in job data");
            const auto& resume_command = resumed_job["data"]["command"];
            expect_equal(resume_command[1].get<std::string>(), "resume-reconstruction",
                         "resume launches the resume-reconstruction subcommand");
            bool found_normalized_run_dir_arg = false;
            for (size_t i = 0; i + 1 < resume_command.size(); ++i) {
                if (resume_command[i].get<std::string>() == "--run-dir" &&
                    resume_command[i + 1].get<std::string>() == (harness.fixture_root() / "runs" / "resume_overlay_without_events").string()) {
                    found_normalized_run_dir_arg = true;
                }
            }
            expect_true(found_normalized_run_dir_arg, "relative resume run_dir is normalized before runner launch");
        }

        // A resume attempt is a SECONDARY action against an already-finished
        // run. If it fails immediately -- before the runner writes a single
        // event to the run's own log, e.g. a real
        // FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH exit -- that failure must
        // not silently overwrite the already-completed run's status; it is
        // surfaced separately via `resume_attempt` instead.
        harness.create_run("resume_fails_after_completion", {
            {{"ts", "2026-03-10T16:00:00Z"}, {"type", "phase_start"}, {"phase_name", "PCC"}},
            {{"ts", "2026-03-10T16:00:01Z"}, {"type", "phase_end"}, {"phase_name", "PCC"}, {"status", "ok"}},
            {{"ts", "2026-03-10T16:00:02Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");
        harness.make_file("runs/resume_fails_after_completion/artifacts/run_provenance.json",
                          "{\"execution_scope\": \"forward_drizzle_m1_m3\"}\n");
        // Tells the fake runner to exit non-zero on the resume-reconstruction
        // call for THIS run_dir, mirroring a real FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH.
        harness.make_file("runs/resume_fails_after_completion/FAIL_RESUME_MARKER", "1\n");

        const auto pre_resume_status = harness.get_json("/api/runs/resume_fails_after_completion/status");
        expect_equal(pre_resume_status["status"].get<std::string>(), "completed",
                     "run completed before resume attempt");

        const auto failing_resume = harness.post_json("/api/runs/resume_fails_after_completion/resume", {
            {"from_phase", "PCC"},
            {"run_dir", "runs/resume_fails_after_completion"},
            {"config_yaml", "data:\n  color_mode: OSC\n"}
        });
        expect_equal(failing_resume["_http_status"].get<long>(), 202L, "failing resume launch accepted");
        const auto failed_job = harness.wait_for_job(failing_resume["job_id"].get<std::string>(), 5.0);
        expect_equal(failed_job["state"].get<std::string>(), "error", "resume job reports error");

        const auto post_resume_status = harness.get_json("/api/runs/resume_fails_after_completion/status");
        expect_equal(post_resume_status["_http_status"].get<long>(), 200L, "status after failed resume attempt");
        expect_equal(post_resume_status["status"].get<std::string>(), "completed",
                     "a failed resume attempt does not overwrite the already-completed run's status");
        expect_true(post_resume_status.contains("resume_attempt") && post_resume_status["resume_attempt"].is_object(),
                    "failed resume attempt is surfaced separately");
        expect_equal(post_resume_status["resume_attempt"]["state"].get<std::string>(), "error",
                     "resume_attempt reports the failed state");

        // The backend applies the SAME downstream-resume section-scope gate
        // the runner itself enforces, checked before any config write or
        // subprocess launch (see downstream_resume_scope_violation). This is
        // exactly the HMS-dialog bug: "Apply & start resume" silently saved
        // an edited config but the re-stretch never visibly ran because the
        // runner rejected out-of-scope drift (e.g. chroma_denoise) after the
        // write already happened. It must now be rejected immediately.
        harness.create_run("hms_resume_scope_check", {
            {{"ts", "2026-03-10T17:00:00Z"}, {"type", "phase_start"}, {"phase_name", "HYPERMETRIC_STRETCH"}},
            {{"ts", "2026-03-10T17:00:01Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"}},
            {{"ts", "2026-03-10T17:00:02Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");
        harness.make_file("runs/hms_resume_scope_check/artifacts/run_provenance.json",
                          "{\"execution_scope\": \"forward_drizzle_m1_m3\"}\n");
        harness.make_file("runs/hms_resume_scope_check/artifacts/config_revisions/orig.yaml",
                          "data:\n  color_mode: OSC\nchroma_denoise:\n  enabled: true\nhypermetric_stretch:\n  sensor_profile: rec709\n");
        harness.make_file("runs/hms_resume_scope_check/artifacts/config_revisions/index.json",
                          "[{\"revision_id\":\"orig_runstart\",\"file_name\":\"orig.yaml\",\"source\":\"run_start\","
                          "\"created_at\":\"2026-03-10T17:00:00Z\",\"run_id\":\"hms_resume_scope_check\"}]\n");

        const auto scope_violation = harness.post_json("/api/runs/hms_resume_scope_check/resume", {
            {"from_phase", "HYPERMETRIC_STRETCH"},
            {"run_dir", "runs/hms_resume_scope_check"},
            {"config_yaml", "data:\n  color_mode: OSC\nchroma_denoise:\n  enabled: false\nhypermetric_stretch:\n  sensor_profile: rec709\n"},
            {"dry_run", true}
        });
        expect_equal(scope_violation["_http_status"].get<long>(), 409L, "out-of-scope HMS resume config rejected");
        expect_equal(scope_violation["error"]["details"]["reason"].get<std::string>(), "config_scope_mismatch",
                     "out-of-scope HMS resume reports config_scope_mismatch");

        const auto scope_ok = harness.post_json("/api/runs/hms_resume_scope_check/resume", {
            {"from_phase", "HYPERMETRIC_STRETCH"},
            {"run_dir", "runs/hms_resume_scope_check"},
            {"config_yaml", "data:\n  color_mode: OSC\nchroma_denoise:\n  enabled: true\nhypermetric_stretch:\n  sensor_profile: \"Sony IMX415 (DWARF II)\"\n"},
            {"dry_run", true}
        });
        expect_equal(scope_ok["_http_status"].get<long>(), 200L, "in-scope-only HMS resume config accepted");
        expect_true(scope_ok.value("feasible", false), "in-scope-only HMS resume reports feasible");

        // After a resume the runner's record is the reference, not the
        // run-start config: chroma_denoise changed there stays accepted, the
        // run-start value is now the out-of-scope one.
        const auto hms_dry_run = [&](const std::string& chroma, const std::string& phase) {
            return harness.post_json("/api/runs/hms_resume_scope_check/resume", {
                {"from_phase", phase},
                {"run_dir", "runs/hms_resume_scope_check"},
                {"config_yaml", "data:\n  color_mode: OSC\nchroma_denoise:\n  enabled: " + chroma +
                                "\nhypermetric_stretch:\n  sensor_profile: rec709\n"},
                {"dry_run", true}
            })["_http_status"].get<long>();
        };
        const auto write_state = [&](const std::string& latest) {
            harness.make_file("runs/hms_resume_scope_check/artifacts/downstream_state.json", nlohmann::json({
                {"schema_version", 1}, {"latest_resume_phase", latest},
                {"config_yaml", "data:\n  color_mode: OSC\nchroma_denoise:\n  enabled: false\n"
                                "hypermetric_stretch:\n  sensor_profile: rec709\n"}}).dump());
        };
        write_state("HYPERMETRIC_STRETCH");
        expect_equal(hms_dry_run("false", "HYPERMETRIC_STRETCH"), 200L, "HMS resume compares with the recorded config");
        expect_equal(hms_dry_run("true", "HYPERMETRIC_STRETCH"), 409L, "the run-start value is out of scope after the resume");
        write_state("PCC");
        expect_equal(hms_dry_run("false", "HYPERMETRIC_STRETCH"), 409L, "HMS resume refused without a current PCC result");
        expect_equal(hms_dry_run("false", "PCC"), 200L, "PCC resume allowed without a current PCC result");
        harness.make_file("runs/hms_resume_scope_check/artifacts/downstream_state.json", "{");
        expect_equal(hms_dry_run("true", "PCC"), 409L, "an unreadable record refuses a later phase");
        expect_equal(hms_dry_run("true", "ASTROMETRY"), 200L, "an unreadable record allows a full downstream resume");

        // GLOBAL_QUALITY/FORWARD_DRIZZLE resume: config sections that never
        // feed the reused reconstruction predecessors are in scope, mirroring
        // the runner's own allowed_reconstruction_resume_sections. This is
        // the actual bug fix -- GLOBAL_QUALITY/FORWARD_DRIZZLE used to
        // require a byte-identical config, making the resume-config editor
        // pointless for them whenever anything at all had changed.
        harness.create_run("global_quality_resume_scope_check", {
            {{"ts", "2026-03-10T18:00:00Z"}, {"type", "phase_start"}, {"phase_name", "GLOBAL_QUALITY"}},
            {{"ts", "2026-03-10T18:00:01Z"}, {"type", "phase_end"}, {"phase_name", "GLOBAL_QUALITY"}, {"status", "ok"}},
            {{"ts", "2026-03-10T18:00:02Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");
        harness.make_file("runs/global_quality_resume_scope_check/artifacts/run_provenance.json",
                          "{\"execution_scope\": \"forward_drizzle_m1_m3\"}\n");
        harness.make_file("runs/global_quality_resume_scope_check/artifacts/config_revisions/orig.yaml",
                          "data:\n  color_mode: OSC\nglobal_metrics:\n  weight_exponent_scale: 1.0\n"
                          "chroma_denoise:\n  enabled: true\nreconstruction:\n  common_overlap_required_fraction: 1.0\n");
        harness.make_file("runs/global_quality_resume_scope_check/artifacts/config_revisions/index.json",
                          "[{\"revision_id\":\"orig_runstart\",\"file_name\":\"orig.yaml\",\"source\":\"run_start\","
                          "\"created_at\":\"2026-03-10T18:00:00Z\",\"run_id\":\"global_quality_resume_scope_check\"}]\n");
        harness.make_file("runs/global_quality_resume_scope_check/artifacts/forward_drizzle_checkpoint.json",
                          "{\"source_cache_retained\":true}\n");
        harness.make_file("runs/global_quality_resume_scope_check/cache/normalized_frames/manifest.json", "{}\n");
        harness.make_file("runs/global_quality_resume_scope_check/cache/source_quality_maps/manifest.json", "{}\n");

        // `reconstruction` stays out of scope even for the reconstruction
        // resume points themselves: reconstruction.quality.pyramid is only
        // consumed while SOURCE_QUALITY_MAPS is (re)built, which a
        // GLOBAL_QUALITY/FORWARD_DRIZZLE resume skips and reuses
        // unvalidated -- an edit there would otherwise be silently ignored.
        const auto reconstruction_out_of_scope = harness.post_json(
            "/api/runs/global_quality_resume_scope_check/resume", {
                {"from_phase", "GLOBAL_QUALITY"},
                {"run_dir", "runs/global_quality_resume_scope_check"},
                {"config_yaml", "data:\n  color_mode: OSC\nglobal_metrics:\n  weight_exponent_scale: 1.0\n"
                                 "chroma_denoise:\n  enabled: true\nreconstruction:\n  common_overlap_required_fraction: 0.9\n"},
                {"dry_run", true}
            });
        expect_equal(reconstruction_out_of_scope["_http_status"].get<long>(), 409L,
                     "reconstruction change rejected for GLOBAL_QUALITY resume");
        expect_equal(reconstruction_out_of_scope["error"]["details"]["reason"].get<std::string>(),
                     "config_scope_mismatch", "reconstruction change has an actionable reason");

        // global_metrics IS in scope for GLOBAL_QUALITY: it is the section
        // that phase exists to let you retune (it re-reads global_metrics to
        // recompute frame weighting), unlike reconstruction above.
        const auto global_metrics_ok = harness.post_json(
            "/api/runs/global_quality_resume_scope_check/resume", {
                {"from_phase", "GLOBAL_QUALITY"},
                {"run_dir", "runs/global_quality_resume_scope_check"},
                {"config_yaml", "data:\n  color_mode: OSC\nglobal_metrics:\n  weight_exponent_scale: 1.2\n"
                                 "chroma_denoise:\n  enabled: true\nreconstruction:\n  common_overlap_required_fraction: 1.0\n"},
                {"dry_run", true}
            });
        expect_equal(global_metrics_ok["_http_status"].get<long>(), 200L,
                     "global_metrics change accepted for GLOBAL_QUALITY resume");
        expect_true(global_metrics_ok.value("feasible", false),
                    "global_metrics change is feasible for GLOBAL_QUALITY resume");

        // The same global_metrics change is OUT of scope for FORWARD_DRIZZLE:
        // that resume point does not recompute GLOBAL_QUALITY, so the edit
        // would be silently ignored instead of applying.
        const auto global_metrics_forward_drizzle = harness.post_json(
            "/api/runs/global_quality_resume_scope_check/resume", {
                {"from_phase", "FORWARD_DRIZZLE"},
                {"run_dir", "runs/global_quality_resume_scope_check"},
                {"config_yaml", "data:\n  color_mode: OSC\nglobal_metrics:\n  weight_exponent_scale: 1.2\n"
                                 "chroma_denoise:\n  enabled: true\nreconstruction:\n  common_overlap_required_fraction: 1.0\n"},
                {"dry_run", true}
            });
        expect_equal(global_metrics_forward_drizzle["_http_status"].get<long>(), 409L,
                     "global_metrics change rejected for FORWARD_DRIZZLE resume");
        expect_equal(global_metrics_forward_drizzle["error"]["details"]["reason"].get<std::string>(),
                     "config_scope_mismatch",
                     "global_metrics change on FORWARD_DRIZZLE has an actionable reason");

        // A downstream-only section change (chroma_denoise) IS in scope for
        // both reconstruction resume points.
        const auto chroma_ok_for_forward_drizzle = harness.post_json(
            "/api/runs/global_quality_resume_scope_check/resume", {
                {"from_phase", "FORWARD_DRIZZLE"},
                {"run_dir", "runs/global_quality_resume_scope_check"},
                {"config_yaml", "data:\n  color_mode: OSC\nglobal_metrics:\n  weight_exponent_scale: 1.0\n"
                                 "chroma_denoise:\n  enabled: false\nreconstruction:\n  common_overlap_required_fraction: 1.0\n"},
                {"dry_run", true}
            });
        expect_equal(chroma_ok_for_forward_drizzle["_http_status"].get<long>(), 200L,
                     "downstream-only section change accepted for FORWARD_DRIZZLE resume");
        expect_true(chroma_ok_for_forward_drizzle.value("feasible", false),
                    "downstream-only section change is feasible for FORWARD_DRIZZLE resume");

        // Runs without forward-drizzle provenance cannot be resumed; the
        // runner would fail its provenance check anyway, so the backend
        // rejects early with a clear error.
        harness.create_run("legacy_run_no_provenance", {
            {{"ts", "2026-03-10T15:00:00Z"}, {"type", "run_start"}, {"input_dir", (harness.fixture_root() / "input").string()}},
            {{"ts", "2026-03-10T15:00:01Z"}, {"type", "phase_start"}, {"phase_name", "TILE_RECONSTRUCTION"}},
            {{"ts", "2026-03-10T15:00:02Z"}, {"type", "phase_end"}, {"phase_name", "TILE_RECONSTRUCTION"}, {"status", "ok"}},
            {{"ts", "2026-03-10T15:00:03Z"}, {"type", "run_end"}, {"success", true}}
        }, "OSC");
        const auto legacy_resume = harness.post_json("/api/runs/legacy_run_no_provenance/resume", {
            {"from_phase", "FORWARD_DRIZZLE"},
            {"run_dir", (harness.fixture_root() / "runs" / "legacy_run_no_provenance").string()},
            {"dry_run", true}
        });
        expect_equal(legacy_resume["_http_status"].get<long>(), 409L,
                     "legacy run without forward-drizzle provenance rejected");
        expect_equal(legacy_resume["error"]["details"]["reason"].get<std::string>(),
                     "run_scope_unsupported", "legacy run scope rejection reason");
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
