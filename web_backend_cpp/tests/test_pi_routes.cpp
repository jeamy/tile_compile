#include "backend_test_harness.hpp"
#include "pi_store_test_support.hpp"
#include "fake_sidecar.hpp"
#include "services/pi/pi_decision_record_store.hpp"
#include "services/pi/pi_decision_state.hpp"
#include "services/pi/pi_preview_store.hpp"
#include "services/pi/pi_decision_writes.hpp"
#include "services/pi/pi_assistant_event_store.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <fitsio.h>

using backend_test::FakeSidecar;
using backend_test::FakeMultiSidecar;

static void create_minimal_fits(const std::filesystem::path& path, int width = 64, int height = 64) {
    fitsfile* fptr = nullptr;
    int status = 0;
    long naxes[2] = {width, height};
    std::filesystem::create_directories(path.parent_path());
    if (fits_create_file(&fptr, path.string().c_str(), &status)) {
        fits_report_error(stderr, status);
        throw std::runtime_error("fits_create_file failed");
    }
    if (fits_create_img(fptr, 16, 2, naxes, &status)) {
        fits_report_error(stderr, status);
        fits_close_file(fptr, &status);
        throw std::runtime_error("fits_create_img failed");
    }
    std::vector<short> pixels(static_cast<size_t>(width) * height, 0);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            pixels[y * width + x] = static_cast<short>(
                ((x + y) * 32000) / (width + height - 2));
        }
    }
    long first[2] = {1, 1};
    if (fits_write_pix(fptr, TSHORT, first, pixels.size(), pixels.data(), &status)) {
        fits_report_error(stderr, status);
        fits_close_file(fptr, &status);
        throw std::runtime_error("fits_write_pix failed");
    }
    fits_close_file(fptr, &status);
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    std::atomic<int> jev_sidecar_posts{0};
    FakeMultiSidecar jev_sidecar([&](const std::string& method, const std::string& path, const nlohmann::json& body)
        -> std::pair<int, nlohmann::json> {
        if (method == "GET" && path == "/decisions/status") {
            return {200, {{"mode", "suggest"}, {"model", "typesafe/jev-1.13"},
                          {"has_api_key", true}, {"allow_experimental_suggestions", true}}};
        }
        if (method == "POST" && path == "/decisions/settings") {
            return {200, {{"mode", body.value("mode", std::string("suggest"))},
                          {"model", "typesafe/jev-1.13"},
                          {"has_api_key", true},
                          {"allow_experimental_suggestions", body.value("allow_experimental_suggestions", true)}}};
        }
        if (method == "POST" && path == "/decisions/test") {
            return {200, {{"ok", true}, {"status", "ok"}, {"model_reported", "typesafe/jev-1.13-20260917"}}};
        }
        if (method == "GET" && path.rfind("/decisions/log", 0) == 0) {
            return {200, {{"entries", nlohmann::json::array({{{"request_id", "log_fixture_1"}, {"status", "ok"}}})}}};
        }
        if (method == "POST" && path == "/decisions") {
            ++jev_sidecar_posts;
            std::string pick = "keep_current";
            for (const auto& c : body.value("allowed_candidates", nlohmann::json::array())) {
                if (c.is_string()) {
                    const std::string id = c.get<std::string>();
                    if (id != "keep_current" && id != "insufficient_evidence") pick = id;
                }
            }
            return {200, {
                {"request_id", body.value("request_id", std::string("req_1"))},
                {"state_hash", body.value("state_hash", std::string())},
                {"status", "ok"},
                {"model_requested", "typesafe/jev-1.13"},
                {"model_reported", "typesafe/jev-1.13-20260917"},
                {"selection", {{"candidate_id", pick}, {"probabilities", {{pick, 0.88}}}, {"provider_confidence", 0.88}}},
                {"usage", {{"input_tokens", 12}, {"output_tokens", 2}, {"cost", 0.00001}}},
                {"generation_id", "gen-harness-1"}
            }};
        }
        return {404, {{"error", "not_found"}, {"message", "not found"}}};
    });
    try {
        jev_sidecar.start();
        harness.set_env("AI_AGENT_URL", jev_sidecar.url());
        harness.start();

        const auto empty_records = harness.get_json("/api/pi/decision-records?limit=20");
        expect_equal(empty_records["_http_status"].get<long>(), 200L, "decision records read endpoint");
        expect_true(empty_records["items"].empty(), "no synthetic decision records");
        expect_equal(harness.get_json("/api/pi/decision-records/unknown")["_http_status"].get<long>(), 404L,
                     "unknown decision record");
        const auto reason_catalog = harness.get_json("/api/pi/reason-codes");
        expect_equal(reason_catalog["_http_status"].get<long>(), 200L, "user reason catalog status");
        expect_equal(reason_catalog["schema_version"].get<std::string>(), "pi.user-reason-codes.v1", "user reason schema");
        expect_equal(reason_catalog["catalog_version"].get<std::string>(), "1", "user reason catalog version");
        const auto retention = harness.get_json("/api/pi/retention");
        expect_equal(retention["_http_status"].get<long>(), 200L, "retention policy status");
        expect_equal(retention["schema_version"].get<std::string>(), "pi.retention-policy.v1", "retention policy schema");
        expect_equal(harness.post_json("/api/pi/retention/maintenance", nlohmann::json::object())["_http_status"].get<long>(),
                     400L, "maintenance requires confirmation");
        expect_equal(harness.post_json("/api/pi/retention/backup", nlohmann::json::object())["_http_status"].get<long>(),
                     400L, "manual backup requires confirmation");
        const auto manual_backup = harness.post_json("/api/pi/retention/backup", {{"confirmed", true}});
        expect_equal(manual_backup["_http_status"].get<long>(), 200L, "confirmed manual backup succeeds");
        expect_true(manual_backup["backup_id"].is_string(), "manual backup returns managed backup id");
        expect_equal(harness.post_json("/api/pi/retention/restore", nlohmann::json::object())["_http_status"].get<long>(),
                     400L, "restore requires confirmation and explicit backup id");
        expect_equal(harness.post_json("/api/pi/retention/reset", {{"confirmed", true}, {"categories", nlohmann::json::array()}})["_http_status"].get<long>(),
                     400L, "reset requires explicit nonempty categories");
        expect_equal(static_cast<long>(reason_catalog["domains"]["config"].size()), 10L, "config reason count");
        expect_equal(static_cast<long>(reason_catalog["domains"]["image"].size()), 8L, "image reason count");

        const auto initial = harness.get_json("/api/pi/context");
        expect_equal(initial["_http_status"].get<long>(), 200L, "pi context status");
        expect_equal(initial["schema_version"].get<std::string>(), "pi.context-overview.v1", "pi context schema");
        expect_equal(initial["privacy_class"].get<std::string>(), "metadata_only", "pi context privacy");
        expect_true(initial["runtime"]["project_root"].contains("name"), "pi context has project root summary");
        expect_true(initial["runtime"]["runs_dir"].contains("name"), "pi context has runs dir summary");
        expect_true(initial["jobs"].is_array(), "pi context jobs array");

        const auto input_dir = harness.make_file("lights/frame_0.fits", "fixture");
        const auto scan = harness.post_json("/api/scan", {
            {"input_dir", input_dir.parent_path().string()},
            {"frames_min", 1}
        });
        expect_equal(scan["_http_status"].get<long>(), 200L, "scan launch status");
        const std::string job_id = scan["job_id"].get<std::string>();
        const auto final_job = harness.wait_for_job(job_id);
        expect_equal(final_job["state"].get<std::string>(), "ok", "scan job ok: " + final_job.dump());

        const auto with_scan = harness.get_json("/api/pi/context");
        expect_equal(with_scan["_http_status"].get<long>(), 200L, "pi context with scan status");
        expect_true(!with_scan["latest_scan_job"].is_null(), "pi context latest scan available");
        expect_equal(with_scan["latest_scan_job"]["type"].get<std::string>(), "scan", "pi context latest scan type");
        expect_true(with_scan["latest_scan_job"]["result"].contains("frames_detected"), "pi context scan result compact");

        const auto tools = harness.get_json("/api/pi/tools");
        expect_equal(tools["_http_status"].get<long>(), 200L, "pi tools list status");
        expect_equal(tools["schema_version"].get<std::string>(), "pi.tools-list.v1", "pi tools list schema");
        expect_equal(tools["tool_registry_version"].get<std::string>(), "1.1.0", "pi tool registry version");
        expect_true(tools["tools"].is_array(), "pi tools array");
        expect_true(tools["tools"].size() >= 2, "pi tools list contains initial tools");
        bool found_bge_preview_tool = false;
        bool found_hms_preview_tool = false;
        bool found_resume_preview_tool = false;
        for (const auto& tool : tools["tools"]) {
            const auto name = tool.value("name", std::string());
            expect_true(tool.value("read_only", false), "pi tool is read-only");
            expect_true(tool.value("mutation_free", false), "pi tool is mutation-free");
            expect_equal(tool["write_policy"].get<std::string>(),
                         "no_direct_writes_use_action_plan_preview_apply",
                         "pi tool write policy");
            if (name == "preview.bge.plan") found_bge_preview_tool = true;
            if (name == "preview.hms.plan") found_hms_preview_tool = true;
            if (name == "preview.resume.plan") {
                found_resume_preview_tool = true;
                const auto& schema = tool["input_schema"];
                expect_true(schema["properties"].contains("run_id"),
                            "pi resume tool schema declares run_id");
                expect_true(schema["properties"].contains("from_phase"),
                            "pi resume tool schema declares from_phase");
                expect_true(schema["properties"].contains("phase"),
                            "pi resume tool schema declares phase alias");
                expect_true(!schema["additionalProperties"].get<bool>(),
                            "pi resume tool schema rejects unknown properties");
            }
        }
        expect_true(found_bge_preview_tool, "pi tools list contains bge preview plan");
        expect_true(found_hms_preview_tool, "pi tools list contains hms preview plan");
        expect_true(found_resume_preview_tool, "pi tools list contains generic resume preview plan");

        const auto context_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "context.overview"},
            {"input", nlohmann::json::object()}
        });
        expect_equal(context_tool["_http_status"].get<long>(), 200L, "pi context tool status");
        expect_true(context_tool["ok"].get<bool>(), "pi context tool ok");
        expect_equal(context_tool["result"]["schema_version"].get<std::string>(), "pi.context-overview.v1",
                     "pi context tool result schema");

        const auto schema_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "config.schema.summary"},
            {"input", nlohmann::json::object()}
        });
        expect_equal(schema_tool["_http_status"].get<long>(), 200L, "pi schema tool status");
        expect_true(schema_tool["ok"].get<bool>(), "pi schema tool ok");
        expect_true(schema_tool["result"].contains("available"), "pi schema tool availability field");

        const auto unknown = harness.post_json("/api/pi/tools/call", {
            {"name", "missing.tool"},
            {"input", nlohmann::json::object()}
        });
        expect_equal(unknown["_http_status"].get<long>(), 404L, "pi unknown tool status");
        expect_true(!unknown["ok"].get<bool>(), "pi unknown tool not ok");

        const auto answer = harness.post_json("/api/pi/assistant/ask", {
            {"question", "Was sagt der letzte Scan zu den Frames?"}
        });
        expect_equal(answer["_http_status"].get<long>(), 200L, "pi assistant ask status");
        expect_equal(answer["schema_version"].get<std::string>(), "pi.assistant-answer.v1", "pi assistant answer schema");
        expect_equal(answer["mode"].get<std::string>(), "local_read_only", "pi assistant mode");
        expect_true(answer["answer"].get<std::string>().find("Frames") != std::string::npos,
                    "pi assistant scan answer mentions frames");
        expect_true(answer["evidence"].is_array() && !answer["evidence"].empty(), "pi assistant evidence present");

        const auto run_dir = harness.create_run("pi_fixture_run", {
            {{"type", "phase_start"}, {"phase_name", "BGE"}},
            {{"type", "phase_end"}, {"phase_name", "BGE"}, {"status", "ok"}}
        });
        harness.make_file("runs/pi_fixture_run/artifacts/bge.json", "{\"ok\":true}\n");
        harness.make_file("runs/pi_fixture_run/artifacts/stats.json", "{\"phase_issues\":[],\"summary\":{\"status\":\"ok\"}}\n");

        const auto artifact_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "run.artifacts.summary"},
            {"input", {{"run_id", "pi_fixture_run"}}}
        });
        expect_equal(artifact_tool["_http_status"].get<long>(), 200L, "pi artifact tool status");
        expect_true(artifact_tool["ok"].get<bool>(), "pi artifact tool ok");
        expect_equal(artifact_tool["result"]["run_id"].get<std::string>(), "pi_fixture_run", "pi artifact run id");
        expect_true(artifact_tool["result"]["artifacts"]["count"].get<int>() >= 2, "pi artifact count");

        const auto report_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "run.report.summary"},
            {"input", {{"run_id", "pi_fixture_run"}}}
        });
        expect_equal(report_tool["_http_status"].get<long>(), 200L, "pi report tool status");
        expect_true(report_tool["ok"].get<bool>(), "pi report tool ok");
        expect_true(report_tool["result"]["report_stats_available"].get<bool>(), "pi report stats available");

        const auto bge_preview_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "preview.bge.plan"},
            {"input", {{"run_id", "pi_fixture_run"}}}
        });
        expect_equal(bge_preview_tool["_http_status"].get<long>(), 200L, "pi bge preview tool status");
        expect_true(bge_preview_tool["ok"].get<bool>(), "pi bge preview tool ok");
        expect_equal(bge_preview_tool["result"]["schema_version"].get<std::string>(), "pi.preview-plan.v1",
                     "pi bge preview schema");
        expect_equal(bge_preview_tool["result"]["phase"].get<std::string>(), "BGE", "pi bge preview phase");
        expect_true(bge_preview_tool["result"]["mutation_free"].get<bool>(), "pi bge preview mutation free");
        expect_true(!bge_preview_tool["result"]["safety"]["will_start_job"].get<bool>(), "pi bge preview no job start");
        expect_true(bge_preview_tool["result"]["ready"].get<bool>(), "pi bge preview ready");
        expect_equal(bge_preview_tool["result"]["phase_state"]["phase"].get<std::string>(), "BGE",
                     "pi bge preview includes phase state");
        expect_true(bge_preview_tool["result"]["artifact_summary"]["count"].get<int>() >= 2,
                    "pi bge preview includes artifact summary");
        expect_true(bge_preview_tool["result"]["report_stats_available"].get<bool>(),
                    "pi bge preview includes report stats availability");

        const auto hms_preview_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "preview.hms.plan"},
            {"input", {{"run_id", "pi_fixture_run"}}}
        });
        expect_equal(hms_preview_tool["_http_status"].get<long>(), 200L, "pi hms preview tool status");
        expect_true(hms_preview_tool["ok"].get<bool>(), "pi hms preview tool ok");
        expect_equal(hms_preview_tool["result"]["phase"].get<std::string>(), "HYPERMETRIC_STRETCH",
                     "pi hms preview phase");

        const auto resume_preview_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "preview.resume.plan"},
            {"input", {{"run_id", "pi_fixture_run"}, {"from_phase", "BGE"}}}
        });
        expect_equal(resume_preview_tool["_http_status"].get<long>(), 200L, "pi resume preview tool status");
        expect_true(resume_preview_tool["ok"].get<bool>(), "pi resume preview tool ok");
        expect_equal(resume_preview_tool["result"]["tool_action"].get<std::string>(), "preview.resume",
                     "pi resume preview action type");
        expect_equal(resume_preview_tool["result"]["planned_command"]["args"][4].get<std::string>(), "BGE",
                     "pi resume preview planned phase");

        const auto pcc_preview_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "preview.resume.plan"},
            {"input", {{"run_id", "pi_fixture_run"}, {"from_phase", "PCC"}}}
        });
        expect_equal(pcc_preview_tool["_http_status"].get<long>(), 200L, "pi pcc preview tool status");
        expect_true(pcc_preview_tool["ok"].get<bool>(), "pi pcc preview tool ok");
        expect_equal(pcc_preview_tool["result"]["phase"].get<std::string>(), "PCC",
                     "pi pcc preview phase");

        const auto invalid_bge_preview_tool = harness.post_json("/api/pi/tools/call", {
            {"name", "preview.bge.plan"},
            {"input", {{"run_id", "pi_fixture_run"}, {"yaml", "data:\n  color_mode: OSC\ninvalid: true\n"}}}
        });
        expect_equal(invalid_bge_preview_tool["_http_status"].get<long>(), 200L, "pi invalid bge preview tool status");
        expect_true(invalid_bge_preview_tool["ok"].get<bool>(), "pi invalid bge preview tool ok");
        expect_true(!invalid_bge_preview_tool["result"]["ready"].get<bool>(), "pi invalid bge preview not ready");
        expect_true(!invalid_bge_preview_tool["result"]["config_valid"].get<bool>(), "pi invalid bge config invalid");

        harness.create_run("pi_failed_prerequisite", {
            {{"type", "phase_start"}, {"phase_name", "SCAN_INPUT"}},
            {{"type", "phase_end"}, {"phase_name", "SCAN_INPUT"}, {"status", "failed"}}
        });
        const auto blocked_bge_preview = harness.post_json("/api/pi/tools/call", {
            {"name", "preview.bge.plan"},
            {"input", {{"run_id", "pi_failed_prerequisite"}}}
        });
        expect_equal(blocked_bge_preview["_http_status"].get<long>(), 200L,
                     "pi blocked bge preview status");
        expect_true(!blocked_bge_preview["result"]["prerequisites"]["ok"].get<bool>(),
                    "pi blocked bge preview reports failed prerequisite");
        expect_true(!blocked_bge_preview["result"]["ready"].get<bool>(),
                    "pi blocked bge preview is not ready");

        harness.post_json("/api/runs/pi_fixture_run/set-current", nlohmann::json::object());
        const auto report_answer = harness.post_json("/api/pi/assistant/ask", {
            {"question", "Welche Report Artefakte und Phasenprobleme gibt es?"}
        });
        expect_equal(report_answer["_http_status"].get<long>(), 200L, "pi report assistant status");
        expect_true(report_answer["answer"].get<std::string>().find("Artefakte") != std::string::npos,
                    "pi report assistant mentions artifacts");
        expect_true(report_answer["evidence"].size() >= 2, "pi report assistant evidence count");

        const auto run_chat = harness.post_json("/api/pi/run-chat", {
            {"run_id", "pi_fixture_run"},
            {"message", "Unten im Zentrum Sterne mit schwarzen Zentren. Der Nebel, in dem diese Sterne sind, ist abgeschnitten und kaum zu erkennen. Loesungsmoeglichkeiten?"}
        });
        expect_equal(run_chat["_http_status"].get<long>(), 200L, "pi run chat status");
        expect_equal(run_chat["schema_version"].get<std::string>(), "pi.run-chat-answer.v1", "pi run chat schema");
        expect_equal(run_chat["context"]["schema_version"].get<std::string>(), "pi.run-chat-context.v1", "pi run chat context schema");
        expect_true(run_chat["context"]["problem_hints"].is_array() && run_chat["context"]["problem_hints"].size() >= 3,
                    "pi run chat detects problem hints");
        bool saw_black_star_cores = false;
        for (const auto& hint : run_chat["context"]["problem_hints"]) {
            if (hint.value("id", std::string()) == "black_star_cores") saw_black_star_cores = true;
        }
        expect_true(saw_black_star_cores, "pi run chat detects black star centers");
        expect_true(run_chat["likely_causes"].is_array() && !run_chat["likely_causes"].empty(),
                    "pi run chat likely causes");
        expect_true(run_chat["checks"].is_array() && !run_chat["checks"].empty(), "pi run chat checks");
        expect_true(run_chat["recommendations"].is_array() && !run_chat["recommendations"].empty(),
                    "pi run chat recommendations");
        expect_true(run_chat["evidence"].is_array() && run_chat["evidence"].size() >= 2, "pi run chat evidence");
        expect_equal(run_chat["resume_recommendation"]["from_phase"].get<std::string>(),
                     "COMMON_OVERLAP", "pi run chat resume phase recommendation");
        expect_true(run_chat["resume_recommendation"].contains("execution_note"),
                    "pi run chat resume explains full rerun phase");
        expect_true(run_chat["action_plan_validation"]["valid"].get<bool>(), "pi run chat action plan valid");

        const auto run_chat_followup = harness.post_json("/api/pi/run-chat", {
            {"run_id", "pi_fixture_run"},
            {"message", "Welche dieser Empfehlungen war in deiner vorherigen Antwort am wichtigsten?"}
        });
        expect_equal(run_chat_followup["_http_status"].get<long>(), 200L, "pi run chat followup status");
        expect_true(run_chat_followup["context"]["conversation"]["previous_turn_count"].get<long>() >= 1,
                    "pi run chat followup uses persisted previous turns");
        expect_true(run_chat_followup["summary"].get<std::string>().find("Folgefrage") != std::string::npos,
                    "pi run chat followup summary marks continuation");
        expect_true(run_chat_followup["action_plan"]["suppressed_repeated_actions"].is_array() &&
                    !run_chat_followup["action_plan"]["suppressed_repeated_actions"].empty(),
                    "pi run chat followup suppresses repeated parameter suggestions");

        const auto run_chat_no_improvement = harness.post_json("/api/pi/run-chat", {
            {"run_id", "pi_fixture_run"},
            {"message", "Das Ergebnis ist gleich geblieben, keine Verbesserung. Was nun?"}
        });
        expect_equal(run_chat_no_improvement["_http_status"].get<long>(), 200L, "pi run chat negative learning status");
        expect_true(run_chat_no_improvement.contains("negative_learning"),
                    "pi run chat records negative learning when repeated suggestions did not help");
        expect_true(!run_chat_no_improvement["negative_learning"].value("memory_id", std::string()).empty(),
                    "pi run chat negative learning returns memory id");

        const auto saved_chat_history = harness.post_json("/api/pi/run-chat/history", {
            {"run_id", "pi_fixture_run"},
            {"history", {
                {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Was tun?"}}})},
                {"turns", nlohmann::json::array({{{"message", "Was tun?"}, {"result", run_chat}}})}
            }}
        });
        expect_equal(saved_chat_history["_http_status"].get<long>(), 200L, "pi run chat history save status");
        expect_true(static_cast<long>(saved_chat_history["turns"].size()) >= 2L, "pi run chat history saved turn merge");
        const auto loaded_chat_history = harness.get_json("/api/pi/run-chat/history?run_id=pi_fixture_run");
        expect_equal(loaded_chat_history["_http_status"].get<long>(), 200L, "pi run chat history load status");
        expect_true(static_cast<long>(loaded_chat_history["turns"].size()) >= 2L, "pi run chat history loaded merged turns");

        const auto storage_default = harness.get_json("/api/pi/storage");
        expect_equal(storage_default["_http_status"].get<long>(), 200L, "pi storage default status");
        expect_equal(storage_default["schema_version"].get<std::string>(), "pi.storage.v1", "pi storage schema");
        expect_true(!storage_default["configured"].get<bool>(), "pi storage initially uses default");

        const auto memory_dir = harness.fixture_root() / "pi_custom_storage";
        const auto storage_saved = harness.post_json("/api/pi/storage", {
            {"storage_dir", memory_dir.string()}
        });
        expect_equal(storage_saved["_http_status"].get<long>(), 200L, "pi storage save status");
        expect_true(storage_saved["configured"].get<bool>(), "pi storage marked configured");
        expect_equal(storage_saved["storage_dir"].get<std::string>(), memory_dir.string(), "pi storage saved path");
        std::filesystem::create_directories(memory_dir);
        {
            std::ofstream legacy(memory_dir / "memories.jsonl");
            legacy << nlohmann::json{
                {"schema_version", "pi.memory.v1"},
                {"memory_id", "legacy_must_be_ignored"},
                {"status", "candidate"},
                {"type", "optimization"}
            }.dump() << "\n";
            PiStoreSeed out(memory_dir, "memories");
            out << nlohmann::json{
                {"schema_version", "pi.memory.v2"},
                {"memory_id", "mem_route_fixture"},
                {"id", "mem_route_fixture"},
                {"status", "candidate"},
                {"type", "optimization"},
                {"privacy_class", "metadata_only"},
                {"context_signature", {
                    {"schema_version", "pi.context_signature.v1"},
                    {"target", {{"object_name", "M42"}, {"object_type", "nebula"}}},
                    {"acquisition", {{"camera_name", "ASI2600MC"}, {"camera_type", "OSC"}, {"filters", nlohmann::json::array({"HaOIII"})}}},
                    {"pipeline", {{"affected_paths", nlohmann::json::array({"data.color_mode"})}}},
                    {"problem", {{"classes", nlohmann::json::array({"faint_nebula"})}}}
                }},
                {"scope", {
                    {"applies_when", nlohmann::json::array({"matching context"})},
                    {"does_not_apply_when", nlohmann::json::array({"different target class"})},
                    {"confidence", 0.5}
                }},
                {"recommendation", {{"patch", nlohmann::json::array({{{"path", "data.color_mode"}, {"value", "MONO"}}})}}},
                {"evidence", {{"validation", "fixture"}}},
                {"outcome", {{"validation_valid", true}, {"applied_count", 1}}},
                {"review", {{"status", "candidate"}, {"reviewed_by", nullptr}, {"reviewed_at", nullptr}, {"notes", ""}}},
                {"retrieval", {{"keywords", nlohmann::json::array({"data.color_mode"})}, {"negative", false}}}
            }.dump() << "\n";
        }
        const auto memories = harness.get_json("/api/pi/memories?limit=20");
        expect_equal(memories["_http_status"].get<long>(), 200L, "pi memories list status");
        expect_equal(memories["schema_version"].get<std::string>(), "pi.memories-list.v1", "pi memories list schema");
        expect_equal(static_cast<long>(memories["items"].size()), 1L, "pi memories list count");
        expect_equal(memories["items"][0]["memory_id"].get<std::string>(), "mem_route_fixture",
                     "pi memories ignores legacy v1 store");

        const auto memory_review = harness.post_json("/api/pi/memories/mem_route_fixture/review", {
            {"status", "accepted"},
            {"reviewer", "fixture"},
            {"request_id", "review-1"},
            {"rationale", {{"user", {{"reason_codes", nlohmann::json::array({"evidence_insufficient"})},
                                      {"catalog_version", "1"}, {"text", "checked"},
                                      {"no_reason_given", false}}}}},
            {"note", "useful"},
            {"outcome", {{"validation_valid", true}, {"report_status", "ok"}}},
            {"scope", {
                {"applies_when", nlohmann::json::array({"M42 OSC HaOIII"})},
                {"does_not_apply_when", nlohmann::json::array({"galaxy mono"})},
                {"confidence", 0.8}
            }}
        });
        expect_equal(memory_review["_http_status"].get<long>(), 200L, "pi memory review status");
        expect_true(memory_review["ok"].get<bool>(), "pi memory review ok");
        expect_true(memory_review["review"]["outcome"]["validation_valid"].get<bool>(),
                    "pi memory review stores outcome metadata");
        expect_equal(memory_review["review"]["scope"]["applies_when"][0].get<std::string>(),
                     "M42 OSC HaOIII",
                     "pi memory review stores scope metadata");
        expect_equal(memory_review["decision"]["kind"].get<std::string>(), "memory_review",
                     "memory review writes a Decision Record");
        expect_equal(memory_review["decision"]["memory_id"].get<std::string>(), "mem_route_fixture",
                     "memory review links its Decision Record");
        expect_equal(memory_review["decision"]["rationale"]["user"]["reason_codes"][0].get<std::string>(),
                     "evidence_insufficient", "memory review keeps the validated reason");
        const auto duplicate_review = harness.post_json("/api/pi/memories/mem_route_fixture/review", {
            {"status", "rejected"}, {"request_id", "review-1"}
        });
        expect_true(duplicate_review["decision"]["duplicate"].get<bool>(), "retry returns the existing decision");
        expect_equal(duplicate_review["decision"]["decision_id"].get<std::string>(),
                     memory_review["decision"]["decision_id"].get<std::string>(), "retry keeps decision identity");
        const auto invalid_review = harness.post_json("/api/pi/memories/mem_route_fixture/review", {
            {"status", "rejected"}, {"request_id", "review-2"},
            {"rationale", {{"user", {{"reason_codes", nlohmann::json::array({"not_in_catalog"})},
                                      {"catalog_version", "1"}}}}}
        });
        expect_equal(invalid_review["_http_status"].get<long>(), 400L, "invalid reason blocks review");
        const auto failed_record = harness.post_json("/api/pi/memories/mem_route_fixture/review", {
            {"status", "rejected"}, {"request_id", "review-3"},
            {"rationale", {{"user", {{"reason_codes", nlohmann::json::array({"artifacts"})},
                                      {"catalog_version", "1"}, {"no_reason_given", true}}}}}
        });
        expect_equal(failed_record["_http_status"].get<long>(), 400L, "record validation rejects contradictory rationale");

        const auto accepted_memories = harness.get_json("/api/pi/memories?status=accepted");
        expect_equal(accepted_memories["_http_status"].get<long>(), 200L, "pi accepted memories status");
        expect_equal(static_cast<long>(accepted_memories["items"].size()), 1L, "pi accepted memories count");
        const auto memory_index = harness.get_json("/api/pi/memories/index");
        expect_equal(memory_index["_http_status"].get<long>(), 200L, "pi memory index status");
        expect_equal(memory_index["schema_version"].get<std::string>(), "pi.memory-indices.v2",
                     "pi memory index schema");
        expect_true(memory_index["by_target"]["m42"].is_array(), "pi memory index by target");
        expect_true(memory_index["by_camera"]["asi2600mc"].is_array(), "pi memory index by camera");
        expect_true(memory_index["by_filter"]["haoiii"].is_array(), "pi memory index by filter");
        expect_true(memory_index["by_problem"]["faint_nebula"].is_array(), "pi memory index by problem");

        tile_compile::pi::PiDecisionRecordStore decision_store(harness.fixture_root() / "runs" / ".pi_memory");
        nlohmann::json export_record = nlohmann::json::object();
        export_record["schema_version"] = tile_compile::pi::kDecisionRecordSchemaVersion;
        export_record["kind"] = "config_reject";
        export_record["actor"] = "user";
        export_record["origin"] = "live";
        export_record["privacy_class"] = "metadata_plus_user_text";
        export_record["decision_id"] = "export_privacy_fixture";
        export_record["context_ref"] = {{"context_id", "ctx_export"}, {"run_uid", "run_export"}};
        export_record["subject"] = {{"paths", nlohmann::json::array({{{"path", "/private/user/run/config.yaml"}}})}};
        export_record["rationale"] = {
            {"user", {{"reason_codes", nlohmann::json::array({"other"})}, {"catalog_version", "v1"},
                       {"text", "private export sentinel"}, {"no_reason_given", false}}},
            {"basis", nlohmann::json::array()}
        };
        decision_store.append(export_record);
        const auto record_export = harness.get_json("/api/pi/decision-records/export");
        expect_equal(record_export["_http_status"].get<long>(), 200L, "decision record privacy export status");
        expect_equal(record_export["schema_version"].get<std::string>(), "pi.decision-records-export.v1", "decision record export schema");
        expect_true(record_export.dump().find("private export sentinel") == std::string::npos, "decision record export omits user free text");
        expect_true(record_export.dump().find("/private/user/run") == std::string::npos, "decision record export omits path metadata");
        expect_true(decision_store.get("export_privacy_fixture")["rationale"]["user"]["text"].get<std::string>() == "private export sentinel",
                    "export omission does not mutate source record");

        const auto exported_memories = harness.get_json("/api/pi/memories/export?privacy=metadata_only");
        expect_equal(exported_memories["_http_status"].get<long>(), 200L, "pi memories export status");
        expect_equal(exported_memories["schema_version"].get<std::string>(), "pi.memories-export.v2",
                     "pi memories export schema");
        expect_equal(static_cast<long>(exported_memories["memory_count"].get<size_t>()), 1L,
                     "pi memories export count");

        const auto import_preview = harness.post_json("/api/pi/memories/import", {
            {"bundle", exported_memories},
            {"dry_run", true}
        });
        expect_equal(import_preview["_http_status"].get<long>(), 200L, "pi memories import dry-run status");
        expect_true(import_preview["dry_run"].get<bool>(), "pi memories import dry-run flag");

        const auto dedupe_preview = harness.post_json("/api/pi/memories/dedupe", {
            {"dry_run", true}
        });
        expect_equal(dedupe_preview["_http_status"].get<long>(), 200L, "pi memories dedupe dry-run status");
        expect_true(dedupe_preview["dry_run"].get<bool>(), "pi memories dedupe dry-run flag");

        const auto retrieved_memories = harness.post_json("/api/pi/memories/retrieve", {
            {"query", {
                {"type", "optimization"},
                {"config_updates", nlohmann::json::array({{{"path", "data.color_mode"}, {"value", "MONO"}}})}
            }},
            {"limit", 5}
        });
        expect_equal(retrieved_memories["_http_status"].get<long>(), 200L, "pi memory retrieve status");
        expect_equal(retrieved_memories["schema_version"].get<std::string>(), "pi.memory-retrieval.v2",
                     "pi memory retrieval schema");
        expect_equal(static_cast<long>(retrieved_memories["matches"].size()), 1L, "pi memory retrieve match count");
        expect_true(retrieved_memories.contains("warnings"), "pi memory retrieval includes warnings");

        const auto memory_outcome = harness.post_json("/api/pi/memories/mem_route_fixture/outcome", {
            {"result", "no_improvement"},
            {"feedback", "same output after resume"},
            {"before", {{"quality_score", 0.60}}},
            {"after", {{"quality_score", 0.60}}},
            {"outcome", {
                {"api_key", "secret_should_not_persist"},
                {"preview_path", "/media/private/stacked_rgb_hms.fits"}
            }}
        });
        expect_equal(memory_outcome["_http_status"].get<long>(), 200L, "pi memory outcome evaluator status");
        expect_equal(memory_outcome["outcome"]["verdict"].get<std::string>(), "unchanged",
                     "pi memory outcome evaluator detects unchanged result");
        expect_equal(memory_outcome["review"]["status"].get<std::string>(), "rejected",
                     "pi memory outcome evaluator recommends rejected for unchanged result");
        expect_equal(memory_outcome["review"]["outcome"]["api_key"].get<std::string>(), "<redacted>",
                     "pi memory outcome redacts api keys");
        expect_equal(memory_outcome["review"]["outcome"]["preview_path"]["redacted"].get<std::string>(), "absolute_path",
                     "pi memory outcome redacts absolute paths");

        const auto rejected_memories = harness.get_json("/api/pi/memories?status=rejected");
        expect_equal(rejected_memories["_http_status"].get<long>(), 200L, "pi rejected memories status");
        expect_true(static_cast<long>(rejected_memories["items"].size()) >= 1L, "pi rejected memories include outcome/negative learning");

        const nlohmann::json plan = {
            {"schema_version", "pi.action-plan.v1"},
            {"goal", "fixture preview"},
            {"actions", nlohmann::json::array({
                {
                    {"id", "set_color"},
                    {"type", "config.set"},
                    {"path", "data.color_mode"},
                    {"value", "MONO"},
                    {"rationale", "fixture"}
                }
            })},
            {"post_conditions", nlohmann::json::array()}
        };
        const auto plan_validation = harness.post_json("/api/pi/action-plans/validate", {{"plan", plan}});
        expect_equal(plan_validation["_http_status"].get<long>(), 200L, "pi action validate status");
        expect_true(plan_validation["valid"].get<bool>(), "pi action validate ok");

        const auto preview = harness.post_json("/api/pi/action-plans/preview", {{"plan", plan}});
        expect_equal(preview["_http_status"].get<long>(), 200L, "pi action preview status");
        expect_true(preview["ok"].get<bool>(), "pi action preview ok");
        expect_true(preview["preview"]["mutation_free"].get<bool>(), "pi action preview mutation free");
        expect_equal(static_cast<long>(preview["preview"]["config_updates"].size()), 1L, "pi action preview update count");
        expect_equal(preview["preview"]["config_updates"][0]["path"].get<std::string>(), "data.color_mode",
                     "pi action preview update path");
        expect_equal(preview["preview"]["patched_config"]["data"]["color_mode"].get<std::string>(), "MONO",
                     "pi action preview patched config");
        expect_true(preview["preview"]["yaml_changed"].get<bool>(), "pi action preview yaml changed");
        expect_true(preview["preview"]["config_valid"].get<bool>(), "pi action preview config valid");

        const auto preview_id = preview["preview"]["preview_id"].get<std::string>();
        const auto stored_preview = harness.get_json("/api/pi/action-plans/previews/" + preview_id);
        expect_equal(stored_preview["_http_status"].get<long>(), 200L, "persistent preview lookup");
        expect_equal(stored_preview["state"].get<std::string>(), "pending", "preview pending");
        expect_true(stored_preview["expires_at_epoch"].get<long>() > stored_preview["created_at_epoch"].get<long>(), "preview TTL");
        auto mismatched_plan = plan;
        mismatched_plan["goal"] = "different plan";
        const auto mismatched_apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", mismatched_plan}, {"confirmed", true}, {"preview_id", preview_id}
        });
        expect_equal(mismatched_apply["_http_status"].get<long>(), 409L, "wrong preview plan rejected");
        const auto missing_preview_apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", "unknown"}
        });
        expect_equal(missing_preview_apply["_http_status"].get<long>(), 404L, "unknown preview rejected");

        tile_compile::pi::PiDatabase::open(memory_dir)->execute(
            "UPDATE action_previews SET expires_at = 0 WHERE preview_id = ?", {preview_id});
        expect_equal(harness.get_json("/api/pi/action-plans/previews/" + preview_id)["state"].get<std::string>(),
                     "expired", "expired preview state computed on read");
        const auto unconfirmed_apply = harness.post_json("/api/pi/action-plans/apply", {{"plan", plan}});
        expect_equal(unconfirmed_apply["_http_status"].get<long>(), 409L, "pi action apply requires review");

        const auto apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan},
            {"confirmed", true},
            {"expected_patched_yaml", preview["preview"]["patched_yaml"]},
            {"preview_id", preview_id}
        });
        expect_equal(apply["_http_status"].get<long>(), 200L, "pi action apply status");
        expect_true(apply["ok"].get<bool>(), "pi action apply ok");
        expect_true(apply.contains("revision_id"), "pi action apply revision id");
        expect_true(slurp_file(harness.config_path()).find("MONO") != std::string::npos,
                    "pi action apply wrote config");

        const auto repeat_apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", preview_id}
        });
        expect_equal(repeat_apply["_http_status"].get<long>(), 200L, "preview repeat apply status");
        expect_true(repeat_apply["already_applied"].get<bool>(), "repeat apply idempotent");
        expect_equal(repeat_apply["revision_id"].get<std::string>(), apply["revision_id"].get<std::string>(), "no extra revision for repeat");
        expect_true(apply["decision_record_written"].get<bool>(), "config apply writes a decision record");
        const auto apply_records = harness.get_json("/api/pi/decision-records?kind=config_apply");
        expect_equal(apply_records["_http_status"].get<long>(), 200L, "decision records list status");
        long records_for_preview = 0;
        for (const auto& item : apply_records["items"])
            if (item.value("preview_id", std::string()) == preview_id) ++records_for_preview;
        expect_equal(records_for_preview, 1L, "repeat apply does not duplicate the decision record");
        const auto dismiss_applied = harness.post_json("/api/pi/action-plans/previews/" + preview_id + "/dismiss", {});
        expect_equal(dismiss_applied["_http_status"].get<long>(), 409L, "applied preview cannot be dismissed");
        const auto dismiss_preview = harness.post_json("/api/pi/action-plans/preview", {{"plan", plan}});
        const auto dismiss_id = dismiss_preview["preview"]["preview_id"].get<std::string>();
        const auto dismissed = harness.post_json("/api/pi/action-plans/previews/" + dismiss_id + "/dismiss", {});
        expect_equal(dismissed["_http_status"].get<long>(), 200L, "explicit preview dismissal");
        const auto dismissed_apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", dismiss_id}
        });
        expect_equal(dismissed_apply["_http_status"].get<long>(), 409L, "dismissed preview not applied");
        const auto legacy_apply = harness.post_json("/api/pi/action-plans/apply", {{"plan", plan}, {"confirmed", true}});
        expect_equal(legacy_apply["_http_status"].get<long>(), 200L, "legacy apply without preview ID");

        const auto audit = harness.get_json("/api/pi/audit?limit=200");
        expect_equal(audit["_http_status"].get<long>(), 200L, "pi audit status");
        expect_equal(audit["schema_version"].get<std::string>(), "pi.audit.v1", "pi audit schema");
        bool found_action_apply_audit = false;
        bool found_memory_review_audit = false;
        for (const auto& item : audit["items"]) {
            if (item.value("audit_type", std::string()) == "pi_event" &&
                item.value("event", std::string()) == "pi.action_plan.apply") {
                found_action_apply_audit = true;
            }
            if (item.value("audit_type", std::string()) == "memory_review" &&
                item.value("memory_id", std::string()) == "mem_route_fixture") {
                found_memory_review_audit = true;
            }
        }
        expect_true(found_action_apply_audit, "pi audit includes action-plan apply event");
        expect_true(found_memory_review_audit, "pi audit includes memory review");

        const auto revisions = harness.get_json("/api/config/revisions");
        expect_equal(revisions["_http_status"].get<long>(), 200L, "pi action revisions status");
        expect_true(!revisions["items"].empty(), "pi action revision listed");
        expect_equal(revisions["active_revision_id"].get<std::string>(), legacy_apply["revision_id"].get<std::string>(),
                     "pi action active revision id");

        // Interrupted apply recovery: a preview left in "applying" is reconciled with the config on disk.
        tile_compile::pi::PiPreviewStore recovery_store(memory_dir);
        const auto config_sha = [&harness] { return tile_compile::pi::sha256_prefixed(slurp_file(harness.config_path())); };
        const auto recovery_preview = [&harness, &plan](const char* label) {
            const auto created = harness.post_json("/api/pi/action-plans/preview", {{"plan", plan}});
            expect_equal(created["_http_status"].get<long>(), 200L, std::string(label) + " preview created");
            return created["preview"];
        };

        // Crash before the write: the config is unchanged, so the retry applies normally.
        const auto pre_write = recovery_preview("pre-write");
        const auto pre_write_id = pre_write["preview_id"].get<std::string>();
        expect_true(recovery_store.begin_apply(pre_write_id, config_sha(), pre_write), "pre-write intent recorded");
        const auto pre_write_retry = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", pre_write_id}
        });
        expect_equal(pre_write_retry["_http_status"].get<long>(), 200L, "pre-write crash retry applies");
        expect_equal(harness.get_json("/api/pi/action-plans/previews/" + pre_write_id)["state"].get<std::string>(),
                     "applied", "pre-write crash retry completes the preview");

        // Crash after the save but before completion: the saved config is finished once, without a second write.
        const auto post_save = recovery_preview("post-save");
        const auto post_save_id = post_save["preview_id"].get<std::string>();
        expect_true(recovery_store.begin_apply(post_save_id, config_sha(), post_save), "post-save intent recorded");
        expect_true(recovery_store.record_saved(post_save_id, config_sha(), harness.config_path().string()),
                    "post-save saved hash recorded");
        const auto post_save_retry = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", post_save_id}
        });
        expect_equal(post_save_retry["_http_status"].get<long>(), 200L, "post-save crash recovery completes");
        expect_true(post_save_retry["recovered"].get<bool>(), "post-save recovery is reported as recovered");
        expect_true(slurp_file(harness.config_path()).find("MONO") != std::string::npos, "post-save recovery keeps the saved config");
        expect_equal(harness.get_json("/api/pi/action-plans/previews/" + post_save_id)["state"].get<std::string>(),
                     "applied", "post-save recovery completes the preview");

        // Config matches neither the pre-write nor the saved hash: fail closed and keep the intent for inspection.
        const auto unknown_state = recovery_preview("unknown-state");
        const auto unknown_id = unknown_state["preview_id"].get<std::string>();
        expect_true(recovery_store.begin_apply(unknown_id, config_sha(), unknown_state), "unknown-state intent recorded");
        expect_true(recovery_store.record_saved(unknown_id, "sha256:not-the-config", harness.config_path().string()),
                    "unknown-state saved hash recorded");
        const auto blocked = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", unknown_id}
        });
        expect_equal(blocked["_http_status"].get<long>(), 409L, "unknown config state blocks apply");
        expect_equal(harness.get_json("/api/pi/action-plans/previews/" + unknown_id)["state"].get<std::string>(),
                     "applying", "unknown config state keeps the preview in applying");
        const auto blocked_dismiss = harness.post_json("/api/pi/action-plans/previews/" + unknown_id + "/dismiss", {});
        expect_equal(blocked_dismiss["_http_status"].get<long>(), 409L, "applying preview cannot be dismissed");

        // Proposal link: a preview apply may reference a recorded llm_proposal, which becomes the config_apply parent.
        tile_compile::pi::PiDecisionRecordStore proposal_records(memory_dir);
        const nlohmann::json proposal_update = {{"path", "data.color_mode"}, {"value", "MONO"}};
        const nlohmann::json proposal_analysis = {{"validated_updates", nlohmann::json::array({proposal_update})}};
        const auto proposal_id = proposal_records.append(tile_compile::pi::build_llm_proposal_record(
            proposal_analysis, "analysis_linked_fixture"))["decision_id"].get<std::string>();
        const auto linked = recovery_preview("proposal-linked");
        const auto linked_id = linked["preview_id"].get<std::string>();
        const auto linked_apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", linked_id}, {"proposal_decision_id", proposal_id}
        });
        expect_equal(linked_apply["_http_status"].get<long>(), 200L, "proposal-linked apply status");
        bool proposal_linked = false;
        const auto linked_records = harness.get_json("/api/pi/decision-records?kind=config_apply");
        // Legacy and preview-less records carry null ids, so compare only real strings.
        const auto string_field = [](const nlohmann::json& item, const char* key) {
            return item[key].is_string() ? item[key].get<std::string>() : std::string();
        };
        for (const auto& item : linked_records["items"])
            if (string_field(item, "preview_id") == linked_id && string_field(item, "parent_decision_id") == proposal_id)
                proposal_linked = true;
        expect_true(proposal_linked, "preview apply links its config_apply to the proposal");
        const auto unknown_proposal = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", linked_id}, {"proposal_decision_id", "dec_missing"}
        });
        expect_equal(unknown_proposal["_http_status"].get<long>(), 400L, "unknown proposal reference is rejected");

        // Reject: optional reasons validated against the config domain; repeats are idempotent; a rejected proposal
        // cannot be applied; an applied proposal cannot be rejected.
        const auto open_proposal = proposal_records.append(tile_compile::pi::build_llm_proposal_record(
            proposal_analysis, "analysis_reject_fixture"))["decision_id"].get<std::string>();
        const nlohmann::json other_reason = {{"reason_codes", nlohmann::json::array({"other"})}};
        const auto rejected = harness.post_json("/api/pi/proposals/" + open_proposal + "/reject", other_reason);
        expect_equal(rejected["_http_status"].get<long>(), 200L, "proposal reject status");
        expect_true(!rejected["duplicate"].get<bool>(), "first reject creates a record");
        const auto repeated_reject = harness.post_json("/api/pi/proposals/" + open_proposal + "/reject", other_reason);
        expect_true(repeated_reject["duplicate"].get<bool>(), "repeated reject is idempotent");
        const auto invalid_reason = harness.post_json("/api/pi/proposals/" + open_proposal + "/reject",
            {{"reason_codes", nlohmann::json::array({"not_a_code"})}});
        expect_equal(invalid_reason["_http_status"].get<long>(), 400L, "unknown reason code is rejected");
        const auto rejected_apply = harness.post_json("/api/pi/action-plans/apply", {
            {"plan", plan}, {"confirmed", true}, {"preview_id", linked_id}, {"proposal_decision_id", open_proposal}
        });
        expect_equal(rejected_apply["_http_status"].get<long>(), 409L, "rejected proposal cannot be applied");
        const auto applied_reject = harness.post_json("/api/pi/proposals/" + proposal_id + "/reject", {});
        expect_equal(applied_reject["_http_status"].get<long>(), 409L, "applied proposal cannot be rejected");
        const auto missing_reject = harness.post_json("/api/pi/proposals/dec_missing/reject", {});
        expect_equal(missing_reject["_http_status"].get<long>(), 404L, "unknown proposal reject is not found");
        bool reject_recorded = false;
        const auto reject_records = harness.get_json("/api/pi/decision-records?kind=config_reject");
        for (const auto& item : reject_records["items"])
            if (item["parent_decision_id"].is_string() && item["parent_decision_id"].get<std::string>() == open_proposal)
                reject_recorded = true;
        expect_true(reject_recorded, "reject writes a config_reject linked to the proposal");

        auto invalid_plan = plan;
        invalid_plan["actions"][0].erase("value");
        const auto invalid_preview = harness.post_json("/api/pi/action-plans/preview", {{"plan", invalid_plan}});
        expect_equal(invalid_preview["_http_status"].get<long>(), 400L, "pi invalid action preview status");
        expect_true(!invalid_preview["ok"].get<bool>(), "pi invalid action preview not ok");

        auto invalid_config_plan = plan;
        invalid_config_plan["actions"][0]["path"] = "invalid";
        invalid_config_plan["actions"][0]["value"] = true;
        const auto invalid_config_preview = harness.post_json("/api/pi/action-plans/preview", {
            {"plan", invalid_config_plan},
            {"base_config", {{"data", {{"color_mode", "OSC"}}}}}
        });
        expect_equal(invalid_config_preview["_http_status"].get<long>(), 200L, "pi invalid config preview status");
        expect_true(!invalid_config_preview["preview"]["config_valid"].get<bool>(), "pi invalid config preview validation");

        // Explicit relink of a moved historical run, without editing its artifacts.
        harness.make_file("runs/historical_move/config.yaml", "data:\n  color_mode: OSC\n");
        harness.make_file("runs/historical_move/artifacts/pi_run_provenance.json", "{\"schema_version\":\"pi.run-provenance.v1\"}");
        const auto old_run_dir = harness.fixture_root() / "runs" / "historical_move";
        const auto old_provenance = slurp_file(old_run_dir / "artifacts" / "pi_run_provenance.json");
        const auto selected_history = harness.post_json("/api/runs/historical_move/set-current", {{"run_dir", old_run_dir.string()}});
        const auto historical_uid = selected_history["run_uid"].get<std::string>();
        const auto new_run_dir = harness.fixture_root() / "moved_history";
        std::filesystem::rename(old_run_dir, new_run_dir);
        const auto relink_url = "/api/pi/run-contexts/" + historical_uid + "/relink";
        expect_equal(harness.post_json(relink_url, {{"run_dir", new_run_dir.string()}})["_http_status"].get<long>(),
                     409L, "relink requires explicit confirmation");
        harness.make_file("not_a_run/sentinel", "fixture");
        expect_equal(harness.post_json(relink_url, {{"run_dir", (harness.fixture_root() / "not_a_run").string()}, {"confirmed", true}})["_http_status"].get<long>(),
                     400L, "arbitrary non-run directory rejected");
        const auto relinked = harness.post_json(relink_url, {{"run_dir", new_run_dir.string()}, {"confirmed", true}});
        expect_equal(relinked["_http_status"].get<long>(), 200L, "historical run relinked");
        expect_equal(relinked["identity"]["run_uid"].get<std::string>(), historical_uid, "relink keeps UID");
        expect_equal(static_cast<long>(relinked["identity"]["run_keys"].size()), 2L, "old alias kept");
        expect_equal(slurp_file(new_run_dir / "artifacts" / "pi_run_provenance.json"), old_provenance,
                     "relink leaves historical provenance untouched");
        expect_equal(harness.get_json("/api/pi/active-context")["context"]["run_key"].get<std::string>(),
                     new_run_dir.string(), "active context follows relink");
        const auto indexed_history = harness.get_json("/api/pi/run-contexts/" + historical_uid);
        expect_equal(indexed_history["_http_status"].get<long>(), 200L, "run identity lookup");
        const auto reactivated = harness.post_json("/api/runs/moved_history/set-current", {{"run_dir", new_run_dir.string()}});
        expect_equal(reactivated["run_uid"].get<std::string>(), historical_uid, "activation after move keeps history UID");
        const auto foreign_dir = harness.fixture_root() / "foreign_run";
        harness.make_file("foreign_run/config.yaml", "data:\n  color_mode: OSC\n");
        harness.post_json("/api/runs/foreign_run/set-current", {{"run_dir", foreign_dir.string()}});
        expect_equal(harness.post_json(relink_url, {{"run_dir", foreign_dir.string()}, {"confirmed", true}})["_http_status"].get<long>(),
                     409L, "relink cannot merge two existing run UIDs");

        // --- Outcome-Delta-Test ---
        // evaluate_memory_outcome_payload muss FWHM-Delta, Report-Warnings-Delta
        // und user_rating verarbeiten und das Verdict korrekt ableiten.
        {
            // Memory fuer Outcome-Delta-Tests anlegen
            PiStoreSeed delta_out(memory_dir, "memories");
            const nlohmann::json delta_ctx = {
                {"schema_version", "pi.context_signature.v1"},
                {"target", {{"object_name", "M31"}, {"object_type", "galaxy"}}},
                {"acquisition", {{"camera_type", "MONO"}}},
                {"pipeline", {{"affected_paths", nlohmann::json::array({"bge.method"})}}}
            };
            delta_out << nlohmann::json{
                {"schema_version", "pi.memory.v2"},
                {"memory_id", "mem_outcome_delta_fixture"},
                {"id", "mem_outcome_delta_fixture"},
                {"status", "candidate"},
                {"type", "config_optimization"},
                {"source", "scan_ai_apply"},
                {"privacy_class", "metadata_only"},
                {"context_signature", delta_ctx},
                {"scope", {
                    {"applies_when", nlohmann::json::array({"galaxy MONO BGE context"})},
                    {"does_not_apply_when", nlohmann::json::array({"OSC context"})},
                    {"confidence", 0.5}
                }},
                {"recommendation", {{"explanation", "delta test fixture"}}},
                {"evidence", {{"validation", "fixture"}, {"run_id", "pi_fixture_run"}}},
                {"outcome", {{"validation_valid", true}, {"applied_count", 1}}},
                {"review", {{"status", "candidate"}, {"reviewed_by", nullptr}, {"reviewed_at", nullptr}, {"notes", ""}}},
                {"retrieval", {{"keywords", nlohmann::json::array({"bge.method"})}, {"negative", false}}}
            }.dump() << "\n";
        }

        // Outcome mit FWHM-Verbesserung: soll verdict=improved ergeben und promotable setzen
        const auto outcome_improved = harness.post_json("/api/pi/memories/mem_outcome_delta_fixture/outcome", {
            {"before", {{"fwhm_median", 3.2}, {"report_warnings", nlohmann::json::array({"faint_nebula"})}}},
            {"after",  {{"fwhm_median", 2.5}, {"report_warnings", nlohmann::json::array()},
                         {"artifact_status", {{"bge.json", "ok"}}}}},
            {"feedback", "Sterne sehen schoerfer aus"}
        });
        expect_equal(outcome_improved["_http_status"].get<long>(), 200L, "outcome-delta: improved outcome status");
        expect_equal(outcome_improved["outcome"]["verdict"].get<std::string>(), "improved",
                     "outcome-delta: FWHM improvement detected");
        expect_true(outcome_improved["outcome"].contains("fwhm_before"),
                    "outcome-delta: fwhm_before field present");
        expect_true(outcome_improved["outcome"].contains("fwhm_after"),
                    "outcome-delta: fwhm_after field present");
        expect_true(outcome_improved["outcome"].contains("report_warnings_delta"),
                    "outcome-delta: report_warnings_delta field present");
        expect_equal(outcome_improved["outcome"]["report_warnings_delta"].get<long>(), -1L,
                     "outcome-delta: one fewer warning after");
        expect_true(outcome_improved["outcome"].contains("artifact_status"),
                    "outcome-delta: artifact_status preserved in outcome");
        expect_equal(outcome_improved["review"]["status"].get<std::string>(), "promotable",
                     "outcome-delta: improved verdict sets promotable status");
        // Kein counterexample bei verbessertem Ergebnis
        expect_true(!outcome_improved.contains("counterexample") ||
                     outcome_improved["counterexample"].is_null(),
                     "outcome-delta: no counterexample created for improved verdict");

        // Outcome mit Verschlechterung: soll verdict=worse + counterexample anlegen
        const auto outcome_worse = harness.post_json("/api/pi/memories/mem_outcome_delta_fixture/outcome", {
            {"result", "worse"},
            {"feedback", "Hintergrund jetzt heller"},
            {"before", {{"quality_score", 0.70}}},
            {"after",  {{"quality_score", 0.55}}},
            {"negative_learning", true}
        });
        expect_equal(outcome_worse["_http_status"].get<long>(), 200L, "outcome-delta: worse outcome status");
        expect_equal(outcome_worse["outcome"]["verdict"].get<std::string>(), "worse",
                     "outcome-delta: worse verdict");
        expect_true(outcome_worse["outcome"].contains("quality_score_delta"),
                    "outcome-delta: quality_score_delta present");
        expect_true(outcome_worse["outcome"]["quality_score_delta"].get<double>() < 0.0,
                    "outcome-delta: negative score delta");
        expect_equal(outcome_worse["review"]["status"].get<std::string>(), "rejected",
                     "outcome-delta: worse verdict sets rejected status");
        expect_true(outcome_worse.contains("counterexample") &&
                    !outcome_worse["counterexample"].is_null() &&
                    !outcome_worse["counterexample"].value("memory_id", std::string()).empty(),
                    "outcome-delta: counterexample created for worse verdict");
        expect_equal(outcome_worse["counterexample"]["type"].get<std::string>(), "counterexample",
                     "outcome-delta: counterexample has correct type");

        // User-Rating ueberschreibt quantitatives Verdict
        const auto outcome_user_rated = harness.post_json("/api/pi/memories/mem_outcome_delta_fixture/outcome", {
            {"user_rating", 5},
            {"negative_learning", false}
        });
        expect_equal(outcome_user_rated["_http_status"].get<long>(), 200L, "outcome-delta: user rating status");
        expect_equal(outcome_user_rated["outcome"]["verdict"].get<std::string>(), "improved",
                     "outcome-delta: user rating 5 overrides to improved");

        // --- Promotable → accepted (promote endpoint) ---
        // mem_outcome_delta_fixture ist nach outcome_improved promotable
        const auto promote = harness.post_json("/api/pi/memories/mem_outcome_delta_fixture/promote", {
            {"reviewer", "fixture"},
            {"note", "manually promoted after FWHM improvement confirmed"}
        });
        expect_equal(promote["_http_status"].get<long>(), 200L, "promote: status");
        expect_true(promote["ok"].get<bool>(), "promote: ok flag");
        expect_equal(promote["review"]["status"].get<std::string>(), "accepted",
                     "promote: memory is now accepted");

        // Nicht-promotable Memory kann nicht promoted werden
        const auto promote_non_promotable = harness.post_json("/api/pi/memories/mem_route_fixture/promote", {
            {"reviewer", "fixture"}
        });
        expect_equal(promote_non_promotable["_http_status"].get<long>(), 400L,
                     "promote: non-promotable memory returns 400");

        // --- Post-Run-Trigger (evaluate-run) ---
        // Ein stats.json mit FWHM anlegen damit evaluate_run Metriken lesen kann
        harness.make_file("runs/pi_fixture_run/artifacts/stats.json",
            "{\"phase_issues\":[\"faint_emission\"],\"summary\":{\"status\":\"ok\"},"
            "\"aggregate\":{\"fwhm\":{\"median\":2.8}}}\n");

        // Memory mit run_id-Provenance anlegen
        {
            PiStoreSeed run_out(memory_dir, "memories");
            run_out << nlohmann::json{
                {"schema_version", "pi.memory.v2"},
                {"memory_id", "mem_postrun_fixture"},
                {"id", "mem_postrun_fixture"},
                {"status", "candidate"},
                {"type", "config_optimization"},
                {"source", "scan_ai_apply"},
                {"privacy_class", "metadata_only"},
                {"context_signature", {
                    {"schema_version", "pi.context_signature.v1"},
                    {"target", {{"object_name", "M42"}}},
                    {"acquisition", {{"camera_type", "OSC"}}},
                    {"pipeline", {{"affected_paths", nlohmann::json::array({"bge.method"})}}}
                }},
                {"scope", {
                    {"applies_when", nlohmann::json::array({"BGE optimization context"})},
                    {"does_not_apply_when", nlohmann::json::array({"galaxy targets"})},
                    {"confidence", 0.5}
                }},
                {"recommendation", {{"explanation", "post-run trigger fixture"}}},
                {"evidence", {{"validation", "fixture"}, {"run_id", "pi_fixture_run"}}},
                {"outcome", {{"validation_valid", true}, {"applied_count", 1}}},
                {"review", {{"status", "candidate"}, {"reviewed_by", nullptr}, {"reviewed_at", nullptr}, {"notes", ""}}},
                {"retrieval", {{"keywords", nlohmann::json::array({"bge.method"})}, {"negative", false}}}
            }.dump() << "\n";
        }

        const auto eval_run = harness.post_json("/api/pi/memories/evaluate-run", {
            {"run_id", "pi_fixture_run"},
            {"result", "improved"},
            {"feedback", "BGE improvement visible"}
        });
        expect_equal(eval_run["_http_status"].get<long>(), 200L, "post-run-trigger: status");
        expect_true(eval_run["ok"].get<bool>(), "post-run-trigger: ok flag");
        expect_equal(eval_run["run_id"].get<std::string>(), "pi_fixture_run",
                     "post-run-trigger: run_id echoed");
        expect_true(eval_run["updated"].get<long>() >= 1L,
                    "post-run-trigger: at least one memory updated");
        expect_true(eval_run["run_metrics"].contains("artifact_status"),
                    "post-run-trigger: run_metrics includes artifact_status");
        expect_true(eval_run["run_metrics"].contains("report_warnings"),
                    "post-run-trigger: run_metrics includes report_warnings from stats.json");

        // Ungueltige run_id
        const auto eval_run_invalid = harness.post_json("/api/pi/memories/evaluate-run", {
            {"run_id", "nonexistent_run_xyz"}
        });
        expect_equal(eval_run_invalid["_http_status"].get<long>(), 404L,
                     "post-run-trigger: nonexistent run returns 404");

        // --- resume_feedback Endpoint ---
        const auto resume_fb = harness.post_json("/api/pi/memories/resume-feedback", {
            {"run_id", "pi_fixture_run"},
            {"from_phase", "BGE"},
            {"result", "improved"},
            {"feedback", "Resuming from BGE reduced gradient artifact"},
            {"context_signature", {
                {"schema_version", "pi.context_signature.v1"},
                {"target", {{"object_name", "M42"}}},
                {"acquisition", {{"camera_type", "OSC"}}},
                {"pipeline", {{"resume_phase", "BGE"}, {"phases", nlohmann::json::array({"BGE"})}}}
            }}
        });
        expect_equal(resume_fb["_http_status"].get<long>(), 200L, "resume-feedback: status");
        expect_true(resume_fb["ok"].get<bool>(), "resume-feedback: ok flag");
        expect_equal(resume_fb["from_phase"].get<std::string>(), "BGE",
                     "resume-feedback: from_phase echoed");
        expect_equal(resume_fb["memory"]["source"].get<std::string>(), "resume_feedback",
                     "resume-feedback: memory source is resume_feedback");
        expect_equal(resume_fb["memory"]["type"].get<std::string>(), "resume_strategy",
                     "resume-feedback: improved feedback creates resume_strategy memory");
        expect_true(resume_fb["outcome"]["verdict"].get<std::string>() == "improved",
                    "resume-feedback: verdict is improved");

        // Negatives Resume-Feedback erzeugt counterexample
        const auto resume_fb_neg = harness.post_json("/api/pi/memories/resume-feedback", {
            {"run_id", "pi_fixture_run"},
            {"from_phase", "PCC"},
            {"result", "worse"},
            {"feedback", "PCC resume made colors worse"}
        });
        expect_equal(resume_fb_neg["_http_status"].get<long>(), 200L, "resume-feedback neg: status");
        expect_equal(resume_fb_neg["memory"]["type"].get<std::string>(), "counterexample",
                     "resume-feedback neg: worse feedback creates counterexample memory");
        expect_equal(resume_fb_neg["memory"]["source"].get<std::string>(), "resume_feedback",
                     "resume-feedback neg: source is resume_feedback");

        // Fehlende Pflichtfelder
        const auto resume_fb_no_phase = harness.post_json("/api/pi/memories/resume-feedback", {
            {"run_id", "pi_fixture_run"},
            {"feedback", "something"}
        });
        expect_equal(resume_fb_no_phase["_http_status"].get<long>(), 400L,
                     "resume-feedback: missing from_phase returns 400");

        // ===== Live Image Chat Tests =====

        // Create a run with a valid FITS output
        const auto live_run_dir = harness.fixture_root() / "runs" / "live_image_test";
        std::filesystem::create_directories(live_run_dir / "outputs");
        std::filesystem::create_directories(live_run_dir / "artifacts");
        create_minimal_fits(live_run_dir / "outputs" / "stacked_rgb_hms.fits", 64, 64);

        // Write run_events.jsonl so the backend recognizes this as a run
        {
            std::ofstream events(live_run_dir / "artifacts" / "run_events.jsonl");
            events << nlohmann::json({
                {"ts", "2026-07-22T12:00:00Z"},
                {"type", "run_start"},
                {"run_id", "live_image_test"},
                {"config", {{"general", {{"color_mode", "OSC"}}}}}
            }).dump() << "\n";
            events << nlohmann::json({
                {"ts", "2026-07-22T12:05:00Z"},
                {"type", "run_end"},
                {"success", true}
            }).dump() << "\n";
        }

        // 1. Create session
        const auto create_resp = harness.post_json("/api/pi/live-image-chat/create", {
            {"run_id", "live_image_test"}
        });
        expect_equal(create_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat create status");
        expect_true(create_resp.contains("session_id"), "live-image-chat create has session_id");
        expect_true(!create_resp["session_id"].get<std::string>().empty(),
                     "live-image-chat create session_id not empty");
        expect_true(create_resp.contains("image_base64"), "live-image-chat create has image_base64");
        expect_true(!create_resp["image_base64"].get<std::string>().empty(),
                     "live-image-chat create image_base64 not empty");
        const std::string session_id = create_resp["session_id"].get<std::string>();

        // 2. Create with invalid run_id
        const auto create_bad = harness.post_json("/api/pi/live-image-chat/create", {
            {"run_id", "nonexistent_run_12345"}
        });
        expect_equal(create_bad["_http_status"].get<long>(), 404L,
                     "live-image-chat create invalid run_id returns 404");

        // 3. Chat with valid session (local fallback - no sidecar)
        const auto chat_resp = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", session_id},
            {"message", "macher heller"}
        });
        expect_equal(chat_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat chat status");
        expect_true(chat_resp.contains("summary"), "live-image-chat chat has summary");
        expect_true(chat_resp.contains("operations"), "live-image-chat chat has operations");
        expect_true(chat_resp.contains("image_base64"), "live-image-chat chat has image_base64");
        expect_true(!chat_resp["image_base64"].get<std::string>().empty(),
                     "live-image-chat chat image_base64 not empty");
        expect_equal(chat_resp["next_undo"]["type"].get<std::string>(), "brightness",
                     "live-image-chat chat identifies brightness as next undo operation");

        // 3a. Adjust the immediately preceding adjustable operation.
        const auto adjust_resp = harness.post_json("/api/pi/live-image-chat/adjust", {
            {"session_id", session_id},
            {"direction", "increase"}
        });
        expect_equal(adjust_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat adjust status");
        expect_true(adjust_resp.contains("image_base64"), "live-image-chat adjust has image_base64");
        expect_true(adjust_resp.contains("adjust_count"), "live-image-chat adjust has adjust_count");

        // 3a'. GUI commands send a structured operation: no model and no text
        // parser, the same result with or without an AI provider.
        const auto preset_resp = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", session_id},
            {"operation", {{"type", "brightness"}, {"params", {{"midtones", 0.0}, {"shadows", 0.15}, {"highlights", 0.0}}}}},
            {"adjust_step", {{"type", "brightness"}, {"params", {{"midtones", 0.0}, {"shadows", 0.05}, {"highlights", 0.0}}}}},
            {"label_key", "liveImage.cmd.shadowsUp"},
            {"message", "Brighten shadows"}
        });
        expect_equal(preset_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat structured operation status");
        expect_equal(preset_resp["mode"].get<std::string>(), "structured",
                     "live-image-chat structured operation bypasses model and parser");
        expect_true(preset_resp.value("adjustable", false),
                    "live-image-chat structured operation with adjust_step is adjustable");
        expect_equal(preset_resp["summary_key"].get<std::string>(), "liveImage.summary.applied",
                     "live-image-chat structured operation has a summary key");
        expect_equal(preset_resp["next_undo"]["type"].get<std::string>(), "brightness",
                     "live-image-chat structured operation is applied");
        const auto black_point_resp = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", session_id},
            {"operation", {{"type", "levels"}}},
            {"suggest", "black_point"},
            {"label_key", "liveImage.cmd.blackLevel"},
            {"message", "Lift black level"}
        });
        expect_equal(black_point_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat black point status");
        expect_true(black_point_resp.value("requires_confirmation", false),
                    "live-image-chat black point opens the levels dialog");
        expect_true(black_point_resp["operations"][0]["params"]["black"].get<double>() > 0.0,
                    "live-image-chat black point suggests a raised black point");
        expect_equal(black_point_resp["summary_key"].get<std::string>(), "liveImage.summary.proposed",
                     "live-image-chat dialog proposal has a summary key");

        // The model selected through the backend AI configuration must be
        // forwarded explicitly; the sidecar process may have no model in its
        // startup environment.
        FakeSidecar live_chat_sidecar({
            {"schema_version", "pi.live-image-chat.v1"},
            {"summary", "Configured model received."},
            {"operations", nlohmann::json::array()},
            {"adjustable", false},
            {"repeatable", false},
            {"warnings", nlohmann::json::array()}
        });
        live_chat_sidecar.start();
        const auto live_chat_ai_config = harness.patch_json("/api/ai/config", {
            {"model", "fixture/model"},
            {"sidecar_url", live_chat_sidecar.url()}
        });
        expect_equal(live_chat_ai_config["_http_status"].get<long>(), 200L,
                     "live-image-chat AI config status");
        const auto sidecar_chat_resp = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", session_id},
            {"message", "use the configured model"}
        });
        expect_equal(sidecar_chat_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat sidecar status");
        expect_equal(sidecar_chat_resp["mode"].get<std::string>(), "sidecar",
                     "live-image-chat uses sidecar response");
        const auto live_chat_request = live_chat_sidecar.request_json();
        expect_equal(live_chat_request["model"].get<std::string>(), "fixture/model",
                     "live-image-chat forwards configured model to sidecar");
        const auto reset_live_chat_ai_config = harness.patch_json("/api/ai/config", {
            {"model", ""}
        });
        expect_equal(reset_live_chat_ai_config["_http_status"].get<long>(), 200L,
                     "live-image-chat AI config reset status");

        // 3b. Repeat a non-adjustable operation with the exact same parameters
        const auto sharpen_resp = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", session_id},
            {"message", "schaerfe das Bild"}
        });
        expect_equal(sharpen_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat sharpen status");
        expect_true(sharpen_resp.value("repeatable", false),
                    "live-image-chat sharpen is repeatable");
        expect_equal(sharpen_resp["next_undo"]["type"].get<std::string>(), "sharpen",
                     "live-image-chat sharpen identifies sharpen as next undo operation");
        const auto repeat_resp = harness.post_json("/api/pi/live-image-chat/repeat", {
            {"session_id", session_id}
        });
        expect_equal(repeat_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat repeat status");
        expect_true(!repeat_resp["image_base64"].get<std::string>().empty(),
                    "live-image-chat repeat image_base64 not empty");
        expect_true(repeat_resp["persisted"].get<bool>(),
                    "live-image-chat repeat reports durable persistence");

        // 3c. Crop can be requested explicitly through the local chat parser
        const auto crop_resp = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", session_id},
            {"message", "schneide 10% Rand ab"}
        });
        expect_equal(crop_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat crop status");
        expect_equal(static_cast<long>(crop_resp["image_width"].get<int>()), 52L,
                     "live-image-chat crop width");
        expect_equal(static_cast<long>(crop_resp["image_height"].get<int>()), 52L,
                     "live-image-chat crop height");

        // 4. Chat with invalid session
        const auto chat_bad = harness.post_json("/api/pi/live-image-chat", {
            {"session_id", "invalid_session_id"},
            {"message", "test"}
        });
        expect_equal(chat_bad["_http_status"].get<long>(), 404L,
                     "live-image-chat chat invalid session returns 404");
        expect_equal(chat_bad["code"].get<std::string>(), "SESSION_NOT_FOUND",
                     "live-image-chat chat invalid session names SESSION_NOT_FOUND");
        const auto undo_bad = harness.post_json("/api/pi/live-image-chat/undo", {
            {"session_id", "invalid_session_id"}
        });
        expect_equal(undo_bad["code"].get<std::string>(), "SESSION_NOT_FOUND",
                     "live-image-chat undo tells a missing session from nothing to undo");

        // 5. Undo
        const auto undo_resp = harness.post_json("/api/pi/live-image-chat/undo", {
            {"session_id", session_id}
        });
        expect_equal(undo_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat undo status");
        expect_true(undo_resp.contains("image_base64"), "live-image-chat undo has image_base64");
        expect_true(undo_resp.contains("can_undo"), "live-image-chat undo has can_undo");
        expect_true(undo_resp.contains("can_redo"), "live-image-chat undo has can_redo");
        expect_true(undo_resp.contains("next_undo"), "live-image-chat undo has next_undo tooltip operation");
        expect_true(undo_resp.contains("next_redo"), "live-image-chat undo has next_redo tooltip operation");
        expect_equal(undo_resp["next_undo"]["type"].get<std::string>(), "sharpen",
                     "live-image-chat undo identifies preceding sharpen operation");
        expect_equal(undo_resp["next_redo"]["type"].get<std::string>(), "crop",
                     "live-image-chat undo identifies crop as next redo operation");
        expect_true(undo_resp["persisted"].get<bool>(),
                    "live-image-chat undo reports durable persistence");

        // 6. Simulate a backend/browser restart: closing the in-memory session
        // leaves only the persisted active and redo stacks.
        const auto close_before_resume = harness.post_json("/api/pi/live-image-chat/close", {
            {"session_id", session_id}
        });
        expect_equal(close_before_resume["_http_status"].get<long>(), 200L,
                     "live-image-chat close before resume status");
        const auto create_resume = harness.post_json("/api/pi/live-image-chat/create", {
            {"run_id", "live_image_test"}
        });
        expect_equal(create_resume["_http_status"].get<long>(), 200L,
                     "live-image-chat create after restart status");
        expect_true(create_resume.value("resumed", false),
                    "live-image-chat create after restart resumes history");
        expect_true(create_resume["can_undo"].get<bool>(),
                    "live-image-chat restart restores undo stack");
        expect_true(create_resume["can_redo"].get<bool>(),
                    "live-image-chat restart restores redo stack");
        expect_equal(create_resume["next_redo"]["type"].get<std::string>(), "crop",
                     "live-image-chat restart identifies persisted redo operation");
        const std::string resumed_session_id = create_resume["session_id"].get<std::string>();

        // 7. Redo after restart
        const auto redo_resp = harness.post_json("/api/pi/live-image-chat/redo", {
            {"session_id", resumed_session_id}
        });
        expect_equal(redo_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat redo status");
        expect_true(redo_resp.contains("image_base64"), "live-image-chat redo has image_base64");
        expect_true(redo_resp.contains("next_undo"), "live-image-chat redo has next_undo tooltip operation");
        expect_true(redo_resp.contains("next_redo"), "live-image-chat redo has next_redo tooltip operation");
        expect_equal(redo_resp["next_undo"]["type"].get<std::string>(), "crop",
                     "live-image-chat redo identifies crop as next undo operation");
        expect_true(redo_resp["next_redo"].is_null(),
                    "live-image-chat redo clears next redo operation at stack end");

        // 8. Export PNG
        const auto export_resp = harness.post_json("/api/pi/live-image-chat/export", {
            {"session_id", resumed_session_id},
            {"format", "png"}
        });
        expect_equal(export_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat export png status");
        expect_true(export_resp["ok"].get<bool>(), "live-image-chat export png ok");
        expect_true(export_resp.contains("path"), "live-image-chat export has path");
        expect_true(std::filesystem::exists(export_resp["path"].get<std::string>()),
                     "live-image-chat export file exists");

        // 9. History endpoint
        const auto history_resp = harness.get_json(
            "/api/pi/live-image-chat/history?run_id=live_image_test");
        expect_equal(history_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat history status");
        expect_true(history_resp.contains("chat_history"), "live-image-chat history has chat_history");
        expect_true(history_resp.contains("operation_history"),
                     "live-image-chat history has operation_history");

        // 10. Reset on resumed session
        const auto reset_resp = harness.post_json("/api/pi/live-image-chat/reset", {
            {"session_id", resumed_session_id}
        });
        expect_equal(reset_resp["_http_status"].get<long>(), 200L,
                     "live-image-chat reset status");
        expect_true(reset_resp.contains("image_base64"), "live-image-chat reset has image_base64");
        expect_equal(static_cast<long>(reset_resp["can_undo"].get<bool>()), 0L,
                     "live-image-chat reset can_undo is false");
        expect_equal(static_cast<long>(reset_resp["can_redo"].get<bool>()), 0L,
                     "live-image-chat reset can_redo is false");

        // Run threads have a stable central UID, independent of artifact moves/deletion.
        harness.create_run("uid_thread_fixture", {}, "OSC");
        const auto context = harness.get_json("/api/pi/assistant/run-context?run_id=uid_thread_fixture");
        expect_equal(context["_http_status"].get<long>(), 200L, "resolve assistant run context");
        const std::string thread_uid = context["run_uid"];
        const auto saved_thread = harness.post_json("/api/pi/run-chat/history", {
            {"run_id", "uid_thread_fixture"}, {"run_uid", thread_uid},
            {"history", {{"turns", nlohmann::json::array({{{"message", "stable thread"}, {"result", {{"summary", "retained"}}}}})}}}
        });
        expect_equal(saved_thread["_http_status"].get<long>(), 200L, "UID history save");
        expect_equal(saved_thread["context_id"].get<std::string>(), "run:" + thread_uid, "thread context identity");
        const auto mismatch = harness.post_json("/api/pi/run-chat", {
            {"run_id", "pi_fixture_run"}, {"run_uid", thread_uid}, {"message", "do not mix contexts"}
        });
        expect_equal(mismatch["_http_status"].get<long>(), 409L, "chat rejects path/UID mismatch before provider call");
        const auto old_dir = harness.fixture_root() / "runs" / "uid_thread_fixture";
        const auto hinted_config = harness.get_json("/api/runs/uid_thread_fixture/config?run_dir=" + old_dir.string());
        expect_equal(hinted_config["_http_status"].get<long>(), 200L, "run config accepts explicit allowed run directory");
        expect_equal(hinted_config["run_dir"].get<std::string>(), old_dir.string(), "run config uses requested directory");
        const auto advice_mismatch = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", "pi_fixture_run"}, {"run_uid", thread_uid}
        });
        expect_equal(advice_mismatch["_http_status"].get<long>(), 409L, "Jev path/UID mismatch rejected");
        const auto hinted_mismatch = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", "uid_thread_fixture"}, {"run_dir", old_dir.string()}, {"run_uid", "wrong_uid"}
        });
        expect_equal(hinted_mismatch["_http_status"].get<long>(), 409L, "Jev run-dir hint still enforces UID");
        const auto durable_advice = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", old_dir.string()}, {"run_uid", thread_uid}, {"request_id", "dock_click_1"}
        });
        expect_equal(durable_advice["_http_status"].get<long>(), 200L, "absolute-path Jev advice stored");
        expect_equal(durable_advice["evaluation_method"].get<std::string>(), "backend_rules", "Jev method honest");
        expect_equal(durable_advice["model_selection"]["status"].get<std::string>(), "skipped_no_candidates",
                     "post-run model is not called when no validated change candidate exists");
        const auto hinted_advice = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", "uid_thread_fixture"}, {"run_dir", old_dir.string()},
            {"run_uid", thread_uid}, {"request_id", "dock_click_1"}
        });
        expect_equal(hinted_advice["_http_status"].get<long>(), 200L, "Jev advice accepts explicit allowed run directory");
        expect_equal(hinted_advice["event_id"].get<std::string>(), durable_advice["event_id"].get<std::string>(),
                     "run-dir hint resolves to the same durable event");
        const auto retried_advice = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", old_dir.string()}, {"run_uid", thread_uid}, {"request_id", "dock_click_1"}
        });
        expect_equal(retried_advice["event_id"].get<std::string>(), durable_advice["event_id"].get<std::string>(), "same request yields one card");
        harness.make_file("runs/uid_thread_fixture/artifacts/pi_run_provenance.json",
            nlohmann::json{{"run_uid", thread_uid}, {"jev_proposal_id", "source_patch_fixture"}}.dump());
        tile_compile::pi::PiAssistantEventStore post_run_events(memory_dir);
        const auto actionable_advice = post_run_events.append("fixture_actionable_advice", thread_uid,
            {{"advice", {{"suggestions", nlohmann::json::array({{{"candidate_id", "fixture_candidate"}}})}}}});
        const auto dismissal = harness.post_json("/api/pi/post-run/dismissal", {
            {"run_id", "uid_thread_fixture"}, {"run_uid", thread_uid},
            {"candidate_id", "fixture_candidate"}, {"advice_event_id", actionable_advice["event_id"]},
            {"request_id", "dismiss_fixture_1"}, {"dismissed", true}
        });
        expect_equal(dismissal["_http_status"].get<long>(), 200L, "post-run suggestion dismissal persists");
        expect_equal(dismissal["dismissal"]["result"]["source_patch_id"].get<std::string>(),
                     "source_patch_fixture", "dismissal is linked to the run's source Jev patch");
        const auto mismatched_candidate = harness.post_json("/api/pi/post-run/dismissal", {
            {"run_id", "uid_thread_fixture"}, {"run_uid", thread_uid},
            {"candidate_id", "not_in_advice"}, {"advice_event_id", actionable_advice["event_id"]},
            {"request_id", "dismiss_fixture_bad"}, {"dismissed", true}
        });
        expect_equal(mismatched_candidate["_http_status"].get<long>(), 409L,
                     "cannot dismiss a candidate absent from the linked advice event");
        const auto advice_with_dismissal = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", "uid_thread_fixture"}, {"run_uid", thread_uid}, {"request_id", "dock_click_after_dismiss"}
        });
        expect_equal(static_cast<long>(advice_with_dismissal["dismissed_candidates"].size()), 1L,
                     "run-bound advice reload includes persisted dismissal");
        const auto restore_dismissal = harness.post_json("/api/pi/post-run/dismissal", {
            {"run_id", "uid_thread_fixture"}, {"run_uid", thread_uid},
            {"candidate_id", "fixture_candidate"}, {"advice_event_id", advice_with_dismissal["event_id"]},
            {"request_id", "restore_fixture_1"}, {"dismissed", false}
        });
        expect_equal(restore_dismissal["_http_status"].get<long>(), 200L, "post-run suggestion dismissal can be restored");
        const auto advice_after_restore = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", "uid_thread_fixture"}, {"run_uid", thread_uid}, {"request_id", "dock_click_after_restore"}
        });
        expect_true(advice_after_restore["dismissed_candidates"].empty(), "restored candidate is removed from dismissal list");
        // An external run cannot be found by basename in runs_dir; the explicit hint locates it.
        harness.make_file("foreign_advice_run/config.yaml", "data:\n  color_mode: OSC\n");
        const auto external_advice = harness.post_json("/api/pi/post-run/advice", {
            {"run_id", "foreign_advice_run"},
            {"run_dir", (harness.fixture_root() / "foreign_advice_run").string()},
            {"request_id", "dock_click_ext"}
        });
        expect_equal(external_advice["_http_status"].get<long>(), 200L, "run_dir hint resolves external run dir");
        const auto external_history = harness.post_json("/api/pi/run-chat/history", {
            {"run_id", "foreign_advice_run"}, {"run_dir", (harness.fixture_root() / "foreign_advice_run").string()},
            {"history", {{"turns", nlohmann::json::array({{{"message", "external history"},
                {"result", {{"summary", "external result"}}}}})}}}
        });
        expect_equal(external_history["_http_status"].get<long>(), 200L, "external run history accepts path hint");
        const auto external_history_alias = harness.get_json("/api/pi/run-chat/history?run_id=foreign_advice_run");
        expect_equal(external_history_alias["_http_status"].get<long>(), 200L, "validated external alias resolves history");
        expect_equal(external_history_alias["turns"][0]["message"].get<std::string>(), "external history",
                     "external history stays on its run");
        harness.make_file("another_root/foreign_advice_run/config.yaml", "data:\n  color_mode: OSC\n");
        const auto conflicting_alias = harness.get_json("/api/runs/foreign_advice_run/config?run_dir=" +
            (harness.fixture_root() / "another_root" / "foreign_advice_run").string());
        expect_equal(conflicting_alias["_http_status"].get<long>(), 409L,
                     "same run id cannot be rebound to another live directory");
        const auto conflicting_selection = harness.post_json("/api/runs/foreign_advice_run/set-current", {
            {"run_dir", (harness.fixture_root() / "another_root" / "foreign_advice_run").string()}
        });
        expect_equal(conflicting_selection["_http_status"].get<long>(), 409L,
                     "run selection rejects alias conflict before changing active context");
        const std::string thread_url = "/api/pi/assistant/thread?run_uid=" + thread_uid;
        const auto durable_thread = harness.get_json(thread_url);
        expect_equal(static_cast<long>(durable_thread["items"].size()), 5L, "PI and durable Jev cards share one thread; dismissal records stay hidden");
        expect_equal(static_cast<long>(harness.get_json(thread_url + "&include_pi=0")["items"].size()), 4L, "PI visibility filter");
        expect_equal(static_cast<long>(harness.get_json(thread_url + "&include_jev=0")["items"].size()), 1L, "Jev visibility filter");
        for (const auto& item : durable_thread["items"])
            expect_true(item.value("kind", std::string()) != "jev_post_run_dismissal", "dismissal audit events are not rendered as advice cards");
        expect_equal(harness.get_json("/api/pi/assistant/thread?run_uid=unknown")["_http_status"].get<long>(), 404L, "unknown thread cannot be fabricated");
        const auto new_dir = harness.fixture_root() / "runs" / "uid_thread_moved";
        std::filesystem::rename(old_dir, new_dir);
        const auto thread_relinked = harness.post_json("/api/pi/run-contexts/" + thread_uid + "/relink", {{"confirmed", true}, {"run_dir", new_dir.string()}});
        expect_equal(thread_relinked["_http_status"].get<long>(), 200L, "thread relink");
        const auto moved_history = harness.get_json("/api/pi/run-chat/history?run_id=uid_thread_moved");
        expect_equal(moved_history["turns"][0]["message"].get<std::string>(), "stable thread", "history follows moved run");
        std::filesystem::remove_all(new_dir);
        const auto deleted_history = harness.get_json("/api/pi/run-chat/history?run_uid=" + thread_uid);
        expect_equal(deleted_history["_http_status"].get<long>(), 200L, "UID history works without run files");
        expect_equal(deleted_history["turns"][0]["message"].get<std::string>(), "stable thread", "history retained after artifact deletion");
        const auto deleted_thread = harness.get_json(thread_url);
        expect_equal(static_cast<long>(deleted_thread["items"].size()), 5L, "Jev retained after move and deletion");
        // Config applies and proposals from earlier in this test are expected; thread cards must add no other kind.
        long unexpected_records = 0;
        const auto all_records = harness.get_json("/api/pi/decision-records");
        for (const auto& item : all_records["items"]) {
            const auto kind = item.value("kind", std::string());
            if (kind != "config_apply" && kind != "llm_proposal" && kind != "config_reject" &&
                kind != "memory_review") ++unexpected_records;
        }
        expect_equal(unexpected_records, 0L, "thread cards do not create Decision Records");
        const auto selected = harness.post_json("/api/pi/assistant/select-context", {{"run_uid", thread_uid}});
        expect_true(!selected["artifacts_reachable"].get<bool>(), "missing context read-only capability");
        expect_true(harness.get_json("/api/pi/assistant/capabilities")["run_uid_threads"].get<bool>(), "UID thread capability");
        // Owned central fixture: proposal display must retain DecisionService's shadow safeguards.
        const auto analysis_db = tile_compile::pi::PiDatabase::open(memory_dir);
        const nlohmann::json analysis_context = {{"kind", "analysis"}, {"analysis_uid", "analysis_fixture"}, {"context_id", "analysis:analysis_fixture"}, {"scan_id", "scan_fixture"}};
        analysis_db->execute("INSERT INTO analysis_contexts(analysis_uid, scan_signature, json) VALUES(?, ?, ?)", {"analysis_fixture", "fixture_signature", analysis_context.dump()});
        analysis_db->execute("INSERT INTO analysis_revisions(revision_id, analysis_uid, json) VALUES(?, ?, ?)", {"revision_fixture", "analysis_fixture", "{}"});
        analysis_db->execute("INSERT INTO jev_documents(proposal_id, part, json) VALUES(?, ?, ?)", {"analysis_proposal", "status", "{\"state\":\"done\",\"mode\":\"shadow\",\"model_called\":true}"});
        analysis_db->execute("INSERT INTO jev_documents(proposal_id, part, json) VALUES(?, ?, ?)", {"analysis_proposal", "proposal", "{\"candidate_id\":\"fixture\",\"updates\":[{\"path\":\"bge.enabled\",\"value\":true}]}"});
        analysis_db->execute("INSERT INTO analysis_proposals(proposal_id, analysis_uid, revision_id) VALUES(?, ?, ?)", {"analysis_proposal", "analysis_fixture", "revision_fixture"});
        const auto analysis_thread = harness.get_json("/api/pi/assistant/analysis-thread/analysis_fixture");
        expect_equal(analysis_thread["_http_status"].get<long>(), 200L, "analysis thread read status");
        expect_true(analysis_thread["items"][0]["result"]["shadow"].get<bool>(), "shadow proposal remains shadow");
        expect_true(analysis_thread["items"][0]["result"]["proposal"]["updates"].empty(), "shadow updates not offered in Dock");
        expect_equal(harness.get_json("/api/pi/assistant/analysis-contexts/analysis_fixture")["context_id"].get<std::string>(), "analysis:analysis_fixture", "analysis metadata UID");
        expect_equal(harness.post_json("/api/pi/assistant/select-analysis", {{"analysis_uid", "analysis_fixture"}})["_http_status"].get<long>(), 200L, "select historical analysis without scan or provider");
        expect_equal(harness.get_json("/api/pi/assistant/analysis-thread/unknown")["_http_status"].get<long>(), 404L, "unknown analysis cannot be manufactured");
        expect_equal(harness.post_json("/api/pi/assistant/analysis-context", nlohmann::json::object())["_http_status"].get<long>(), 400L, "analysis requires explicit draft and successful scan");

        // --- Pre-Run Jev HTTP routes via BackendHarness ---
        const auto jev_status = harness.get_json("/api/pi/decisions/status");
        expect_equal(jev_status["_http_status"].get<long>(), 200L, "jev status route");
        expect_true(jev_status["available"].get<bool>(), "jev sidecar reachable");
        expect_equal(jev_status["mode"].get<std::string>(), "suggest", "jev status mode");
        const auto jev_settings = harness.post_json("/api/pi/decisions/settings", {
            {"mode", "suggest"}, {"allow_experimental_suggestions", true}, {"api_key", "sk-or-test"}
        });
        expect_equal(jev_settings["_http_status"].get<long>(), 200L, "jev settings route");
        expect_true(!jev_settings.contains("api_key"), "jev settings never echoes api_key");
        const auto jev_probe = harness.post_json("/api/pi/decisions/test", nlohmann::json::object());
        expect_equal(jev_probe["_http_status"].get<long>(), 200L, "jev probe route");
        expect_true(jev_probe["ok"].get<bool>(), "jev probe ok");
        const auto jev_log = harness.get_json("/api/pi/decisions/log?limit=10");
        expect_equal(jev_log["_http_status"].get<long>(), 200L, "jev log route");
        expect_equal(harness.get_json("/api/pi/decisions/log?limit=bad")["_http_status"].get<long>(), 400L, "jev log rejects non-numeric limit");

        // Prepare 12 FITS files matching fake_tile_compile_cli's scan and scan-metrics output.
        for (int i = 0; i < 12; ++i) {
            harness.make_file("jev_lights/frame_" + std::to_string(i) + ".fits", "fits_fixture_" + std::to_string(i));
        }
        const std::string jev_input_dir = (harness.fixture_root() / "jev_lights").string();
        const auto jev_scan = harness.post_json("/api/scan", {{"input_dir", jev_input_dir}, {"frames_min", 1}});
        expect_equal(jev_scan["_http_status"].get<long>(), 200L, "jev scan launch");
        expect_equal(harness.wait_for_job(jev_scan["job_id"].get<std::string>())["state"].get<std::string>(), "ok", "jev scan job ok");

        const std::string jev_draft =
            "data:\n  color_mode: OSC\n"
            "reconstruction:\n  drizzle:\n    pixfrac: 0.8\n"
            "  clipping:\n    clip_sigma_low: 4.0\n    clip_sigma_high: 4.0\n";
        const auto no_metrics_dec = harness.post_json("/api/scan/decisions", {{"yaml", jev_draft}});
        expect_equal(no_metrics_dec["_http_status"].get<long>(), 400L, "decisions without scan-metrics returns 400");
        expect_equal(no_metrics_dec["code"].get<std::string>(), "NO_SCAN_METRICS", "NO_SCAN_METRICS code");

        const auto jev_metrics = harness.post_json("/api/scan/metrics", {{"input_path", jev_input_dir}, {"force", true}});
        expect_equal(jev_metrics["_http_status"].get<long>(), 200L, "jev scan-metrics launch");
        expect_equal(harness.wait_for_job(jev_metrics["job_id"].get<std::string>())["state"].get<std::string>(), "ok", "jev scan-metrics job ok");

        expect_equal(harness.post_json("/api/scan/decisions", nlohmann::json::object())["_http_status"].get<long>(), 400L, "missing draft rejected");
        const auto created_dec = harness.post_json("/api/scan/decisions", {
            {"yaml", jev_draft},
            {"locked_paths", nlohmann::json::array()},
            {"session_context", {{"object_class", {{"value", "compact"}, {"source", "user"}}}}}
        });
        expect_equal(created_dec["_http_status"].get<long>(), 202L, "POST /api/scan/decisions returns 202");
        expect_true(created_dec["proposal_ids"].is_array() && created_dec["proposal_ids"].size() >= 2, "multiple candidate groups create multiple proposals");

        std::vector<std::string> validated_ids;
        for (const auto& pid_json : created_dec["proposal_ids"]) {
            const std::string pid = pid_json.get<std::string>();
            nlohmann::json view;
            for (int attempt = 0; attempt < 50; ++attempt) {
                view = harness.get_json("/api/scan/decisions/" + pid);
                if (view.value("state", std::string()) == "done" || view.value("state", std::string()) == "failed") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            expect_equal(view["_http_status"].get<long>(), 200L, "GET /api/scan/decisions/<id> status");
            expect_equal(view["state"].get<std::string>(), "done", "proposal finished: " + view.dump());
            if (view["proposal"].value("status", std::string()) == "validated") {
                validated_ids.push_back(pid);
            }
        }
        expect_true(validated_ids.size() >= 2, "at least two groups yielded validated proposals");
        expect_true(jev_sidecar_posts.load() >= 2, "sidecar /decisions called per group");

        const std::string first_id = validated_ids[0];
        const std::string second_id = validated_ids[1];
        const auto stale_apply = harness.post_json("/api/scan/decisions/" + first_id + "/apply", {
            {"yaml", jev_draft + "other:\n  flag: 1\n"},
            {"locked_paths", nlohmann::json::array()},
            {"session_context", {{"object_class", {{"value", "compact"}, {"source", "user"}}}}}
        });
        expect_equal(stale_apply["_http_status"].get<long>(), 409L, "apply with modified draft returns 409");
        expect_equal(stale_apply["code"].get<std::string>(), "PROPOSAL_STALE", "PROPOSAL_STALE code");

        const auto single_apply = harness.post_json("/api/scan/decisions/" + first_id + "/apply", {
            {"yaml", jev_draft},
            {"locked_paths", nlohmann::json::array()},
            {"session_context", {{"object_class", {{"value", "compact"}, {"source", "user"}}}}}
        });
        expect_equal(single_apply["_http_status"].get<long>(), 200L, "single apply returns 200");
        expect_true(single_apply.contains("patched_yaml") && single_apply["patched_yaml"].is_string(), "single apply returns patched_yaml");
        expect_true(!single_apply["already_applied"].get<bool>(), "first apply is not already_applied");

        const auto idempotent_apply = harness.post_json("/api/scan/decisions/" + first_id + "/apply", {
            {"yaml", single_apply["patched_yaml"].get<std::string>()},
            {"locked_paths", nlohmann::json::array()},
            {"session_context", {{"object_class", {{"value", "compact"}, {"source", "user"}}}}}
        });
        expect_equal(idempotent_apply["_http_status"].get<long>(), 200L, "idempotent repeat apply returns 200");
        expect_true(idempotent_apply["already_applied"].get<bool>(), "repeat apply sets already_applied");

        // Fresh decision request for batch apply test
        const auto batch_dec = harness.post_json("/api/scan/decisions", {
            {"yaml", jev_draft},
            {"locked_paths", nlohmann::json::array()},
            {"session_context", {{"object_class", {{"value", "compact"}, {"source", "user"}}}}}
        });
        expect_equal(batch_dec["_http_status"].get<long>(), 202L, "second POST /api/scan/decisions returns 202");
        std::vector<std::string> batch_ids;
        for (const auto& pid_json : batch_dec["proposal_ids"]) {
            const std::string pid = pid_json.get<std::string>();
            nlohmann::json view;
            for (int attempt = 0; attempt < 50; ++attempt) {
                view = harness.get_json("/api/scan/decisions/" + pid);
                if (view.value("state", std::string()) == "done" || view.value("state", std::string()) == "failed") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (view["proposal"].value("status", std::string()) == "validated") batch_ids.push_back(pid);
        }
        expect_true(batch_ids.size() >= 2, "batch proposals ready");
        const auto batch_apply = harness.post_json("/api/scan/decisions/apply-batch", {
            {"proposal_ids", batch_ids},
            {"yaml", jev_draft},
            {"locked_paths", nlohmann::json::array()},
            {"session_context", {{"object_class", {{"value", "compact"}, {"source", "user"}}}}}
        });
        expect_equal(batch_apply["_http_status"].get<long>(), 200L, "POST /api/scan/decisions/apply-batch returns 200");
        expect_true(batch_apply["patched_yaml"].get<std::string>().find("pixfrac: 1") != std::string::npos, "batch apply includes pixfrac update");
        expect_true(batch_apply["patched_yaml"].get<std::string>().find("clip_sigma_low: 5") != std::string::npos, "batch apply includes clip_sigma update");
        (void)second_id;
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
