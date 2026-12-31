#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <thread>
#include <vector>
#include <cstdlib>
#ifndef _WIN32
#include <unistd.h>
#endif

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        // As a runner of before the queue's ids when the test says so: no features.
        nlohmann::json info = {{"component", "tile_compile_runner"}};
        if (!std::getenv("FAKE_TILE_COMPILE_RUNNER_OLD")) info["features"] = {"nested_run_id"};
        std::cout << info.dump() << std::endl;
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "preprocess") {
        if (std::find(argv + 2, argv + argc, std::string("--check")) != argv + argc) {
            // One source left aside is enough here; the rules are the runner's own.
            const auto config = nlohmann::json::parse(std::cin, nullptr, false);
            nlohmann::json issues = nlohmann::json::array();
            const auto cal = config.value("calibration", nlohmann::json::object());
            if (!cal.value("dark_master", std::string()).empty() && !cal.value("dark_use_master", false)) {
                issues.push_back({{"key", "calibration.dark_master"}, {"status", "unused"}, {"blocking", false},
                                  {"message", "set but not used"}});
            }
            std::cout << nlohmann::json{{"path_issues", issues}}.dump() << std::endl;
            return 0;
        }
        std::string runs_dir;
        std::string run_id = "preprocessing_fake";
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--runs-dir" && i + 1 < argc) runs_dir = argv[++i];
            else if (arg == "--run-id" && i + 1 < argc) run_id = argv[++i];
        }
        if (!runs_dir.empty()) {
            const std::filesystem::path run_dir = std::filesystem::path(runs_dir) / run_id;
            const std::filesystem::path artifacts = run_dir / "artifacts" / "preprocess";
            std::filesystem::create_directories(artifacts);
            std::ofstream events(artifacts / "events.jsonl");
            events << "{\"type\":\"run_start\",\"run_id\":\"" << run_id << "\"}\n";
            events << "{\"type\":\"phase_start\",\"phase_name\":\"INPUT_SCAN\"}\n";
            events << "{\"type\":\"phase_end\",\"phase_name\":\"INPUT_SCAN\",\"status\":\"ok\"}\n";
            events << "{\"type\":\"phase_start\",\"phase_name\":\"ASTROMETRY\"}\n";
            events << "{\"type\":\"phase_end\",\"phase_name\":\"ASTROMETRY\",\"status\":\"skipped\",\"reason\":\"astap_not_found\"}\n";
            events << "{\"type\":\"phase_start\",\"phase_name\":\"BGE\"}\n";
            events << "{\"type\":\"phase_end\",\"phase_name\":\"BGE\",\"status\":\"skipped\",\"reason\":\"no_rgb_stack\"}\n";
            events << "{\"type\":\"phase_start\",\"phase_name\":\"PCC\"}\n";
            events << "{\"type\":\"phase_end\",\"phase_name\":\"PCC\",\"status\":\"skipped\",\"reason\":\"missing_wcs\"}\n";
            events << "{\"type\":\"phase_start\",\"phase_name\":\"HYPERMETRIC_STRETCH\"}\n";
            events << "{\"type\":\"phase_end\",\"phase_name\":\"HYPERMETRIC_STRETCH\",\"status\":\"ok\"}\n";
            events << "{\"type\":\"phase_start\",\"phase_name\":\"REPORT\"}\n";
            events << "{\"type\":\"phase_end\",\"phase_name\":\"REPORT\",\"status\":\"ok\"}\n";
            events << "{\"type\":\"run_end\",\"status\":\"ok\"}\n";
            std::ofstream(artifacts / "effective_config.json") << "{}\n";
            std::ofstream(artifacts / "frame_quality.csv") << "index,filename,included,star_count\n0,frame.fit,1,10\n";
            std::ofstream(artifacts / "quality_analysis.json") << "{\"n_total\":1,\"n_accepted\":1,\"n_rejected\":0}\n";
            std::ofstream(artifacts / "rejected_frames.txt") << "";
            std::ofstream(artifacts / "stacking_diagnostics.json") << "{\"frames_used\":1,\"method\":\"sigma\"}\n";
            std::ofstream(artifacts / "bge_diagnostics.json") << "{\"success\":false,\"failure_reason\":\"no_rgb_stack\"}\n";
            std::ofstream(artifacts / "pcc_diagnostics.json") << "{\"success\":false,\"error\":\"missing_wcs\"}\n";
            std::ofstream(artifacts / "hms_diagnostics.json") << "{\"success\":true}\n";
            std::filesystem::create_directories(run_dir / "outputs");
            std::ofstream(run_dir / "outputs" / "stacked_linear.fits") << "fake fits\n";
            std::ofstream(run_dir / "outputs" / "stacked_rgb_hms.fits") << "fake hms fits\n";
            std::ofstream(artifacts / "preprocessing_report.json")
                << "{\"status\":\"ok\",\"phases\":[{\"phase\":\"ASTROMETRY\",\"status\":\"skipped\"}],\"artifacts\":[]}\n";
            std::ofstream(artifacts / "preprocessing_report.md") << "# Preprocessing Report\n";
            std::ofstream(artifacts / "preprocessing_report.html") << "<!doctype html><html><body>Preprocessing Report</body></html>\n";
            std::ofstream(artifacts / "artifacts_manifest.json")
                << "{\"artifacts\":["
                << "{\"type\":\"report\",\"phase\":\"REPORT\",\"path\":\"" << (artifacts / "preprocessing_report.json").string() << "\"},"
                << "{\"type\":\"report_markdown\",\"phase\":\"REPORT\",\"path\":\"" << (artifacts / "preprocessing_report.md").string() << "\"},"
                << "{\"type\":\"report_html\",\"phase\":\"REPORT\",\"path\":\"" << (artifacts / "preprocessing_report.html").string() << "\"}"
                << "]}\n";
            std::cout << nlohmann::json{
                {"ok", true},
                {"run_id", run_id},
                {"run_dir", run_dir.string()},
                {"artifacts_dir", artifacts.string()},
                {"report_json", (artifacts / "preprocessing_report.json").string()},
                {"report_markdown", (artifacts / "preprocessing_report.md").string()},
                {"report_html", (artifacts / "preprocessing_report.html").string()},
                {"frame_quality_csv", (artifacts / "frame_quality.csv").string()},
                {"stacked_linear", (run_dir / "outputs" / "stacked_linear.fits").string()},
                {"stacking_diagnostics", (artifacts / "stacking_diagnostics.json").string()},
            }.dump() << std::endl;
        } else {
            std::cout << nlohmann::json{{"ok", true}, {"run_id", run_id}}.dump() << std::endl;
        }
        return 0;
    }

#ifndef _WIN32
    // A resume whose --run-dir has LEAVE_CHILD_MARKER dies at once and leaves a program behind that holds
    // its output open, like a hanging solver. With "own_session" in the marker it also left the group.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--run-dir") continue;
        const std::filesystem::path run_dir = argv[i + 1];
        std::ifstream marker(run_dir / "LEAVE_CHILD_MARKER");
        std::string kind;
        if (!(marker >> kind)) break;
        const pid_t child = fork();
        if (child == 0) {
            if (kind == "own_session") setsid();
            execlp("sleep", "sleep", "60", static_cast<char*>(nullptr));
            _exit(127);
        }
        std::ofstream(run_dir / "child.pid") << child << "\n";
        return 3;
    }
#endif

    int sleep_ms = 100;
    if (const char* raw = std::getenv("FAKE_TILE_COMPILE_RUNNER_SLEEP_MS")) {
        try {
            sleep_ms = std::max(0, std::stoi(raw));
        } catch (...) {}
    }
    // As a runner before TeeBuf went on without its stdout: each event goes to stdout and into the run's
    // event log together, and a stdout that fails ends the log too.
    if (std::getenv("FAKE_TILE_COMPILE_RUNNER_EVENTS")) {
        std::string runs_dir, run_id, run_dir, phase = "SCAN_INPUT";
        for (int i = 1; i + 1 < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--runs-dir") runs_dir = argv[i + 1];
            if (arg == "--run-id") run_id = argv[i + 1];
            if (arg == "--run-dir") run_dir = argv[i + 1];
            if (arg == "--from-phase") phase = argv[i + 1];
        }
        if (run_id.empty()) run_id = "named_by_the_runner";
        const std::filesystem::path dir = run_dir.empty() ? std::filesystem::path(runs_dir) / run_id : std::filesystem::path(run_dir);
        std::filesystem::create_directories(dir / "logs");
        std::ofstream log(dir / "logs" / "run_events.jsonl", std::ios::app);
        const auto event = [&](const std::string& text) {
            std::cout << text << std::endl;
            std::cerr << "note" << std::endl;
            if (std::cout) log << text << std::endl;
        };
        // A resume of the real runner writes no mark of its own: its log goes on with the first phase.
        if (run_dir.empty()) event("{\"type\":\"run_start\",\"ts\":\"2026-03-10T10:00:00Z\"}");
        event("{\"type\":\"phase_start\",\"phase_name\":\"" + phase + "\",\"ts\":\"2026-03-10T10:00:00Z\"}");
        for (int waited = 0; waited < sleep_ms; waited += 50) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            event("{\"type\":\"phase_progress\",\"phase_name\":\"" + phase + "\",\"progress\":0.5,\"ts\":\"2026-03-10T10:00:01Z\"}");
        }
        event("{\"type\":\"run_end\",\"success\":true,\"ts\":\"2026-03-10T10:00:02Z\"}");
        return 0;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));

    // Test-controlled failure injection for resume-reconstruction, so tests
    // can exercise a resume attempt that fails immediately (before writing
    // any event to the target run's log) -- e.g. mirroring a real
    // FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH exit. Driven by a marker FILE
    // (not an env var) in the target --run-dir: the backend process (and
    // this fake runner, forked from it) is already running by the time a
    // test wants to control one specific resume call, so a var set in the
    // test process itself would arrive too late to be inherited.
    const bool is_resume = argc > 1 && std::string(argv[1]) == "resume-reconstruction";
    if (is_resume) {
        std::string run_dir;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--run-dir" && i + 1 < argc) run_dir = argv[++i];
        }
        if (!run_dir.empty() &&
            std::filesystem::exists(std::filesystem::path(run_dir) / "FAIL_RESUME_MARKER")) {
            std::cerr << "FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH" << std::endl;
            return 1;
        }
    }

    nlohmann::json args = nlohmann::json::array();
    for (int i = 1; i < argc; ++i) args.push_back(argv[i]);

    // As the runner leaves a run behind: its log below --runs-dir/--run-id, and here also what it was given.
    if (argc > 1 && std::string(argv[1]) == "reconstruct" && std::getenv("FAKE_TILE_COMPILE_RUNNER_WRITES")) {
        std::string runs_dir, run_id, input_dir;
        for (int i = 2; i + 1 < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--runs-dir") runs_dir = argv[++i];
            else if (arg == "--run-id") run_id = argv[++i];
            else if (arg == "--input-dir") input_dir = argv[++i];
        }
        const std::filesystem::path run_dir = std::filesystem::path(runs_dir) / run_id;
        std::filesystem::create_directories(run_dir / "logs");
        std::ofstream events(run_dir / "logs" / "run_events.jsonl");
        events << nlohmann::json{{"type", "run_start"}, {"run_id", run_id}, {"ts", "2026-01-01T10:00:00Z"}}.dump() << "\n"
               << nlohmann::json{{"type", "run_end"}, {"run_id", run_id}, {"status", "ok"}, {"success", true},
                                 {"ts", "2026-01-01T10:00:01Z"}}.dump() << "\n";
        std::vector<std::string> lights;
        for (const auto& entry : std::filesystem::directory_iterator(input_dir))
            if (entry.path().extension() == ".fits") lights.push_back(entry.path().filename().string());
        std::sort(lights.begin(), lights.end());
        std::ofstream(run_dir / "given.json") << nlohmann::json{{"args", args}, {"lights", lights}}.dump() << "\n";
    }
    std::cout << nlohmann::json{{"ok", true}, {"args", args}}.dump() << std::endl;
    return 0;
}
