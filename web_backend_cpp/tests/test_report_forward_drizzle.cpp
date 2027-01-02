#include "backend_test_harness.hpp"

#include <map>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

// Plan M8 (§23.1): the run report must surface the single-method CFA-forward-
// drizzle / multiband contract from forward_drizzle.json (+ the coverage gate
// from sampling_geometry.json) so the displayed numbers can be checked against
// the real run artifacts. This fixture mirrors the shape of a real M42 run.
//
// The test renders the SAME fixture twice:
//   * locale "en" - the English base strings must survive report_en.json's
//     greedy longest-key-first replacement pass verbatim (a partial match
//     against one of its keys would corrupt the new section mid-string).
//   * locale "de" - the German card titles from report_de.json must actually
//     appear, and the English forms must be gone. This is the check that
//     discriminates a broken i18n key match: an escaped character in a base
//     title (e.g. "&" -> "&amp;") silently reverts the card to English while
//     the "en" pass above stays green.
namespace {

nlohmann::json make_fd_fixture() {
    return nlohmann::json{
        {"schema_version", 2},
        {"pipeline_method", "cfa_forward_drizzle_multiband"},
        {"pipeline_contract_version", 1},
        {"coverage_geometry_hash", "3b2e5442dd25b220e4db6458aac3b76bd60c478bd55f314fa31a7ba1a6b6cfe8"},
        {"luma_definition", "0.25R+0.50G+0.25B"},
        {"pixels_supported", 24879983},
        {"geometry", {
            {"source_width", 3840}, {"source_height", 2160},
            {"reconstruction_width", 3858}, {"reconstruction_height", 2190},
            {"internal_scale", 1}, {"output_scale", 1}, {"output_scale_applied", false},
            {"kernel", "square"}, {"pixfrac", 0.8}
        }},
        {"clipping", {{"pixel_channel_evaluations", 25072320}, {"pixel_channel_rejected", 173667},
                      {"candidate_contributions_clipped", 93750053}}},
        {"throughput", {
            {"frames_used", 40}, {"source_width", 3840}, {"source_height", 2160},
            {"processed_source_samples", 331776000},
            {"forward_drizzle_wall_seconds", 1831.95},
            {"source_samples_per_second", 181104.0}
        }},
        {"runtime_environment", {
            {"build", {{"toolchain", {{"build_type", "Release"}}},
                       {"source", {{"git_describe", "1ab46847"}, {"git_dirty", true}}}}},
            {"hardware", {{"cpu_model", "AMD Ryzen 7 3700X 8-Core Processor"},
                          {"logical_cores", 16}, {"gpu", "NVIDIA GeForce GTX 1660 Ti"}}},
            {"threads", {{"parallel_workers_config", 4}, {"workers_used", 1}}}
        }},
        {"flux_space", {
            {"space", "normalised_linear_working"},
            {"luma_definition", "0.25R+0.50G+0.25B"},
            {"same_space_as", "reconstruction_multiband.fits"},
            {"stacking_normalisation_undo_applied", false},
            {"note", "17.4 scale_r/g/b + pedestal undo pending M10 cutover"}
        }},
        {"alpha_confidence_summary", {
            {{"band", 0}, {"support_px", 24879983}, {"alpha_below_one_px", 120000},
             {"alpha_below_one_fraction", 0.0048}, {"mean_alpha_on_support", 0.997}, {"min_alpha_on_support", 0.41}},
            {{"band", 1}, {"support_px", 24879983}, {"alpha_below_one_px", 0},
             {"alpha_below_one_fraction", 0.0}, {"mean_alpha_on_support", 1.0}, {"min_alpha_on_support", 1.0}}
        }},
        {"resources", {
            {"rss_process_peak_kib", 3963900},
            {"multiband_phase_rss_within_envelope", true},
            {"multiband_temp_space_ok", true},
            {"multiband_working_set_fits_budget", true}
        }},
        {"acceleration", {
            {"forward_drizzle_backend", "cuda_hybrid"},
            {"cuda_fallback_reason", nullptr},
            {"cuda_stripe_path", {{"bands", 24}, {"resolved_chunk_rows", 95},
                                  {"hybrid_local_frames", 1}, {"hybrid_cpu_seconds", 444.17},
                                  {"hybrid_gpu_raster_seconds", 0.6}}}
        }},
        {"timing_seconds", {{"FORWARD_DRIZZLE", 1831.95}}},
        {"validation", {
            {"stars_total", 102}, {"stars_multiband_effective", 1},
            {"drizzle_uniform", {
                {"background_rms", {{"value", 1.0296}, {"applicable", true}, {"sample_count", 0}}},
                {"seam_score", {{"value", 1.2365}, {"applicable", true}, {"sample_count", 4294}}},
                {"median_fwhm", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0},
                                 {"reason_if_not_applicable", "fewer than 20 effective stars"}}},
                {"p90_fwhm", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"tail", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"elongation", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"support_ok", true}, {"numerics_ok", true}
            }},
            {"drizzle_raw", {
                {"background_rms", {{"value", 1.1221}, {"applicable", true}, {"sample_count", 0}}},
                {"seam_score", {{"value", 1.2330}, {"applicable", true}, {"sample_count", 4294}}},
                {"median_fwhm", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"p90_fwhm", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"tail", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"elongation", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"support_ok", true}, {"numerics_ok", true}
            }},
            {"drizzle_multiband", {
                {"background_rms", {{"value", 1.1218}, {"applicable", true}, {"sample_count", 0}}},
                {"seam_score", {{"value", 1.1891}, {"applicable", true}, {"sample_count", 4294}}},
                {"median_fwhm", {{"value", nullptr}, {"applicable", false}, {"sample_count", 1}}},
                {"p90_fwhm", {{"value", nullptr}, {"applicable", false}, {"sample_count", 1}}},
                {"tail", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"elongation", {{"value", nullptr}, {"applicable", false}, {"sample_count", 0}}},
                {"support_ok", true}, {"numerics_ok", true}
            }}
        }},
        {"selected_candidate", "drizzle_uniform"},
        {"selection_reason", "raw rejected -> uniform: raw background_rms regression vs uniform"},
        {"fallback_reason", "raw rejected -> uniform: raw background_rms regression vs uniform"}
    };
}

nlohmann::json make_sg_fixture() {
    return nlohmann::json{
        {"coverage_geometry_hash", "3b2e5442dd25b220e4db6458aac3b76bd60c478bd55f314fa31a7ba1a6b6cfe8"},
        {"coverage_gate", {
            {"passed", true},
            {"min_supported_fraction", 1.0},
            {"min_channel_n_eff_p10", 15.0322},
            {"largest_internal_hole_area_px", 0},
            {"analysis_pixels", 8240098},
            {"valid_frames", 40},
            {"supported_fraction", {{"R", 1.0}, {"G", 1.0}, {"B", 1.0}}},
            {"geometric_uniform_neff_p10", {{"R", 15.0322}, {"G", 30.3721}, {"B", 15.0327}}},
            {"violations", nlohmann::json::array()}
        }}
    };
}

nlohmann::json make_registration_sampling_fixture() {
    return nlohmann::json{
        {"schema_version", 2},
        {"bayer_pattern", "GBRG"},
        {"color_mode", "OSC"},
        {"source_width", 3840}, {"source_height", 2160},
        {"canvas_width_native", 3924}, {"canvas_height_native", 2310},
        {"canvas_offset_x_native", 50}, {"canvas_offset_y_native", 8},
        {"cfa_origin_x", 0}, {"cfa_origin_y", 0},
        {"internal_scale", 1}, {"output_scale", 1},
        {"warp_convention", "canvas_to_source"},
        {"plan_hash", "ec60ed6f63aef6a4b7ac4b88650f78df133041d24629b75f29c37c6f3a33c757"},
        {"frames", {
            {{"frame_id", "f0"}, {"provenance", "direct_global"}, {"valid", true},
             {"has_smooth_local_model", false}, {"model_predicted", false}},
            {{"frame_id", "f1"}, {"provenance", "direct_global"}, {"valid", true},
             {"has_smooth_local_model", true}, {"model_predicted", false}},
            {{"frame_id", "f2"}, {"provenance", "model_predicted"}, {"valid", true},
             {"has_smooth_local_model", false}, {"model_predicted", true}}
        }}
    };
}

nlohmann::json make_common_overlap_fixture() {
    return nlohmann::json{
        {"schema_version", 1},
        {"analysis_mask", "sampling_geometry_analysis_common_mask.fits"},
        {"support_mask", "sampling_geometry_reconstruction_support_mask.fits"},
        {"analysis_pixels", 8240098},
        {"width", 3924}, {"height", 2310},
        {"source", "sampling_geometry"},
        {"geometry_hash", "3b2e5442dd25b220e4db6458aac3b76bd60c478bd55f314fa31a7ba1a6b6cfe8"}
    };
}

nlohmann::json make_source_quality_plan_fixture() {
    return nlohmann::json{
        {"schema_version", 1},
        {"metrics_source", "source_quality_metrics-v1.json"},
        {"quality_plan", {
            {"plan_hash", "ec60ed6f63aef6a4b7ac4b88650f78df133041d24629b75f29c37c6f3a33c757"},
            {"frames", {
                {{"frame_id", "f0"}, {"g_quality", 0.8}, {"g_eff", 0.8},
                 {"registration_residual_factor", 1.0}, {"model_prediction_factor", 1.0}},
                {{"frame_id", "f1"}, {"g_quality", 0.5}, {"g_eff", 0.4},
                 {"registration_residual_factor", 0.8}, {"model_prediction_factor", 1.0}},
                {{"frame_id", "f2"}, {"g_quality", 0.2}, {"g_eff", 0.2},
                 {"registration_residual_factor", 1.0}, {"model_prediction_factor", 1.0}}
            }}
        }}
    };
}

nlohmann::json make_acceleration_context_fixture() {
    return nlohmann::json{
        {"requested_backend", "auto"},
        {"device_id", 0},
        {"device_name", "NVIDIA GeForce GTX 1660 Ti"},
        {"opencv_cuda_runtime", true},
        {"opencv_opencl_runtime", true},
        {"phases", {
            {"FORWARD_DRIZZLE", {
                {"phase", "FORWARD_DRIZZLE"}, {"requested_backend", "auto"},
                {"selected_backend", "cuda"}, {"using_gpu", true},
                {"request_honored", true}
            }},
            {"PREWARP", {
                {"phase", "PREWARP"}, {"requested_backend", "auto"},
                {"selected_backend", "opencv_opencl"}, {"using_gpu", true},
                {"request_honored", true}
            }}
        }}
    };
}

// Boots the backend fresh (start() picks up the current TILE_COMPILE_REPORT_LOCALE
// env), renders the fixture, and returns report.html.
std::string render_report(BackendHarness& harness) {
    harness.start();

    const std::vector<nlohmann::json> events = {
        {{"ts", "2026-09-08T08:20:00Z"}, {"type", "run_start"}, {"run_id", "fd_run"}, {"frames_discovered", 40}},
        {{"ts", "2026-09-08T08:20:01Z"}, {"type", "phase_start"}, {"phase_name", "FORWARD_DRIZZLE"}},
        {{"ts", "2026-09-08T08:35:01Z"}, {"type", "phase_end"}, {"phase_name", "FORWARD_DRIZZLE"}, {"status", "ok"}},
        {{"ts", "2026-09-08T08:38:00Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"},
         {"status", "ok"}, {"local_noise_shrink", "applied"}, {"support_source", "effective_support"},
         {"low_support_pixel_fraction", 0.283}, {"detail_noise_core", 0.00042}},
        {{"ts", "2026-09-08T08:40:00Z"}, {"type", "run_end"}, {"status", "ok"}}
    };
    const fs::path run_dir = harness.create_run("fd_run", events);
    harness.make_file("runs/fd_run/artifacts/forward_drizzle.json", make_fd_fixture().dump(2));
    harness.make_file("runs/fd_run/artifacts/sampling_geometry.json", make_sg_fixture().dump(2));
    harness.make_file("runs/fd_run/artifacts/registration_sampling.json", make_registration_sampling_fixture().dump(2));
    harness.make_file("runs/fd_run/artifacts/forward_common_overlap.json", make_common_overlap_fixture().dump(2));
    harness.make_file("runs/fd_run/artifacts/source_quality_plan.json", make_source_quality_plan_fixture().dump(2));
    harness.make_file("runs/fd_run/artifacts/acceleration_context.json", make_acceleration_context_fixture().dump(2));
    harness.make_file("runs/fd_run/artifacts/static_defect_map.json", nlohmann::json{
        {"schema_version", 1}, {"status", "capped"}, {"reason", ""}, {"pilot_frames", 32},
        {"d_min_px", 0.4}, {"d_max_px", 37.5}, {"candidates", 51234}, {"hot", 48311}, {"cold", 17},
        {"rejected", {{"rest_zone", 12}, {"isolation", 2048}, {"dust", 3}, {"presence", 840}}},
        {"zone_fraction", {{"rest", 0.01}, {"transition", 0.04}, {"moving", 0.95}}},
        {"defect_map_hash", "0123456789abcdef0123456789abcdef"}}.dump(2));
    harness.make_file("runs/fd_run/artifacts/luma_denoise.json", nlohmann::json{
        {"passes", nlohmann::json::array({{
            {"stage", "post_stack_linear"}, {"applied", true}, {"input_luma_sigma", 0.0012},
            {"combined_protected_fraction", 0.31}, {"mean_denoise_fraction", 0.42},
            {"noise_source_used", "effective_support"}, {"low_support_fraction", 0.283},
            {"guard_band_px", 9}, {"edge_backoff_steps", 2}, {"edge_guard_reason", "ok"}}})}}.dump(2));

    const auto stats_job = harness.post_json("/api/runs/fd_run/stats", {{"run_dir", run_dir.string()}});
    expect_equal(stats_job["_http_status"].get<long>(), 202L, "stats job accepted");
    const auto done = harness.wait_for_job(stats_job["job_id"].get<std::string>(), 20.0);
    expect_equal(done["state"].get<std::string>(), "ok", "stats job completed");

    return slurp_file(run_dir / "artifacts" / "report.html");
}

/// Writes the files, lets the backend make the report and returns what is seen in German.
std::string german_report(BackendHarness& harness, const std::string& id, const std::vector<nlohmann::json>& events,
                          const std::map<std::string, nlohmann::json>& artifacts, const std::string& config) {
    const fs::path dir = harness.create_run(id, events);
    for (const auto& [name, content] : artifacts)
        harness.make_file("runs/" + id + "/artifacts/" + name + ".json", content.dump());
    harness.make_file("runs/" + id + "/config.yaml", config);
    const auto job = harness.post_json("/api/runs/" + id + "/stats", nlohmann::json::object());
    expect_equal(harness.wait_for_job(job["job_id"].get<std::string>(), 20.0)["state"].get<std::string>(), "ok", "report of " + id);
    const std::string all = slurp_file(dir / "artifacts" / "report.html");
    return all.substr(0, all.find("const templates="));
}

nlohmann::json measured(double value) { return {{"value", value}, {"applicable", true}, {"sample_count", 249}}; }

/// The figures of a real run (M31, 1 January 2027), shortened to three frames, one of them left out.
void check_real_run(BackendHarness& harness) {
    const auto stretch = [](const char* ts, double target) {
        return nlohmann::json{{"ts", ts}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"},
                              {"target_bg", target}, {"log_d", 3.5}, {"black_clip_percent", 0.0}, {"white_clip_percent", 1.3e-5}};
    };
    auto drizzle = make_fd_fixture();
    drizzle["selected_candidate"] = "drizzle_raw";
    drizzle["selection_reason"] = "multiband not promoted -> raw: median FWHM improvement below 0.97x raw";
    drizzle["acceleration"] = {{"forward_drizzle_backend", "cpu_v2"},
                               {"cuda_fallback_reason", "reserve() reported a device failure: reserve/cudaMalloc: out of memory"}};
    drizzle["validation"]["drizzle_raw"]["median_fwhm"] = measured(3.775);
    drizzle["validation"]["drizzle_multiband"]["median_fwhm"] = measured(3.7739);
    const std::string report = german_report(
        harness, "real",
        {{{"ts", "2027-01-01T00:34:43Z"}, {"type", "run_start"}, {"frames_discovered", 3}},
         {{"ts", "2027-01-01T02:01:22Z"}, {"type", "phase_end"}, {"phase_name", "FORWARD_DRIZZLE"}, {"status", "ok"},
          {"acceleration_backend", "cpu_v2"}, {"v2_full_frame_accepted", 9891}, {"v2_full_frame_rejected", 109},
          {"v2_frames_participating", 2}},
         {{"ts", "2027-01-01T02:02:47Z"}, {"type", "phase_end"}, {"phase_name", "ASTROMETRY"}, {"status", "ok"}, {"solver", "astap"},
          {"ra", 10.65375}, {"dec", -41.16159}, {"pixel_scale_arcsec", 2.98}, {"local_gaia_image_stars", 0}, {"local_gaia_inlier_stars", 0}},
         {{"ts", "2027-01-01T02:02:48Z"}, {"type", "phase_end"}, {"phase_name", "BGE"}, {"status", "skipped"}, {"reason", "auto_detect_no_gradient"}},
         {{"ts", "2027-01-01T02:03:03Z"}, {"type", "phase_end"}, {"phase_name", "PCC"}, {"status", "ok"}, {"stars_matched", 737},
          {"stars_used", 700}, {"residual_rms", 0.1094}},
         stretch("2027-01-01T02:03:05Z", 0.14),
         {{"ts", "2027-01-01T02:03:05Z"}, {"type", "run_end"}, {"success", true}, {"status", "final_image_ready"}},
         stretch("2027-01-01T08:27:20Z", 0.097),
         {{"ts", "2027-01-01T08:27:21Z"}, {"type", "run_end"}, {"success", true}, {"status", "final_image_ready"}}},
        {{"forward_drizzle", drizzle},
         {"sampling_geometry", make_sg_fixture()},
         {"registration_sampling", {{"color_mode", "OSC"}, {"frames", {{{"valid", true}}, {{"valid", true}}, {{"valid", false}}}}}},
         {"source_quality_plan", {{"quality_plan", {{"frames", {
             {{"g_quality", 0.5}, {"g_eff", 0.5}, {"registration_residual_factor", 1.0}, {"model_prediction_factor", 1.0}},
             {{"g_quality", 0.4}, {"g_eff", 0.3}, {"registration_residual_factor", 0.75}, {"model_prediction_factor", 1.0}},
             {{"g_quality", 0.0}, {"g_eff", 0.0}, {"registration_residual_factor", 0.55}, {"model_prediction_factor", 0.9}}}}}}}},
         {"image_quality", {{"star_profiles", {{"status", "measured"}, {"halfmax_diameter_px", 2.8209}, {"sample_size", 1108}}}}},
         {"acceleration_context", make_acceleration_context_fixture()},
         {"bge", {{"bge_method", "auto"}, {"auto_detect", {{"gradient_strength", 0.0124}, {"gradient_threshold", 0.05}}},
                  {"autotune", {{"evals_performed", 0}, {"best", {{"fit_method", "rbf"}, {"cv_rms", 0.0}}}}},
                  {"summary", {{"channels_applied", 0}, {"channels_total", 0}}}, {"channels", nlohmann::json::array()}}}},
        "reconstruction:\n  multiband_validation:\n    fwhm_ratio_max: 0.97\npcc:\n  min_stars: 3\n  max_residual_rms: 0.9\n");
    const auto has = [&](const std::string& text) { expect_true(report.find(text) != std::string::npos, "real run says: " + text); };
    const auto lacks = [&](const std::string& text) { expect_true(report.find(text) == std::string::npos, "real run must not say: " + text); };
    // The card was planned, the processor worked.
    has("<th>Zusammengerechnet auf</th><td>Prozessor</td>");
    has("Der Speicher der Grafikkarte reichte nicht");
    // The limit is the run's own, 3 % and not the usual 5 %.
    has("Multiband macht die Sterne nur 0,03 % schmaler, nötig wären 3 %.");
    has("1,09 %");
    has("2,82 px");
    // The frame left out is no weak frame.
    has("<th>Gewichtete Bilder</th><td>2</td>");
    has("ein Bild, um 25 %");
    has("0,30 bis 0,50");
    has("0 h 42 min 37 s");
    has("&minus;41&deg; 09&prime; 42&Prime;");
    has("Der Hintergrund ist gleichmäßig genug, eine Korrektur war nicht nötig.");
    has("1,2 % der Himmelshelligkeit (korrigiert wird ab 5 %)");
    has("700 von 737 gefundenen (nötig sind 3)");
    has("0,109 (erlaubt bis 0,90, 0 wäre vollkommen)");
    has("mit einem Himmelshintergrund von 0,097.");
    has("2-mal, hier steht der letzte Stand");
    has("weniger als 0,001 %");
    // Zeros that stand for "never measured".
    lacks("Passende Gaia-Sterne");
    lacks("Beste Einstellung der Suche");
}

/// Inexact alignment and a camera profile that isn't the camera's: told only where both rules hold.
void check_noticed(BackendHarness& harness) {
    const auto report_of = [&](const std::string& id, double off, const std::string& camera, int width, int height) {
        nlohmann::json sampled = nlohmann::json::array(), stars = nlohmann::json::array(), entries = nlohmann::json::array();
        nlohmann::json warps = nlohmann::json::array();
        for (int i = 0; i < 3; ++i) {
            sampled.push_back({{"source_index", i}, {"valid", true}, {"registration_residual_factor", i == 0 ? 1.0 : 0.55}});
            stars.push_back({{"applicable", true}, {"median_px", off}, {"p90_px", off}});
            entries.push_back({{"path", "/in/" + std::to_string(i) + ".fits"}, {"acquisition", {{"INSTRUME", camera}}}});
            warps.push_back({{"a00", 1}, {"a01", 0}, {"a10", 0}, {"a11", 1}, {"tx", 0}, {"ty", 0}});
        }
        return german_report(
            harness, id,
            {{{"ts", "2027-01-01T00:00:00Z"}, {"type", "run_start"}},
             {{"ts", "2027-01-01T00:10:00Z"}, {"type", "phase_end"}, {"phase_name", "HYPERMETRIC_STRETCH"}, {"status", "ok"},
              {"target_bg", 0.1}, {"profile", "Sony IMX415 (DWARF II)"}},
             {{"ts", "2027-01-01T00:10:01Z"}, {"type", "run_end"}, {"success", true}, {"status", "final_image_ready"}}},
            {{"registration_sampling", {{"source_width", width}, {"source_height", height}, {"frames", sampled}}},
             {"global_registration", {{"ref_frame", 0}, {"scale", 2.0}, {"warps", warps}, {"star_residuals", stars}}},
             {"run_provenance", {{"input_manifest", {{"entries", entries}}}}}}, "");
    };
    const auto has = [](const std::string& report, const std::string& text, bool wanted) {
        expect_true((report.find(text) != std::string::npos) == wanted, (wanted ? "says: " : "must not say: ") + text);
    };
    const std::string inexact = "Die Sterne liegen im Mittel 1,70 px daneben, 2 von 3 Bildern zählen deshalb weniger.";
    const std::string odd = report_of("noticed_canon", 0.85, "Canon EOS 600D", 5202, 3464);
    has(odd, inexact, true);
    has(odd, "Die Kamera ist „Canon EOS 600D“.", true);
    has(odd, "Canon EOS (Modern - 60D/600D/500D)", true);
    const std::string unnamed = report_of("noticed_size", 0.4, "RAW2FITS", 5202, 3464);
    has(unnamed, "Die Ausrichtung ist ungenau", false);
    has(unnamed, "Die Aufnahmen (5202 x 3464 Pixel) sind größer als dieser Sensor.", true);
    has(unnamed, "sonst das allgemeine „rec709“", true);
    has(unnamed, "Nichts Auffälliges", true);  // a note in its card, no warning
    has(unnamed, "class=\"card warn\"", false);
    has(report_of("noticed_fits", 0.4, "DWARFII", 3840, 2160), "Das Kameraprofil „", false);
}

void check_mono_run(BackendHarness& harness) {
    auto drizzle = make_fd_fixture();
    drizzle["pixels_supported"] = 4224510;  // half of 3858 x 2190, of one channel
    auto geometry = make_sg_fixture();
    geometry["coverage_gate"]["supported_fraction"] = {{"L", 1.0}};
    geometry["coverage_gate"]["geometric_uniform_neff_p10"] = {{"L", 15.0}};
    const std::string report = german_report(harness, "mono", {{{"ts", "2027-01-01T00:00:00Z"}, {"type", "run_start"}}},
                                             {{"forward_drizzle", drizzle}, {"sampling_geometry", geometry},
                                              {"registration_sampling", {{"color_mode", "MONO"}, {"frames", nlohmann::json::array()}}}}, "");
    expect_true(report.find("<th>Fläche mit Bilddaten</th><td>50,0 %</td>") != std::string::npos, "one channel is not divided by three");
    expect_true(report.find("Schwarzweiß (MONO)") != std::string::npos, "a mono camera is named");
    expect_true(report.find("Kanal L") != std::string::npos, "the one channel is named");
}

void check_broken_off_run(BackendHarness& harness) {
    const std::string report = german_report(
        harness, "broken_off",
        {{{"ts", "2027-01-01T00:00:00Z"}, {"type", "run_start"}},
         {{"ts", "2027-01-01T00:01:00Z"}, {"type", "phase_start"}, {"phase_name", "SAMPLING_GEOMETRY"}}},
        {{"registration_sampling", make_registration_sampling_fixture()}}, "");
    expect_true(report.find("Der Lauf kam nicht bis zur Prüfung der Bildfläche.") != std::string::npos, "says how far it came");
    for (const char* title : {">Gewählte Fassung</h2>", ">Himmelsposition</h2>", ">Farben (PCC)</h2>", ">Ergebnisbild</h2>", ">Entrauschen</h2>"})
        expect_true(report.find(title) == std::string::npos, std::string("no empty section: ") + title);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    setenv("TILE_COMPILE_BACKEND_REPORT_EVENTS_MAX", "512", 1);
    setenv("TILE_COMPILE_BACKEND_REPORT_JSON_FILE_BYTES", "4194304", 1);
    setenv("TILE_COMPILE_BACKEND_RETAINED_JOBS", "16", 1);

    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        // ---- Pass 1: English -------------------------------------------------
        setenv("TILE_COMPILE_REPORT_LOCALE", "en", 1);
        const std::string en = render_report(harness);

        const auto en_has = [&](const std::string& text) { expect_true(en.find(text) != std::string::npos, "English report says: " + text); };
        en_has("Uniform was taken as a stand-in: Raw is noisier than allowed.");
        en_has("raw rejected -&gt; uniform: raw background_rms regression vs uniform");
        en_has("3858 x 2190 pixels");
        en_has("98.2 %");   // 24879983 counts over three colours
        en_has("90.9 %");   // common area of the whole picture
        en_has("one frame, by 20 %");
        en_has("AMD Ryzen 7 3700X 8-Core Processor");
        en_has("NVIDIA GeForce GTX 1660 Ti");
        en_has("3.8 GiB");  // 3963900 KiB
        en_has("Static defect map (sensor space)");
        en_has("48311 / 17");
        en_has("0123456789abcdef<");
        en_has("Brightness, before the colour match");

        // ---- Pass 2: German ------------------------------------------------
        // The i18n key match must actually fire: German card titles present,
        // English forms gone. This is what an "&" -> "&amp;" style base-title
        // escape would break while pass 1 stayed green.
        setenv("TILE_COMPILE_REPORT_LOCALE", "de", 1);
        const std::string de = render_report(harness);

        const auto de_has = [&](const std::string& text) { expect_true(de.find(text) != std::string::npos, "German report says: " + text); };
        de_has("Uniform wurde als Ersatz genommen: Raw rauscht stärker als erlaubt.");
        de_has("Gewicht im Ergebnis");
        de_has("3858 x 2190 Pixel");
        de_has("98,2 %");
        de_has("3,8 GiB");
        de_has("im Mittel zu 42 % geglättet");
        de_has("28,3 %");  // area with few frames, of denoising and stretching
        de_has("Statische Defektkarte (Sensorraum)");
        de_has("Reparierte Hot- / Cold-Pixel");

        // The embedded language-switch templates intentionally contain the
        // rendered English variant; scope the English-absence checks to the
        // visible document before the switch script.
        const auto de_visible = de.substr(0, de.find("const templates="));
        expect_true(de_visible.find('\x01') == std::string::npos, "every text mark is filled in");
        expect_true(de_visible.find(">rec.") == std::string::npos, "every text has its key");
        // No English sentence left in the visible German text (outside
        // <pre>, scripts and styles): two or more common English words.
        {
            std::string text = de_visible;
            for (const char* tag : {"pre", "script", "style"}) {
                const std::string open = std::string("<") + tag, close = std::string("</") + tag + ">";
                for (size_t a; (a = text.find(open)) != std::string::npos;) {
                    const size_t b = text.find(close, a);
                    text.erase(a, b == std::string::npos ? std::string::npos : b + close.size() - a);
                }
            }
            std::vector<std::string> english;
            for (size_t a = 0; (a = text.find('>', a)) != std::string::npos; ++a) {
                const size_t b = text.find('<', a);
                if (b == std::string::npos) break;
                const std::string seg = " " + text.substr(a + 1, b - a - 1) + " ";
                int n = 0;
                for (const char* w : {" the ", " with ", " are ", " is ", " of ", " from ", " because ",
                                      " instead ", " which ", " when ", " was ", " were "})
                    if (seg.find(w) != std::string::npos) ++n;
                if (n >= 2) english.push_back(seg);
                a = b;
            }
            std::string all;
            for (const auto& e : english) all += "\n  " + e;
            expect_true(english.empty(), "English sentences left in the German report:" + all);
        }
        check_real_run(harness);
        check_noticed(harness);
        check_mono_run(harness);
        check_broken_off_run(harness);

        expect_true(de.find("180Grad") == std::string::npos,
                    "CSS linear-gradient angle not corrupted by German translation");
        expect_true(de.find("class=\"toc\"") != std::string::npos,
                    "Section TOC rendered");

        harness.stop();
        return 0;
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
