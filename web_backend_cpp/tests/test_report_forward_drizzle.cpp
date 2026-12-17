#include "backend_test_harness.hpp"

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

        // English base strings survive the en translation pass verbatim.
        expect_true(en.find("CFA Forward Drizzle / Multiband") != std::string::npos,
                    "forward-drizzle section title survives en pass");
        expect_true(en.find("Coverage and geometry") != std::string::npos,
                    "coverage and geometry card title survives en pass");
        expect_true(en.find("Candidate selection and gates") != std::string::npos,
                    "candidate selection card title survives en pass");
        expect_true(en.find("Flux space and pixel scale") != std::string::npos,
                    "flux space card title survives en pass");
        expect_true(en.find("Resources and throughput") != std::string::npos,
                    "resources and throughput card title survives en pass");
        expect_true(en.find("Alpha confidence") != std::string::npos,
                    "alpha confidence card title survives en pass");
        expect_true(en.find("cfa_forward_drizzle_multiband") != std::string::npos,
                    "pipeline method value rendered");
        expect_true(en.find("drizzle_uniform") != std::string::npos,
                    "selected candidate rendered");
        expect_true(en.find("raw rejected -&gt; uniform") != std::string::npos,
                    "selection reason rendered");
        expect_true(en.find("331776000") != std::string::npos,
                    "processed source samples rendered");
        expect_true(en.find("AMD Ryzen 7 3700X 8-Core Processor") != std::string::npos,
                    "cpu model rendered");
        expect_true(en.find("15.0322") != std::string::npos || en.find("15.032") != std::string::npos,
                    "coverage-gate n_eff p10 rendered");
        expect_true(en.find("normalised_linear_working") != std::string::npos,
                    "flux space value rendered");
        expect_true(en.find("Sampling geometry and common overlap") != std::string::npos,
                    "sampling geometry section title survives en pass");
        expect_true(en.find("Source quality plan") != std::string::npos,
                    "source quality section title survives en pass");
        expect_true(en.find("Acceleration") != std::string::npos,
                    "acceleration section title survives en pass");
        expect_true(en.find("direct_global") != std::string::npos,
                    "warp provenance rendered");
        expect_true(en.find("sampling_geometry_analysis_common_mask.fits") != std::string::npos,
                    "common-overlap mask rendered");
        expect_true(en.find("NVIDIA GeForce GTX 1660 Ti") != std::string::npos,
                    "acceleration device rendered");
        expect_true(en.find("Static defect map (sensor space)") != std::string::npos,
                    "static defect map card rendered");
        expect_true(en.find("48311 / 17") != std::string::npos,
                    "repaired hot / cold pixels rendered");
        expect_true(en.find("0123456789abcdef<") != std::string::npos,
                    "defect map hash shortened to 16 characters");
        expect_true(en.find("noise source=effective_support, low coverage=28.3%, guard band=9 px, edge backoff=2, edge guard=ok") != std::string::npos,
                    "luma noise source and edge guard rendered");
        expect_true(en.find("applied (support: effective_support, low coverage 28.3%") != std::string::npos,
                    "HMS local noise shrink rendered");

        // ---- Pass 2: German ------------------------------------------------
        // The i18n key match must actually fire: German card titles present,
        // English forms gone. This is what an "&" -> "&amp;" style base-title
        // escape would break while pass 1 stayed green.
        setenv("TILE_COMPILE_REPORT_LOCALE", "de", 1);
        const std::string de = render_report(harness);

        expect_true(de.find("CFA-Forward-Drizzle / Multiband") != std::string::npos,
                    "section title translated to German");
        expect_true(de.find("Abdeckung und Geometrie") != std::string::npos,
                    "coverage card title translated to German");
        expect_true(de.find("Kandidatenauswahl und Gates") != std::string::npos,
                    "candidate selection card title translated to German");
        expect_true(de.find("Fluxraum und Pixelmaßstab") != std::string::npos,
                    "flux space card title translated to German");
        expect_true(de.find("Rauschdiagnostik") != std::string::npos,
                    "noise diagnostics card title translated to German");
        expect_true(de.find("Ressourcen und Durchsatz") != std::string::npos,
                    "resources card title translated to German");
        expect_true(de.find("Alpha-Konfidenz") != std::string::npos,
                    "alpha confidence card title translated to German");
        // Also cover the render_kv_table row-label path (the bulk of the keys),
        // not just card/section titles.
        expect_true(de.find("Verwendete Frames") != std::string::npos,
                    "kv-table row label 'Frames used' translated to German");
        expect_true(de.find("Auswahlgrund") != std::string::npos,
                    "kv-table row label 'Selection reason' translated to German");
        expect_true(de.find("Sampling-Geometrie und gemeinsame Überlappung") != std::string::npos,
                    "sampling geometry section title translated to German");
        expect_true(de.find("Quell-Qualitätsplan") != std::string::npos,
                    "source quality section title translated to German");
        expect_true(de.find("Beschleunigung") != std::string::npos,
                    "acceleration section title translated to German");
        expect_true(de.find("Angefordertes Backend") != std::string::npos,
                    "kv-table row label 'Requested backend' translated to German");
        expect_true(de.find("Statische Defektkarte (Sensorraum)") != std::string::npos,
                    "static defect map card translated to German");
        expect_true(de.find("Reparierte Hot- / Cold-Pixel") != std::string::npos,
                    "static defect row translated to German");
        expect_true(de.find("Rauschquelle=effective_support, geringe Deckung=28.3%, Schutzband=9 px") != std::string::npos,
                    "luma noise source detail translated to German");
        expect_true(de.find("Lokales Rausch-Schrumpfen") != std::string::npos,
                    "HMS local noise shrink row translated to German");
        expect_true(de.find("raw verworfen -&gt; uniform: raw-background_rms schlechter als uniform") != std::string::npos,
                    "escaped selection reason translated to German");
        expect_true(de.find("Enge g_quality-Verteilung") != std::string::npos,
                    "source quality hint translated to German");
        expect_true(de.find("Frames mit Residuum &lt; 1") != std::string::npos,
                    "a key with '<' matches the escaped HTML");

        // The embedded language-switch templates intentionally contain the
        // rendered English variant; scope the English-absence checks to the
        // visible document before the switch script.
        const auto de_visible = de.substr(0, de.find("const templates="));
        expect_true(de_visible.find(">Coverage and geometry<") == std::string::npos,
                    "English coverage card title gone from German report");
        expect_true(de_visible.find(">Candidate selection and gates<") == std::string::npos,
                    "English candidate card title gone from German report");
        expect_true(de_visible.find(">Resources and throughput<") == std::string::npos,
                    "English resources card title gone from German report");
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
        expect_true(de.find("180Grad") == std::string::npos,
                    "CSS linear-gradient angle not corrupted by German translation");
        expect_true(de.find("kpi-ribbon") != std::string::npos,
                    "Executive KPI ribbon rendered");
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
