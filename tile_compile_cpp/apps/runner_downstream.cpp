#include "runner_downstream.hpp"
#include "tile_compile/core/atomic_output.hpp"

#include "tile_compile/astrometry/annotation.hpp"
#include "tile_compile/astrometry/gaia_catalog.hpp"
#include "tile_compile/astrometry/photometric_color_cal.hpp"
#include "tile_compile/astrometry/wcs.hpp"
#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/acceleration.hpp"
#include "tile_compile/core/events.hpp"
#include "tile_compile/core/pipeline_contract.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/background_extraction.hpp"
#include "tile_compile/image/cfa_processing.hpp"
#include "tile_compile/image/color_cast_correction.hpp"
#include "tile_compile/image/hypermetric_stretch.hpp"
#include "tile_compile/image/normalization.hpp"
#include "tile_compile/image/processing.hpp"
#include "tile_compile/image/support_maps.hpp"
#include "tile_compile/io/fits_io.hpp"
#include "tile_compile/reconstruction/chroma_denoise.hpp"
#include "tile_compile/reconstruction/luma_denoise.hpp"
#include "tile_compile/pipeline/adaptive_tile_grid.hpp"

#include "runner_shared.hpp"
#include "runner_phase_post_stack_output.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
using namespace tile_compile;
namespace runner = tile_compile::runner;

std::vector<TileMetrics> build_bge_tile_metrics_from_rgb(
    const TileGrid &grid, const tile_compile::Matrix2Df &R,
    const tile_compile::Matrix2Df &G, const tile_compile::Matrix2Df &B,
    const std::vector<uint8_t> &valid_mask, int mask_rows, int mask_cols) {
  std::vector<TileMetrics> out;
  out.reserve(grid.tiles.size());
  const bool mask_ok =
      mask_rows == R.rows() && mask_cols == R.cols() &&
      G.rows() == R.rows() && B.rows() == R.rows() &&
      G.cols() == R.cols() && B.cols() == R.cols() &&
      valid_mask.size() == static_cast<size_t>(R.rows() * R.cols());

  for (const auto &tile : grid.tiles) {
    TileMetrics tm{};
    tm.fwhm = 0.0f;
    tm.roundness = 0.0f;
    tm.contrast = 0.0f;
    tm.sharpness = 0.0f;
    tm.background = 0.0f;
    tm.noise = 0.0f;
    tm.gradient_energy = 0.0f;
    tm.star_count = 0;
    tm.type = TileType::STRUCTURE;
    tm.quality_score = 0.0f;

    const int x0 = std::max(0, tile.x);
    const int y0 = std::max(0, tile.y);
    const int x1 = std::min(tile.x + tile.width, static_cast<int>(R.cols()));
    const int y1 = std::min(tile.y + tile.height, static_cast<int>(R.rows()));
    if (x1 <= x0 || y1 <= y0 || !mask_ok) {
      out.push_back(tm);
      continue;
    }

    std::vector<float> values;
    values.reserve(static_cast<size_t>((x1 - x0) * (y1 - y0)));
    double gradient_sum = 0.0;
    size_t gradient_count = 0;
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        const size_t idx =
            static_cast<size_t>(y) * static_cast<size_t>(mask_cols) +
            static_cast<size_t>(x);
        if (valid_mask[idx] == 0) {
          continue;
        }
        const float rv = R(y, x);
        const float gv = G(y, x);
        const float bv = B(y, x);
        if (!(std::isfinite(rv) && std::isfinite(gv) && std::isfinite(bv))) {
          continue;
        }
        const float luma = 0.2126f * rv + 0.7152f * gv + 0.0722f * bv;
        if (!std::isfinite(luma)) {
          continue;
        }
        values.push_back(luma);

        const int xm = std::max(x0, x - 1);
        const int xp = std::min(x1 - 1, x + 1);
        const int ym = std::max(y0, y - 1);
        const int yp = std::min(y1 - 1, y + 1);
        const float l_xm =
            0.2126f * R(y, xm) + 0.7152f * G(y, xm) + 0.0722f * B(y, xm);
        const float l_xp =
            0.2126f * R(y, xp) + 0.7152f * G(y, xp) + 0.0722f * B(y, xp);
        const float l_ym =
            0.2126f * R(ym, x) + 0.7152f * G(ym, x) + 0.0722f * B(ym, x);
        const float l_yp =
            0.2126f * R(yp, x) + 0.7152f * G(yp, x) + 0.0722f * B(yp, x);
        if (std::isfinite(l_xm) && std::isfinite(l_xp) &&
            std::isfinite(l_ym) && std::isfinite(l_yp)) {
          gradient_sum += std::fabs(l_xp - l_xm) + std::fabs(l_yp - l_ym);
          ++gradient_count;
        }
      }
    }
    if (!values.empty()) {
      std::vector<float> median_values = values;
      tm.background = tile_compile::core::median_of(median_values);
      std::vector<float> noise_values = values;
      tm.noise = tile_compile::core::robust_sigma_mad(noise_values);
      tm.gradient_energy =
          gradient_count > 0
              ? static_cast<float>(gradient_sum /
                                   static_cast<double>(gradient_count))
              : 0.0f;
      tm.contrast = tm.gradient_energy;
      tm.sharpness = tm.gradient_energy;
    }
    out.push_back(tm);
  }

  return out;
}

}

namespace tile_compile::runner {
int run_rgb_downstream(const fs::path &run_dir, const std::string &run_id,
    const config::Config &cfg, std::string phase_upper, std::ostream &log_file,
    const std::function<bool(const std::string &)> &abort_if_runtime_limit_exceeded,
    DownstreamOutcome *outcome) {
  namespace core = tile_compile::core;
  namespace io = tile_compile::io;
  namespace astro = tile_compile::astrometry;
  namespace image = tile_compile::image;
  std::string phase_l = core::to_lower(phase_upper);
  auto write_atomic_rgb = [](const fs::path &path, const Matrix2Df &r,
      const Matrix2Df &g, const Matrix2Df &b, const io::FitsHeader &header) {
    core::AtomicOutput out(path);
    io::write_fits_rgb(out.path(),r,g,b,header);
    out.commit();
  };
  // Seeded from any existing artifacts/chroma_denoise.json on disk (a full
  // run or an earlier resume), not started fresh: a resume that only
  // re-executes some phases must not erase the record of passes an EARLIER
  // phase already applied and won't re-run this time -- the file is meant
  // to be the full history of every pass this run has ever recorded, not
  // just this process invocation's.
  auto load_existing_passes = [&](const fs::path &path) {
    core::json out = core::json::array();
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return out;
    try {
      const auto doc = core::json::parse(core::read_text(path));
      if (doc.contains("passes") && doc["passes"].is_array())
        out = doc["passes"];
    } catch (...) {
    }
    return out;
  };
  core::json chroma_denoise_passes =
      load_existing_passes(run_dir / "artifacts" / "chroma_denoise.json");
  auto record_chroma_denoise = [&](
      const char *stage,
      const reconstruction::ChromaDenoiseStats &stats) {
    chroma_denoise_passes.push_back({
        {"stage", stage},
        {"applied", stats.applied},
        {"guided_applied", stats.guided_applied},
        {"valid_pixels", stats.valid_pixels},
        {"input_chroma_sigma", stats.input_chroma_sigma},
        {"measured_chroma_to_luma_ratio", stats.measured_chroma_to_luma_ratio},
        {"expected_chroma_to_luma_ratio", stats.expected_chroma_to_luma_ratio},
        {"chroma_noise_excess", stats.chroma_noise_excess},
        {"auto_mode_scale", stats.auto_mode_scale},
        {"skip_reason", stats.skip_reason},
        {"adaptation", stats.adaptation},
        {"effective_blend_amount", stats.effective_blend_amount},
        {"star_protected_fraction", stats.star_protected_fraction},
        {"structure_protected_fraction", stats.structure_protected_fraction},
        {"extended_source_raw_fraction",
         stats.extended_source_raw_fraction},
        {"extended_source_protected_fraction",
         stats.extended_source_protected_fraction},
        {"combined_protected_fraction", stats.combined_protected_fraction},
        {"mean_protection", stats.mean_protection},
        {"mean_denoise_fraction", stats.mean_denoise_fraction},
        {"extended_source_sky_median",
         stats.extended_source_sky_median},
        {"extended_source_sky_sigma", stats.extended_source_sky_sigma},
        {"extended_source_threshold", stats.extended_source_threshold},
        {"input_luma_sigma", stats.input_luma_sigma},
        {"large_scale_bias_removed_rms_c1",
         stats.large_scale_bias_removed_rms_c1},
        {"large_scale_bias_removed_rms_c2",
         stats.large_scale_bias_removed_rms_c2},
        {"large_scale_bias_grid_holes_filled_fraction",
         stats.large_scale_bias_grid_holes_filled_fraction},
        {"excess_source", stats.excess_source},
        {"luminance_preserved", stats.luminance_preserved},
        {"luminance_weights", stats.luminance_weights},
    });
    core::write_text_atomic(
        run_dir / "artifacts" / "chroma_denoise.json",
        core::json({{"version", 1}, {"passes", chroma_denoise_passes}})
            .dump(2));
  };
  // Plan part 2 (§2.2.2): built by ensure_support_maps below.
  std::optional<image::SupportMaps> support_maps;
  std::string support_maps_note;
  core::json luma_denoise_passes =
      load_existing_passes(run_dir / "artifacts" / "luma_denoise.json");
  auto record_luma_denoise = [&](
      const char *stage,
      const reconstruction::LumaDenoiseStats &stats) {
    luma_denoise_passes.push_back({
        {"stage", stage},
        {"applied", stats.applied},
        {"valid_pixels", stats.valid_pixels},
        {"input_luma_sigma", stats.input_luma_sigma},
        {"star_protected_fraction", stats.star_protected_fraction},
        {"structure_protected_fraction", stats.structure_protected_fraction},
        {"combined_protected_fraction", stats.combined_protected_fraction},
        {"mean_protection", stats.mean_protection},
        {"mean_denoise_fraction", stats.mean_denoise_fraction},
        {"effective_blend_amount", stats.effective_blend_amount},
        {"fwhm_before", stats.fwhm_before},
        {"fwhm_after", stats.fwhm_after},
        {"fwhm_delta_pct", stats.fwhm_delta_pct},
        {"matched_stars", stats.matched_stars},
        {"guard_rejected", stats.guard_rejected},
        {"guard_reason", stats.guard_reason},
        {"backoff_steps", stats.backoff_steps},
        {"noise_source_used", stats.noise_source_used},
        {"support_source", support_maps ? support_maps->source : std::string("disabled")},
        {"core_guard_reason", stats.guard_reason},
        {"core_backoff_steps", stats.backoff_steps},
        {"edge_guard_reason", stats.edge_guard_reason},
        {"edge_backoff_steps", stats.edge_backoff_steps},
        {"edge_matched_stars", stats.edge_matched_stars},
        {"edge_fwhm_delta_pct", stats.edge_fwhm_delta_pct},
        {"edge_fwhm_delta_vs_global_pct", stats.edge_fwhm_delta_vs_global_pct},
        {"guard_band_px", stats.guard_band_px},
        {"low_support_fraction", stats.low_support_fraction},
    });
    core::write_text_atomic(
        run_dir / "artifacts" / "luma_denoise.json",
        core::json({{"version", 1}, {"passes", luma_denoise_passes}})
            .dump(2));
  };

  fs::path stacked_rgb_path = run_dir / "outputs" / "stacked_rgb.fits";
  fs::path stacked_rgb_solve_path = run_dir / "outputs" / "stacked_rgb_solve.fits";
  if (fs::exists(stacked_rgb_solve_path) && fs::exists(stacked_rgb_path)) {
    try {
      const auto [solve_w, solve_h, solve_planes] =
          io::get_fits_dimensions(stacked_rgb_solve_path);
      const auto [rgb_w, rgb_h, rgb_planes] =
          io::get_fits_dimensions(stacked_rgb_path);
      if ((solve_planes != 3 || solve_w != rgb_w || solve_h != rgb_h) &&
          rgb_planes == 3) {
        auto stacked_rgb = io::read_fits_rgb(stacked_rgb_path);
        write_atomic_rgb(stacked_rgb_solve_path, stacked_rgb.R,
                           stacked_rgb.G, stacked_rgb.B, stacked_rgb.header);
        std::cout << "[ASTROMETRY][resume] Rewrote stale "
                  << "stacked_rgb_solve.fits as RGB cube from stacked_rgb.fits"
                  << std::endl;
      }
    } catch (const std::exception &e) {
      std::cout << "[ASTROMETRY][resume] Could not validate "
                << "stacked_rgb_solve.fits shape: " << e.what() << std::endl;
    }
  }
  fs::path rgb_path = stacked_rgb_solve_path;
  if (!fs::exists(rgb_path)) {
    rgb_path = stacked_rgb_path;
  }
  if (!fs::exists(rgb_path)) {
    std::cerr << "Error: missing stacked RGB cube in run outputs" << std::endl;
    core::emit_event("downstream_end", run_id,
                     {{"success", false},
                      {"status", "missing_rgb"},
                      {"error", "missing stacked RGB cube in run outputs"}},
                     log_file);
    return 1;
  }

  io::RGBImage rgb;
  try {
    rgb = io::read_fits_rgb(rgb_path);
  } catch (const std::exception &e) {
    std::cerr << "Error: failed to read RGB FITS: " << e.what() << std::endl;
    core::emit_event("downstream_end", run_id,
                     {{"success", false},
                      {"status", "read_rgb_failed"},
                      {"error", e.what()}},
                     log_file);
    return 1;
  }
  std::vector<std::uint8_t> denoise_valid_mask;
  bool denoise_mask_loaded = false;
  auto ensure_denoise_valid_mask = [&]() -> bool {
    if (denoise_mask_loaded) return true;
    int mask_rows = static_cast<int>(rgb.R.rows());
    int mask_cols = static_cast<int>(rgb.R.cols());
    std::string mask_error;
    if (!tile_compile::runner::load_canvas_mask_for_rgb(
            run_dir / "outputs" / "canvas_mask.fits", rgb.R, rgb.G, rgb.B,
            denoise_valid_mask, mask_rows, mask_cols, mask_error)) {
      std::cerr << "Error: invalid denoise canvas mask: " << mask_error
                << std::endl;
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "output_canvas_mask_invalid"},
                        {"error", mask_error}},
                       log_file);
      return false;
    }
    denoise_mask_loaded = true;
    return true;
  };
  // Plan part 2 (§2.2.2): the coverage u and noise scale s of the stack,
  // built once from the linear image before any denoise and shared by
  // luma_denoise and HMS. From outputs/effective_support.fits (derived from
  // the v2 store for older runs), else from the local sky noise of the image.
  auto hms_needs_support_maps = [&]() -> bool {
    const auto &lc = cfg.hypermetric_stretch.local_contrast;
    return cfg.hypermetric_stretch.enabled && lc.enabled && lc.local_noise_shrink;
  };
  auto support_maps_needed = [&]() -> bool {
    return (cfg.luma_denoise.enabled && cfg.luma_denoise.wavelet.enabled &&
            cfg.luma_denoise.wavelet.noise_source == "effective_support") ||
           hms_needs_support_maps();
  };
  // `R/G/B`: the linear image the image fallback is measured on (before any
  // denoise; the HMS resume passes the pre-denoise PCC state when it has it).
  auto ensure_support_maps_from = [&](const Matrix2Df &lin_R, const Matrix2Df &lin_G,
                                      const Matrix2Df &lin_B) -> const image::SupportMaps & {
    if (support_maps) return *support_maps;
    image::SupportMaps maps;
    std::vector<std::uint8_t> overlap;
    {
      int overlap_rows = static_cast<int>(rgb.R.rows());
      int overlap_cols = static_cast<int>(rgb.R.cols());
      std::string overlap_error;
      if (!tile_compile::runner::load_canvas_mask_for_rgb(
              run_dir / "outputs" / "common_overlap_mask.fits", rgb.R, rgb.G,
              rgb.B, overlap, overlap_rows, overlap_cols, overlap_error))
        overlap.clear();
    }
    std::vector<std::uint8_t> canvas_local;
    const std::vector<std::uint8_t> *canvas = nullptr;
    if (denoise_mask_loaded) {
      canvas = &denoise_valid_mask;
    } else {
      int canvas_rows = static_cast<int>(rgb.R.rows());
      int canvas_cols = static_cast<int>(rgb.R.cols());
      std::string canvas_error;
      if (tile_compile::runner::load_canvas_mask_for_rgb(
              run_dir / "outputs" / "canvas_mask.fits", rgb.R, rgb.G, rgb.B,
              canvas_local, canvas_rows, canvas_cols, canvas_error))
        canvas = &canvas_local;
    }
    const std::vector<std::uint8_t> *overlap_ptr =
        overlap.empty() ? nullptr : &overlap;
    const fs::path n_eff_path =
        tile_compile::runner::ensure_effective_support(run_dir, &support_maps_note);
    if (!n_eff_path.empty()) {
      try {
        const Matrix2Df n_eff = io::read_fits_pixels_float(n_eff_path);
        if (n_eff.rows() == rgb.R.rows() && n_eff.cols() == rgb.R.cols())
          maps = image::build_support_maps_from_neff(n_eff, canvas, overlap_ptr);
        else
          support_maps_note = "effective_support_shape_mismatch";
      } catch (const std::exception &e) {
        support_maps_note = std::string("effective_support_unreadable: ") + e.what();
      }
    }
    if (!maps.available() && lin_R.rows() == rgb.R.rows() &&
        lin_R.cols() == rgb.R.cols()) {
      const Matrix2Df luma = (0.25f * lin_R + 0.5f * lin_G + 0.25f * lin_B).eval();
      maps = image::build_support_maps_from_image(luma, canvas, overlap_ptr);
    }
    support_maps = std::move(maps);
    core::write_text_atomic(
        run_dir / "artifacts" / "support_maps.json",
        core::json({{"version", 1},
                    {"source", support_maps->source},
                    {"reference", support_maps->reference},
                    {"full_support_fraction", support_maps->full_support_fraction},
                    {"low_support_pixel_fraction",
                     support_maps->low_support_pixel_fraction},
                    {"note", support_maps_note}})
            .dump(2));
    std::cout << "[SUPPORT_MAPS] source=" << support_maps->source
              << " low_support_fraction=" << support_maps->low_support_pixel_fraction
              << (support_maps_note.empty() ? "" : " note=" + support_maps_note)
              << std::endl;
    return *support_maps;
  };
  auto ensure_support_maps = [&]() -> const image::SupportMaps & {
    return ensure_support_maps_from(rgb.R, rgb.G, rgb.B);
  };
  // Diagnostic only (reconstruction.diagnostics.level == "full"): the
  // combined protection mask (star_protection/structure_protection/
  // extended_source_protection, feathered and combined, in [0,1]) that
  // chroma_denoise_rgb_inplace/luma_denoise_rgb_inplace scaled denoise
  // strength by for this pass -- lets a config change like blend.amount/
  // luma_guard_strength tuning be checked against where and how strongly
  // denoise was actually held back, not just the mask-fraction summary
  // stats already in chroma_denoise.json/luma_denoise.json.
  auto save_protection_mask = [&](const char *stage_tag,
                                  const Matrix2Df &mask) {
    if (cfg.reconstruction.diagnostics.level != "full") return;
    if (mask.size() <= 0) return;
    io::FitsHeader hdr = rgb.header;
    io::write_fits_float(
        run_dir / "artifacts" /
            (std::string("protection_mask_") + stage_tag + ".fits"),
        mask, hdr);
  };
  auto save_chroma_diagnostics = [&](
      const char *stage_tag,
      const reconstruction::ChromaDenoiseDiagnostics &diag) {
    save_protection_mask((std::string("chroma_star_") + stage_tag).c_str(),
                         diag.star_mask);
    save_protection_mask(
        (std::string("chroma_structure_") + stage_tag).c_str(),
        diag.structure_mask);
    save_protection_mask(
        (std::string("chroma_extended_") + stage_tag).c_str(),
        diag.extended_source_mask);
    save_protection_mask(
        (std::string("chroma_amount_") + stage_tag).c_str(),
        diag.effective_amount);
  };
  auto save_luma_diagnostics = [&](
      const char *stage_tag,
      const reconstruction::LumaDenoiseDiagnostics &diag) {
    save_protection_mask((std::string("luma_star_") + stage_tag).c_str(),
                         diag.star_mask);
    save_protection_mask(
        (std::string("luma_structure_") + stage_tag).c_str(),
        diag.structure_mask);
    save_protection_mask((std::string("luma_amount_") + stage_tag).c_str(),
                         diag.effective_amount);
  };

  auto inject_wcs_keywords = [](io::FitsHeader &hdr, const astro::WCS &wcs) {
    hdr.numeric_values["CRVAL1"] = wcs.crval1;
    hdr.numeric_values["CRVAL2"] = wcs.crval2;
    hdr.numeric_values["CRPIX1"] = wcs.crpix1;
    hdr.numeric_values["CRPIX2"] = wcs.crpix2;
    hdr.numeric_values["CD1_1"] = wcs.cd1_1;
    hdr.numeric_values["CD1_2"] = wcs.cd1_2;
    hdr.numeric_values["CD2_1"] = wcs.cd2_1;
    hdr.numeric_values["CD2_2"] = wcs.cd2_2;
    hdr.numeric_values["EQUINOX"] = 2000.0;
    hdr.string_values["CTYPE1"] = "RA---TAN";
    hdr.string_values["CTYPE2"] = "DEC--TAN";
    hdr.string_values["CUNIT1"] = "deg";
    hdr.string_values["CUNIT2"] = "deg";
    hdr.bool_values["PLTSOLVD"] = true;
  };

  astro::WCS wcs;
  bool have_wcs = false;
  fs::path wcs_path = run_dir / "artifacts" / "stacked_rgb.wcs";
  if (!fs::exists(wcs_path)) {
    fs::path wcs_path2 = rgb_path;
    wcs_path2.replace_extension(".wcs");
    if (fs::exists(wcs_path2))
      wcs_path = wcs_path2;
  }

  std::string astrometry_resume_error;

  auto resolve_astrometry_image_height = [&]() -> int {
    if (cfg.data.image_height > 0) {
      return cfg.data.image_height;
    }
    const fs::path events_path = run_dir / "logs" / "run_events.jsonl";
    std::ifstream in(events_path);
    std::string line;
    while (std::getline(in, line)) {
      try {
        const auto event = core::json::parse(line);
        if (event.value("phase_name", std::string()) != "SCAN_INPUT" ||
            event.value("status", std::string()) != "ok" ||
            !event.contains("image_height")) {
          continue;
        }
        const int image_height = event["image_height"].get<int>();
        if (image_height > 0) {
          return image_height;
        }
      } catch (const std::exception &) {
      }
    }
    return 0;
  };

  bool astrometry_ran = false;
  auto run_astrometry_if_needed = [&](bool force_rerun = false) -> bool {
    if (astrometry_ran) return have_wcs || !cfg.astrometry.enabled;
    astrometry_ran = true;
    core::EventEmitter emitter;
    emitter.phase_start(run_id, Phase::ASTROMETRY, "ASTROMETRY", log_file);

    if (have_wcs && !force_rerun) {
      emitter.phase_end(run_id, Phase::ASTROMETRY, "skipped",
                        {{"reason", "existing_wcs"},
                         {"wcs_file",
                          (run_dir / "artifacts" / "stacked_rgb.wcs")
                              .string()}},
                        log_file);
      return true;
    }

    if (force_rerun) {
      have_wcs = false;
    }

    if (!cfg.astrometry.enabled) {
      emitter.phase_end(run_id, Phase::ASTROMETRY, "skipped",
                        {{"reason", "disabled"}}, log_file);
      return true;
    }

    const auto astap_paths =
        runner::resolve_astap_paths(cfg.astrometry.astap_bin, cfg.astrometry.astap_data_dir);
    std::string astap_data = astap_paths.data_dir;
    fs::path astap_bin_path = astap_paths.binary;

    if (astap_bin_path.empty()) {
      const std::string reported_bin = cfg.astrometry.astap_bin.empty() ? astap_data + "/astap_cli" : cfg.astrometry.astap_bin;
      emitter.phase_end(run_id, Phase::ASTROMETRY, "skipped",
                        {{"reason", "astap_not_found"},
                         {"astap_bin", reported_bin}},
                        log_file);
      return true;
    }

    const auto astap_stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path astap_output_prefix =
        fs::temp_directory_path() /
        ("tile_compile_astap_" + runner::run_id_file_token(run_id) + "_" +
         std::to_string(astap_stamp));
    fs::path wcs_out = astap_output_prefix;
    wcs_out.replace_extension(".wcs");

    std::string cmd = runner::shell_quote(astap_bin_path.string()) + " -f " +
                      runner::shell_quote(rgb_path.string()) + " -d " +
                      runner::shell_quote(astap_data) + " -r " +
                      std::to_string(cfg.astrometry.search_radius) +
                      " -wcs -o " +
                      runner::shell_quote(astap_output_prefix.string());

    std::cout << "[ASTROMETRY][resume] Running: " << cmd << std::endl;
    int ret = std::system(runner::system_cmd(cmd).c_str());
    std::string astrometry_solver = "astap";
    int local_gaia_image_stars = 0;
    int local_gaia_catalog_stars = 0;
    int local_gaia_inlier_stars = 0;
    bool local_gaia_reflected = false;
    std::string local_gaia_error = "not_attempted";

    if (ret == 0 && fs::exists(wcs_out)) {
      try {
        wcs = astro::parse_wcs_file(wcs_out.string());
        have_wcs = wcs.valid();
      } catch (const std::exception &) {
        have_wcs = false;
      }
    }

    const int solve_height = rgb.R.rows() > 0
                                ? static_cast<int>(rgb.R.rows())
                                : resolve_astrometry_image_height();
    if (!have_wcs && solve_height > 0) {
      const auto canvas_fov_deg =
          runner::estimate_astap_sensor_fov_deg(rgb.header, solve_height);
      if (canvas_fov_deg) {
        const std::vector<double> fov_candidates = {
            *canvas_fov_deg * 0.75,
            *canvas_fov_deg * 0.60,
            *canvas_fov_deg,
            *canvas_fov_deg * 0.50};
        for (double cand_fov : fov_candidates) {
          std::ostringstream fov_ss;
          fov_ss << std::fixed << std::setprecision(3) << cand_fov;
          const std::string retry_cmd = cmd + " -fov " + fov_ss.str();
          std::cout << "[ASTROMETRY][resume] Retry with FOV " << fov_ss.str()
                    << " deg: " << retry_cmd << std::endl;
          ret = std::system(retry_cmd.c_str());
          if (ret == 0 && fs::exists(wcs_out)) {
            try {
              wcs = astro::parse_wcs_file(wcs_out.string());
              have_wcs = wcs.valid();
              if (have_wcs) break;
            } catch (const std::exception &) {
              have_wcs = false;
            }
          }
        }
      }
    }

    if (!have_wcs) {
      try {
        const auto local_gaia = runner::solve_with_local_gaia_catalog(rgb);
        local_gaia_image_stars = local_gaia.image_stars;
        local_gaia_catalog_stars = local_gaia.catalog_stars;
        local_gaia_inlier_stars = local_gaia.inlier_stars;
        local_gaia_reflected = local_gaia.reflected_solution;
        local_gaia_error = local_gaia.error_message;
        if (local_gaia.success && runner::write_wcs_sidecar(local_gaia.wcs, wcs_out)) {
          wcs = local_gaia.wcs;
          have_wcs = true;
          astrometry_solver = "local_gaia_dr3";
          std::cout << "[ASTROMETRY][resume] Local Gaia DR3 fallback solved: image_stars="
                    << local_gaia_image_stars << " catalog_stars="
                    << local_gaia_catalog_stars << " inliers="
                    << local_gaia_inlier_stars << " reflected="
                    << (local_gaia_reflected ? "true" : "false") << std::endl;
        } else {
          std::cout << "[ASTROMETRY][resume] Local Gaia DR3 fallback failed: "
                    << local_gaia.error_message << std::endl;
        }
      } catch (const std::exception &e) {
        local_gaia_error = e.what();
        std::cerr << "[ASTROMETRY][resume] Local Gaia DR3 fallback error: "
                  << e.what() << std::endl;
      }
    }

    if (have_wcs) {
      fs::path wcs_artifact = run_dir / "artifacts" / "stacked_rgb.wcs";
      try {
        fs::create_directories(wcs_artifact.parent_path());
        fs::copy_file(wcs_out, wcs_artifact,
                      fs::copy_options::overwrite_existing);
      } catch (const std::exception &) {
      }

      emitter.phase_end(run_id, Phase::ASTROMETRY, "ok",
                        {{"solver", astrometry_solver},
                         {"ra", wcs.crval1},
                         {"dec", wcs.crval2},
                         {"pixel_scale_arcsec", wcs.pixel_scale_arcsec()},
                         {"rotation_deg", wcs.rotation_deg()},
                         {"local_gaia_image_stars", local_gaia_image_stars},
                         {"local_gaia_catalog_stars", local_gaia_catalog_stars},
                         {"local_gaia_inlier_stars", local_gaia_inlier_stars},
                         {"local_gaia_reflected", local_gaia_reflected},
                         {"wcs_file",
                          (run_dir / "artifacts" / "stacked_rgb.wcs")
                              .string()}},
                        log_file);
      return true;
    } else {
      if (have_wcs) {
        emitter.phase_end(run_id, Phase::ASTROMETRY, "skipped",
                          {{"reason", "solve_failed_existing_wcs"}, {"exit_code", ret}},
                          log_file);
        return true;
      } else {
        astrometry_resume_error =
            "astap plate solve failed (exit code " + std::to_string(ret) +
            "); local Gaia DR3 fallback: " + local_gaia_error;
        emitter.phase_end(run_id, Phase::ASTROMETRY, "error",
                          {{"reason", "solve_failed"},
                           {"exit_code", ret},
                           {"local_gaia_error", local_gaia_error},
                           {"local_gaia_image_stars", local_gaia_image_stars},
                           {"local_gaia_catalog_stars", local_gaia_catalog_stars},
                           {"local_gaia_inlier_stars", local_gaia_inlier_stars},
                           {"local_gaia_reflected", local_gaia_reflected}},
                          log_file);
        return false;
      }
    }
  };

  fs::path stacked_rgb_bge_path = run_dir / "outputs" / "stacked_rgb_bge.fits";
  fs::path stacked_rgb_bge_linear_path =
      run_dir / "outputs" / "stacked_rgb_bge_linear.fits";
  std::vector<TileMetrics> bge_tile_metrics;
  TileGrid bge_tile_grid;
  bool bge_have_local_metrics = false;
  bool bge_have_bge_grid = false;
  bool bge_metrics_tiles_match = false;
  bool bge_tile_context_loaded = false;
  std::string bge_tile_metrics_source = "none";
  bool seeing_fwhm_loaded = false;
  bool have_seeing_fwhm = false;
  double seeing_fwhm_median = 0.0;

  auto load_seeing_fwhm_if_needed = [&]() {
    if (seeing_fwhm_loaded) return;
    seeing_fwhm_loaded = true;

    const std::array<fs::path, 2> candidates = {
        run_dir / "artifacts" / "tile_grid.json",
        run_dir / "artifacts" / "validation.json"};
    for (const auto &path : candidates) {
      if (!fs::exists(path)) continue;
      try {
        const auto j = core::json::parse(core::read_text(path));
        if (j.contains("seeing_fwhm_median") &&
            j["seeing_fwhm_median"].is_number()) {
          const double f = j["seeing_fwhm_median"].get<double>();
          if (std::isfinite(f) && f > 0.0) {
            seeing_fwhm_median = f;
            have_seeing_fwhm = true;
            return;
          }
        }
      } catch (const std::exception &) {
      }
    }
  };

  auto load_bge_tile_context_if_needed = [&]() {
    if (bge_tile_context_loaded) return;
    bge_tile_context_loaded = true;

    // The single-method pipeline has no tile grid or local-metrics artifacts;
    // BGE builds a synthetic tile grid over the reconstructed RGB image when
    // a grid-aware method needs one.
    bge_have_local_metrics = false;
    bge_tile_metrics_source = "reconstruction_output";
    bge_have_bge_grid = false;
    if (!bge_have_bge_grid && rgb.R.rows() > 0 &&
        rgb.R.cols() > 0) {
      load_seeing_fwhm_if_needed();
      const float fwhm = have_seeing_fwhm
                             ? static_cast<float>(seeing_fwhm_median)
                             : 3.0f;
      // Fixed BGE tile-grid geometry. These were the defaults of the removed
      // Classic `tile.*` block, which the legacy migration strips and the
      // parser never populated, so the grid always resolved to these values.
      constexpr int kBgeTileSizeFactor = 32;
      constexpr int kBgeTileMinSize = 64;
      constexpr int kBgeTileMaxDivisor = 6;
      constexpr float kBgeTileOverlapFraction = 0.25f;
      const int tmin = std::max(16, kBgeTileMinSize);
      const int divisor = std::max(1, kBgeTileMaxDivisor);
      const int tmax = std::max(
          tmin, std::min(static_cast<int>(rgb.R.cols()),
                         static_cast<int>(rgb.R.rows())) /
                    divisor);
      const int tile_size = static_cast<int>(std::floor(std::clamp(
          static_cast<float>(kBgeTileSizeFactor) * fwhm,
          static_cast<float>(tmin), static_cast<float>(tmax))));
      const float overlap =
          std::clamp(kBgeTileOverlapFraction, 0.0f, 0.5f);
      bge_tile_grid.tile_size = tile_size;
      bge_tile_grid.overlap_fraction = overlap;
      bge_tile_grid.tiles = tile_compile::pipeline::build_initial_tile_grid(
          rgb.R.cols(), rgb.R.rows(), tile_size, overlap);
      for (const auto &tile : bge_tile_grid.tiles) {
        bge_tile_grid.rows = std::max(bge_tile_grid.rows, tile.row + 1);
        bge_tile_grid.cols = std::max(bge_tile_grid.cols, tile.col + 1);
      }
      bge_have_bge_grid = !bge_tile_grid.tiles.empty();
      if (bge_have_bge_grid) {
        std::cout << "[BGE][resume] Reconstructed BGE grid from RGB output: "
                  << bge_tile_grid.tiles.size() << " tiles, tile_size="
                  << tile_size << ", overlap=" << overlap << std::endl;
      }
    }
    bge_metrics_tiles_match =
        bge_have_local_metrics && bge_have_bge_grid &&
        (bge_tile_metrics.size() == bge_tile_grid.tiles.size());
  };

	  auto write_stretched_rgb_snapshot = [&](const fs::path &path,
	                                          const Matrix2Df &R_src,
	                                          const Matrix2Df &G_src,
	                                          const Matrix2Df &B_src,
	                                          const io::FitsHeader &hdr,
	                                          bool apply_stretch,
	                                          const char* stage_tag) {
	    std::vector<uint8_t> canvas_mask;
	    std::vector<uint8_t> statistics_mask;
	    std::string canvas_mask_error;
	    std::string statistics_mask_error;
	    int canvas_rows = 0;
	    int canvas_cols = 0;
	    int statistics_rows = 0;
	    int statistics_cols = 0;
	    tile_compile::runner::load_canvas_mask_for_rgb(
	            run_dir / "outputs" / "canvas_mask.fits", R_src, G_src, B_src,
	            canvas_mask, canvas_rows, canvas_cols, canvas_mask_error);
	    if (!tile_compile::runner::load_canvas_mask_for_rgb(
	            run_dir / "outputs" / "common_overlap_mask.fits", R_src, G_src,
	            B_src, statistics_mask, statistics_rows, statistics_cols,
	            statistics_mask_error)) {
	      statistics_mask = canvas_mask;
	    }
	    runner::write_stretched_rgb_snapshot(
	        path, R_src, G_src, B_src, canvas_mask, statistics_mask, canvas_rows,
	        canvas_cols, hdr, apply_stretch, stage_tag);
  };

  auto write_linear_rgb_snapshot = [&](const fs::path &path,
                                       const Matrix2Df &R_src,
                                       const Matrix2Df &G_src,
                                       const Matrix2Df &B_src,
                                       const io::FitsHeader &hdr) {
    write_stretched_rgb_snapshot(path, R_src, G_src, B_src, hdr, false,
                                 "BGE");
  };

  std::string bge_resume_error;

  auto run_bge_phase = [&]() -> bool {
    namespace image = tile_compile::image;
    core::EventEmitter emitter;
    const std::string bge_phase_label =
        (cfg.bge.method == "none")    ? "BGE (Skipped)" :
        (cfg.bge.method == "classic") ? "BGE (Classic)" :
                                        "BGE (AutoBGE)";
    emitter.phase_start(run_id, Phase::BGE, "BGE", log_file,
                        {{"label", bge_phase_label},
                         {"bge_method", cfg.bge.method}});

    io::FitsHeader bge_hdr = rgb.header;
    if (have_wcs) {
      inject_wcs_keywords(bge_hdr, wcs);
    }

    if (cfg.bge.method == "none") {
      std::error_code ec_linear;
      std::error_code ec_display;
      fs::remove(stacked_rgb_bge_linear_path, ec_linear);
      fs::remove(stacked_rgb_bge_path, ec_display);
      emitter.phase_end(run_id, Phase::BGE, "skipped",
                        {{"reason", "disabled"},
                         {"bge_method", cfg.bge.method},
                         {"artifact", (run_dir / "artifacts" / "bge.json").string()}},
                        log_file);
      return true;
    }

    load_bge_tile_context_if_needed();

    image::BGEDiagnostics bge_diag;
    image::BGEConfig bge_cfg =
        tile_compile::runner::to_image_bge_config(cfg.bge);
    bge_cfg.max_workers = cfg.runtime_limits.parallel_workers;
    std::string mask_error;
    const int rows = static_cast<int>(rgb.R.rows());
    const int cols = static_cast<int>(rgb.R.cols());
    if (rows <= 0 || cols <= 0 || rgb.G.rows() != rows ||
        rgb.B.rows() != rows || rgb.G.cols() != cols ||
        rgb.B.cols() != cols) {
      mask_error = "invalid RGB dimensions";
      bge_resume_error = mask_error;
      emitter.phase_end(run_id, Phase::BGE, "error",
                        {{"reason", "output_canvas_mask_invalid"},
                         {"error", mask_error}},
                        log_file);
      return false;
    }
    if (!tile_compile::runner::load_canvas_mask_for_rgb(
            run_dir / "outputs" / "canvas_mask.fits", rgb.R, rgb.G, rgb.B,
            bge_cfg.common_valid_mask, bge_cfg.common_mask_rows,
            bge_cfg.common_mask_cols, mask_error)) {
      bge_resume_error = mask_error;
      emitter.phase_end(run_id, Phase::BGE, "error",
                        {{"reason", "output_canvas_mask_invalid"},
                         {"error", mask_error}},
                        log_file);
      return false;
    }
    std::cout << "[BGE][resume] Using canvas mask from outputs/canvas_mask.fits ("
              << bge_cfg.common_mask_cols << "x" << bge_cfg.common_mask_rows
              << ")" << std::endl;
    tile_compile::runner::apply_autobge_exclusion_polygons(
        cfg.bge, rows, cols, bge_cfg);

    if (!bge_have_local_metrics && bge_have_bge_grid) {
      bge_tile_metrics = build_bge_tile_metrics_from_rgb(
          bge_tile_grid, rgb.R, rgb.G, rgb.B, bge_cfg.common_valid_mask,
          bge_cfg.common_mask_rows, bge_cfg.common_mask_cols);
      bge_tile_metrics_source = "reconstruction_output";
    }

    const bool bge_have_tile_metrics = !bge_tile_metrics.empty();
    const bool bge_have_tile_data = bge_have_tile_metrics && bge_have_bge_grid;
    bge_metrics_tiles_match =
        bge_have_tile_data &&
        (bge_tile_metrics.size() == bge_tile_grid.tiles.size());

    if (cfg.bge.method == "autobge" || cfg.bge.method == "auto" ||
        (bge_have_tile_data && bge_metrics_tiles_match)) {
      Matrix2Df R_bge = rgb.R;
      Matrix2Df G_bge = rgb.G;
      Matrix2Df B_bge = rgb.B;
      const bool bge_success = image::apply_background_extraction(
          R_bge, G_bge, B_bge, bge_tile_metrics, bge_tile_grid,
          bge_cfg, &bge_diag);
      if (bge_success) {
        rgb.R = std::move(R_bge);
        rgb.G = std::move(G_bge);
        rgb.B = std::move(B_bge);
      }
    } else {
      std::cout << "[BGE][resume] Skipping BGE fit (missing/mismatched tile artifacts)"
                << std::endl;
    }

    core::json bge_artifact = tile_compile::runner::bge_diag_to_json(
        bge_diag, (cfg.bge.method != "none"), bge_have_tile_data, bge_metrics_tiles_match);
    bge_artifact["have_local_metrics"] = bge_have_local_metrics;
    bge_artifact["have_tile_metrics"] = bge_have_tile_metrics;
    bge_artifact["tile_metrics_source"] = bge_tile_metrics_source;
    bge_artifact["have_bge_grid"] = bge_have_bge_grid;
    bge_artifact["local_metrics_tiles"] = static_cast<int>(bge_tile_metrics.size());
    bge_artifact["bge_grid_tiles"] = static_cast<int>(bge_tile_grid.tiles.size());
    bge_artifact["config"] = {
        {"enabled", (cfg.bge.method != "none")},
        {"method", cfg.bge.method},
        {"auto_detect",
         {
             {"gradient_threshold", cfg.bge.auto_detect.gradient_threshold},
             {"extended_source_sigma",
              cfg.bge.auto_detect.extended_source_sigma},
             {"extended_source_dilate_px",
              cfg.bge.auto_detect.extended_source_dilate_px},
         }},
        {"autobge",
         {
             {"num_sample_points", cfg.bge.autobge.num_sample_points},
             {"poly_degree", cfg.bge.autobge.poly_degree},
             {"rbf_smooth", cfg.bge.autobge.rbf_smooth},
             {"downsample_scale", cfg.bge.autobge.downsample_scale},
             {"patch_size", cfg.bge.autobge.patch_size},
             {"patch_estimator", cfg.bge.autobge.patch_estimator},
             {"stretch_mode", cfg.bge.autobge.stretch_mode},
             {"stretch_target_median", cfg.bge.autobge.stretch_target_median},
             {"border_margin", cfg.bge.autobge.border_margin},
             {"bright_exclusion_fraction",
              cfg.bge.autobge.bright_exclusion_fraction},
             {"gradient_descent_max_iters",
              cfg.bge.autobge.gradient_descent_max_iters},
             {"random_seed", cfg.bge.autobge.random_seed},
             {"normalize_between_stages",
              cfg.bge.autobge.normalize_between_stages},
             {"apply_guards", cfg.bge.autobge.apply_guards},
             {"mono_mode", cfg.bge.autobge.mono_mode},
         }},
        {"classic",
         {
        {"sample_quantile", cfg.bge.sample_quantile},
        {"sample_estimator", cfg.bge.sample_estimator},
        {"min_sample_bg_value", cfg.bge.min_sample_bg_value},
        {"structure_thresh_percentile", cfg.bge.structure_thresh_percentile},
        {"min_tiles_per_cell", cfg.bge.min_tiles_per_cell},
        {"min_valid_sample_fraction_for_apply",
         cfg.bge.min_valid_sample_fraction_for_apply},
        {"min_valid_samples_for_apply", cfg.bge.min_valid_samples_for_apply},
        {"tile_weight_lambda_structure",
         cfg.bge.tile_weight_lambda_structure},
        {"mask",
         {
             {"star_dilate_px", cfg.bge.mask.star_dilate_px},
             {"sat_dilate_px", cfg.bge.mask.sat_dilate_px},
         }},
        {"grid",
         {
             {"N_g", cfg.bge.grid.N_g},
             {"G_min_px", cfg.bge.grid.G_min_px},
             {"G_max_fraction", cfg.bge.grid.G_max_fraction},
             {"insufficient_cell_strategy", cfg.bge.grid.insufficient_cell_strategy},
         }},
        {"fit",
         {
             {"method", cfg.bge.fit.method},
             {"robust_loss", cfg.bge.fit.robust_loss},
             {"huber_delta", cfg.bge.fit.huber_delta},
             {"irls_max_iterations", cfg.bge.fit.irls_max_iterations},
             {"irls_tolerance", cfg.bge.fit.irls_tolerance},
             {"polynomial_order", cfg.bge.fit.polynomial_order},
             {"rbf_phi", cfg.bge.fit.rbf_phi},
             {"rbf_mu_factor", cfg.bge.fit.rbf_mu_factor},
             {"rbf_lambda", cfg.bge.fit.rbf_lambda},
             {"rbf_epsilon", cfg.bge.fit.rbf_epsilon},
         }},
        {"autotune",
         {
             {"enabled", cfg.bge.autotune.enabled},
             {"max_evals", cfg.bge.autotune.max_evals},
             {"holdout_fraction", cfg.bge.autotune.holdout_fraction},
             {"alpha_flatness", cfg.bge.autotune.alpha_flatness},
             {"beta_roughness", cfg.bge.autotune.beta_roughness},
             {"strategy", cfg.bge.autotune.strategy},
         }},
        }},
    };
    const fs::path bge_artifact_path = run_dir / "artifacts" / "bge.json";
    core::write_text(bge_artifact_path, bge_artifact.dump(2));
    if (bge_diag.success) {
      write_linear_rgb_snapshot(stacked_rgb_bge_linear_path, rgb.R, rgb.G, rgb.B,
                                bge_hdr);
      write_stretched_rgb_snapshot(stacked_rgb_bge_path, rgb.R, rgb.G, rgb.B,
                                  bge_hdr, false, "BGE");
    } else {
      std::error_code ec_linear;
      std::error_code ec_display;
      fs::remove(stacked_rgb_bge_linear_path, ec_linear);
      fs::remove(stacked_rgb_bge_path, ec_display);
    }

    core::json phase_extra = {
        {"requested", (cfg.bge.method != "none")},
        {"attempted", bge_diag.attempted},
        {"success", bge_diag.success},
        {"have_tile_data", bge_have_tile_data},
        {"metrics_tiles_match", bge_metrics_tiles_match},
        {"artifact", bge_artifact_path.string()},
    };
    if (cfg.bge.method != "autobge" && cfg.bge.method != "auto" &&
        !bge_have_tile_data) {
      phase_extra["reason"] = "no_tile_data";
    } else if (cfg.bge.method != "autobge" && cfg.bge.method != "auto" &&
               !bge_metrics_tiles_match) {
      phase_extra["reason"] = "tile_metric_grid_mismatch";
    } else if (bge_diag.attempted && !bge_diag.success) {
      phase_extra["reason"] =
          bge_diag.failure_reason.empty() ? "fit_failed"
                                          : bge_diag.failure_reason;
    }

    emitter.phase_end(run_id, Phase::BGE, bge_diag.success ? "ok" : "skipped",
                      phase_extra, log_file);
    // A rejected BGE candidate is a guarded no-op, not a resume failure. The
    // normal pipeline continues from the unchanged linear RGB in this case.
    // Hard failures (invalid dimensions or masks) return false above.
    return true;
  };

  // Shared PCC/HMS state: pcc_cfg carries the mask contract HMS consumes,
  // out_hdr the output header. Populated by whichever entry ran (PCC block
  // or the HYPERMETRIC_STRETCH resume entry below).
  astro::PCCConfig pcc_cfg{};
  io::FitsHeader out_hdr;

  // The linear RGB just before the post_pcc chroma_denoise pass (after PCC
  // and the speckle suppressor, i.e. what HMS would get with the chroma pass
  // off), for hypermetric_stretch.params_from_pre_denoise: HMS stretches it
  // first and applies its derived parameters to the denoised image. Taken in
  // this run right before the chroma pass, or reloaded from
  // outputs/pcc_predenoise_{R,G,B}.fit on a HYPERMETRIC_STRETCH-only resume.
  // predenoise_reason says why it is or is not used (phase_end).
  bool have_pcc_predenoise = false;
  Matrix2Df pcc_predenoise_R, pcc_predenoise_G, pcc_predenoise_B;
  std::string predenoise_reason =
      cfg.hypermetric_stretch.params_from_pre_denoise ? "reference_missing"
                                                      : "disabled";
  const bool chroma_configured =
      cfg.chroma_denoise.mode == "auto" ||
      (cfg.chroma_denoise.mode != "off" && cfg.chroma_denoise.enabled);
  const bool chroma_configured_post_pcc =
      chroma_configured && cfg.chroma_denoise.apply_stage == "post_pcc";
  const bool post_stack_denoise_configured =
      cfg.luma_denoise.enabled ||
      (chroma_configured && cfg.chroma_denoise.apply_stage == "post_stack_linear");
  const auto predenoise_reason_for_config = [&]() -> std::string {
    if (!cfg.hypermetric_stretch.params_from_pre_denoise) return "disabled";
    if (!chroma_configured_post_pcc && !post_stack_denoise_configured)
      return "denoise_inactive";
    return "";
  };
  // The pre-denoise state is also needed to measure the chroma excess on it
  // (chroma_denoise.excess_from_pre_denoise).
  const bool need_pre_denoise_state =
      cfg.hypermetric_stretch.params_from_pre_denoise ||
      (chroma_configured && cfg.chroma_denoise.excess_from_pre_denoise);
  // What the post-stack linear denoise passes (luma_denoise, chroma_denoise
  // at post_stack_linear) changed, after - before, so the pre-denoise state
  // at the post_pcc chroma pass can be rebuilt: BGE subtracts a background
  // per channel and PCC applies a linear transform plus offsets
  // (affine_diagonal, linear), so that state is the PCC output minus PCC's
  // linear part applied to this delta. One plane when only luma_denoise
  // changed the image (it adds the same delta to R, G and B), three when the
  // chroma pass ran there too. Kept only when need_pre_denoise_state;
  // persisted as outputs/post_stack_denoise_delta_{R[,G,B]}.fit for a PCC
  // resume, which reuses the BGE snapshot and does not rerun the passes.
  std::vector<Matrix2Df> post_stack_delta;
  // none: no post-stack pass changed the image; kept; missing: a pass is
  // configured but its delta is not there (PCC resume of an older run).
  std::string post_stack_delta_state = "none";
  // How the post-stack passes are taken out of the pre-denoise state:
  // compensated | none (nothing to take out) | delta_missing |
  // pcc_apply_nonlinear | delta_size_mismatch | from_saved_reference.
  std::string predenoise_post_stack = "none";
  auto post_stack_delta_path = [&](int c) {
    static const char *names[3] = {"R", "G", "B"};
    return run_dir / "outputs" /
           (std::string("post_stack_denoise_delta_") + names[c] + ".fit");
  };
  // chroma_denoise inputs from outside its section: the HMS luminance
  // weights for preserve_luminance=hms_profile (the same call HMS makes).
  auto chroma_options_for_config = [&]() {
    reconstruction::ChromaDenoiseOptions o;
    if (cfg.chroma_denoise.preserve_luminance == "hms_profile") {
      o.preserve_weights = image::hypermetric_profile_weights(
          cfg.hypermetric_stretch.sensor_profile,
          cfg.hypermetric_stretch.fallback_profile);
      o.have_preserve_weights = true;
    }
    return o;
  };

  // Loads the output canvas mask and the COMMON_OVERLAP analysis mask into
  // pcc_cfg for the current `rgb` image. On failure emits a `err_phase`
  // error event + downstream_end and returns false.
  auto load_pcc_masks_for_rgb = [&](Phase err_phase) -> bool {
    core::EventEmitter mask_emitter;
    std::string mask_error;
    const int rows = static_cast<int>(rgb.R.rows());
    const int cols = static_cast<int>(rgb.R.cols());
    if (rows <= 0 || cols <= 0 || rgb.G.rows() != rows ||
        rgb.B.rows() != rows || rgb.G.cols() != cols ||
        rgb.B.cols() != cols) {
      mask_error = "invalid RGB dimensions";
      mask_emitter.phase_end(
          run_id, err_phase, "error",
          {{"reason", "output_canvas_mask_invalid"}, {"error", mask_error}},
          log_file);
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "output_canvas_mask_invalid"},
                        {"error", mask_error}},
                       log_file);
      return false;
    }
    int mask_rows = rows;
    int mask_cols = cols;
    if (!tile_compile::runner::load_canvas_mask_for_rgb(
            run_dir / "outputs" / "canvas_mask.fits", rgb.R, rgb.G, rgb.B,
            pcc_cfg.output_valid_mask, mask_rows, mask_cols, mask_error)) {
      mask_emitter.phase_end(
          run_id, err_phase, "error",
          {{"reason", "output_canvas_mask_invalid"}, {"error", mask_error}},
          log_file);
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "output_canvas_mask_invalid"},
                        {"error", mask_error}},
                       log_file);
      return false;
    }
    std::vector<uint8_t> analysis_mask;
    std::string analysis_mask_error;
    int analysis_rows = 0;
    int analysis_cols = 0;
    fs::path analysis_mask_path =
        run_dir / "outputs" / "common_overlap_mask.fits";
    if (!fs::exists(analysis_mask_path)) {
      analysis_mask_path = run_dir / "outputs" / "canvas_mask.fits";
    }
    if (!tile_compile::runner::load_canvas_mask_for_rgb(
            analysis_mask_path, rgb.R, rgb.G, rgb.B, analysis_mask,
            analysis_rows, analysis_cols, analysis_mask_error)) {
      mask_emitter.phase_end(
          run_id, err_phase, "error",
          {{"reason", "analysis_mask_invalid"}, {"error", analysis_mask_error}},
          log_file);
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "analysis_mask_invalid"},
                        {"error", analysis_mask_error}},
                       log_file);
      return false;
    }
    pcc_cfg.common_valid_mask = std::move(analysis_mask);
    pcc_cfg.common_mask_rows = analysis_rows;
    pcc_cfg.common_mask_cols = analysis_cols;
    pcc_cfg.output_mask_rows = rows;
    pcc_cfg.output_mask_cols = cols;
    return true;
  };

  const auto star_profiles_json = [](const astro::StarProfileSummary &p) -> core::json {
    if (p.count == 0) return {{"status", "insufficient_stars"}, {"sample_size", 0}};
    return {{"status", "measured"}, {"method", "halfmax_area_v1"},
        {"sample_size", p.count}, {"halfmax_diameter_px", p.halfmax_px},
        {"halfmax_p25_px", p.halfmax_p25_px}, {"halfmax_p75_px", p.halfmax_p75_px},
        {"moment_fwhm_px", p.moment_fwhm_px}};
  };

  // Annotated preview from the stretched rgb (after HMS) and the linear
  // luminance kept from before it. Never fails the phase: every problem is a
  // status in the returned summary.
  auto run_annotation = [&](const Matrix2Df &lin_luminance) -> core::json {
    if (!cfg.annotation.enabled) return {{"status", "off"}};
    astro::AnnotationInputs ain;
    ain.R = &rgb.R;
    ain.G = &rgb.G;
    ain.B = &rgb.B;
    ain.linear_luminance = &lin_luminance;
    const int rows = static_cast<int>(rgb.R.rows());
    const int cols = static_cast<int>(rgb.R.cols());
    const size_t npx = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (pcc_cfg.output_valid_mask.size() == npx) ain.valid_mask = &pcc_cfg.output_valid_mask;
    if (pcc_cfg.common_valid_mask.size() == npx &&
        pcc_cfg.common_mask_rows == rows && pcc_cfg.common_mask_cols == cols) {
      ain.overlap_mask = &pcc_cfg.common_valid_mask;
    }
    ain.wcs = astro::wcs_from_fits_header(out_hdr, cols, rows);
    if (!ain.wcs.valid() && have_wcs && wcs.naxis1 == cols && wcs.naxis2 == rows) {
      ain.wcs = wcs;
    }
    auto hs = [&](const char *k) {
      auto v = out_hdr.get_string(k);
      std::string t = v ? *v : std::string();
      while (!t.empty() && t.back() == ' ') t.pop_back();
      return t;
    };
    ain.title = hs("OBJECT");
    if (const auto ins = hs("INSTRUME"); !ins.empty()) ain.info_rows.push_back({"Instrument", ins});
    if (const auto fl = out_hdr.get_double("FOCALLEN"); fl && *fl > 0) {
      std::ostringstream o;
      o << std::fixed << std::setprecision(0) << *fl << " mm";
      ain.info_rows.push_back({"Focal length", o.str()});
    }
    if (const auto px = out_hdr.get_double("XPIXSZ"); px && *px > 0) {
      std::ostringstream o;
      o << std::fixed << std::setprecision(2) << *px << " um";
      ain.info_rows.push_back({"Pixel size", o.str()});
    }
    // Frames and PCC from this run's phase events.
    try {
      std::ifstream ev(run_dir / "logs" / "run_events.jsonl");
      std::string line;
      core::json scan, pcc_end, drizzle;
      while (std::getline(ev, line)) {
        if (line.find("\"phase_end\"") == std::string::npos) continue;
        auto j = core::json::parse(line, nullptr, false);
        if (j.is_discarded()) continue;
        const std::string ph = j.value("phase_name", "");
        if (ph == "SCAN_INPUT") scan = j;
        else if (ph == "PCC") pcc_end = j;
        else if (ph == "FORWARD_DRIZZLE") drizzle = j;
      }
      // Frames that entered the stack, of those scanned.
      const long long scanned = scan.value("frames_scanned", 0LL);
      const long long stacked = drizzle.value("v2_frames_participating", 0LL);
      if (stacked > 0 && scanned > 0)
        ain.info_rows.push_back({"Frames", std::to_string(stacked) + " of " + std::to_string(scanned)});
      else if (scanned > 0)
        ain.info_rows.push_back({"Frames scanned", std::to_string(scanned)});
      if (pcc_end.value("status", "") == "ok") {
        std::ostringstream o;
        o << pcc_end.value("stars_used", 0) << " stars, rms " << std::fixed
          << std::setprecision(3) << pcc_end.value("residual_rms", 0.0);
        ain.process_rows.push_back({"PCC", o.str()});
        const std::string hp = pcc_end.value("highlight_protection", "");
        if (!hp.empty()) {
          ain.process_rows.push_back(
              {"Highlights", hp == "applied"
                                 ? "protected (" + std::to_string(pcc_end.value("highlight_pixels", 0LL)) + " px)"
                                 : hp});
        }
      }
    } catch (const std::exception &) {
    }
    astro::AnnotationOptions aopt;
    aopt.max_width = cfg.annotation.max_width;
    aopt.bright_stars = cfg.annotation.bright_stars;
    aopt.faint_stars = cfg.annotation.faint_stars;
    aopt.gaia_catalog_dir = cfg.pcc.siril_catalog_dir;
    aopt.object_catalog_dir = cfg.annotation.object_catalog_dir;
    fs::path out(cfg.annotation.output);
    if (out.is_relative()) out = run_dir / "outputs" / out;
    const auto ar = astro::render_annotated_preview(ain, aopt, out);
    std::cout << "[ANNOTATION] " << ar.status;
    if (ar.status == "ok") {
      std::cout << " " << ar.output << " verified=" << ar.stars_verified
                << " position_rms_px=" << ar.position_rms_px
                << " faintest_G=" << ar.faintest_mag
                << " objects=" << ar.objects.size();
    } else if (!ar.error.empty()) {
      std::cout << " (" << ar.error << ")";
    }
    std::cout << std::endl;
    core::json bright = core::json::array(), faint = core::json::array(),
               objects = core::json::array();
    for (const auto &st : ar.bright)
      bright.push_back({{"name", st.name}, {"band", st.band}, {"mag", st.mag},
                        {"ra", st.ra}, {"dec", st.dec}, {"x", st.x}, {"y", st.y},
                        {"snr", st.snr}, {"offset_px", st.offset_px}});
    for (const auto &st : ar.faint)
      faint.push_back({{"mag", st.mag}, {"mag_measured", st.mag_measured},
                       {"snr", st.snr}, {"offset_px", st.offset_px}, {"ra", st.ra},
                       {"dec", st.dec}, {"x", st.x}, {"y", st.y}});
    for (const auto &o : ar.objects)
      objects.push_back({{"name", o.name}, {"alias", o.alias}, {"catalog", o.catalog},
                         {"diameter_arcmin", o.diameter_arcmin}, {"mag", o.mag},
                         {"x", o.x}, {"y", o.y}});
    core::json summary = {
        {"status", ar.status},
        {"output", ar.output},
        {"pixel_scale_arcsec", ar.pixel_scale_arcsec},
        {"center_ra", ar.center_ra},
        {"center_dec", ar.center_dec},
        {"background", ar.background},
        {"noise_sigma", ar.noise_sigma},
        {"fwhm_px", ar.fwhm_px},
        {"position_rms_px", ar.position_rms_px},
        {"position_stars", ar.position_stars},
        {"zero_point", ar.zero_point},
        {"zero_point_scatter", ar.zero_point_scatter},
        {"zero_point_stars", ar.zero_point_stars},
        {"stars_verified", ar.stars_verified},
        {"bright_unconfirmed", ar.bright_unconfirmed},
        {"gaia_stars", ar.gaia_stars},
        {"gaia_faintest_mag", ar.gaia_faintest_mag},
        {"faintest_verified_mag", ar.faintest_mag},
        {"limit_capped_by_catalog", ar.limit_capped_by_catalog},
        {"object_catalog", ar.object_catalog_dir.empty() ? "none" : ar.object_catalog_dir},
        {"objects", objects.size()}};
    if (ar.status == "ok") summary["star_profiles"] = star_profiles_json(ar.star_profiles);
    if (!ar.error.empty()) summary["error"] = ar.error;
    try {
      core::json full = summary;
      full["bright_stars"] = bright;
      full["faint_stars"] = faint;
      full["objects"] = objects;
      core::write_text(run_dir / "artifacts" / "annotation.json", full.dump(2));
    } catch (const std::exception &) {
    }
    return summary;
  };

  // The HYPERMETRIC_STRETCH phase body, shared between the PCC fall-through
  // and the "hms" resume entry. Requires rgb (the linear HMS input),
  // out_hdr and the pcc_cfg mask fields to be populated by the caller.
  // The caller emits phase_start(HYPERMETRIC_STRETCH) so the phase event is
  // recorded exactly once for both the PCC fall-through and the resume
  // entry.
  std::string hms_input_stage = "pcc";
  auto run_hms_phase = [&]() -> int {
    if (!cfg.hypermetric_stretch.enabled) return 0;
    core::EventEmitter hms_emitter;
    image::HyperMetricStretchConfig hms_cfg =
        to_image_hms_config(cfg.hypermetric_stretch);
    // params_from_pre_denoise: stretch the pre-denoise state first, with the
    // same config and masks, and take its derived parameters.
    image::HyperMetricStretchDiagnostics ref_diag;
    bool use_reference = false;
    if (cfg.hypermetric_stretch.params_from_pre_denoise && have_pcc_predenoise) {
      Matrix2Df ref_R = pcc_predenoise_R, ref_G = pcc_predenoise_G,
                ref_B = pcc_predenoise_B;
      if (ref_R.rows() == rgb.R.rows() && ref_R.cols() == rgb.R.cols()) {
        ref_diag = image::run_hypermetric_stretch_rgb(
            ref_R, ref_G, ref_B, hms_cfg, &pcc_cfg.common_valid_mask,
            pcc_cfg.common_mask_rows, pcc_cfg.common_mask_cols,
            &pcc_cfg.output_valid_mask);
        use_reference = ref_diag.success && ref_diag.derived.valid;
        predenoise_reason = use_reference ? "used" : "reference_stretch_failed";
      } else {
        predenoise_reason = "reference_size_mismatch";
      }
    }
    // Linear luminance for the annotated preview's detection and noise; the
    // stretch below overwrites rgb in place.
    Matrix2Df annotation_luminance;
    if (cfg.annotation.enabled && rgb.R.size() > 0 &&
        rgb.G.rows() == rgb.R.rows() && rgb.B.rows() == rgb.R.rows() &&
        rgb.G.cols() == rgb.R.cols() && rgb.B.cols() == rgb.R.cols()) {
      annotation_luminance = (rgb.R + rgb.G + rgb.B) / 3.0f;
    }
    // The maps go to the main pass only, never to the reference stretch.
    const image::SupportMaps *hms_support = nullptr;
    if (hms_needs_support_maps()) {
      hms_support = have_pcc_predenoise
                        ? &ensure_support_maps_from(pcc_predenoise_R, pcc_predenoise_G,
                                                    pcc_predenoise_B)
                        : &ensure_support_maps();
    }
    auto hms_diag = image::run_hypermetric_stretch_rgb(
        rgb.R, rgb.G, rgb.B, hms_cfg, &pcc_cfg.common_valid_mask,
        pcc_cfg.common_mask_rows, pcc_cfg.common_mask_cols,
        &pcc_cfg.output_valid_mask,
        use_reference ? &ref_diag.derived : nullptr, hms_support);
    if (!hms_diag.success) {
      hms_emitter.phase_end(run_id, Phase::HYPERMETRIC_STRETCH, "error",
                            {{"reason", "stretch_failed"},
                             {"error", hms_diag.error_message}},
                            log_file);
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "stretch_failed"},
                        {"error", hms_diag.error_message}},
                       log_file);
      return 1;
    }

    // Adaptive colour-cast (average neutral) correction on the stretched RGB.
    image::ColorCastCorrectionResult cast_res;
    if (cfg.hypermetric_stretch.color_cast_correction.enabled &&
        rgb.G.rows() > 0 && rgb.B.rows() > 0) {
      const image::ColorCastCorrectionConfig &icc =
          cfg.hypermetric_stretch.color_cast_correction;
      cast_res = image::apply_color_cast_correction(
          rgb.R, rgb.G, rgb.B, icc, &pcc_cfg.output_valid_mask);
      std::cout << "[HMS] color cast correction: " << cast_res.status
                << " amount=" << cast_res.amount
                << " ratio " << cast_res.ratio_before << " -> "
                << cast_res.ratio_after << std::endl;
    }

    io::FitsHeader hms_hdr = out_hdr;
    hms_hdr.set("HMS", true);
    hms_hdr.set("HMSVER", std::string("1"));
    hms_hdr.set("HMSMODE", hms_cfg.mode);
    hms_hdr.set("HMSPROF", hms_diag.profile);
    hms_hdr.set("HMSWR", static_cast<double>(hms_diag.weights_r));
    hms_hdr.set("HMSWG", static_cast<double>(hms_diag.weights_g));
    hms_hdr.set("HMSWB", static_cast<double>(hms_diag.weights_b));
    hms_hdr.set("HMSANCH", static_cast<double>(hms_diag.anchor));
    hms_hdr.set("HMSLOGD", static_cast<double>(hms_diag.log_d));
    hms_hdr.set("HMSB", static_cast<double>(hms_diag.protect_b));
    hms_hdr.set("HMSTGBG", static_cast<double>(hms_diag.target_bg));
    hms_hdr.set("HMSCONV", static_cast<double>(hms_diag.convergence_power));
    hms_hdr.set("HMSSTAR", static_cast<double>(hms_diag.star_pressure));

    fs::path hms_rgb_path(hms_cfg.output_rgb);
    if (hms_rgb_path.is_relative()) {
      hms_rgb_path = run_dir / "outputs" / hms_rgb_path;
    }
    write_atomic_rgb(hms_rgb_path, rgb.R, rgb.G, rgb.B, hms_hdr);
    if (outcome) outcome->hms_output_written = true;
    if (hms_cfg.write_channels) {
      io::write_fits_float(run_dir / "outputs" / "hms_R.fit", rgb.R, hms_hdr);
      io::write_fits_float(run_dir / "outputs" / "hms_G.fit", rgb.G, hms_hdr);
      io::write_fits_float(run_dir / "outputs" / "hms_B.fit", rgb.B, hms_hdr);
    }

    const core::json annotation_json = run_annotation(annotation_luminance);
    annotation_luminance.resize(0, 0);

    hms_emitter.phase_end(
        run_id, Phase::HYPERMETRIC_STRETCH, "ok",
        {{"annotation", annotation_json},
         {"input_stage", hms_input_stage},
         {"output_rgb", hms_rgb_path.string()},
         {"profile", hms_diag.profile},
         {"profile_source", hms_diag.profile_source},
         {"anchor", hms_diag.anchor},
         {"log_d", hms_diag.log_d},
         {"target_bg", hms_diag.target_bg},
         {"star_pressure", hms_diag.star_pressure},
         {"color_strategy", hms_diag.color_strategy},
         {"color_grip", hms_diag.color_grip},
         {"shadow_convergence", hms_diag.shadow_convergence},
         {"highlight_ceiling_percentile", hms_diag.highlight_ceiling_percentile},
         {"black_clip_percent", hms_diag.black_clip_percent},
         {"white_clip_percent", hms_diag.white_clip_percent},
         {"local_noise_shrink", hms_diag.local_noise_shrink_status},
         {"support_source", hms_diag.support_source},
         {"low_support_pixel_fraction", hms_diag.low_support_pixel_fraction},
         {"detail_noise_core", hms_diag.detail_noise_core},
         {"params_source", hms_diag.params_source == "frozen"
                               ? "pre_denoise_reference" : "image"},
         {"params_from_pre_denoise", predenoise_reason},
         {"pre_denoise_post_stack", predenoise_post_stack},
         {"output_scaling",
          {{"floor_margin", use_reference ? ref_diag.output_floor_margin
                                          : hms_diag.output_floor_margin},
           {"margin_source", use_reference ? ref_diag.output_margin_source
                                           : hms_diag.output_margin_source},
           {"scale", hms_diag.output_scale},
           {"scale_source", hms_diag.output_scale_source},
           {"mtf_midtone", hms_diag.output_mtf_midtone}}},
         {"color_cast_correction",
          {{"status", cast_res.status},
           {"applied", cast_res.applied},
           {"amount", cast_res.amount},
           {"ratio_before", cast_res.ratio_before},
           {"ratio_after", cast_res.ratio_after},
           {"object_pixels", cast_res.object_pixels},
           {"amounts", cast_res.amounts},
           {"sky_neutralized", cast_res.sky_neutralized},
           {"sky_offset_g", cast_res.sky_offset_g}}}},
        log_file);
    if (abort_if_runtime_limit_exceeded("HYPERMETRIC_STRETCH")) {
      return 1;
    }
    return 0;
  };

  if (phase_l == "astrometry") {
    if (!run_astrometry_if_needed(true) || (cfg.astrometry.enabled && !have_wcs)) {
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "astrometry_failed"},
                        {"error", astrometry_resume_error.empty()
                            ? "astrometry phase failed during resume"
                            : astrometry_resume_error}},
                       log_file);
      return 1;
    }
    if (abort_if_runtime_limit_exceeded("ASTROMETRY")) {
      return 1;
    }
    phase_l = "bge";
  }
  // Set once the BGE block has handled the post-stack linear denoisers, so
  // the PCC block it falls through to does not apply them again when BGE is
  // off (no linear BGE snapshot to reload). A resume that starts at PCC
  // still applies them there.
  // Luma then chroma denoise on the post-stack linear RGB (both opt-in).
  // Luma runs first: it smooths brightness noise on the rawest available
  // post-stack linear RGB, before chroma_denoise, BGE, PCC or HMS touch it
  // (config::LumaDenoiseConfig). It runs once per run: in the BGE block, or
  // in the PCC block when BGE did not run. False if the valid mask cannot be
  // built.
  auto chroma_denoise_active = [&]() -> bool {
    return cfg.chroma_denoise.mode == "auto" ||
           (cfg.chroma_denoise.mode != "off" && cfg.chroma_denoise.enabled);
  };
  auto run_post_stack_linear_denoise = [&]() -> bool {
    const bool chroma_here =
        chroma_denoise_active() &&
        cfg.chroma_denoise.apply_stage == "post_stack_linear";
    // A delta of an earlier run or configuration never stands for this one.
    post_stack_delta.clear();
    post_stack_delta_state = "none";
    for (int c = 0; c < 3; ++c) {
      std::error_code ec_delta;
      fs::remove(post_stack_delta_path(c), ec_delta);
    }
    if (!cfg.luma_denoise.enabled && !chroma_here) return true;
    if (!ensure_denoise_valid_mask()) return false;
    if (rgb.G.rows() <= 0 || rgb.B.rows() <= 0) return true;
    const bool full_diag = cfg.reconstruction.diagnostics.level == "full";
    // The input of these passes, kept while the pre-denoise state is needed.
    Matrix2Df before_R, before_G, before_B;
    if (need_pre_denoise_state) {
      before_R = rgb.R;
      before_G = rgb.G;
      before_B = rgb.B;
    }
    bool luma_applied = false;
    bool chroma_applied = false;
    if (support_maps_needed()) ensure_support_maps();
    if (cfg.luma_denoise.enabled) {
      Matrix2Df luma_mask;
      reconstruction::LumaDenoiseDiagnostics luma_diag;
      // Only the coverage map of the stack scales the thresholds; without it
      // luma_denoise keeps the "global" result ("global_fallback").
      const Matrix2Df *luma_support_scale =
          (support_maps && support_maps->source == "effective_support")
              ? &support_maps->s
              : nullptr;
      const auto luma_stats = reconstruction::luma_denoise_rgb_inplace(
          rgb.R, rgb.G, rgb.B, cfg.luma_denoise,
          full_diag ? &luma_mask : nullptr, &denoise_valid_mask,
          full_diag ? &luma_diag : nullptr, luma_support_scale);
      record_luma_denoise("post_stack_linear", luma_stats);
      luma_applied = luma_stats.applied;
      save_protection_mask("luma_post_stack_linear", luma_mask);
      if (full_diag) save_luma_diagnostics("post_stack_linear", luma_diag);
      if (luma_stats.applied)
        std::cout << "[LUMA_DENOISE] applied post_stack_linear" << std::endl;
    }
    if (chroma_here) {
      Matrix2Df chroma_mask;
      reconstruction::ChromaDenoiseDiagnostics chroma_diag;
      reconstruction::ChromaDenoiseOptions chroma_opts = chroma_options_for_config();
      if (need_pre_denoise_state && luma_applied) {
        chroma_opts.excess_r = &before_R;
        chroma_opts.excess_g = &before_G;
        chroma_opts.excess_b = &before_B;
      }
      const auto chroma_stats = reconstruction::chroma_denoise_rgb_inplace(
          rgb.R, rgb.G, rgb.B, cfg.chroma_denoise,
          full_diag ? &chroma_mask : nullptr, &denoise_valid_mask,
          full_diag ? &chroma_diag : nullptr, &chroma_opts);
      record_chroma_denoise("post_stack_linear", chroma_stats);
      chroma_applied = chroma_stats.applied;
      save_protection_mask("chroma_post_stack_linear", chroma_mask);
      if (full_diag)
        save_chroma_diagnostics("post_stack_linear", chroma_diag);
      if (chroma_stats.applied)
        std::cout << "[CHROMA_DENOISE] applied post_stack_linear (chroma-only)"
                  << std::endl;
    }
    if (need_pre_denoise_state && (luma_applied || chroma_applied)) {
      post_stack_delta.push_back(rgb.R - before_R);
      if (chroma_applied) {
        post_stack_delta.push_back(rgb.G - before_G);
        post_stack_delta.push_back(rgb.B - before_B);
      }
      for (std::size_t c = 0; c < post_stack_delta.size(); ++c)
        io::write_fits_float(post_stack_delta_path(static_cast<int>(c)),
                             post_stack_delta[c], rgb.header);
      post_stack_delta_state = "kept";
    }
    return true;
  };
  // PCC resume from the BGE snapshot: the post-stack passes are in it, their
  // delta comes from the files the run wrote.
  auto load_post_stack_delta = [&]() {
    post_stack_delta.clear();
    post_stack_delta_state = "none";
    if (!need_pre_denoise_state || !post_stack_denoise_configured) return;
    post_stack_delta_state = "missing";
    std::error_code ec;
    if (!fs::is_regular_file(post_stack_delta_path(0), ec)) return;
    const bool three = fs::is_regular_file(post_stack_delta_path(1), ec) &&
                       fs::is_regular_file(post_stack_delta_path(2), ec);
    try {
      for (int c = 0; c < (three ? 3 : 1); ++c)
        post_stack_delta.push_back(
            io::read_fits_float(post_stack_delta_path(c)).first);
      post_stack_delta_state = "kept";
    } catch (const std::exception &) {
      post_stack_delta.clear();
    }
  };
  bool post_stack_denoise_done = false;
  if (phase_l == "bge") {
    (void)run_astrometry_if_needed();
    if (abort_if_runtime_limit_exceeded("ASTROMETRY")) {
      return 1;
    }
    if (!run_post_stack_linear_denoise()) return 1;
    post_stack_denoise_done = true;
    if (!run_bge_phase()) {
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "bge_failed"},
                        {"error", bge_resume_error.empty()
                            ? "BGE phase failed during resume"
                            : bge_resume_error}},
                       log_file);
      return 1;
    }
    if (abort_if_runtime_limit_exceeded("BGE")) {
      return 1;
    }
    phase_l = "pcc";
  } else if (phase_l == "hypermetric_stretch") {
    phase_l = "hms";
  } else if (phase_l != "pcc" && phase_l != "hms") {
    std::cerr << "Error: unsupported resume phase: " << phase_upper
              << std::endl;
    core::emit_event("downstream_end", run_id,
                     {{"success", false},
                      {"status", "unsupported_phase"},
                      {"from_phase", phase_upper},
                      {"error", "unsupported resume phase: " + phase_upper}},
                     log_file);
    return 1;
  }

  if (phase_l == "hms") {
    // Downstream-only resume entry: reuse the persisted linear PCC output.
    // stacked_rgb_pcc.fits is the documented HMS input; fail closed when it
    // is absent (e.g. a run where PCC was disabled or never reached).
    if (!cfg.hypermetric_stretch.enabled) {
      std::cerr << "Error: cannot resume at HYPERMETRIC_STRETCH; "
                   "hypermetric_stretch is disabled in the effective config"
                << std::endl;
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "hms_disabled"},
                        {"error", "hypermetric_stretch is disabled"}},
                       log_file);
      return 1;
    }
    core::EventEmitter hms_entry_emitter;
    hms_entry_emitter.phase_start(run_id, Phase::HYPERMETRIC_STRETCH,
                                  "HYPERMETRIC_STRETCH", log_file);
    const fs::path hms_input_path =
        run_dir / "outputs" / "stacked_rgb_pcc.fits";
    if (!fs::exists(hms_input_path)) {
      hms_entry_emitter.phase_end(
          run_id, Phase::HYPERMETRIC_STRETCH, "error",
          {{"reason", "missing_input"},
           {"error", "outputs/stacked_rgb_pcc.fits is required for "
                     "HYPERMETRIC_STRETCH resume"}},
          log_file);
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "missing_pcc_rgb"},
                        {"error", "outputs/stacked_rgb_pcc.fits missing"}},
                       log_file);
      return 1;
    }
    try {
      rgb = io::read_fits_rgb(hms_input_path);
    } catch (const std::exception &e) {
      hms_entry_emitter.phase_end(
          run_id, Phase::HYPERMETRIC_STRETCH, "error",
          {{"reason", "read_input_failed"}, {"error", e.what()}}, log_file);
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "read_pcc_rgb_failed"},
                        {"error", e.what()}},
                       log_file);
      return 1;
    }
    out_hdr = rgb.header;
    pcc_cfg = tile_compile::runner::to_astrometry_pcc_config(cfg.pcc);
    if (!load_pcc_masks_for_rgb(Phase::HYPERMETRIC_STRETCH)) {
      return 1;
    }
    // Best-effort reload of the pre-denoise state (see the snapshot in the PCC
    // block below): absent for a run/config that never wrote it, which is a
    // normal fallback (phase_end names the reason), not an error. Only for a
    // config whose chroma pass would have produced it, so a file left by an
    // earlier configuration is never used.
    predenoise_reason = predenoise_reason_for_config();
    if (predenoise_reason.empty()) {
      predenoise_reason = "reference_missing";
      const fs::path predenoise_r_path = run_dir / "outputs" / "pcc_predenoise_R.fit";
      const fs::path predenoise_g_path = run_dir / "outputs" / "pcc_predenoise_G.fit";
      const fs::path predenoise_b_path = run_dir / "outputs" / "pcc_predenoise_B.fit";
      std::error_code ec_exists;
      if (fs::is_regular_file(predenoise_r_path, ec_exists) &&
          fs::is_regular_file(predenoise_g_path, ec_exists) &&
          fs::is_regular_file(predenoise_b_path, ec_exists)) {
        try {
          pcc_predenoise_R = io::read_fits_float(predenoise_r_path).first;
          pcc_predenoise_G = io::read_fits_float(predenoise_g_path).first;
          pcc_predenoise_B = io::read_fits_float(predenoise_b_path).first;
          have_pcc_predenoise = true;
          predenoise_post_stack = "from_saved_reference";
        } catch (const std::exception &) {
          have_pcc_predenoise = false;
        }
      }
    }
    if (run_hms_phase() != 0) {
      return 1;
    }
    core::emit_event("downstream_end", run_id,
                     {{"success", true}, {"status", "ok"}}, log_file);
    return 0;
  }

  if (phase_l == "pcc") {
    if (!run_astrometry_if_needed()) {
      core::emit_event("downstream_end", run_id,
                       {{"success", false},
                        {"status", "astrometry_failed"},
                        {"error", astrometry_resume_error.empty()
                            ? "astrometry phase failed during resume"
                            : astrometry_resume_error}},
                       log_file);
      return 1;
    }
    if (abort_if_runtime_limit_exceeded("ASTROMETRY")) {
      return 1;
    }

    // A stale BGE snapshot may outlive a config that now disables BGE; only
    // reuse it when the effective config still runs BGE.
    const bool have_bge_linear = cfg.bge.method != "none" &&
                                 fs::exists(stacked_rgb_bge_linear_path);
    if (have_bge_linear) {
      try {
        rgb = io::read_fits_rgb(stacked_rgb_bge_linear_path);
        std::cout << "[PCC][resume] Using precomputed linear BGE snapshot: "
                  << stacked_rgb_bge_linear_path << std::endl;
      } catch (const std::exception &e) {
        std::cout << "[PCC][resume] Warning: failed to load stacked_rgb_bge_linear.fits: "
                  << e.what() << std::endl;
      }
    }
    const bool denoise_here = !have_bge_linear && !post_stack_denoise_done;
    if (denoise_here && !run_post_stack_linear_denoise()) return 1;
    if (have_bge_linear && !post_stack_denoise_done) load_post_stack_delta();

    const fs::path pcc_input_rgb_path =
        have_bge_linear ? stacked_rgb_bge_linear_path : rgb_path;

    core::EventEmitter emitter;
    emitter.phase_start(run_id, Phase::PCC, "PCC", log_file);

    // PCC did not run or did not succeed. hypermetric_stretch.
    // require_successful_pcc decides: true skips HMS (and the annotated
    // preview inside it) with the reason, false stretches the uncalibrated
    // RGB. Returns false when the stretch itself failed.
    auto hms_without_pcc = [&](const std::string &pcc_reason) -> bool {
      if (!cfg.hypermetric_stretch.enabled) return true;
      core::EventEmitter skip_emitter;
      skip_emitter.phase_start(run_id, Phase::HYPERMETRIC_STRETCH,
                               "HYPERMETRIC_STRETCH", log_file);
      if (cfg.hypermetric_stretch.require_successful_pcc) {
        skip_emitter.phase_end(run_id, Phase::HYPERMETRIC_STRETCH, "skipped",
                               {{"reason", "pcc_not_successful"},
                                {"pcc_reason", pcc_reason}},
                               log_file);
        return true;
      }
      pcc_cfg = tile_compile::runner::to_astrometry_pcc_config(cfg.pcc);
      if (!load_pcc_masks_for_rgb(Phase::HYPERMETRIC_STRETCH)) return false;
      hms_input_stage = "without_pcc:" + pcc_reason;
      return run_hms_phase() == 0;
    };
    // A failed PCC fails the downstream only when HMS needs it.
    const bool pcc_failure_fatal = cfg.hypermetric_stretch.require_successful_pcc;

    out_hdr = rgb.header;
    if (have_wcs) {
      inject_wcs_keywords(out_hdr, wcs);
    }

    if (!cfg.pcc.enabled) {
      emitter.phase_end(run_id, Phase::PCC, "skipped",
                        {{"reason", "disabled"},
                         {"input_rgb", pcc_input_rgb_path.string()}},
                        log_file);
      if (!hms_without_pcc("disabled")) return 1;
      core::emit_event("downstream_end", run_id,
                       {{"success", true}, {"status", "ok"}}, log_file);
      return 0;
    }

    if (!have_wcs) {
      emitter.phase_end(run_id, Phase::PCC, "skipped",
                        {{"reason", "no_wcs"},
                         {"input_rgb", pcc_input_rgb_path.string()}},
                        log_file);
      if (!hms_without_pcc("no_wcs")) return 1;
      core::emit_event("downstream_end", run_id,
                       {{"success", !pcc_failure_fatal},
                        {"status", "no_wcs"},
                        {"error", "no valid WCS solution available for PCC"}},
                       log_file);
      return pcc_failure_fatal ? 1 : 0;
    }

    // Step times of the PCC phase, reported in phase_end as timing_seconds
    // (analysis 2026-12-08: PCC ran serially for about 126 s on IC434a).
    core::json pcc_timing = core::json::object();
    auto pcc_lap_t0 = std::chrono::steady_clock::now();
    auto pcc_lap = [&](const char *step) {
      const auto now = std::chrono::steady_clock::now();
      pcc_timing[step] =
          std::chrono::duration<double>(now - pcc_lap_t0).count();
      pcc_lap_t0 = now;
    };

    double search_r = wcs.search_radius_deg();
    std::string source = cfg.pcc.source;
    tile_compile::runner::PCCCatalogQueryResult catalog =
        tile_compile::runner::query_pcc_catalog_stars(
            wcs, cfg.pcc, std::cout, "[PCC][resume]");
    std::string used_source = catalog.used_source;
    std::vector<astro::GaiaStar> stars = std::move(catalog.stars);
    pcc_lap("catalog_query_s");

    if (stars.empty()) {
      emitter.phase_end(run_id, Phase::PCC, "skipped",
                        {{"reason", "no_catalog_stars"},
                         {"search_radius_deg", search_r},
                         {"source", source},
                         {"input_rgb", pcc_input_rgb_path.string()}},
                        log_file);
      if (!hms_without_pcc("no_catalog_stars")) return 1;
      core::emit_event(
          "downstream_end", run_id,
          {{"success", !pcc_failure_fatal},
           {"status", "no_catalog_stars"},
           {"error", "PCC catalog query returned no stars"},
           {"search_radius_deg", search_r},
           {"source", used_source}},
          log_file);
      return pcc_failure_fatal ? 1 : 0;
    }

    pcc_cfg = tile_compile::runner::to_astrometry_pcc_config(cfg.pcc);
    if (!load_pcc_masks_for_rgb(Phase::PCC)) {
      return 1;
    }
    std::cout << "[PCC][resume] Using COMMON_OVERLAP analysis mask and full "
                 "output canvas mask ("
              << pcc_cfg.output_mask_cols << "x" << pcc_cfg.output_mask_rows
              << ")" << std::endl;
    pcc_lap("masks_s");

    if (pcc_cfg.radii_mode == "auto_fwhm") {
      load_seeing_fwhm_if_needed();
      std::string pcc_auto_fwhm_source;
      const double F = tile_compile::runner::resolve_pcc_auto_fwhm_px(
          rgb.R, rgb.G, rgb.B, have_seeing_fwhm, seeing_fwhm_median,
          &pcc_auto_fwhm_source);
      const double r_ap = std::max(static_cast<double>(pcc_cfg.min_aperture_px),
                                   pcc_cfg.aperture_fwhm_mult * F);
      const double r_in = std::max(r_ap + 1.0,
                                   pcc_cfg.annulus_inner_fwhm_mult * F);
      const double r_out = std::max(r_in + 2.0,
                                    pcc_cfg.annulus_outer_fwhm_mult * F);
      pcc_cfg.aperture_radius_px = r_ap;
      pcc_cfg.annulus_inner_px = r_in;
      pcc_cfg.annulus_outer_px = r_out;
      std::cout << "[PCC][resume] auto_fwhm radii source: "
                << pcc_auto_fwhm_source
                << " (F=" << F << ")" << std::endl;
    }
    pcc_lap("auto_fwhm_s");

    std::optional<astro::PccWhiteLevel> pcc_white;
    if (pcc_cfg.saturation_rule == "white_level") {
      pcc_white = astro::resolve_pcc_white_level(run_dir, pcc_cfg.saturation_white_fraction);
      if (pcc_white->known) {
        std::array<double, 3> removed = {{0.0, 0.0, 0.0}};
        bool background_known = true;
        if (have_bge_linear) {
          // BGE takes the background off, and with it the white level.
          try {
            const auto before = io::read_fits_rgb(rgb_path);
            const auto *mask = pcc_cfg.common_valid_mask.empty() ? nullptr
                                                                 : &pcc_cfg.common_valid_mask;
            removed = {{astro::removed_background_level(before.R, rgb.R, mask),
                        astro::removed_background_level(before.G, rgb.G, mask),
                        astro::removed_background_level(before.B, rgb.B, mask)}};
          } catch (const std::exception &) {
            background_known = false;
          }
        }
        for (size_t c = 0; c < removed.size(); ++c) {
          pcc_cfg.saturation_white_level[c] = pcc_white->level[c] - removed[c];
          background_known = background_known && pcc_cfg.saturation_white_level[c] > 0.0;
        }
        if (!background_known) {
          pcc_cfg.saturation_white_level = {{0.0, 0.0, 0.0}};
          pcc_cfg.saturation_unproven = "background_shift_unknown";
        }
      } else {
        pcc_cfg.saturation_unproven = pcc_white->reason;
      }
      pcc_lap("white_level_s");
    }

    auto result = astro::run_pcc(rgb.R, rgb.G, rgb.B, wcs, stars, pcc_cfg);
    pcc_lap("run_pcc_s");
    const core::json saturation_json = tile_compile::runner::pcc_saturation_json(
        pcc_cfg, result.saturation, pcc_white ? &*pcc_white : nullptr);
    if (!result.saturation.fallback_reason.empty()) {
      emitter.warning(run_id,
                      "PCC: pcc.saturation_rule white_level not applied (" +
                          result.saturation.fallback_reason + "); percentile rule used",
                      log_file);
    }

    if (!result.success) {
      emitter.phase_end(run_id, Phase::PCC, "skipped",
                        {{"reason", "fit_failed"},
                         {"error", result.error_message},
                         {"stars_matched", result.n_stars_matched},
                         {"stars_used", result.n_stars_used},
                         {"residual_rms", result.residual_rms},
                         {"determinant", result.determinant},
                         {"condition_number", result.condition_number},
                         {"apply_mode", result.apply_mode},
                         {"apply_attenuation", pcc_cfg.apply_attenuation},
                         {"chroma_strength", pcc_cfg.chroma_strength},
                         {"k_max", pcc_cfg.k_max},
                         {"radii_mode", pcc_cfg.radii_mode},
                         {"aperture_radius_px", pcc_cfg.aperture_radius_px},
                         {"annulus_inner_px", pcc_cfg.annulus_inner_px},
                         {"annulus_outer_px", pcc_cfg.annulus_outer_px},
                         {"saturation", saturation_json},
                         {"source", used_source},
                         {"input_rgb", pcc_input_rgb_path.string()}},
                        log_file);
      if (!hms_without_pcc("fit_failed")) return 1;
      core::emit_event("downstream_end", run_id,
                       {{"success", !pcc_failure_fatal},
                        {"status", "fit_failed"},
                        {"error", result.error_message},
                        {"residual_rms", result.residual_rms},
                        {"stars_matched", result.n_stars_matched},
                        {"stars_used", result.n_stars_used}},
                       log_file);
      return pcc_failure_fatal ? 1 : 0;
    }

    // The pre-denoise state: what HMS would get with every denoise pass off,
    // at the point right before the post_pcc chroma pass. The post-stack
    // passes are taken out here, before the speckle suppressor, by PCC's
    // linear part applied to their delta (see post_stack_delta); BGE's and
    // PCC's offsets do not depend on the pixel. The suppressor then runs on
    // that state as well, as it would in a run without denoise: it decides
    // on single extreme pixels, and those set HMS's output floor margin.
    // Only built when needed: for hypermetric_stretch.params_from_pre_denoise
    // and for chroma_denoise.excess_from_pre_denoise.
    predenoise_reason = predenoise_reason_for_config();
    have_pcc_predenoise = false;
    predenoise_post_stack = "none";
    Matrix2Df pre_R, pre_G, pre_B;
    bool post_stack_compensated = false;
    if (need_pre_denoise_state && rgb.G.rows() > 0 && rgb.B.rows() > 0) {
      if (post_stack_delta_state == "missing") {
        predenoise_post_stack = "delta_missing";
      } else if (post_stack_delta_state == "kept") {
        if (!result.applied_linear_valid) {
          predenoise_post_stack = "pcc_apply_nonlinear";
        } else {
          pre_R = rgb.R;
          pre_G = rgb.G;
          pre_B = rgb.B;
          post_stack_compensated = reconstruction::remove_denoise_delta_inplace(
              pre_R, pre_G, pre_B, post_stack_delta, result.applied_linear,
              &pcc_cfg.output_valid_mask);
          predenoise_post_stack =
              post_stack_compensated ? "compensated" : "delta_size_mismatch";
          if (post_stack_compensated) {
            (void)image::suppress_isolated_chroma_speckles_rgb_inplace(
                pre_R, pre_G, pre_B, &pcc_cfg.common_valid_mask,
                pcc_cfg.common_mask_rows, pcc_cfg.common_mask_cols);
          }
        }
      }
    }
    pcc_lap("predenoise_state_s");

    const auto chroma_speckle_stats =
        image::suppress_isolated_chroma_speckles_rgb_inplace(
            rgb.R, rgb.G, rgb.B, &pcc_cfg.common_valid_mask,
            pcc_cfg.common_mask_rows, pcc_cfg.common_mask_cols);
    pcc_lap("speckle_suppressor_s");
    if (chroma_speckle_stats.corrected_pixels > 0) {
      std::cout << "[PCC][resume] Post-PCC chroma speckle suppressor corrected "
                << chroma_speckle_stats.corrected_pixels
                << " isolated pixels (candidates="
                << chroma_speckle_stats.candidate_pixels << ")" << std::endl;
    }
    if (predenoise_reason.empty() && rgb.G.rows() > 0 && rgb.B.rows() > 0) {
      // Without the chroma pass here the reference differs from the image
      // only by the compensated post-stack passes.
      if (post_stack_compensated) {
        pcc_predenoise_R = std::move(pre_R);
        pcc_predenoise_G = std::move(pre_G);
        pcc_predenoise_B = std::move(pre_B);
        have_pcc_predenoise = true;
      } else if (chroma_configured_post_pcc) {
        pcc_predenoise_R = rgb.R;
        pcc_predenoise_G = rgb.G;
        pcc_predenoise_B = rgb.B;
        have_pcc_predenoise = true;
      }
      if (have_pcc_predenoise) {
        predenoise_reason = "reference_missing";  // until HMS uses it
      } else {
        predenoise_reason = predenoise_post_stack == "none"
                                ? "denoise_not_applied"
                                : "post_stack_denoise_not_compensated";
      }
    }
    if (rgb.G.rows() > 0 && rgb.B.rows() > 0 &&
        chroma_denoise_active() &&
        cfg.chroma_denoise.apply_stage == "post_pcc") {
      if (!ensure_denoise_valid_mask()) return 1;
      Matrix2Df chroma_mask;
      reconstruction::ChromaDenoiseDiagnostics chroma_diag;
      const bool full_diag = cfg.reconstruction.diagnostics.level == "full";
      reconstruction::ChromaDenoiseOptions chroma_opts = chroma_options_for_config();
      if (post_stack_compensated) {
        const bool in_reference = have_pcc_predenoise;
        chroma_opts.excess_r = in_reference ? &pcc_predenoise_R : &pre_R;
        chroma_opts.excess_g = in_reference ? &pcc_predenoise_G : &pre_G;
        chroma_opts.excess_b = in_reference ? &pcc_predenoise_B : &pre_B;
      }
      const auto chroma_stats = reconstruction::chroma_denoise_rgb_inplace(
          rgb.R, rgb.G, rgb.B, cfg.chroma_denoise,
          full_diag ? &chroma_mask : nullptr, &denoise_valid_mask,
          full_diag ? &chroma_diag : nullptr, &chroma_opts);
      record_chroma_denoise("post_pcc", chroma_stats);
      save_protection_mask("chroma_post_pcc", chroma_mask);
      if (full_diag) save_chroma_diagnostics("post_pcc", chroma_diag);
      if (chroma_stats.applied)
        std::cout << "[CHROMA_DENOISE] applied post_pcc (chroma-only)"
                  << std::endl;
    }
    pcc_lap("chroma_denoise_s");

    const fs::path pcc_r_path = run_dir / "outputs" / "pcc_R.fit";
    const fs::path pcc_g_path = run_dir / "outputs" / "pcc_G.fit";
    const fs::path pcc_b_path = run_dir / "outputs" / "pcc_B.fit";
    const fs::path pcc_rgb_path = run_dir / "outputs" / "stacked_rgb_pcc.fits";
    std::error_code ec_r;
    std::error_code ec_g;
    std::error_code ec_b;
    std::error_code ec_rgb;
    fs::remove(pcc_r_path, ec_r);
    fs::remove(pcc_g_path, ec_g);
    fs::remove(pcc_b_path, ec_b);
    fs::remove(pcc_rgb_path, ec_rgb);
    io::write_fits_float(pcc_r_path, rgb.R, out_hdr);
    io::write_fits_float(pcc_g_path, rgb.G, out_hdr);
    io::write_fits_float(pcc_b_path, rgb.B, out_hdr);
    // stacked_rgb_pcc.fits must remain LINEAR float32 — it is the HMS input.
    // Never apply output_stretch here; HMS needs the original linear data.
    write_atomic_rgb(pcc_rgb_path, rgb.R, rgb.G, rgb.B, out_hdr);

    // Persist the pre-denoise state (see the snapshot above) so a
    // HYPERMETRIC_STRETCH-only resume can use it without redoing PCC and the
    // chroma pass. Files of an earlier configuration are always removed, so
    // they never stand for this run's pre-denoise state.
    {
      const fs::path predenoise_r_path = run_dir / "outputs" / "pcc_predenoise_R.fit";
      const fs::path predenoise_g_path = run_dir / "outputs" / "pcc_predenoise_G.fit";
      const fs::path predenoise_b_path = run_dir / "outputs" / "pcc_predenoise_B.fit";
      std::error_code ec_pr, ec_pg, ec_pb;
      fs::remove(predenoise_r_path, ec_pr);
      fs::remove(predenoise_g_path, ec_pg);
      fs::remove(predenoise_b_path, ec_pb);
      if (have_pcc_predenoise) {
        io::write_fits_float(predenoise_r_path, pcc_predenoise_R, out_hdr);
        io::write_fits_float(predenoise_g_path, pcc_predenoise_G, out_hdr);
        io::write_fits_float(predenoise_b_path, pcc_predenoise_B, out_hdr);
      }
    }
    if (outcome) outcome->pcc_output_written = true;
    pcc_lap("write_outputs_s");
    try {
      const auto &r = have_pcc_predenoise ? pcc_predenoise_R : rgb.R;
      const auto &g = have_pcc_predenoise ? pcc_predenoise_G : rgb.G;
      const auto &b = have_pcc_predenoise ? pcc_predenoise_B : rgb.B;
      const Matrix2Df luminance = (r + g + b) / 3.0f;
      const auto *mask = pcc_cfg.common_valid_mask.size() ==
                                 static_cast<std::size_t>(luminance.size())
                             ? &pcc_cfg.common_valid_mask
                             : &pcc_cfg.output_valid_mask;
      const auto detection = astro::detail::detect_stars(luminance, mask, 10.0);
      const core::json quality = {{"schema_version", 1},
          {"stage", have_pcc_predenoise ? "pcc_predenoise" : "pcc"},
          {"star_profiles", star_profiles_json(detection.star_profiles)}};
      core::write_text_atomic(run_dir / "artifacts" / "image_quality.json", quality.dump(2));
    } catch (const std::exception &e) {
      emitter.warning(run_id, std::string("image quality: ") + e.what(), log_file);
    }
    pcc_lap("image_quality_s");

    core::json matrix_json = core::json::array();
    for (int r = 0; r < 3; ++r) {
      matrix_json.push_back(
          {result.matrix[r][0], result.matrix[r][1], result.matrix[r][2]});
    }

    emitter.phase_end(run_id, Phase::PCC, "ok",
                      {{"stars_matched", result.n_stars_matched},
                       {"stars_used", result.n_stars_used},
                       {"residual_rms", result.residual_rms},
                       {"determinant", result.determinant},
                       {"condition_number", result.condition_number},
                       {"apply_mode", result.apply_mode},
                       {"apply_attenuation", pcc_cfg.apply_attenuation},
                       {"chroma_strength", pcc_cfg.chroma_strength},
                       {"k_max", pcc_cfg.k_max},
                       {"highlight_protection", result.highlight_protection},
                       {"highlight_knee", pcc_cfg.highlight_knee},
                       {"highlight_color", pcc_cfg.highlight_color},
                       {"white_level",
                        {result.white_level.level[0], result.white_level.level[1],
                         result.white_level.level[2]}},
                       {"white_level_plateau_pixels",
                        {result.white_level.plateau_pixels[0],
                         result.white_level.plateau_pixels[1],
                         result.white_level.plateau_pixels[2]}},
                       {"white_level_channels_reaching",
                        result.white_level.channels_reaching},
                       {"highlight_pixels", result.highlight_pixels},
                       {"highlight_neutral_pixels", result.highlight_full_pixels},
                       {"saturation", saturation_json},
                       {"radii_mode", pcc_cfg.radii_mode},
                       {"aperture_radius_px", pcc_cfg.aperture_radius_px},
                       {"annulus_inner_px", pcc_cfg.annulus_inner_px},
                       {"annulus_outer_px", pcc_cfg.annulus_outer_px},
                       {"isolated_chroma_speckles_corrected",
                        chroma_speckle_stats.corrected_pixels},
                       {"isolated_chroma_speckle_candidates",
                        chroma_speckle_stats.candidate_pixels},
                       {"matrix", matrix_json},
                       {"source", used_source},
                       {"input_rgb", pcc_input_rgb_path.string()},
                       {"timing_seconds", pcc_timing}},
                      log_file);

    if (abort_if_runtime_limit_exceeded("PCC")) {
      return 1;
    }

    if (cfg.hypermetric_stretch.enabled) {
      emitter.phase_start(run_id, Phase::HYPERMETRIC_STRETCH,
                          "HYPERMETRIC_STRETCH", log_file);
      if (run_hms_phase() != 0) {
        return 1;
      }
    }
  }

  core::emit_event("downstream_end", run_id, {{"success", true}, {"status", "ok"}},
                   log_file);
  return 0;
}
} // namespace tile_compile::runner
