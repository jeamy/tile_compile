#include "runner_downstream.hpp"
#include "tile_compile/core/atomic_output.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/io/fits_io.hpp"
#include "tile_compile/reconstruction/forward_drizzle.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2_store.hpp"
#include "tile_compile/reconstruction/source_quality_artifact.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <optional>
#include <vector>

namespace tile_compile::runner {
fs::path ensure_effective_support(const fs::path &dir, std::string *note) {
  auto fail = [&](const std::string &why) {
    if (note) *note = why;
    return fs::path{};
  };
  const auto out = dir / "outputs/effective_support.fits";
  std::error_code ec;
  if (fs::exists(out, ec)) return out;
  const auto canvas_path = dir / "outputs/canvas_mask.fits";
  if (!fs::exists(canvas_path, ec)) return fail("canvas_mask_missing");
  try {
    const auto canvas = io::read_fits_pixels_float(canvas_path);
    const int h = static_cast<int>(canvas.rows()), w = static_cast<int>(canvas.cols());
    Matrix2Df n_eff;
    const auto native = dir / "artifacts/effective_support_native.fits";
    if (fs::exists(native, ec)) {
      n_eff = io::read_fits_pixels_float(native);
    } else {
      reconstruction::ForwardDrizzleV2RunPlan plan;
      std::string error;
      if (!reconstruction::load_forward_drizzle_v2_published_plan(
              dir / "artifacts/forward_drizzle_v2", plan, error))
        return fail("v2_store_unavailable: " + error);
      const auto values =
          reconstruction::extract_forward_drizzle_v2_effective_support(
              dir / "artifacts/forward_drizzle_v2", plan);
      n_eff.resize(plan.native_height, plan.native_width);
      for (int y = 0; y < plan.native_height; ++y)
        for (int x = 0; x < plan.native_width; ++x)
          n_eff(y, x) = values[static_cast<size_t>(y) * plan.native_width + x];
    }
    if (n_eff.rows() != h || n_eff.cols() != w) return fail("shape_mismatch");
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x)
      if (!(canvas(y, x) > 0.0f) || !std::isfinite(n_eff(y, x)) || n_eff(y, x) < 0.0f)
        n_eff(y, x) = 0.0f;
    core::AtomicOutput target(out);
    io::write_fits_float(target.path(), n_eff, io::FitsHeader{});
    target.commit();
    return out;
  } catch (const std::exception &e) {
    return fail(std::string("derivation_failed: ") + e.what());
  }
}

void write_forward_downstream_inputs(const fs::path &dir,
    const registration::RegistrationSamplingPlan &sampling,
    const config::ReconstructionDrizzleConfig &drizzle,
    core::EventEmitter *emitter, const std::string &run_id, std::ostream *log) {
  const bool mono = sampling.color_mode == ColorMode::MONO;
  if (drizzle.output_scale < 1 || drizzle.internal_scale < drizzle.output_scale ||
      drizzle.internal_scale % drizzle.output_scale != 0)
    throw std::runtime_error("FORWARD_OUTPUT_SCALE: internal_scale must be a positive multiple of output_scale");
  const auto normalization_path = dir / "artifacts/normalization.json";
  const auto normalization = core::json::parse(core::read_text(normalization_path));
  auto median = [&](const std::string &key, bool positive) {
    const auto &values = normalization.at(key);
    if (!values.is_array() || values.empty())
      throw std::runtime_error("FORWARD_OUTPUT_NORMALIZATION_MISSING: " + key);
    std::vector<float> finite;
    for (const auto &j : values) {
      if (!j.is_number()) continue;
      const float v = j.get<float>();
      if (std::isfinite(v) && (!positive || v > 0)) finite.push_back(v);
    }
    if (finite.empty()) throw std::runtime_error("FORWARD_OUTPUT_NORMALIZATION_INVALID: " + key);
    return core::median_of(finite);
  };
  const int w = sampling.canvas_width_native * drizzle.output_scale;
  const int h = sampling.canvas_height_native * drizzle.output_scale;
  const size_t pixels = static_cast<size_t>(w) * h;
  auto output_budget = drizzle;
  output_budget.internal_scale = drizzle.output_scale;
  output_budget.chunk_rows = h;
  // Full output RGB/L, mask conversion, and downstream input serialization.
  // Fail before reading image planes if this working set does not fit.
  reconstruction::plan_drizzle_memory_autogrow(
      sampling, output_budget, 128, 0, true, [](const std::string &msg) {
        std::cout << "[FORWARD_OUTPUT][warn] " << msg << std::endl;
      });
  const auto outputs = dir / "outputs";
  const std::vector<std::string> channels = mono
      ? std::vector<std::string>{"L"} : std::vector<std::string>{"R", "G", "B"};
  std::vector<Matrix2Df> planes;
  std::vector<uint8_t> support(pixels, 1), analysis(pixels, 0);
  core::json inputs = core::json::object();
  for (const auto &c : channels) {
    const auto path = outputs / ("reconstructed_" + c + ".fit");
    auto plane = io::read_fits_pixels_float(path);
    if (plane.rows() != h || plane.cols() != w)
      throw std::runtime_error("FORWARD_OUTPUT_SHAPE");
    std::string key = mono ? "mono" : core::to_lower(c);
    const float scale = median("P_" + key, true);
    const float background = median("B_" + key, false);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
      const size_t i = static_cast<size_t>(y) * w + x;
      if (!std::isfinite(plane(y,x))) support[i] = 0;
      else {
        plane(y,x) = plane(y,x) * scale + background;
        if (!std::isfinite(plane(y,x)))
          throw std::runtime_error("FORWARD_OUTPUT_PHOTOMETRY_OVERFLOW");
      }
    }
    inputs[c] = {{"bytes",fs::file_size(path)}, {"scale",scale}, {"background",background}};
    planes.push_back(std::move(plane));
  }
  const auto mask_path = dir / "artifacts/sampling_geometry_analysis_common_mask.fits";
  auto mask = io::read_fits_pixels_float(mask_path);
  const int ratio = drizzle.internal_scale / drizzle.output_scale;
  if (ratio < 1 || mask.rows() != h * ratio || mask.cols() != w * ratio)
    throw std::runtime_error("FORWARD_OUTPUT_MASK_SHAPE");
  // P0.2/P0.3: `geom_ok` is the geometric-coverage check alone (unchanged from
  // before); `analysis[i]`/common_overlap_mask.fits keeps its existing
  // support-AND-geometry meaning bit-identically. The new count below is
  // purely additive diagnostics -- distinguishing "never geometrically
  // covered" (geom_ok false) from "clipped away after full coverage"
  // (geom_ok true but support[i] false), which canvas_mask alone conflates.
  size_t geometric_but_unsupported = 0, geometric_covered = 0;
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
    const size_t i = static_cast<size_t>(y) * w + x;
    bool geom_ok = true;
    for (int dy = 0; dy < ratio; ++dy) for (int dx = 0; dx < ratio; ++dx)
      geom_ok = geom_ok && std::isfinite(mask(y*ratio+dy,x*ratio+dx)) &&
                mask(y*ratio+dy,x*ratio+dx) > 0;
    analysis[i] = support[i] && geom_ok;
    if (geom_ok) {
      ++geometric_covered;
      if (!support[i]) ++geometric_but_unsupported;
    }
    if (!support[i]) for (auto &plane : planes) plane(y,x) = 0;
  }
  const double geometric_but_unsupported_fraction =
      geometric_covered > 0
          ? static_cast<double>(geometric_but_unsupported) / static_cast<double>(geometric_covered)
          : 0.0;
  // Warn, do not fail: a nontrivial fraction here is expected on thin R/B
  // CFA channels at low frame counts, where a geometrically covered pixel can
  // receive no positive-weight source sample (the kernel leaves only such
  // no-source-support pixels unsupported) -- this is visibility, not a gate.
  if (emitter && geometric_but_unsupported_fraction > 0.01 && log) {
    emitter->warning(run_id,
        "FORWARD_OUTPUT_GEOMETRIC_COVERAGE_LOST: " +
            std::to_string(geometric_but_unsupported) + "/" +
            std::to_string(geometric_covered) + " geometrically covered pixels (" +
            std::to_string(geometric_but_unsupported_fraction * 100.0) +
            "%) were zeroed by post-clip support loss, not missing geometry -- "
            "see forward_downstream_inputs.json:geometric_but_unsupported_fraction",
        *log);
  }
  io::FitsHeader header;
  // Copy only pointing/instrument metadata, never a source-frame WCS onto a
  // transformed canvas. Astrometry solves the actual output geometry below.
  const auto provenance = core::json::parse(core::read_text(dir / "artifacts/run_provenance.json"));
  if (provenance.at("input_manifest").contains("entries") &&
      !provenance.at("input_manifest").at("entries").empty()) {
    // Only pointing/instrument hints are copied. On a resume the original
    // lights may have been moved or deleted; that must not fail the run,
    // astrometry then solves without the hints.
    const std::string source_path =
        provenance.at("input_manifest").at("entries").at(0).at("path").get<std::string>();
    std::optional<io::FitsHeader> source;
    try {
      source = io::read_fits_header(source_path);
    } catch (const std::exception &e) {
      const std::string msg = "FORWARD_OUTPUT_SOURCE_HEADER_UNAVAILABLE: " + source_path +
                              " (" + e.what() + "); output written without pointing metadata";
      if (emitter && log) emitter->warning(run_id, msg, *log);
      else std::cout << "[FORWARD_OUTPUT][warn] " << msg << std::endl;
    }
    if (source) {
      for (const auto *key : {"RA", "DEC", "OBJCTRA", "OBJCTDEC", "OBJECT", "INSTRUME", "TELESCOP"}) {
        if (auto v = source->get_string(key)) header.set(key,*v);
        else if (auto v = source->get_double(key)) header.set(key,*v);
      }
      for (const auto *key : {"FOCALLEN", "XPIXSZ", "YPIXSZ"})
        if (auto v = source->get_double(key)) header.set(key,*v);
    }
  }
  header.set("FDSPACE",std::string("RESTORED_LINEAR"));
  header.set("FDSCALE",drizzle.output_scale);
  header.set("FDNORM",std::to_string(fs::file_size(normalization_path)));  // T1: size, no SHA
  core::AtomicOutput generation(dir / "artifacts/forward_downstream_inputs");
  fs::create_directories(generation.path());
  const auto stage = generation.path();
  Matrix2Df luma = mono ? planes[0] :
      (0.25f * planes[0] + 0.5f * planes[1] + 0.25f * planes[2]).eval();
  io::write_fits_float(stage / "stacked.fits",luma,header);
  if (!mono) {
    io::write_fits_rgb(stage / "stacked_rgb.fits",planes[0],planes[1],planes[2],header);
    // Byte-identical to stacked_rgb.fits: copy instead of encoding it twice.
    fs::copy_file(stage / "stacked_rgb.fits",stage / "stacked_rgb_solve.fits");
  }
  io::write_fits_mask_rows(stage / "canvas_mask.fits",support,h,w,header);
  // Plan part 2 (§2.2.1): the effective sample count of the stack, 0 outside
  // the canvas. MULTIBAND writes it on the native raster; it matches the
  // output only at output_scale 1 (the v2 store refuses any other).
  bool effective_support_written = false;
  {
    const auto native = dir / "artifacts/effective_support_native.fits";
    std::error_code ec;
    if (drizzle.output_scale == 1 && fs::exists(native, ec)) {
      auto n_eff = io::read_fits_pixels_float(native);
      if (n_eff.rows() != h || n_eff.cols() != w)
        throw std::runtime_error("FORWARD_OUTPUT_EFFECTIVE_SUPPORT_SHAPE");
      for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (!support[i] || !std::isfinite(n_eff(y,x)) || n_eff(y,x) < 0.0f) n_eff(y,x) = 0.0f;
      }
      io::write_fits_float(stage / "effective_support.fits",n_eff,header);
      effective_support_written = true;
    }
  }
  io::write_fits_mask_rows(stage / "common_overlap_mask.fits",analysis,h,w,header);
  core::json files=core::json::object();
  std::vector<fs::path> staged;
  for (const auto &entry : fs::directory_iterator(stage)) staged.push_back(entry.path());
  std::sort(staged.begin(),staged.end());
  for (const auto &path : staged) {
    files[path.filename().string()]=fs::file_size(path);
    // Same run directory, so a rename moves the finished file without a
    // second copy; the staging generation removes itself on scope exit.
    core::AtomicOutput target(outputs / path.filename());
    fs::rename(path,target.path());
    target.commit();
  }
  core::write_text_atomic(dir / "artifacts/forward_downstream_inputs.json",
      core::json({{"version",2},{"normalization_bytes",fs::file_size(normalization_path)},
        {"source_profiles",inputs},{"files",files},{"width",w},{"height",h},
        {"crop_x",0},{"crop_y",0},{"photometry_applied_once",true},
        {"geometric_but_unsupported_pixels",geometric_but_unsupported},
        {"geometric_covered_pixels",geometric_covered},
        {"geometric_but_unsupported_fraction",geometric_but_unsupported_fraction},
        {"effective_support",effective_support_written}}).dump(2));
}
}
