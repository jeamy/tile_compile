#include "runner_photometric_scale.hpp"

#include "tile_compile/image/ensemble_photometry.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

namespace tile_compile::runner {

namespace {

using core::json;
namespace fs = std::filesystem;

int photometry_workers(const config::Config &cfg) {
  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  return std::min(std::max(1, cfg.runtime_limits.parallel_workers), hw);
}

// Runs fn(k) for k in [0, n) on `workers` threads; the first exception wins.
template <class Fn>
void parallel_for(size_t n, int workers, Fn &&fn) {
  std::atomic<size_t> next{0};
  std::exception_ptr err;
  std::mutex err_mutex;
  std::atomic<bool> failed{false};
  auto run = [&]() {
    while (!failed.load(std::memory_order_relaxed)) {
      const size_t k = next.fetch_add(1);
      if (k >= n) break;
      try {
        fn(k);
      } catch (...) {
        std::lock_guard<std::mutex> lock(err_mutex);
        if (!err) err = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
  };
  const int nw = static_cast<int>(std::min<size_t>(std::max(1, workers), std::max<size_t>(1, n)));
  if (nw <= 1) {
    run();
  } else {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));
    for (int w = 0; w < nw; ++w) pool.emplace_back(run);
    for (auto &t : pool) t.join();
  }
  if (err) std::rethrow_exception(err);
}

// p90 of the per-frame FWHM (source px) recorded by GLOBAL_METRICS; 8 px when
// the artifact is missing or carries no usable value.
float fwhm_p90(const fs::path &run_dir, const std::vector<size_t> &frames) {
  try {
    const auto j = json::parse(core::read_text(run_dir / "artifacts" / "global_metrics.json"));
    const auto &m = j.at("metrics");
    std::vector<float> v;
    for (size_t i : frames) {
      if (i >= m.size() || !m[i].contains("fwhm") || !m[i]["fwhm"].is_number()) continue;
      const float f = m[i]["fwhm"].get<float>();
      if (std::isfinite(f) && f > 0.0f) v.push_back(f);
    }
    if (v.empty()) return 8.0f;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (v.size() * 9) / 10)];
  } catch (...) {
    return 8.0f;
  }
}

WarpMatrix inverse_affine(const WarpMatrix &a) {
  const float det = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
  if (!(std::fabs(det) > 1e-12f)) throw std::runtime_error("PHOTOMETRIC_SCALE_SINGULAR_WARP");
  WarpMatrix inv;
  inv(0, 0) = a(1, 1) / det;
  inv(0, 1) = -a(0, 1) / det;
  inv(1, 0) = -a(1, 0) / det;
  inv(1, 1) = a(0, 0) / det;
  inv(0, 2) = -(inv(0, 0) * a(0, 2) + inv(0, 1) * a(1, 2));
  inv(1, 2) = -(inv(1, 0) * a(0, 2) + inv(1, 1) * a(1, 2));
  return inv;
}

}  // namespace

json apply_ensemble_photometric_scale(const std::string &run_id, const config::Config &cfg,
                                      const fs::path &run_dir,
                                      const registration::RegistrationSamplingPlan &sampling,
                                      RunnerFrameCache &cache, core::EventEmitter &emitter,
                                      std::ostream &log) {
  const auto artifact_path = run_dir / "artifacts" / "photometric_scale.json";
  const auto normalization_path = run_dir / "artifacts" / "normalization.json";
  json summary;
  if (cfg.normalization.photometric_scale != "ensemble_star_flux") {
    std::error_code ec;
    fs::remove(artifact_path, ec);
    summary["photometric_scale"] = cfg.normalization.photometric_scale;
    return summary;
  }

  const bool osc = sampling.color_mode == ColorMode::OSC;
  const auto layout = osc ? image::PhotometryChannelLayout::osc(
                                bayer_pattern_to_string(sampling.bayer_pattern))
                          : image::PhotometryChannelLayout::mono();
  const int nch = layout.channels;
  static const char *kOscNames[3] = {"r", "g", "b"};
  auto channel_key = [&](int c) { return osc ? std::string(kOscNames[c]) : std::string("mono"); };

  // Registered frames in index order (the order of acquisition).
  std::vector<size_t> plan_pos;
  for (size_t k = 0; k < sampling.frames.size(); ++k)
    if (sampling.frames[k].valid) plan_pos.push_back(k);
  std::sort(plan_pos.begin(), plan_pos.end(), [&](size_t a, size_t b) {
    return sampling.frames[a].source_index < sampling.frames[b].source_index;
  });
  std::vector<size_t> src_idx;
  for (size_t k : plan_pos) src_idx.push_back(sampling.frames[k].source_index);

  json artifact = {{"schema_version", 1},
                   {"method", "ensemble_star_flux"},
                   {"base", "exposure_ratio"},
                   {"channels", json::array()}};
  for (int c = 0; c < nch; ++c) artifact["channels"].push_back(channel_key(c));
  auto give_up = [&](const std::string &reason) {
    artifact["status"] = "not_applied";
    artifact["reason"] = reason;
    core::write_text_atomic(artifact_path, artifact.dump(2));
    emitter.warning(run_id,
                    "photometric_scale: ensemble_star_flux not applied (" + reason +
                        "); the exposure ratio stays the photometric scale",
                    log);
    summary["photometric_scale"] = "exposure_ratio_fallback";
    summary["photometric_scale_reason"] = reason;
    return summary;
  };
  if (src_idx.size() < 3) return give_up("fewer_than_3_registered_frames");

  // Star set: the registration reference, else the middle registered frame.
  size_t ref_pos = plan_pos[plan_pos.size() / 2];
  for (size_t k : plan_pos)
    if (sampling.frames[k].provenance == "reference") { ref_pos = k; break; }
  const auto &ref_frame = sampling.frames[ref_pos];

  image::EnsemblePhotometryParams params;
  const float fwhm = fwhm_p90(run_dir, src_idx);
  params.aperture_radius_px = std::clamp(1.8f * fwhm, 8.0f, 40.0f);
  params.annulus_inner_px = params.aperture_radius_px + 4.0f;
  params.annulus_outer_px =
      params.annulus_inner_px + std::max(8.0f, 0.5f * params.aperture_radius_px);

  std::vector<image::CanvasStar> stars;
  {
    Matrix2Df ref = cache.load_normalized(ref_frame.source_index);
    cache.release_normalized_mapping(ref_frame.source_index);
    if (ref.size() == 0) return give_up("reference_frame_unreadable");
    stars = image::detect_photometry_stars(ref, params);
    const WarpMatrix to_canvas = ref_frame.source_to_canvas_affine_valid
                                     ? ref_frame.source_to_canvas
                                     : inverse_affine(ref_frame.canvas_to_source);
    for (auto &s : stars) {
      const double x = s.x, y = s.y;
      s.x = to_canvas(0, 0) * x + to_canvas(0, 1) * y + to_canvas(0, 2);
      s.y = to_canvas(1, 0) * x + to_canvas(1, 1) * y + to_canvas(1, 2);
    }
  }
  artifact["reference_frame"] = ref_frame.source_index;
  artifact["fwhm_p90_px"] = fwhm;
  artifact["aperture_radius_px"] = params.aperture_radius_px;
  artifact["annulus_px"] = {params.annulus_inner_px, params.annulus_outer_px};
  artifact["stars_detected"] = stars.size();
  if (static_cast<int>(stars.size()) < params.min_stars_total)
    return give_up("too_few_reference_stars");

  // Measurement pass: flux[channel][frame][star].
  const size_t nf = src_idx.size();
  std::vector<std::vector<std::vector<float>>> flux(
      static_cast<size_t>(nch), std::vector<std::vector<float>>(nf));
  const int workers = photometry_workers(cfg);
  std::atomic<size_t> done{0};
  std::mutex progress_mutex;
  parallel_for(nf, workers, [&](size_t k) {
    const auto &fr = sampling.frames[plan_pos[k]];
    Matrix2Df img = cache.load_normalized(fr.source_index);
    cache.release_normalized_mapping(fr.source_index);
    if (img.size() == 0)
      throw std::runtime_error("PHOTOMETRIC_SCALE_FRAME_UNREADABLE: " +
                               std::to_string(fr.source_index));
    const auto f = image::measure_aperture_fluxes(img, fr.canvas_to_source, stars, layout, params);
    for (int c = 0; c < nch; ++c) {
      auto &row = flux[static_cast<size_t>(c)][k];
      row.resize(stars.size());
      for (size_t s = 0; s < stars.size(); ++s) row[s] = f[s][static_cast<size_t>(c)];
    }
    const size_t d = done.fetch_add(1) + 1;
    if (d % 16 == 0 || d == nf) {
      std::lock_guard<std::mutex> lock(progress_mutex);
      emitter.phase_progress(run_id, Phase::NORMALIZED_CACHE,
                             0.5f * static_cast<float>(d) / static_cast<float>(nf),
                             "photometric_scale measure " + std::to_string(d) + "/" +
                                 std::to_string(nf),
                             log);
    }
  });

  std::vector<std::vector<float>> scale(static_cast<size_t>(nch));
  std::vector<image::EnsembleChannelSolution> sol(static_cast<size_t>(nch));
  json ch_stats = json::object();
  for (int c = 0; c < nch; ++c) {
    const size_t ci = static_cast<size_t>(c);
    sol[ci] = image::solve_ensemble_scales(flux[ci], params);
    if (!sol[ci].ok) return give_up(channel_key(c) + ":" + sol[ci].reason);
    scale[ci] = sol[ci].scale;
    const int filled = image::fill_unmeasured_scales(scale[ci]);
    std::vector<float> sorted = scale[ci];
    std::sort(sorted.begin(), sorted.end());
    ch_stats[channel_key(c)] = {{"stars_in_fit", sol[ci].stars_in_fit},
                                {"measured_frames", sol[ci].measured_frames},
                                {"filled_from_neighbour", filled},
                                {"scale_min", sorted.front()},
                                {"scale_p10", sorted[sorted.size() / 10]},
                                {"scale_p90", sorted[(sorted.size() * 9) / 10]},
                                {"scale_max", sorted.back()}};
  }

  cache.forget_unscaled();
  // Rescale pass: the cache holds (x - B) / P; it becomes (x - B) / (P * s).
  done = 0;
  parallel_for(nf, workers, [&](size_t k) {
    const size_t fi = sampling.frames[plan_pos[k]].source_index;
    float inv[3] = {1.0f, 1.0f, 1.0f};
    bool unit = true;
    for (int c = 0; c < nch; ++c) {
      const float s = scale[static_cast<size_t>(c)][k];
      inv[c] = 1.0f / s;
      unit = unit && s == 1.0f;
    }
    if (!unit) {
      Matrix2Df img = cache.load_normalized(fi);
      cache.release_normalized_mapping(fi);
      for (int y = 0; y < img.rows(); ++y)
        for (int x = 0; x < img.cols(); ++x)
          img(y, x) *= inv[layout.channel_of(y, x)];
      cache.store_normalized(fi, img);
    }
    const size_t d = done.fetch_add(1) + 1;
    if (d % 16 == 0 || d == nf) {
      std::lock_guard<std::mutex> lock(progress_mutex);
      emitter.phase_progress(run_id, Phase::NORMALIZED_CACHE,
                             0.5f + 0.5f * static_cast<float>(d) / static_cast<float>(nf),
                             "photometric_scale apply " + std::to_string(d) + "/" +
                                 std::to_string(nf),
                             log);
    }
  });

  // P_* of normalization.json follow the cache.
  auto norm = json::parse(core::read_text(normalization_path));
  for (int c = 0; c < nch; ++c) {
    auto &arr = norm.at("P_" + channel_key(c));
    for (size_t k = 0; k < nf; ++k) {
      const size_t fi = src_idx[k];
      if (fi < arr.size() && arr[fi].is_number())
        arr[fi] = arr[fi].get<float>() * scale[static_cast<size_t>(c)][k];
    }
  }
  norm["photometric_scale_base"] = norm.value("photometric_scale_method", std::string());
  norm["photometric_scale_method"] = "ensemble_star_flux";
  core::write_text_atomic(normalization_path, norm.dump(2));

  json frames = json::array();
  for (size_t k = 0; k < nf; ++k) {
    json fj = {{"frame_index", src_idx[k]}};
    for (int c = 0; c < nch; ++c) {
      const size_t ci = static_cast<size_t>(c);
      fj["scale_" + channel_key(c)] = scale[ci][k];
      fj["stars_" + channel_key(c)] = sol[ci].stars_used_per_frame[k];
      if (std::isfinite(sol[ci].residual[k])) fj["residual_" + channel_key(c)] = sol[ci].residual[k];
      if (!std::isfinite(sol[ci].scale[k])) fj["filled_" + channel_key(c)] = true;
    }
    frames.push_back(std::move(fj));
  }
  artifact["status"] = "applied";
  artifact["channel_stats"] = ch_stats;
  artifact["frames"] = std::move(frames);
  core::write_text_atomic(artifact_path, artifact.dump(2));

  std::cout << "[NORMALIZED_CACHE] photometric_scale ensemble_star_flux: " << stars.size()
            << " stars, " << nf << " frames" << std::endl;
  summary["photometric_scale"] = "ensemble_star_flux";
  summary["photometric_stars"] = stars.size();
  summary["photometric_channels"] = ch_stats;
  return summary;
}

}  // namespace tile_compile::runner
