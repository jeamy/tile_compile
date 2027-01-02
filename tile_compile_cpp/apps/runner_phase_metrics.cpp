#include "runner_phase_metrics.hpp"
#include "runner_shared.hpp"

#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/cfa_processing.hpp"
#include "tile_compile/image/processing.hpp"
#include "tile_compile/io/fits_io.hpp"
#include "tile_compile/metrics/metrics.hpp"

#include <algorithm>
#include <atomic>

#include <cmath>
#include <iostream>
#include <limits>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <thread>
#include <vector>

namespace tile_compile::runner {

namespace core = tile_compile::core;
namespace image = tile_compile::image;
namespace io = tile_compile::io;
namespace metrics = tile_compile::metrics;

namespace {

/// Pilot frames of the static defect map, read from the calibrated inputs.
class FitsPilotFrameSource : public image::PilotFrameSource {
public:
  FitsPilotFrameSource(const std::vector<std::filesystem::path> &frames,
                       std::vector<size_t> indices)
      : frames_(frames), indices_(std::move(indices)) {
    const auto [w, h, naxis] = io::get_fits_dimensions(frames_[indices_.front()]);
    (void)naxis;
    width_ = w;
    height_ = h;
  }
  size_t count() const override { return indices_.size(); }
  int width() const override { return width_; }
  int height() const override { return height_; }
  Matrix2Df read(size_t k) override {
    return io::read_fits_pixels_float(frames_[indices_[k]]);
  }
  Matrix2Df read_rows(size_t k, int row0, int rows) override {
    return io::read_fits_rows_float(frames_[indices_[k]], row0, rows);
  }
  size_t frame_index(size_t k) const override { return indices_[k]; }

private:
  const std::vector<std::filesystem::path> &frames_;
  std::vector<size_t> indices_;
  int width_ = 0;
  int height_ = 0;
};

void append_bytes(std::string &out, const void *p, size_t n) {
  out.append(static_cast<const char *>(p), n);
}

/// artifacts/static_defect_map.json and .bin (sorted y, x, type, z_score;
/// little-endian int32, int32, int8, float32 after an 8-byte tag and a uint32
/// count).
void write_static_defect_artifacts(const std::filesystem::path &run_dir,
                                   const config::StaticDefectMapConfig &cfg,
                                   const image::StaticDefectMapResult &r,
                                   const std::vector<size_t> &pilots) {
  const auto dir = run_dir / "artifacts";
  std::filesystem::create_directories(dir);
  const auto &st = r.stats;
  core::json transforms = core::json::array();
  for (const auto &t : r.transforms)
    transforms.push_back({{"frame_index", t.frame_index},
                          {"theta_deg", t.theta * 180.0 / CV_PI},
                          {"tx", t.tx},
                          {"ty", t.ty},
                          {"valid_tiles", t.valid_tiles},
                          {"inlier_tiles", t.inlier_tiles},
                          {"model", t.rigid ? "rigid" : "translation"},
                          {"anchor_pilot", t.anchor_pilot},
                          {"measured", t.measured}});
  core::json sigma_med = core::json::array(), med = core::json::array();
  for (int g = 0; g < st.parities; ++g) {
    sigma_med.push_back(st.sigma_med[static_cast<size_t>(g)]);
    med.push_back(st.med_zmed[static_cast<size_t>(g)]);
  }
  core::json j = {
      {"schema_version", 1},
      {"status", st.status},
      {"reason", st.reason},
      {"pilot_frames", st.pilot_frames},
      {"pilot_frame_indices", pilots},
      {"proxy_step", st.proxy_step},
      {"stripe_rows", st.stripe_rows},
      {"stripes", st.stripes},
      {"transforms", transforms},
      {"d_min_px", st.d_min},
      {"d_max_px", st.d_max},
      {"zone_fraction",
       {{"rest", st.rest_zone_fraction},
        {"transition", st.transition_zone_fraction},
        {"moving", st.moving_zone_fraction}}},
      {"sigma_med", sigma_med},
      {"median_z_med", med},
      {"candidates", st.candidates},
      {"rejected",
       {{"rest_zone", st.rest_zone_rejected},
        {"isolation", st.isolation_rejected},
        {"dust", st.dust_rejected},
        {"presence", st.presence_rejected}}},
      {"hot", st.hot},
      {"cold", st.cold},
      {"config",
       {{"sigma_threshold", cfg.sigma_threshold},
        {"min_presence_fraction", cfg.min_presence_fraction},
        {"isolation_ratio_min", cfg.isolation_ratio_min},
        {"isolation_ratio_slow_drift", cfg.isolation_ratio_slow_drift},
        {"min_drift_px", cfg.min_drift_px},
        {"min_frames", cfg.min_frames},
        {"max_probe_frames", cfg.max_probe_frames},
        {"max_defect_fraction", cfg.max_defect_fraction},
        {"max_defect_density", cfg.max_defect_density},
        {"correct_cold", cfg.correct_cold}}}};
  if (!r.hash.empty()) j["defect_map_hash"] = r.hash;
  std::string bin("TCSDM1\0\0", 8);
  const uint32_t n = static_cast<uint32_t>(r.pixels.size());
  append_bytes(bin, &n, sizeof(n));
  for (const auto &p : r.pixels) {
    append_bytes(bin, &p.y, sizeof(p.y));
    append_bytes(bin, &p.x, sizeof(p.x));
    append_bytes(bin, &p.type, sizeof(p.type));
    append_bytes(bin, &p.z_score, sizeof(p.z_score));
  }
  core::write_text_atomic(dir / "static_defect_map.bin", bin);
  core::write_text_atomic(dir / "static_defect_map.json", j.dump(2));
}

}  // namespace

/// @brief Runs phase channel split normalization global metrics.
/// @details Part of the channel metadata, normalization, and global-metrics phase implementation; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool run_phase_channel_split_normalization_global_metrics(
    const std::string &run_id, const config::Config &cfg,
    const std::vector<std::filesystem::path> &frames,
    const std::filesystem::path &run_dir, ColorMode detected_mode,
    const std::string &detected_bayer_str, core::EventEmitter &emitter,
    std::ostream &log_file, PhaseMetricsContext &out, bool from_normalization) {
  // Phase 1: CHANNEL_SPLIT (metadata-only; actual split happens later)
  if (!from_normalization) emitter.phase_start(run_id, Phase::CHANNEL_SPLIT, "CHANNEL_SPLIT", log_file);

  core::json extra;
  if (detected_mode == ColorMode::OSC) {
    extra["mode"] = "OSC";
    extra["channels"] = core::json::array({"R", "G", "B"});
    extra["bayer_pattern"] = detected_bayer_str;
    extra["note"] = "deferred_to_forward_drizzle_cfa";
  } else {
    extra["mode"] = "MONO";
    extra["channels"] = core::json::array({"L"});
  }
  if (!from_normalization)
    emitter.phase_end(run_id, Phase::CHANNEL_SPLIT, "ok", extra, log_file);

  // Phase 2: NORMALIZATION (// Methodik v3 §3)
  emitter.phase_start(run_id, Phase::NORMALIZATION, "NORMALIZATION", log_file);

  if (!cfg.normalization.enabled) {
    emitter.phase_end(
        run_id, Phase::NORMALIZATION, "error",
        {{"error", "NORMALIZATION: disabled but required"}}, log_file);
    emitter.run_end(run_id, false, "error", log_file,
                    {{"message", "NORMALIZATION: disabled but required"}});
    return false;
  }

  const float eps_b = 1.0e-6f;
  out.norm_scales.assign(frames.size(), {});
  auto &norm_scales = out.norm_scales;
  std::vector<float> B_mono(frames.size(), 0.0f);
  std::vector<float> B_r(frames.size(), 0.0f);
  std::vector<float> B_g(frames.size(), 0.0f);
  std::vector<float> B_b(frames.size(), 0.0f);
  std::vector<float> P_mono(frames.size(), 1.0f);
  std::vector<float> P_r(frames.size(), 1.0f);
  std::vector<float> P_g(frames.size(), 1.0f);
  std::vector<float> P_b(frames.size(), 1.0f);
  out.frame_cache.reset();

  std::vector<float> frame_photometric_scale(
      frames.size(), 1.0f);
  std::string photometric_scale_method = "identity_fallback";
  if (!frames.empty()) {
    std::vector<float> exposure_seconds(
        frames.size(), std::numeric_limits<float>::quiet_NaN());
    bool all_exposures_available = true;
    for (size_t i = 0; i < frames.size(); ++i) {
      try {
        const auto header = io::read_fits_header(frames[i]);
        const auto exposure = header_exposure_seconds(header);
        if (!exposure || !std::isfinite(*exposure) || *exposure <= 0.0) {
          all_exposures_available = false;
          break;
        }
        exposure_seconds[i] = static_cast<float>(*exposure);
      } catch (...) {
        all_exposures_available = false;
        break;
      }
    }
    const float ref_exposure =
        exposure_seconds.empty() ? std::numeric_limits<float>::quiet_NaN()
                                 : exposure_seconds.front();
    if (all_exposures_available && std::isfinite(ref_exposure) &&
        ref_exposure > 0.0f) {
      for (size_t i = 0; i < frames.size(); ++i) {
        const float exposure = exposure_seconds[i];
        frame_photometric_scale[i] =
            (std::isfinite(exposure) && exposure > 0.0f)
                ? (exposure / ref_exposure)
                : 1.0f;
      }
      photometric_scale_method = "exposure_ratio";
    }
  }

  if (!frames.empty()) {
    try {
      const auto [cache_width, cache_height, cache_naxis] =
          io::get_fits_dimensions(frames.front());
      (void)cache_naxis;
      if (cache_width > 0 && cache_height > 0) {
        out.frame_cache = std::make_shared<RunnerFrameCache>(
            run_dir / "cache" / "normalized_frames", frames.size(), cache_height,
            cache_width);
      }
    } catch (const std::exception &e) {
      emitter.warning(run_id,
                      std::string("FRAME_CACHE disabled: ") + e.what(),
                      log_file);
    }
  }

  // Static defect map: one pilot scan before any frame is normalized, then
  // an in-memory repair of every frame before background estimation, the
  // normalized-frame cache and the registration proxy.
  out.static_defect_pixels.clear();
  out.defect_map_hash.clear();
  out.static_defect_osc = (detected_mode == ColorMode::OSC);
  {
    const auto &sdm = cfg.stacking.static_defect_map;
    const auto json_path = run_dir / "artifacts" / "static_defect_map.json";
    const auto bin_path = run_dir / "artifacts" / "static_defect_map.bin";
    if (!sdm.enabled) {
      std::error_code ec;
      std::filesystem::remove(json_path, ec);
      std::filesystem::remove(bin_path, ec);
    } else {
      try {
        const auto pilots =
            core::sample_indices(frames.size(), sdm.max_probe_frames);
        image::StaticDefectMapResult result;
        if (detected_mode != ColorMode::OSC && detected_mode != ColorMode::MONO) {
          result.stats.status = "skipped_color_mode";
          result.stats.reason = "only raw CFA (OSC) and MONO frames";
        } else if (pilots.empty()) {
          result.stats.status = "skipped_insufficient_frames";
        } else {
          FitsPilotFrameSource source(frames, pilots);
          const size_t budget =
              static_cast<size_t>(std::max(1, cfg.runtime_limits.memory_budget)) << 20;
          result = image::build_static_defect_map(
              source, sdm, detected_mode == ColorMode::OSC, detected_bayer_str,
              budget);
        }
        write_static_defect_artifacts(run_dir, sdm, result, pilots);
        std::cout << "[NORMALIZATION] static_defect_map: " << result.stats.status
                  << " hot=" << result.stats.hot << " cold=" << result.stats.cold
                  << " candidates=" << result.stats.candidates << std::endl;
        if (result.stats.status == "capped" ||
            result.stats.status == "vetoed_excessive_candidates" ||
            result.stats.status.rfind("skipped", 0) == 0) {
          emitter.warning(run_id,
                          "static_defect_map: " + result.stats.status + " (" +
                              std::to_string(result.stats.candidates) +
                              " candidates) " + result.stats.reason,
                          log_file);
        }
        out.static_defect_pixels = std::move(result.pixels);
        out.defect_map_hash = result.hash;
      } catch (const std::exception &e) {
        const std::string msg =
            std::string("NORMALIZATION: static_defect_map failed: ") + e.what();
        emitter.phase_end(run_id, Phase::NORMALIZATION, "error",
                          {{"error", msg}}, log_file);
        emitter.run_end(run_id, false, "error", log_file, {{"message", msg}});
        return false;
      }
    }
  }
  // stacking.per_frame_cosmetic_correction: a sigma-based hot-pixel
  // correction of every frame, after the static defect map and before
  // normalization, so it reaches the normalized-frame cache and everything
  // read from it (the preprocess runner applies it in its own prewarp).
  const bool per_frame_cosmetic = cfg.stacking.per_frame_cosmetic_correction;
  const float per_frame_cosmetic_sigma =
      cfg.stacking.per_frame_cosmetic_correction_sigma;
  const bool per_frame_cosmetic_cfa = (detected_mode == ColorMode::OSC);
  std::vector<image::CosmeticCorrectionStats> cosmetic_stats(
      per_frame_cosmetic ? frames.size() : 0);
  auto repair_defects = [&](Matrix2Df &img, image::CosmeticCorrectionStats *stats = nullptr) {
    if (!out.static_defect_pixels.empty() && img.size() > 0)
      image::apply_static_defect_map_inplace(img, out.static_defect_pixels,
                                             out.static_defect_osc);
    if (per_frame_cosmetic && img.size() > 0) {
      img = per_frame_cosmetic_cfa
                ? image::cosmetic_correction_cfa(img, per_frame_cosmetic_sigma,
                                                 true, 0, 0, stats)
                : image::cosmetic_correction(img, per_frame_cosmetic_sigma,
                                             true, stats);
    }
  };

  auto load_or_build_normalized = [&](size_t frame_index) -> Matrix2Df {
    if (out.frame_cache && out.frame_cache->has_normalized(frame_index)) {
      return out.frame_cache->load_normalized(frame_index);
    }
    Matrix2Df img = io::read_fits_pixels_float(frames[frame_index]);
    repair_defects(img);
    if (img.size() > 0) {
      image::apply_normalization_inplace(img, norm_scales[frame_index],
                                         detected_mode, detected_bayer_str, 0,
                                         0);
      if (out.frame_cache) {
        out.frame_cache->store_normalized(frame_index, img);
        out.frame_cache->store_registration_proxy(
            frame_index,
            build_registration_proxy(img, detected_mode, detected_bayer_str));
      }
    }
    return img;
  };

  const int normalization_workers = compute_adaptive_worker_count(
      cfg, frames.size(), frames, WorkerParallelProfile::MixedIo);

  std::cout << "[NORMALIZATION] Using " << normalization_workers
            << " parallel workers for " << frames.size() << " frames"
            << std::endl;

  std::atomic<size_t> norm_next{0};
  std::atomic<size_t> norm_done{0};
  std::atomic<bool> norm_failed{false};
  std::mutex norm_error_mutex;
  std::mutex norm_progress_mutex;
  std::string norm_error;

  auto normalization_worker = [&]() {
    std::vector<float> r_samples;
    std::vector<float> g_samples;
    std::vector<float> b_samples;
    std::vector<float> mono_samples;
    std::vector<float> shared_samples;
    auto reset_samples = [](std::vector<float> &samples, size_t reserve_count) {
      samples.clear();
      if (samples.capacity() < reserve_count) {
        samples.reserve(reserve_count);
      }
    };

    while (true) {
      const size_t i = norm_next.fetch_add(1);
      if (i >= frames.size()) {
        break;
      }
      const auto &path = frames[i];
      try {
        Matrix2Df img = io::read_fits_pixels_float(path);
        repair_defects(img, per_frame_cosmetic ? &cosmetic_stats[i] : nullptr);

        image::NormalizationScales s;
        {
          const size_t pixel_count = static_cast<size_t>(img.size());
          cv::Mat coarse_cv(img.rows(), img.cols(), CV_32F, img.data());
          const cv::Mat1b bg_mask =
              metrics::build_background_mask_sigma_clip(coarse_cv, 3.0f, 3);
          const bool median_mode = (cfg.normalization.mode == "median");
          const bool per_channel_norm =
              (detected_mode != ColorMode::OSC) || cfg.normalization.per_channel;
          const float p_frame = (i < frame_photometric_scale.size() &&
                                 std::isfinite(frame_photometric_scale[i]) &&
                                 frame_photometric_scale[i] > 0.0f)
                                    ? frame_photometric_scale[i]
                                    : 1.0f;

          auto estimate_center =
              [&](std::vector<float> &samples,
                  const auto &fallback_fill) -> float {
            if (median_mode) {
              if (samples.empty()) {
                fallback_fill();
              }
              return samples.empty() ? 0.0f : core::median_of(samples);
            }

            float center = samples.empty() ? 0.0f : core::median_of(samples);
            if (!std::isfinite(center)) {
              fallback_fill();
              center = core::estimate_background_sigma_clip(samples);
            }
            return center;
          };

          if (detected_mode == ColorMode::OSC) {
            s.is_osc = true;
            int r_row, r_col, b_row, b_col;
            image::bayer_offsets(detected_bayer_str, r_row, r_col, b_row, b_col);

            reset_samples(r_samples, pixel_count / 4);
            reset_samples(g_samples, pixel_count / 2);
            reset_samples(b_samples, pixel_count / 4);
            // shared_samples is read only without per-channel normalization
            // (analysis 2026-12-08 A3.3); per_channel_norm holds for the run.
            if (!per_channel_norm) reset_samples(shared_samples, pixel_count);

            for (int y = 0; y < img.rows(); ++y) {
              const uint8_t *mrow = bg_mask.ptr<uint8_t>(y);
              const int py = y & 1;
              for (int x = 0; x < img.cols(); ++x) {
                const float v = img(y, x);
                if (!std::isfinite(v)) {
                  continue;
                }
                const bool use_sample = median_mode || (mrow[x] != 0);
                if (!use_sample) {
                  continue;
                }
                const int px = x & 1;
                if (!per_channel_norm) shared_samples.push_back(v);
                if (py == r_row && px == r_col) {
                  r_samples.push_back(v);
                } else if (py == b_row && px == b_col) {
                  b_samples.push_back(v);
                } else {
                  g_samples.push_back(v);
                }
              }
            }

            auto refill_shared = [&]() {
              reset_samples(shared_samples, pixel_count);
              for (Eigen::Index k = 0; k < img.size(); ++k) {
                const float v = img.data()[k];
                if (std::isfinite(v)) {
                  shared_samples.push_back(v);
                }
              }
            };
            auto refill_r = [&]() {
              reset_samples(r_samples, pixel_count / 4);
              for (int y = 0; y < img.rows(); ++y) {
                const int py = y & 1;
                for (int x = 0; x < img.cols(); ++x) {
                  const int px = x & 1;
                  if (py == r_row && px == r_col && std::isfinite(img(y, x))) {
                    r_samples.push_back(img(y, x));
                  }
                }
              }
            };
            auto refill_g = [&]() {
              reset_samples(g_samples, pixel_count / 2);
              for (int y = 0; y < img.rows(); ++y) {
                const int py = y & 1;
                for (int x = 0; x < img.cols(); ++x) {
                  const int px = x & 1;
                  if (!((py == r_row && px == r_col) ||
                        (py == b_row && px == b_col)) &&
                      std::isfinite(img(y, x))) {
                    g_samples.push_back(img(y, x));
                  }
                }
              }
            };
            auto refill_b = [&]() {
              reset_samples(b_samples, pixel_count / 4);
              for (int y = 0; y < img.rows(); ++y) {
                const int py = y & 1;
                for (int x = 0; x < img.cols(); ++x) {
                  const int px = x & 1;
                  if (py == b_row && px == b_col && std::isfinite(img(y, x))) {
                    b_samples.push_back(img(y, x));
                  }
                }
              }
            };

            float br = 0.0f;
            float bg = 0.0f;
            float bb = 0.0f;
            if (per_channel_norm) {
              br = estimate_center(r_samples, refill_r);
              bg = estimate_center(g_samples, refill_g);
              bb = estimate_center(b_samples, refill_b);
            } else {
              const float shared_center =
                  estimate_center(shared_samples, refill_shared);
              br = shared_center;
              bg = shared_center;
              bb = shared_center;
            }

            if (!std::isfinite(br) || !std::isfinite(bg) || !std::isfinite(bb)) {
              throw std::runtime_error(
                  "NORMALIZATION: invalid background estimate");
            }

            const float pr = p_frame;
            const float pg = p_frame;
            const float pb = p_frame;

            s.background_r = br;
            s.background_g = bg;
            s.background_b = bb;
            s.scale_r = 1.0f / std::max(pr, eps_b);
            s.scale_g = 1.0f / std::max(pg, eps_b);
            s.scale_b = 1.0f / std::max(pb, eps_b);
            B_r[i] = br;
            B_g[i] = bg;
            B_b[i] = bb;
            P_r[i] = pr;
            P_g[i] = pg;
            P_b[i] = pb;
          } else {
            reset_samples(mono_samples, pixel_count);
            for (int y = 0; y < img.rows(); ++y) {
              const uint8_t *mrow = bg_mask.ptr<uint8_t>(y);
              for (int x = 0; x < img.cols(); ++x) {
                if (mrow[x] != 0)
                  mono_samples.push_back(img(y, x));
              }
            }
            float b = mono_samples.empty() ? 0.0f : core::median_of(mono_samples);
            if (median_mode) {
              if (!std::isfinite(b)) {
                reset_samples(mono_samples, pixel_count);
                for (Eigen::Index k = 0; k < img.size(); ++k) {
                  const float v = img.data()[k];
                  if (std::isfinite(v)) {
                    mono_samples.push_back(v);
                  }
                }
                b = mono_samples.empty() ? 0.0f : core::median_of(mono_samples);
              }
            } else if (!std::isfinite(b)) {
              reset_samples(mono_samples, pixel_count);
              for (Eigen::Index k = 0; k < img.size(); ++k) {
                const float v = img.data()[k];
                if (std::isfinite(v)) {
                  mono_samples.push_back(v);
                }
              }
              b = core::estimate_background_sigma_clip(mono_samples);
            }
            if (!std::isfinite(b)) {
              throw std::runtime_error(
                  "NORMALIZATION: invalid background estimate");
            }
            const float p = p_frame;
            s.background_mono = b;
            s.scale_mono = 1.0f / std::max(p, eps_b);
            B_mono[i] = b;
            P_mono[i] = p;
          }
        }
        norm_scales[i] = s;
        if (out.frame_cache && img.size() > 0) {
          image::apply_normalization_inplace(img, s, detected_mode,
                                             detected_bayer_str, 0, 0);
          out.frame_cache->store_normalized(i, img);
          out.frame_cache->store_registration_proxy(
              i, build_registration_proxy(img, detected_mode,
                                          detected_bayer_str));
        }
      } catch (const std::exception &e) {
        norm_failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(norm_error_mutex);
        if (norm_error.empty()) {
          norm_error = e.what();
        }
      } catch (...) {
        norm_failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(norm_error_mutex);
        if (norm_error.empty()) {
          norm_error = "unknown_error";
        }
      }

      const size_t done = norm_done.fetch_add(1) + 1;
      if (done % 2 == 0 || done == frames.size()) {
        const float progress =
            frames.empty() ? 1.0f
                           : static_cast<float>(done) /
                                 static_cast<float>(frames.size());
        std::lock_guard<std::mutex> lock(norm_progress_mutex);
        emitter.phase_progress(run_id, Phase::NORMALIZATION, progress,
                               "normalize " + std::to_string(done) + "/" +
                                   std::to_string(frames.size()) +
                                   " workers=" +
                                   std::to_string(normalization_workers),
                               log_file);
      }
    }
  };

  {
    ScopedOpenCvThreadLimit cv_thread_limit(normalization_workers);
    if (normalization_workers > 1) {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(normalization_workers));
      for (int w = 0; w < normalization_workers; ++w) {
        workers.emplace_back(normalization_worker);
      }
      for (auto &worker : workers) {
        if (worker.joinable()) {
          worker.join();
        }
      }
    } else {
      normalization_worker();
    }
  }

  if (norm_failed.load(std::memory_order_relaxed)) {
    emitter.phase_end(run_id, Phase::NORMALIZATION, "error",
                      {{"error", norm_error.empty() ? "unknown_error"
                                                     : norm_error}},
                      log_file);
    emitter.run_end(run_id, false, "error", log_file,
                    {{"message", std::string("Error during NORMALIZATION: ") + (norm_error.empty() ? "unknown_error" : norm_error)}});
    std::cerr << "Error during NORMALIZATION: "
              << (norm_error.empty() ? "unknown_error" : norm_error)
              << std::endl;
    return false;
  }

  {
    core::json artifact;
    artifact["mode"] = (detected_mode == ColorMode::OSC) ? "OSC" : "MONO";
    artifact["bayer_pattern"] = detected_bayer_str;
    artifact["normalization_mode"] = cfg.normalization.mode;
    artifact["normalization_per_channel"] = cfg.normalization.per_channel;
    artifact["B_mono"] = core::json::array();
    artifact["B_r"] = core::json::array();
    artifact["B_g"] = core::json::array();
    artifact["B_b"] = core::json::array();
    artifact["P_mono"] = core::json::array();
    artifact["P_r"] = core::json::array();
    artifact["P_g"] = core::json::array();
    artifact["P_b"] = core::json::array();
    artifact["photometric_scale_method"] = photometric_scale_method;
    for (size_t i = 0; i < frames.size(); ++i) {
      artifact["B_mono"].push_back(B_mono[i]);
      artifact["B_r"].push_back(B_r[i]);
      artifact["B_g"].push_back(B_g[i]);
      artifact["B_b"].push_back(B_b[i]);
      artifact["P_mono"].push_back(P_mono[i]);
      artifact["P_r"].push_back(P_r[i]);
      artifact["P_g"].push_back(P_g[i]);
      artifact["P_b"].push_back(P_b[i]);
    }
    core::write_text_atomic(run_dir / "artifacts" / "normalization.json",
                     artifact.dump(2));
  }

  out.output_pedestal = 0.0f;
  out.output_scale_mono = core::median_finite_positive(P_mono, 1.0f);
  out.output_scale_r = core::median_finite_positive(P_r, 1.0f);
  out.output_scale_g = core::median_finite_positive(P_g, 1.0f);
  out.output_scale_b = core::median_finite_positive(P_b, 1.0f);
  out.output_bg_mono = core::median_finite(B_mono, 0.0f);
  out.output_bg_r = core::median_finite(B_r, 0.0f);
  out.output_bg_g = core::median_finite(B_g, 0.0f);
  out.output_bg_b = core::median_finite(B_b, 0.0f);

  emitter.phase_end(run_id, Phase::NORMALIZATION, "ok",
                    {
                        {"num_frames", static_cast<int>(frames.size())},
                        {"normalization_mode", cfg.normalization.mode},
                        {"normalization_per_channel",
                         cfg.normalization.per_channel},
                        {"photometric_scale_method", photometric_scale_method},
                    },
                    log_file);

  // Phase 3: GLOBAL_METRICS
  // The metrics are still needed for downstream BGE validation and the
  // registration weight penalty, but the phase is not exposed as a pipeline
  // stage in the single-method pipeline, so no phase events are emitted.
  out.frame_metrics.assign(frames.size(), {});
  auto &frame_metrics = out.frame_metrics;
  std::vector<metrics::FrameStarMetrics> frame_star_metrics;
  frame_star_metrics.resize(frames.size());
  int ref_star_count = 0;
  const int global_metrics_workers = compute_adaptive_worker_count(
      cfg, frames.size(), frames, WorkerParallelProfile::MixedIo);

  std::cout << "[GLOBAL_METRICS] Using " << global_metrics_workers
            << " parallel workers for " << frames.size() << " frames"
            << std::endl;

  std::atomic<size_t> gm_next{0};
  std::atomic<size_t> gm_done{0};
  std::atomic<bool> gm_failed{false};
  std::mutex gm_error_mutex;
  std::mutex gm_log_mutex;
  std::string gm_error;

  auto global_metrics_worker = [&]() {
    while (true) {
      const size_t i = gm_next.fetch_add(1);
      if (i >= frames.size()) {
        break;
      }
      try {
        Matrix2Df img = load_or_build_normalized(i);
        if (img.size() <= 0) {
          {
            std::lock_guard<std::mutex> lock(gm_log_mutex);
            emitter.warning(run_id,
                            "GLOBAL_METRICS: empty frame for " +
                                frames[i].filename().string(),
                            log_file);
          }
          FrameMetrics m;
          m.background = 0.0f;
          m.noise = 0.0f;
          m.gradient_energy = 0.0f;
          m.sky_gradient = 0.0f;
          m.quality_score = 1.0f;
          frame_metrics[i] = m;
          frame_star_metrics[i] = metrics::FrameStarMetrics{};
        } else {
          FrameMetrics m = metrics::calculate_frame_metrics(img);
          // Methodik v3: for the global background metric B_f, use the raw
          // (pre-normalization) background estimate from the normalization
          // stage.
          if (detected_mode == ColorMode::OSC) {
            const float b_raw = image::rgb_to_luma(B_r[i], B_g[i], B_b[i]);
            if (std::isfinite(b_raw))
              m.background = b_raw;
          } else {
            const float b_raw = B_mono[i];
            if (std::isfinite(b_raw))
              m.background = b_raw;
          }
          frame_metrics[i] = m;
          frame_star_metrics[i] = metrics::measure_frame_stars(img, 0);
        }
      } catch (const std::exception &e) {
        gm_failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(gm_error_mutex);
        if (gm_error.empty()) {
          gm_error = e.what();
        }
      } catch (...) {
        gm_failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(gm_error_mutex);
        if (gm_error.empty()) {
          gm_error = "unknown_error";
        }
      }

      gm_done.fetch_add(1);
    }
  };

  {
    ScopedOpenCvThreadLimit cv_thread_limit(global_metrics_workers);
    if (global_metrics_workers > 1) {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(global_metrics_workers));
      for (int w = 0; w < global_metrics_workers; ++w) {
        workers.emplace_back(global_metrics_worker);
      }
      for (auto &worker : workers) {
        if (worker.joinable()) {
          worker.join();
        }
      }
    } else {
      global_metrics_worker();
    }
  }

  if (gm_failed.load(std::memory_order_relaxed)) {
    emitter.run_end(run_id, false, "error", log_file,
                    {{"message", std::string("Error during GLOBAL_METRICS: ") + (gm_error.empty() ? "unknown_error" : gm_error)}});
    std::cerr << "Error during GLOBAL_METRICS: "
              << (gm_error.empty() ? "unknown_error" : gm_error) << std::endl;
    return false;
  }

  // Determine reference star count (max) and recompute wFWHM
  for (const auto &sm : frame_star_metrics) {
    if (sm.star_count > ref_star_count)
      ref_star_count = sm.star_count;
  }
  if (ref_star_count > 0) {
    for (auto &sm : frame_star_metrics) {
      if (sm.star_count > 0 && sm.fwhm > 0) {
        sm.wfwhm = sm.fwhm * static_cast<float>(ref_star_count) /
                   static_cast<float>(sm.star_count);
      }
    }
  }

  out.frame_star_metrics = frame_star_metrics;
  out.global_weights = metrics::calculate_global_weights_with_stars(
      frame_metrics, frame_star_metrics, cfg.global_metrics.weights.background,
      cfg.global_metrics.weights.noise, cfg.global_metrics.weights.gradient,
      cfg.global_metrics.weights.fwhm, cfg.global_metrics.weights.roundness,
      cfg.global_metrics.weights.star_count, cfg.global_metrics.clamp[0],
      cfg.global_metrics.clamp[1], cfg.global_metrics.adaptive_weights,
      cfg.global_metrics.weight_exponent_scale);
  auto &global_weights = out.global_weights;

  {
    core::json artifact;
    artifact["metrics"] = core::json::array();
    for (size_t i = 0; i < frame_metrics.size(); ++i) {
      core::json m;
      m["background"] = frame_metrics[i].background;
      m["noise"] = frame_metrics[i].noise;
      m["gradient_energy"] = frame_metrics[i].gradient_energy;
      m["sky_gradient"] = frame_metrics[i].sky_gradient;
      m["quality_score"] = frame_metrics[i].quality_score;
      m["global_weight"] = (i < static_cast<size_t>(global_weights.size()))
                               ? global_weights[static_cast<int>(i)]
                               : 0.0f;
      m["fwhm"] = frame_star_metrics[i].fwhm;
      m["fwhm_x"] = frame_star_metrics[i].fwhm_x;
      m["fwhm_y"] = frame_star_metrics[i].fwhm_y;
      m["roundness"] = frame_star_metrics[i].roundness;
      m["wfwhm"] = frame_star_metrics[i].wfwhm;
      m["star_count"] = frame_star_metrics[i].star_count;
      artifact["metrics"].push_back(m);
    }

    artifact["weights"] = {
        {"background", cfg.global_metrics.weights.background},
        {"noise", cfg.global_metrics.weights.noise},
        {"gradient", cfg.global_metrics.weights.gradient},
        {"fwhm", cfg.global_metrics.weights.fwhm},
        {"roundness", cfg.global_metrics.weights.roundness},
        {"star_count", cfg.global_metrics.weights.star_count}};
    artifact["clamp"] = {cfg.global_metrics.clamp[0],
                          cfg.global_metrics.clamp[1]};
    artifact["adaptive_weights"] = cfg.global_metrics.adaptive_weights;
    artifact["adaptive_weighting_method"] =
        "leave_one_out_positive_correlation_squared";
    artifact["adaptive_weighting_target"] =
        "For each metric, predict the leave-one-out consensus of the other two "
        "higher-is-better normalized signals using static weights renormalized "
        "over the remaining metrics.";
    artifact["adaptive_weighting_tie_break"] =
        "If utilities are degenerate or nearly tied, keep the static weights. "
        "Otherwise clip adaptive weights to [0.1,0.7] and renormalize.";
    core::write_text_atomic(run_dir / "artifacts" / "global_metrics.json",
                     artifact.dump(2));
  }

  if (per_frame_cosmetic) {
    const auto stats_json = [](const image::CosmeticCorrectionStats &s) {
      return core::json{{"examined", s.examined}, {"star_like_hot_candidates", s.star_like_hot_candidates},
          {"lowered", s.lowered}, {"raised", s.raised},
          {"value_removed", s.value_removed}, {"value_added", s.value_added}};
    };
    image::CosmeticCorrectionStats total;
    auto per_frame = core::json::array();
    for (std::size_t i = 0; i < cosmetic_stats.size(); ++i) {
      const auto &s = cosmetic_stats[i];
      auto row = stats_json(s);
      row["frame_index"] = i;
      per_frame.push_back(std::move(row));
      total.examined += s.examined;
      total.star_like_hot_candidates += s.star_like_hot_candidates;
      total.lowered += s.lowered;
      total.raised += s.raised;
      total.value_removed += s.value_removed;
      total.value_added += s.value_added;
    }
    const core::json artifact = {{"schema_version", 1}, {"stage", "normalization_input"},
        {"sigma", per_frame_cosmetic_sigma}, {"cfa", per_frame_cosmetic_cfa},
        {"totals", stats_json(total)}, {"frames", std::move(per_frame)}};
    core::write_text_atomic(run_dir / "artifacts" / "cosmetic_correction.json", artifact.dump(2));
  }

  return true;
}


void load_phase_metrics(const std::filesystem::path &run_dir, size_t n_frames,
                        int height, int width, ColorMode mode,
                        PhaseMetricsContext &out) {
  const auto artifacts = run_dir / "artifacts";
  const auto norm = core::json::parse(core::read_text(artifacts / "normalization.json"));
  const auto metrics_json = core::json::parse(core::read_text(artifacts / "global_metrics.json"));
  const auto &rows = metrics_json.at("metrics");
  // JSON has no word for what isn't finite.
  const auto number = [](const core::json &v) {
    return v.is_number() ? v.get<float>() : std::numeric_limits<float>::quiet_NaN();
  };
  const auto column = [&](const char *name) {
    const auto &values = norm.at(name);
    if (values.size() != n_frames)
      throw std::runtime_error(std::string("RESUME_NORMALIZATION_MISMATCH: ") + name);
    std::vector<float> v;
    for (const auto &value : values) v.push_back(number(value));
    return v;
  };
  if (rows.size() != n_frames)
    throw std::runtime_error("RESUME_NORMALIZATION_MISMATCH: global_metrics.json");
  const auto scale = [](float p) { return 1.0f / std::max(p, 1.0e-6f); };
  out.norm_scales.assign(n_frames, {});
  if (mode == ColorMode::OSC) {
    const auto br = column("B_r"), bg = column("B_g"), bb = column("B_b");
    const auto pr = column("P_r"), pg = column("P_g"), pb = column("P_b");
    for (size_t i = 0; i < n_frames; ++i) {
      auto &s = out.norm_scales[i];
      s.is_osc = true;
      s.background_r = br[i];
      s.background_g = bg[i];
      s.background_b = bb[i];
      s.scale_r = scale(pr[i]);
      s.scale_g = scale(pg[i]);
      s.scale_b = scale(pb[i]);
    }
  } else {
    const auto b = column("B_mono"), p = column("P_mono");
    for (size_t i = 0; i < n_frames; ++i) {
      out.norm_scales[i].background_mono = b[i];
      out.norm_scales[i].scale_mono = scale(p[i]);
    }
  }
  out.frame_metrics.assign(n_frames, {});
  out.global_weights = VectorXf::Zero(static_cast<Eigen::Index>(n_frames));
  for (size_t i = 0; i < n_frames; ++i) {
    const auto &row = rows[i];
    auto &m = out.frame_metrics[i];
    m.background = number(row.at("background"));
    m.noise = number(row.at("noise"));
    m.gradient_energy = number(row.at("gradient_energy"));
    m.sky_gradient = number(row.at("sky_gradient"));
    m.quality_score = number(row.at("quality_score"));
    out.global_weights[static_cast<Eigen::Index>(i)] = number(row.at("global_weight"));
  }
  out.frame_cache = std::make_shared<RunnerFrameCache>(
      run_dir / "cache" / "normalized_frames", n_frames, height, width,
      /*attach_existing=*/true);
  for (size_t i = 0; i < n_frames; ++i)
    if (!out.frame_cache->has_normalized(i))
      throw std::runtime_error("RESUME_NORMALIZED_FRAME_MISSING: " + std::to_string(i));
}

} // namespace tile_compile::runner
