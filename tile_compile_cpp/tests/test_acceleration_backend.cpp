#if __has_include(<catch2/catch_test_macros.hpp>)
#include "../apps/runner_shared.hpp"
#include "../apps/runner_phase_registration.hpp"
#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/acceleration.hpp"
#include "tile_compile/io/fits_io.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <chrono>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <thread>
#include <fstream>
#include <limits>
#include <unistd.h>

TEST_CASE("runtime_limits_acceleration_backend_parses_and_validates") {
  YAML::Node node = YAML::Load(R"(
data:
  frames_min: 1
  color_mode: MONO
runtime_limits:
  acceleration_backend: auto
)");

  auto cfg = tile_compile::config::Config::from_yaml(node);
  REQUIRE(cfg.runtime_limits.acceleration_backend == "auto");
  REQUIRE_NOTHROW(cfg.validate());
}

TEST_CASE("runtime_limits_acceleration_backend_accepts_opencl_alias") {
  YAML::Node node = YAML::Load(R"(
data:
  frames_min: 1
  color_mode: MONO
runtime_limits:
  acceleration_backend: opencl
)");

  auto cfg = tile_compile::config::Config::from_yaml(node);
  REQUIRE(cfg.runtime_limits.acceleration_backend == "opencl");
  REQUIRE_NOTHROW(cfg.validate());
}

TEST_CASE("runtime_limits_acceleration_backend_rejects_invalid_value") {
  YAML::Node node = YAML::Load(R"(
data:
  frames_min: 1
  color_mode: MONO
runtime_limits:
  acceleration_backend: vulkan
)");

  auto cfg = tile_compile::config::Config::from_yaml(node);
  REQUIRE_THROWS(cfg.validate());
}

TEST_CASE("runtime_limits_thresholds_parse_and_validate") {
  YAML::Node node = YAML::Load(R"(
data:
  frames_min: 1
  color_mode: MONO
runtime_limits:
  hard_abort_hours: 3.5
)");

  auto cfg = tile_compile::config::Config::from_yaml(node);
  REQUIRE(cfg.runtime_limits.hard_abort_hours == Catch::Approx(3.5f));
  REQUIRE_NOTHROW(cfg.validate());
}

TEST_CASE("runtime_limits_thresholds_reject_non_positive_values") {
  YAML::Node node = YAML::Load(R"(
data:
  frames_min: 1
  color_mode: MONO
runtime_limits:
  hard_abort_hours: -1.0
)");

  auto cfg = tile_compile::config::Config::from_yaml(node);
  REQUIRE_THROWS(cfg.validate());
}

TEST_CASE("acceleration_backend_selection_keeps_cpu_requests") {
  const auto selection = tile_compile::core::select_acceleration_backend(
      "cpu", tile_compile::core::AccelerationPhase::prewarp);

  REQUIRE(selection.request_honored);
  REQUIRE(tile_compile::core::acceleration_backend_name(selection.requested) ==
          "cpu");
  REQUIRE(tile_compile::core::acceleration_backend_name(selection.selected) ==
          "cpu");
  REQUIRE_FALSE(selection.using_gpu);
}

TEST_CASE("acceleration_backend_selection_auto_chooses_supported_backend") {
  const auto selection = tile_compile::core::select_acceleration_backend(
      "auto", tile_compile::core::AccelerationPhase::forward_drizzle);

  REQUIRE(selection.requested_name == "auto");
  REQUIRE(selection.auto_requested);
  REQUIRE(selection.request_honored);
  if (selection.tile_compile_with_cuda) {
    REQUIRE(tile_compile::core::acceleration_backend_name(selection.selected) ==
            "cuda");
    REQUIRE(selection.using_gpu);
  } else {
    REQUIRE(tile_compile::core::acceleration_backend_name(selection.selected) ==
            "cpu");
    REQUIRE_FALSE(selection.using_gpu);
  }
}

TEST_CASE("acceleration_backend_metal_is_selected_only_on_request") {
  tile_compile::core::AccelerationBackend backend =
      tile_compile::core::AccelerationBackend::cpu;
  REQUIRE(tile_compile::core::parse_acceleration_backend("metal", backend));
  REQUIRE(tile_compile::core::acceleration_backend_name(backend) == "metal");

  const auto selection = tile_compile::core::select_acceleration_backend(
      "metal", tile_compile::core::AccelerationPhase::forward_drizzle);
  if (selection.tile_compile_with_metal) {
    REQUIRE(selection.request_honored);
    REQUIRE(selection.using_gpu);
    REQUIRE(selection.selected == tile_compile::core::AccelerationBackend::metal);
  } else {
    REQUIRE_FALSE(selection.request_honored);
    REQUIRE(selection.fallback_reason == "metal_backend_not_built");
  }
  const auto automatic = tile_compile::core::select_acceleration_backend(
      "auto", tile_compile::core::AccelerationPhase::forward_drizzle);
  REQUIRE(automatic.selected != tile_compile::core::AccelerationBackend::metal);
}

TEST_CASE("acceleration_backend_selection_parses_opencl_requests") {
  tile_compile::core::AccelerationBackend backend =
      tile_compile::core::AccelerationBackend::cpu;
  REQUIRE(tile_compile::core::parse_acceleration_backend("opencl", backend));
  REQUIRE(tile_compile::core::acceleration_backend_name(backend) ==
          "opencv_opencl");

  const auto selection = tile_compile::core::select_acceleration_backend(
      "opencl", tile_compile::core::AccelerationPhase::prewarp);
  REQUIRE(selection.requested_name == "opencl");
  REQUIRE(tile_compile::core::acceleration_backend_name(selection.requested) ==
          "opencv_opencl");
  if (selection.opencv_opencl_headers && selection.opencv_opencl_runtime) {
    REQUIRE(selection.request_honored);
    REQUIRE(tile_compile::core::acceleration_backend_name(selection.selected) ==
            "opencv_opencl");
    REQUIRE(selection.using_gpu);
  } else {
    REQUIRE_FALSE(selection.request_honored);
    REQUIRE(tile_compile::core::acceleration_backend_name(selection.selected) ==
            "cpu");
    REQUIRE_FALSE(selection.fallback_reason.empty());
    REQUIRE_FALSE(selection.using_gpu);
  }
}

TEST_CASE("acceleration_selection_json_includes_opencl_capabilities") {
  const auto selection = tile_compile::core::select_acceleration_backend(
      "auto", tile_compile::core::AccelerationPhase::prewarp);
  const auto json =
      tile_compile::core::acceleration_selection_to_json(selection);

  REQUIRE(json.find("opencv_cuda_headers") != json.end());
  REQUIRE(json.find("opencv_cuda_runtime") != json.end());
  REQUIRE(json.find("opencv_opencl_headers") != json.end());
  REQUIRE(json.find("opencv_opencl_runtime") != json.end());
}

TEST_CASE("acceleration_context_keeps_run_scoped_cpu_selection") {
  tile_compile::core::AccelerationContext context("cpu");
  for (const auto phase : {
           tile_compile::core::AccelerationPhase::prewarp,
           tile_compile::core::AccelerationPhase::forward_drizzle}) {
    const auto selection = context.selection_for(phase);
    REQUIRE(selection.request_honored);
    REQUIRE(selection.selected ==
            tile_compile::core::AccelerationBackend::cpu);
    REQUIRE_FALSE(selection.using_gpu);
  }
  const auto artifact = context.to_json();
  REQUIRE(artifact["requested_backend"] == "cpu");
  REQUIRE(artifact["phases"].contains("PREWARP"));
  REQUIRE(artifact["phases"].contains("FORWARD_DRIZZLE"));
}

TEST_CASE("acceleration_context_selects_supported_forward_drizzle_backend") {
  tile_compile::core::AccelerationContext context("opencv_cuda");
  const auto selection =
      context.selection_for(tile_compile::core::AccelerationPhase::forward_drizzle);
  const bool cuda_available = selection.opencv_cuda_headers &&
                              selection.opencv_cuda_runtime;
  if (cuda_available) {
    REQUIRE(selection.selected ==
            tile_compile::core::AccelerationBackend::opencv_cuda);
    REQUIRE(selection.using_gpu);
    REQUIRE(selection.request_honored);
    REQUIRE(selection.fallback_reason.empty());
  } else {
    REQUIRE(selection.selected == tile_compile::core::AccelerationBackend::cpu);
    REQUIRE_FALSE(selection.using_gpu);
    REQUIRE_FALSE(selection.request_honored);
    REQUIRE_FALSE(selection.fallback_reason.empty());
  }
}

TEST_CASE("worker_cuda_streams_match_selected_cuda_backend") {
  tile_compile::core::AccelerationContext context("auto");
  const auto selection =
      context.selection_for(tile_compile::core::AccelerationPhase::forward_drizzle);
  const bool use_cuda =
      selection.selected == tile_compile::core::AccelerationBackend::opencv_cuda;
  tile_compile::core::WorkerCudaStreams streams(use_cuda, 3);
  if (use_cuda) {
    REQUIRE(streams.size() == 3);
    REQUIRE(streams.get(0) != nullptr);
    REQUIRE(streams.get(1) != nullptr);
    REQUIRE(streams.get(0) != streams.get(1));
  } else {
    REQUIRE(streams.size() == 0);
    REQUIRE(streams.get(0) == nullptr);
  }
}

TEST_CASE("device_batch_descriptors_report_expected_sizes") {
  const auto frame_batch =
      tile_compile::core::make_device_frame_batch(5, 10, 12, 3);
  REQUIRE(frame_batch.batch_size == 5);
  REQUIRE(frame_batch.frame.rows == 10);
  REQUIRE(frame_batch.frame.cols == 12);
  REQUIRE(frame_batch.frame.channels == 3);
  REQUIRE(frame_batch.frame.bytes ==
          static_cast<size_t>(10 * 12 * 3 * sizeof(float)));
  REQUIRE(frame_batch.total_bytes ==
          static_cast<size_t>(5 * 10 * 12 * 3 * sizeof(float)));

  std::vector<tile_compile::Tile> tiles = {
      {0, 0, 32, 32, 0, 0},
      {16, 16, 32, 24, 0, 1},
  };
  const auto tile_batch = tile_compile::core::make_device_tile_batch(tiles, 3);
  REQUIRE(tile_batch.batch_size == tiles.size());
  REQUIRE(tile_batch.channels == 3);
  REQUIRE(tile_batch.max_tile_width == 32);
  REQUIRE(tile_batch.max_tile_height == 32);
  REQUIRE(tile_batch.total_pixels == static_cast<size_t>(32 * 32 + 32 * 24));
  REQUIRE(tile_batch.total_bytes ==
          static_cast<size_t>((32 * 32 + 32 * 24) * 3 * sizeof(float)));
}

TEST_CASE("warp_affine_frame_preserves_support_for_negative_samples") {
  tile_compile::core::AccelerationSelection selection;
  selection.phase = tile_compile::core::AccelerationPhase::prewarp;
  selection.requested = tile_compile::core::AccelerationBackend::cpu;
  selection.selected = tile_compile::core::AccelerationBackend::cpu;
  selection.requested_name = "cpu";

  tile_compile::core::AccelerationOps ops(selection);
  tile_compile::Matrix2Df frame(2, 2);
  frame << -1.0f, -2.0f, -3.0f, -4.0f;

  tile_compile::WarpMatrix warp = tile_compile::WarpMatrix::Identity();
  tile_compile::Matrix2Df warped;
  std::vector<uint8_t> valid_mask;
  bool has_data = false;

  REQUIRE(ops.warp_affine_frame(frame, warp, tile_compile::ColorMode::MONO, 2,
                                2, 0, 0, warped, &valid_mask, &has_data));
  REQUIRE(has_data);
  REQUIRE(valid_mask == std::vector<uint8_t>({1u, 1u, 1u, 1u}));
  REQUIRE(warped(0, 0) == Catch::Approx(-1.0f));
  REQUIRE(warped(1, 1) == Catch::Approx(-4.0f));
}

TEST_CASE("warp_affine_frame_marks_expanded_canvas_outside_support_nonfinite") {
  tile_compile::core::AccelerationSelection selection;
  selection.phase = tile_compile::core::AccelerationPhase::prewarp;
  selection.requested = tile_compile::core::AccelerationBackend::cpu;
  selection.selected = tile_compile::core::AccelerationBackend::cpu;
  selection.requested_name = "cpu";

  tile_compile::core::AccelerationOps ops(selection);
  tile_compile::Matrix2Df frame(2, 2);
  frame << 0.0f, -2.0f, 3.0f, 4.0f;

  tile_compile::WarpMatrix warp = tile_compile::WarpMatrix::Identity();
  tile_compile::Matrix2Df warped;
  std::vector<uint8_t> valid_mask;
  bool has_data = false;

  REQUIRE(ops.warp_affine_frame(frame, warp, tile_compile::ColorMode::MONO, 4,
                                5, 2, 1, warped, &valid_mask, &has_data));
  REQUIRE(has_data);
  REQUIRE(warped.rows() == 4);
  REQUIRE(warped.cols() == 5);
  REQUIRE(std::isfinite(warped(1, 2)));
  REQUIRE(warped(1, 2) == Catch::Approx(0.0f));
  REQUIRE(warped(1, 3) == Catch::Approx(-2.0f));
  REQUIRE_FALSE(std::isfinite(warped(0, 0)));
  REQUIRE_FALSE(std::isfinite(warped(3, 4)));

  std::vector<uint8_t> derived;
  derived.reserve(static_cast<size_t>(warped.size()));
  for (int i = 0; i < warped.size(); ++i)
    derived.push_back(std::isfinite(warped.data()[i]) ? 1u : 0u);
  REQUIRE(derived == valid_mask);
  REQUIRE(std::count(derived.begin(), derived.end(), uint8_t{1}) == 4);
}

TEST_CASE("warp_affine_frame_mask_matches_non_identity_warp_support") {
  tile_compile::core::AccelerationSelection selection;
  selection.phase = tile_compile::core::AccelerationPhase::prewarp;
  selection.requested = tile_compile::core::AccelerationBackend::cpu;
  selection.selected = tile_compile::core::AccelerationBackend::cpu;
  selection.requested_name = "cpu";

  tile_compile::core::AccelerationOps ops(selection);
  tile_compile::Matrix2Df frame = tile_compile::Matrix2Df::Constant(3, 3, 7.0f);
  frame(1, 1) = 0.0f;
  tile_compile::WarpMatrix warp = tile_compile::WarpMatrix::Identity();
  warp(0, 2) = 1.0f;
  warp(1, 2) = -1.0f;

  tile_compile::Matrix2Df warped;
  std::vector<uint8_t> valid_mask;
  bool has_data = false;
  REQUIRE(ops.warp_affine_frame(frame, warp, tile_compile::ColorMode::MONO, 5,
                                5, 0, 0, warped, &valid_mask, &has_data));
  REQUIRE(has_data);

  std::vector<uint8_t> derived;
  derived.reserve(static_cast<size_t>(warped.size()));
  for (int i = 0; i < warped.size(); ++i)
    derived.push_back(std::isfinite(warped.data()[i]) ? 1u : 0u);
  REQUIRE(derived == valid_mask);
  REQUIRE(std::count(derived.begin(), derived.end(), uint8_t{1}) == 6);
  REQUIRE(std::count_if(warped.data(), warped.data() + warped.size(),
                        [](float v) { return !std::isfinite(v); }) == 19);
}

// The OpenCV-CUDA prewarp wrappers reuse per-thread device buffers. Reuse
// must never leak state between calls: warping frame A, then a frame of a
// different size, then A again must reproduce A's result bit for bit, for
// the MONO wrapper and the 4-plane CFA wrapper, with and without a stream.
TEST_CASE("opencv_cuda prewarp buffer reuse is stateless across calls") {
  tile_compile::core::AccelerationContext context("opencv_cuda");
  const auto selection =
      context.selection_for(tile_compile::core::AccelerationPhase::prewarp);
  if (selection.selected != tile_compile::core::AccelerationBackend::opencv_cuda)
    return;  // no OpenCV-CUDA device: nothing to exercise
  tile_compile::core::AccelerationOps ops(selection);
  auto make = [](int rows, int cols, float phase) {
    tile_compile::Matrix2Df m(rows, cols);
    for (int y = 0; y < rows; ++y)
      for (int x = 0; x < cols; ++x)
        m(y, x) = std::sin(0.37f * x + phase) * std::cos(0.23f * y) + 0.01f * x;
    return m;
  };
  tile_compile::WarpMatrix warp;
  warp << 0.998f, -0.052f, 1.3f, 0.052f, 0.998f, -0.7f;
  tile_compile::core::WorkerCudaStreams streams(true, 1);
  for (auto mode : {tile_compile::ColorMode::MONO, tile_compile::ColorMode::OSC})
    for (cv::cuda::Stream *stream : {static_cast<cv::cuda::Stream *>(nullptr),
                                     streams.get(0)}) {
      CAPTURE(mode == tile_compile::ColorMode::OSC, stream != nullptr);
      const auto a = make(40, 48, 0.0f);
      const auto b = make(64, 72, 1.0f);
      tile_compile::Matrix2Df r1, rb, r2;
      REQUIRE(ops.warp_affine_frame(a, warp, mode, 40, 48, 0, 0, r1, nullptr,
                                    nullptr, stream));
      REQUIRE(ops.warp_affine_frame(b, warp, mode, 64, 72, 0, 0, rb, nullptr,
                                    nullptr, stream));
      REQUIRE(ops.warp_affine_frame(a, warp, mode, 40, 48, 0, 0, r2, nullptr,
                                    nullptr, stream));
      REQUIRE(r1.rows() == r2.rows());
      REQUIRE(r1.cols() == r2.cols());
      REQUIRE(std::memcmp(r1.data(), r2.data(),
                          static_cast<size_t>(r1.size()) * sizeof(float)) == 0);
    }
}

TEST_CASE("parallel_for_indices rethrows a worker exception on the caller", "[runner][parallel]") {
  std::atomic<int> ran{0};
  std::string message;
  try {
    tile_compile::runner::parallel_for_indices(64, 4, [&](size_t i) {
      ++ran;
      if (i == 5) throw std::runtime_error("frame 5 failed");
    });
  } catch (const std::runtime_error &e) {
    message = e.what();
  }
  REQUIRE(message == "frame 5 failed");
  REQUIRE(ran.load() >= 1);
  REQUIRE(ran.load() <= 64);

  std::vector<int> seen(32, 0);
  tile_compile::runner::parallel_for_indices(seen.size(), 4, [&](size_t i) { seen[i] = 1; });
  REQUIRE(std::count(seen.begin(), seen.end(), 1) == 32);
}
TEST_CASE("DiskCacheFrameStore reports a failed write instead of dropping the frame", "[runner][disk-cache]") {
  const auto dir = std::filesystem::temp_directory_path() /
                   ("tc-disk-cache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  {
    tile_compile::runner::DiskCacheFrameStore cache(dir, 2, 4, 5);
    tile_compile::Matrix2Df frame = tile_compile::Matrix2Df::Constant(4, 5, 3.5f);
    cache.store(0, frame);
    REQUIRE(cache.has_data(0));
    REQUIRE(cache.load(0).isApprox(frame));
    cache.clear_mappings();
    std::filesystem::remove_all(dir);  // the cache directory vanishes (or the disk fails)
    std::string message;
    try {
      cache.store(1, frame);
    } catch (const std::runtime_error &e) {
      message = e.what();
    }
    REQUIRE(message.rfind("DISK_CACHE_WRITE_FAILED: frame 1", 0) == 0);
    REQUIRE_FALSE(cache.has_data(1));
  }
  std::filesystem::remove_all(dir);
}

#else
int tile_compile_tests_acceleration_backend_stub() { return 0; }

#endif

TEST_CASE("header_exposure_seconds reads the first positive exposure key", "[runner][exposure]") {
  using tile_compile::io::FitsHeader;
  using tile_compile::runner::header_exposure_seconds;
  {
    FitsHeader h;  // a FITS string value with blanks around the number
    h.set("EXPTIME", std::string("  30  "));
    REQUIRE(header_exposure_seconds(h) == 30.0);
  }
  {
    FitsHeader h;  // zero is no exposure: the next key counts
    h.set("EXPTIME", 0.0);
    h.set("EXPOSURE", 10.0);
    REQUIRE(header_exposure_seconds(h) == 10.0);
  }
  {
    FitsHeader h;
    h.set("DURATION", 120);
    REQUIRE(header_exposure_seconds(h) == 120.0);
  }
  {
    FitsHeader h;
    h.set("EXPTIME", std::string("n/a"));
    REQUIRE_FALSE(header_exposure_seconds(h).has_value());
    REQUIRE_FALSE(header_exposure_seconds(FitsHeader{}).has_value());
  }
}

TEST_CASE("model-predicted frames above the residual limit are left out", "[runner][registration]") {
  using tile_compile::runner::drop_model_predicted_frame;
  REQUIRE_FALSE(drop_model_predicted_frame(true, 0.10f, 0.7f));  // close to the stars
  REQUIRE_FALSE(drop_model_predicted_frame(true, 0.70f, 0.7f));  // at the limit
  REQUIRE(drop_model_predicted_frame(true, 1.89f, 0.7f));        // ic434: ~3.8 px full-res
  REQUIRE(drop_model_predicted_frame(false, 0.0f, 0.7f));        // not measurable
  REQUIRE_FALSE(drop_model_predicted_frame(false, 0.0f, 0.0f));  // check disabled
  REQUIRE_FALSE(drop_model_predicted_frame(true, 5.0f, 0.0f));
}

TEST_CASE("calibration frames are discovered and averaged in double, NaN-aware",
          "[calibration]") {
  namespace fs = std::filesystem;
  namespace io = tile_compile::io;
  const fs::path dir = fs::temp_directory_path() /
                       ("tc_calib_avg_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  io::FitsHeader hdr;
  tile_compile::Matrix2Df a(2, 3), b(2, 3);
  a << 1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(), 6.0f, 0.5f,
      std::numeric_limits<float>::quiet_NaN();
  b << 3.0f, 2.0f, 5.0f, 1.0f, 0.25f, std::numeric_limits<float>::quiet_NaN();
  io::write_fits_float(dir / "b.fits", b, hdr);
  io::write_fits_float(dir / "a.fit", a, hdr);
  std::ofstream(dir / "notes.txt") << "x";

  const auto frames =
      tile_compile::runner::discover_calibration_frames(dir, "*.fit;*.fits,*.txt");
  REQUIRE(frames.size() == 2);
  REQUIRE(frames[0].filename() == "a.fit");
  REQUIRE(frames[1].filename() == "b.fits");

  tile_compile::Matrix2Df mean;
  std::string error;
  REQUIRE(tile_compile::runner::average_calibration_frames(frames, 2, 3, mean, error));
  REQUIRE(mean(0, 0) == 2.0f);
  REQUIRE(mean(0, 1) == 2.0f);
  REQUIRE(mean(0, 2) == 5.0f);           // the NaN sample is skipped
  REQUIRE(mean(1, 0) == 3.5f);
  REQUIRE(mean(1, 1) == 0.375f);
  REQUIRE(mean(1, 2) == 0.0f);           // no finite sample

  REQUIRE_FALSE(tile_compile::runner::average_calibration_frames(frames, 3, 3, mean, error));
  REQUIRE(error.find("dimension mismatch") != std::string::npos);
  REQUIRE_FALSE(tile_compile::runner::average_calibration_frames({}, 2, 3, mean, error));
  fs::remove_all(dir);
}
