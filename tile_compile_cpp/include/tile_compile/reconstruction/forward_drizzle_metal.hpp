#pragma once

// Metal backend for Apple Silicon (docs/metal_backend_plan_2026-12-22_de.md).
// Device probe, the affine SAMPLING_GEOMETRY coverage gather (not yet called by
// SAMPLING_GEOMETRY) and the FORWARD_DRIZZLE v2 band kernel.
//
// Numerics: Metal has no fp64. Results are float32 and agree with the CPU
// reference within a tolerance, NOT bit for bit like the CUDA path.
//
// Builds without TILE_COMPILE_WITH_METAL get stubs that report "unavailable".
//
// Which ForwardDrizzleV2Kernel entry points a Metal kernel has to provide
// (plan M1; derived from make_forward_drizzle_v2 production provider and the
// driver's piece sink):
//
//   entry point                      production use                 Metal
//   accumulate_frame_affine_samples  every affine frame             required
//   accumulate_frame_cached_leaves   every local-warp frame (the    required
//                                    geometry cache is mandatory)
//   skip_frame                       frame misses the band          required
//   end_pilot                        full-frame pilot               required
//   finalize                         once per band                  required
//   accumulate_frame_local_window    never                          refuse
//   begin/accumulate/finish affine   never                          refuse
//   accumulate_frame(_local/_window) never                          refuse
//
// "refuse" = return false; the driver then restarts the phase on the CPU. As
// the production provider never produces those pieces, no run depends on it.

#include "tile_compile/reconstruction/forward_drizzle_v2_cpu.hpp"

#include <memory>
#include <string>

namespace tile_compile::reconstruction {

/// True when this build has Metal and a device with a usable pipeline exists.
bool forward_drizzle_metal_runtime_available();

/// Device name, empty when unavailable.
std::string forward_drizzle_metal_device_name();

/// Metal twin of forward_drizzle_cuda_affine_coverage_gather (same arguments
/// and channel-major `out_b` layout). Returns false when the caller must use
/// the CPU path. Thread-safe (calls are serialized internally).
bool forward_drizzle_metal_affine_coverage_gather(
    const double affine6[6], const double inverse6[6], int internal_scale,
    double half, int target_x_begin, int target_y_begin, int target_cols,
    int target_rows, int source_w, int source_h, int bayer_pattern,
    int cfa_origin_x, int cfa_origin_y, bool mono, double *out_b);

// FORWARD_DRIZZLE v2 band kernel on the Apple GPU: scatter, fold, pilot barrier
// and finalize, with the semantics of ForwardDrizzleV2CpuKernel in float32.
// Affine scatter is deterministic (colour classes); cached local-warp leaves
// use atomic adds, so their sums depend on the GPU's execution order.
// The entry points the production provider never uses return false (table
// above). Without Metal every call returns false.
class ForwardDrizzleV2MetalKernel final : public ForwardDrizzleV2Kernel {
 public:
  ForwardDrizzleV2MetalKernel();
  ~ForwardDrizzleV2MetalKernel() override;
  ForwardDrizzleV2MetalKernel(const ForwardDrizzleV2MetalKernel &) = delete;
  ForwardDrizzleV2MetalKernel &operator=(const ForwardDrizzleV2MetalKernel &) =
      delete;

  bool reserve(int native_cols, int native_rows, int source_w, int source_h,
               const ForwardDrizzleV2KernelConfig &cfg) override;
  bool begin_band(int native_rows,
                  const ForwardDrizzleV2KernelConfig &cfg) override;
  bool accumulate_frame_cached_leaves(
      const double affine6[6], const ForwardDrizzleV2SourceWindow &window,
      const float *source, const float *sigma2_or_null,
      const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
      const ForwardDrizzleV2CachedLeaf *leaves, std::size_t leaf_count,
      std::uint64_t unique_source_samples, std::uint64_t frame_order,
      const ForwardDrizzleV2FrameQuality *quality_or_null = nullptr,
      const ForwardDrizzleV2FrameMeta *meta_or_null = nullptr) override;
  bool accumulate_frame_affine_samples(
      const double affine6[6], const ForwardDrizzleV2SourceSample *samples,
      std::size_t sample_count, bool sigma2_present,
      const ForwardDrizzleV2AlignedQuality *quality_or_null,
      std::uint64_t frame_order,
      const ForwardDrizzleV2FrameMeta *meta_or_null = nullptr) override;
  bool skip_frame(std::uint64_t frame_order,
                  const ForwardDrizzleV2FrameMeta *meta_or_null =
                      nullptr) override;
  bool end_pilot() override;
  bool finalize(ForwardDrizzleV2PixelResult *results,
                ForwardDrizzleV2ProfileResult *profiles_or_null,
                std::uint64_t *dense_overlap_count) override;
  const ForwardDrizzleV2PrototypeStats &stats() const override;
  bool device_backend() const override { return true; }
  std::string last_device_error() const override;

  // Not offered on Metal.
  bool accumulate_frame(const double[6], const float *, const float *,
                        std::uint64_t, const ForwardDrizzleV2FrameQuality *,
                        const ForwardDrizzleV2FrameMeta *) override {
    return false;
  }
  bool accumulate_frame_local(const double[6],
                              const ForwardDrizzleV2LocalWarp &, const float *,
                              const float *, std::uint64_t,
                              const ForwardDrizzleV2FrameQuality *,
                              const ForwardDrizzleV2FrameMeta *) override {
    return false;
  }
  bool accumulate_frame_window(
      const double[6], const ForwardDrizzleV2SourceWindow &, const float *,
      const float *, const ForwardDrizzleV2Sigma2FrameModel *, std::uint64_t,
      const ForwardDrizzleV2FrameQuality *,
      const ForwardDrizzleV2FrameMeta *) override {
    return false;
  }
  bool accumulate_frame_local_window(
      const double[6], const ForwardDrizzleV2LocalWarp &,
      const ForwardDrizzleV2SourceWindow &, const float *, const float *,
      const ForwardDrizzleV2Sigma2FrameModel *, std::uint64_t,
      const ForwardDrizzleV2FrameQuality *,
      const ForwardDrizzleV2FrameMeta *) override {
    return false;
  }
  bool begin_affine_frame(std::uint64_t,
                          const ForwardDrizzleV2FrameMeta *) override {
    return false;
  }
  bool accumulate_affine_piece(
      const double[6], int, int, const ForwardDrizzleV2SourceWindow &,
      const float *, const float *, const ForwardDrizzleV2Sigma2FrameModel *,
      const ForwardDrizzleV2FrameQuality *) override {
    return false;
  }
  bool finish_affine_frame(std::uint64_t) override { return false; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ForwardDrizzleV2PrototypeStats stats_;
};

}  // namespace tile_compile::reconstruction
