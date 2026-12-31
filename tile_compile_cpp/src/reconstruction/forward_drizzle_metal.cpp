// Stubs for builds without Metal; the real implementation is
// forward_drizzle_metal_device.mm.
#include "tile_compile/reconstruction/forward_drizzle_metal.hpp"

#if !TILE_COMPILE_WITH_METAL

namespace tile_compile::reconstruction {

bool forward_drizzle_metal_runtime_available() { return false; }

std::string forward_drizzle_metal_device_name() { return {}; }

bool forward_drizzle_metal_affine_coverage_gather(
    const double[6], const double[6], int, double, int, int, int, int, int, int,
    int, int, int, bool, double *) {
  return false;
}

struct ForwardDrizzleV2MetalKernel::Impl {};
ForwardDrizzleV2MetalKernel::ForwardDrizzleV2MetalKernel() = default;
ForwardDrizzleV2MetalKernel::~ForwardDrizzleV2MetalKernel() = default;
bool ForwardDrizzleV2MetalKernel::reserve(
    int, int, int, int, const ForwardDrizzleV2KernelConfig &) {
  return false;
}
bool ForwardDrizzleV2MetalKernel::begin_band(
    int, const ForwardDrizzleV2KernelConfig &) {
  return false;
}
bool ForwardDrizzleV2MetalKernel::accumulate_frame_cached_leaves(
    const double[6], const ForwardDrizzleV2SourceWindow &, const float *,
    const float *, const ForwardDrizzleV2Sigma2FrameModel *,
    const ForwardDrizzleV2CachedLeaf *, std::size_t, std::uint64_t,
    std::uint64_t, const ForwardDrizzleV2FrameQuality *,
    const ForwardDrizzleV2FrameMeta *) {
  return false;
}
bool ForwardDrizzleV2MetalKernel::accumulate_frame_affine_samples(
    const double[6], const ForwardDrizzleV2SourceSample *, std::size_t, bool,
    const ForwardDrizzleV2AlignedQuality *, std::uint64_t,
    const ForwardDrizzleV2FrameMeta *) {
  return false;
}
bool ForwardDrizzleV2MetalKernel::skip_frame(
    std::uint64_t, const ForwardDrizzleV2FrameMeta *) {
  return false;
}
bool ForwardDrizzleV2MetalKernel::end_pilot() { return false; }
bool ForwardDrizzleV2MetalKernel::finalize(ForwardDrizzleV2PixelResult *,
                                           ForwardDrizzleV2ProfileResult *,
                                           std::uint64_t *) {
  return false;
}
const ForwardDrizzleV2PrototypeStats &
ForwardDrizzleV2MetalKernel::stats() const {
  return stats_;
}
std::string ForwardDrizzleV2MetalKernel::last_device_error() const {
  return "Metal backend not built";
}

}  // namespace tile_compile::reconstruction

#endif
