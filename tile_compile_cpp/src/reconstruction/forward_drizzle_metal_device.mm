// Host side of the Metal backend (see forward_drizzle_metal.hpp).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "tile_compile/reconstruction/forward_drizzle_metal.hpp"
#include "forward_drizzle_metal_context.h"
#include "forward_drizzle_metal_shared.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <vector>

namespace tile_compile::reconstruction {

using metal_detail::MetalContext;
using metal_detail::context;

bool forward_drizzle_metal_runtime_available() { return context().ok; }

std::string forward_drizzle_metal_device_name() {
  if (!context().ok) return {};
  @autoreleasepool {
    return context().device.name.UTF8String;
  }
}

bool forward_drizzle_metal_affine_coverage_gather(
    const double affine6[6], const double inverse6[6], int internal_scale,
    double half, int target_x_begin, int target_y_begin, int target_cols,
    int target_rows, int source_w, int source_h, int bayer_pattern,
    int cfa_origin_x, int cfa_origin_y, bool mono, double *out_b) {
  if (!affine6 || !inverse6 || !out_b || internal_scale <= 0 ||
      target_cols <= 0 || target_rows <= 0 || source_w <= 0 || source_h <= 0)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(affine6[i]) || !std::isfinite(inverse6[i])) return false;
  MetalContext &ctx = context();
  if (!ctx.ok) return false;

  const int channels = mono ? 1 : 3;
  const std::size_t cells =
      static_cast<std::size_t>(target_cols) * target_rows;
  if (cells > 500000000u) return false;
  const std::size_t values = cells * channels;

  const double sc = internal_scale;
  TcMetalCoverageParams params{};
  params.fwd[0] = static_cast<float>(affine6[0] * sc);
  params.fwd[1] = static_cast<float>(affine6[1] * sc);
  params.fwd[2] = static_cast<float>(affine6[3] * sc);
  params.fwd[3] = static_cast<float>(affine6[4] * sc);
  params.inv[0] = static_cast<float>(inverse6[0] / sc);
  params.inv[1] = static_cast<float>(inverse6[1] / sc);
  params.inv[2] = static_cast<float>(inverse6[3] / sc);
  params.inv[3] = static_cast<float>(inverse6[4] / sc);
  params.half_size = static_cast<float>(half);
  params.cols = target_cols;
  params.rows = target_rows;
  params.tiles_x =
      (target_cols + TC_METAL_COVERAGE_TILE - 1) / TC_METAL_COVERAGE_TILE;
  params.source_w = source_w;
  params.source_h = source_h;
  params.bayer = bayer_pattern;
  params.ox = cfa_origin_x;
  params.oy = cfa_origin_y;
  params.mono = mono ? 1 : 0;

  const int tiles_y =
      (target_rows + TC_METAL_COVERAGE_TILE - 1) / TC_METAL_COVERAGE_TILE;
  std::vector<TcMetalCoverageTile> tiles(
      static_cast<std::size_t>(params.tiles_x) * tiles_y);
  for (int j = 0; j < tiles_y; ++j) {
    for (int i = 0; i < params.tiles_x; ++i) {
      const double x0 = target_x_begin + i * TC_METAL_COVERAGE_TILE;
      const double y0 = target_y_begin + j * TC_METAL_COVERAGE_TILE;
      const double sx = inverse6[0] * (x0 / sc) + inverse6[1] * (y0 / sc) +
                        inverse6[2];
      const double sy = inverse6[3] * (x0 / sc) + inverse6[4] * (y0 / sc) +
                        inverse6[5];
      // A frame far outside the canvas has no usable integer anchor.
      if (!(std::abs(sx) < 1e8 && std::abs(sy) < 1e8)) return false;
      const double ax = std::floor(sx), ay = std::floor(sy);
      TcMetalCoverageTile &t = tiles[static_cast<std::size_t>(j) *
                                         params.tiles_x + i];
      t.base[0] = static_cast<float>(
          (affine6[0] * ax + affine6[1] * ay + affine6[2]) * sc - x0);
      t.base[1] = static_cast<float>(
          (affine6[3] * ax + affine6[4] * ay + affine6[5]) * sc - y0);
      t.inv0[0] = static_cast<float>(sx - ax);
      t.inv0[1] = static_cast<float>(sy - ay);
      t.anchor[0] = static_cast<int>(ax);
      t.anchor[1] = static_cast<int>(ay);
    }
  }

  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  @autoreleasepool {
    const std::size_t bytes = values * sizeof(float);
    if (bytes > ctx.device.maxBufferLength) return false;
    static id<MTLBuffer> out = nil;  // grow-only, guarded by `mutex`
    if (!out || out.length < bytes)
      out = [ctx.device newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> tile_buffer = [ctx.device
        newBufferWithBytes:tiles.data()
                    length:tiles.size() * sizeof(TcMetalCoverageTile)
                   options:MTLResourceStorageModeShared];
    if (!out || !tile_buffer) return false;

    id<MTLCommandBuffer> commands = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (!encoder) return false;
    [encoder setComputePipelineState:ctx.coverage_gather];
    [encoder setBytes:&params length:sizeof(params) atIndex:0];
    [encoder setBuffer:tile_buffer offset:0 atIndex:1];
    [encoder setBuffer:out offset:0 atIndex:2];
    const NSUInteger width = ctx.coverage_gather.threadExecutionWidth;
    const NSUInteger height = std::max<NSUInteger>(
        1, ctx.coverage_gather.maxTotalThreadsPerThreadgroup / width);
    [encoder dispatchThreads:MTLSizeMake(target_cols, target_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) return false;

    const float *result = static_cast<const float *>(out.contents);
    std::copy(result, result + values, out_b);
  }
  return true;
}

}  // namespace tile_compile::reconstruction
