// Device, queue and pipelines shared by the Metal host files (Objective-C++).
#pragma once

#import <Metal/Metal.h>

#include "tile_compile/generated/metal_library.hpp"

namespace tile_compile::reconstruction::metal_detail {

struct MetalContext {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> coverage_gather = nil;
  id<MTLComputePipelineState> scatter_affine = nil;
  id<MTLComputePipelineState> scatter_leaves = nil;
  id<MTLComputePipelineState> fold = nil;
  id<MTLComputePipelineState> end_pilot = nil;
  id<MTLComputePipelineState> finalize = nil;
  bool ok = false;
  NSString *failure = nil;

  MetalContext() {
    @autoreleasepool {
      device = MTLCreateSystemDefaultDevice();
      if (!device) return;
      NSError *error = nil;
      dispatch_data_t data = dispatch_data_create(
          generated::kMetalLibrary, generated::kMetalLibrarySize, nil,
          DISPATCH_DATA_DESTRUCTOR_DEFAULT);
      id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
      if (!library) {
        failure = error.localizedDescription;
        return;
      }
      auto make = [&](NSString *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) return nil;
        NSError *e = nil;
        id<MTLComputePipelineState> state =
            [device newComputePipelineStateWithFunction:function error:&e];
        if (!state) failure = e.localizedDescription;
        return state;
      };
      coverage_gather = make(@"tc_affine_coverage_gather");
      scatter_affine = make(@"tc_scatter_affine");
      scatter_leaves = make(@"tc_scatter_leaves");
      fold = make(@"tc_fold");
      end_pilot = make(@"tc_end_pilot");
      finalize = make(@"tc_finalize");
      queue = [device newCommandQueue];
      ok = queue && coverage_gather && scatter_affine && scatter_leaves &&
           fold && end_pilot && finalize;
    }
  }
};

inline MetalContext &context() {
  static MetalContext instance;
  return instance;
}

}  // namespace tile_compile::reconstruction::metal_detail
