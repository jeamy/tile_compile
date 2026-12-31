// ForwardDrizzleV2MetalKernel: host side. Validation and bookkeeping mirror
// ForwardDrizzleV2CpuKernel; samples and leaves are decoded here and the
// numeric work runs in forward_drizzle_metal.metal.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "tile_compile/reconstruction/forward_drizzle_metal.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2.hpp"
#include "forward_drizzle_metal_context.h"
#include "forward_drizzle_metal_shared.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace tile_compile::reconstruction {

namespace {

using metal_detail::context;
using metal_detail::MetalContext;

constexpr int kSlots = 2;  // frames in flight
constexpr std::size_t kPixelChunk = 1u << 15;  // per command buffer
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

float decode_code(std::uint16_t code, bool veto) {
  return (veto || code == 0) ? kNaN : static_cast<float>(code) / 65535.0f;
}

// Float plane (active-local index) or packed storage-grid window.
float quality_sample(const float *plane,
                     const ForwardDrizzleV2PackedQualityPlane &packed,
                     std::size_t tid, int sx, int sy) {
  if (packed.cells != nullptr) {
    const std::size_t i =
        static_cast<std::size_t>(sy / packed.storage_divisor -
                                 packed.storage_y_begin) *
            static_cast<std::size_t>(packed.storage_width) +
        static_cast<std::size_t>(sx / packed.storage_divisor -
                                 packed.storage_x_begin);
    return decode_code(packed.cells[i],
                       packed.veto != nullptr && packed.veto[i]);
  }
  return plane != nullptr ? plane[tid] : kNaN;
}

bool packed_covers(const ForwardDrizzleV2PackedQualityPlane &p, int x0, int y0,
                   int w, int h) {
  if (p.cells == nullptr) return true;
  if (p.storage_width <= 0 || p.storage_height <= 0 || p.storage_divisor <= 0)
    return false;
  const int d = p.storage_divisor;
  return p.storage_x_begin <= x0 / d &&
         p.storage_x_begin + p.storage_width > (x0 + w - 1) / d &&
         p.storage_y_begin <= y0 / d &&
         p.storage_y_begin + p.storage_height > (y0 + h - 1) / d;
}

bool same_fixed_cfg(const ForwardDrizzleV2KernelConfig &a,
                    const ForwardDrizzleV2KernelConfig &b) {
  return a.internal_scale == b.internal_scale &&
         a.reservoir_size == b.reservoir_size &&
         a.reservoir_seed == b.reservoir_seed &&
         a.stream_length == b.stream_length &&
         a.min_clip_contributors == b.min_clip_contributors &&
         a.min_candidates == b.min_candidates &&
         a.robust_passes == b.robust_passes && a.sigma_low == b.sigma_low &&
         a.sigma_high == b.sigma_high && a.half == b.half &&
         a.bayer_pattern == b.bayer_pattern &&
         a.cfa_origin_x == b.cfa_origin_x && a.cfa_origin_y == b.cfa_origin_y &&
         a.mono == b.mono && a.sigma2_plane == b.sigma2_plane &&
         a.emit_profiles == b.emit_profiles &&
         a.fine_quality_exponent == b.fine_quality_exponent &&
         a.medium_quality_exponent == b.medium_quality_exponent &&
         a.canvas_width_native == b.canvas_width_native &&
         a.canvas_height_native == b.canvas_height_native &&
         a.band_origin_x_native == b.band_origin_x_native &&
         a.cached_leaf_capacity == b.cached_leaf_capacity &&
         a.full_frame_estimator == b.full_frame_estimator &&
         a.bimodal_veto == b.bimodal_veto &&
         a.bimodal_veto_gap_sigma == b.bimodal_veto_gap_sigma &&
         a.shared_frame_rejection == b.shared_frame_rejection &&
         a.shared_frame_rejection_consensus ==
             b.shared_frame_rejection_consensus;
}

// Grow-only shared buffer.
bool ensure(id<MTLBuffer> __strong &buffer, std::size_t bytes) {
  if (bytes == 0) bytes = 16;
  if (buffer && buffer.length >= bytes) return true;
  MetalContext &ctx = context();
  if (bytes > ctx.device.maxBufferLength) return false;
  buffer = [ctx.device newBufferWithLength:bytes
                                   options:MTLResourceStorageModeShared];
  return buffer != nil;
}

}  // namespace

struct ForwardDrizzleV2MetalKernel::Impl {
  struct Slot {
    id<MTLBuffer> items = nil, leaves = nil, tiles = nil, counters = nil;
    id<MTLCommandBuffer> pending = nil;
  };

  ForwardDrizzleV2KernelConfig cfg;
  int ncols = 0, nrows = 0, max_nrows = 0, icols = 0, irows = 0;
  int source_w = 0, source_h = 0, channels = 0, res_slots = 0;
  std::size_t nplane = 0, iplane = 0, pc_elems = 0;
  std::uint64_t frames = 0;
  bool finalized = false, pilot_done = false, failed = false;
  std::string error;
  std::size_t reserved_bytes = 0;
  bool pending_reservation = false;

  id<MTLBuffer> planes = nil, acc = nil, footprint = nil, res = nil,
                full = nil, meta = nil, results = nil, profiles = nil,
                sync_counters = nil;
  Slot slot[kSlots];
  int next_slot = 0;
  std::vector<std::uint64_t> counts =
      std::vector<std::uint64_t>(TC_CNT_COUNT, 0);
  std::vector<std::uint8_t> colour;  // scratch

  void fail(NSString *what) {
    failed = true;
    error = what ? what.UTF8String : "unknown Metal error";
  }

  void harvest(id<MTLBuffer> counters) {
    const std::uint32_t *c =
        static_cast<const std::uint32_t *>(counters.contents);
    for (int i = 0; i < TC_CNT_COUNT; ++i) counts[i] += c[i];
    std::memset(counters.contents, 0, TC_CNT_COUNT * sizeof(std::uint32_t));
  }

  bool finish(id<MTLCommandBuffer> commands, ForwardDrizzleV2PrototypeStats &s) {
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
      fail(commands.error.localizedDescription);
      return false;
    }
    s.kernel_seconds += commands.GPUEndTime - commands.GPUStartTime;
    return true;
  }

  bool drain(Slot &sl, ForwardDrizzleV2PrototypeStats &s) {
    if (!sl.pending) return !failed;
    const bool ok = finish(sl.pending, s);
    sl.pending = nil;
    if (ok) harvest(sl.counters);
    return ok && !failed;
  }

  bool drain_all(ForwardDrizzleV2PrototypeStats &s) {
    bool ok = true;
    for (int i = 0; i < kSlots; ++i)
      ok = drain(slot[(next_slot + i) % kSlots], s) && ok;
    return ok;
  }

  TcMetalParams params() const {
    TcMetalParams p{};
    p.icols = icols;
    p.irows = irows;
    p.ncols = ncols;
    p.nrows = nrows;
    p.channels = channels;
    p.scale = cfg.internal_scale;
    p.res_slots = res_slots;
    p.iplane = static_cast<unsigned int>(iplane);
    p.nplane = static_cast<unsigned int>(nplane);
    p.half_size = static_cast<float>(cfg.half);
    p.emit_profiles = cfg.emit_profiles ? 1 : 0;
    p.shared_rejection = cfg.shared_frame_rejection ? 1 : 0;
    p.consensus = static_cast<float>(cfg.shared_frame_rejection_consensus);
    p.bimodal = cfg.bimodal_veto ? 1 : 0;
    p.gap_sigma = static_cast<float>(cfg.bimodal_veto_gap_sigma);
    p.sigma_low = static_cast<float>(cfg.sigma_low);
    p.sigma_high = static_cast<float>(cfg.sigma_high);
    p.fine_exp = cfg.fine_quality_exponent;
    p.medium_exp = cfg.medium_quality_exponent;
    p.min_clip = cfg.min_clip_contributors;
    p.min_candidates = cfg.min_candidates;
    p.robust_passes = cfg.robust_passes;
    p.full_frame = cfg.full_frame_estimator ? 1 : 0;
    p.frames = static_cast<unsigned int>(frames);
    return p;
  }

  void bind_state(id<MTLComputeCommandEncoder> e, id<MTLBuffer> counters) {
    [e setBuffer:planes offset:0 atIndex:3];
    [e setBuffer:counters offset:0 atIndex:4];
    [e setBuffer:acc offset:0 atIndex:5];
    [e setBuffer:footprint offset:0 atIndex:6];
    [e setBuffer:res offset:0 atIndex:7];
    [e setBuffer:full offset:0 atIndex:8];
    [e setBuffer:meta offset:0 atIndex:9];
  }

  static void dispatch(id<MTLComputeCommandEncoder> e,
                       id<MTLComputePipelineState> state, MTLSize grid) {
    [e setComputePipelineState:state];
    const NSUInteger width = state.threadExecutionWidth;
    const NSUInteger total = state.maxTotalThreadsPerThreadgroup;
    const MTLSize group =
        grid.height > 1
            ? MTLSizeMake(width, std::max<NSUInteger>(1, total / width), 1)
            : MTLSizeMake(std::min(total, width * 4), 1, 1);
    [e dispatchThreads:grid threadsPerThreadgroup:group];
  }

  void store_meta(std::uint64_t order, const ForwardDrizzleV2FrameMeta &m) {
    TcMetalMeta *table = static_cast<TcMetalMeta *>(meta.contents);
    table[order] = {m.g_eff, m.residual_factor,
                    static_cast<unsigned int>(m.is_direct)};
  }

  bool meta_valid(const ForwardDrizzleV2FrameMeta *m) const {
    return !cfg.emit_profiles ||
           (m != nullptr && std::isfinite(m->g_eff) && m->g_eff >= 0.0f &&
            std::isfinite(m->residual_factor));
  }

  bool frame_is_kept(std::uint64_t order) const {
    const std::uint64_t n = cfg.stream_length;
    if (n <= static_cast<std::uint64_t>(cfg.reservoir_size)) return true;
    const std::uint64_t threshold = static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(cfg.reservoir_size) << 64) / n);
    return splitmix64(order ^ cfg.reservoir_seed) < threshold;
  }

  // Clear the frame planes, scatter (encoded by `scatter`), fold; commit.
  template <typename Scatter>
  bool submit_frame(Slot &sl, TcMetalParams &p, Scatter scatter) {
    MetalContext &ctx = context();
    id<MTLCommandBuffer> commands = [ctx.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    const std::size_t stride = static_cast<std::size_t>(channels) * iplane;
    const int used = p.q_frame ? TC_PL_COUNT : (p.has_s2 ? 4 : 3);
    [blit fillBuffer:planes
               range:NSMakeRange(0, stride * used * sizeof(float))
               value:0];
    [blit endEncoding];
    id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
    if (!e) return false;
    bind_state(e, sl.counters);
    [e setBytes:&p length:sizeof(p) atIndex:0];
    scatter(e);
    [e setBytes:&p length:sizeof(p) atIndex:0];
    dispatch(e, ctx.fold, MTLSizeMake(ncols, nrows, 1));
    [e endEncoding];
    [commands commit];
    sl.pending = commands;
    return true;
  }
};

ForwardDrizzleV2MetalKernel::ForwardDrizzleV2MetalKernel() = default;
ForwardDrizzleV2MetalKernel::~ForwardDrizzleV2MetalKernel() {
  if (impl_) impl_->drain_all(stats_);
}

const ForwardDrizzleV2PrototypeStats &
ForwardDrizzleV2MetalKernel::stats() const {
  return stats_;
}

std::string ForwardDrizzleV2MetalKernel::last_device_error() const {
  return impl_ ? impl_->error : std::string("Metal reserve() failed");
}

bool ForwardDrizzleV2MetalKernel::reserve(
    int native_cols, int native_rows, int source_w, int source_h,
    const ForwardDrizzleV2KernelConfig &cfg) {
  if (impl_) return false;
  if (!context().ok) return false;
  if (native_cols <= 0 || native_rows <= 0 || source_w <= 0 || source_h <= 0 ||
      source_w > 65535 || source_h > 65535 || cfg.internal_scale < 1 ||
      cfg.internal_scale > 2 || cfg.reservoir_size < 1 ||
      cfg.reservoir_size > 64 ||
      (cfg.full_frame_estimator && !cfg.emit_profiles) ||
      cfg.stream_length == 0 || cfg.stream_length > 65536 ||
      cfg.min_clip_contributors < 1 || cfg.min_candidates < 1 ||
      cfg.robust_passes < 1 || !(cfg.sigma_low > 0.0) ||
      !(cfg.sigma_high > 0.0) || !(cfg.half > 0.0) || cfg.half > 0.5 ||
      cfg.bayer_pattern < 0 || cfg.bayer_pattern > 4 ||
      (cfg.bimodal_veto && !(cfg.bimodal_veto_gap_sigma > 0.0)))
    return false;

  @autoreleasepool {
    auto im = std::make_unique<Impl>();
    im->cfg = cfg;
    im->ncols = native_cols;
    im->nrows = im->max_nrows = native_rows;
    im->icols = native_cols * cfg.internal_scale;
    im->irows = native_rows * cfg.internal_scale;
    im->source_w = source_w;
    im->source_h = source_h;
    im->channels = cfg.mono ? 1 : 3;
    const auto selected = forward_drizzle_v2_selected_frame_orders(
        cfg.stream_length, cfg.reservoir_size, cfg.reservoir_seed);
    im->res_slots = static_cast<int>(std::max<std::size_t>(
        1, std::min<std::size_t>(
               selected.size(),
               2 * static_cast<std::size_t>(cfg.reservoir_size))));
    im->nplane = static_cast<std::size_t>(native_cols) * native_rows;
    im->iplane = static_cast<std::size_t>(im->icols) * im->irows;
    im->pc_elems = im->nplane * im->channels;
    // Shader indices are 32-bit.
    if (im->iplane * im->channels * TC_PL_COUNT > 0xffffffffull ||
        im->pc_elems * im->res_slots > 0xffffffffull)
      return false;

    std::size_t total = 0;
    auto take = [&](id<MTLBuffer> __strong &b, std::size_t bytes) {
      total += bytes;
      return ensure(b, bytes);
    };
    const int planes = cfg.emit_profiles ? TC_PL_COUNT : 4;
    if (!take(im->planes,
              im->iplane * im->channels * planes * sizeof(float)) ||
        !take(im->acc, im->pc_elems * sizeof(TcMetalAcc)) ||
        !take(im->footprint, im->nplane * sizeof(std::uint32_t)) ||
        !take(im->res,
              im->pc_elems * im->res_slots * sizeof(TcMetalRecord)) ||
        !take(im->full, (cfg.full_frame_estimator ? im->pc_elems : 1) *
                            sizeof(TcMetalFull)) ||
        !take(im->meta, cfg.stream_length * sizeof(TcMetalMeta)) ||
        !take(im->results, im->pc_elems * sizeof(TcMetalResult)) ||
        !take(im->profiles, (cfg.emit_profiles ? im->pc_elems : 1) *
                                sizeof(TcMetalProfile)) ||
        !take(im->sync_counters, TC_CNT_COUNT * sizeof(std::uint32_t)))
      return false;
    for (auto &sl : im->slot)
      if (!take(sl.counters, TC_CNT_COUNT * sizeof(std::uint32_t)))
        return false;
    std::memset(im->acc.contents, 0, im->acc.length);
    std::memset(im->footprint.contents, 0, im->footprint.length);
    std::memset(im->full.contents, 0, im->full.length);
    std::memset(im->meta.contents, 0, im->meta.length);
    std::memset(im->sync_counters.contents, 0, im->sync_counters.length);
    for (auto &sl : im->slot)
      std::memset(sl.counters.contents, 0, sl.counters.length);

    im->reserved_bytes = total;
    im->pending_reservation = true;
    stats_ = ForwardDrizzleV2PrototypeStats{};
    stats_.allocations = 1;
    stats_.workspace_reservations = 1;
    stats_.reserved_device_bytes = total;
    impl_ = std::move(im);
  }
  return true;
}

bool ForwardDrizzleV2MetalKernel::begin_band(
    int native_rows, const ForwardDrizzleV2KernelConfig &cfg) {
  if (!impl_ || impl_->failed) return false;
  Impl &im = *impl_;
  if (!im.finalized && im.frames != 0) return false;
  if (native_rows < 1 || native_rows > im.max_nrows ||
      !same_fixed_cfg(im.cfg, cfg) || cfg.band_origin_y_native < 0 ||
      (cfg.canvas_height_native > 0 &&
       cfg.band_origin_y_native + native_rows > cfg.canvas_height_native))
    return false;
  if (!im.drain_all(stats_)) return false;
  im.cfg = cfg;
  im.nrows = native_rows;
  im.irows = native_rows * cfg.internal_scale;
  im.nplane = static_cast<std::size_t>(im.ncols) * native_rows;
  im.iplane = static_cast<std::size_t>(im.icols) * im.irows;
  im.pc_elems = im.nplane * im.channels;
  std::memset(im.acc.contents, 0, im.pc_elems * sizeof(TcMetalAcc));
  std::memset(im.footprint.contents, 0, im.nplane * sizeof(std::uint32_t));
  if (cfg.full_frame_estimator)
    std::memset(im.full.contents, 0, im.pc_elems * sizeof(TcMetalFull));
  std::memset(im.meta.contents, 0, im.meta.length);
  std::fill(im.counts.begin(), im.counts.end(), 0);
  im.frames = 0;
  im.finalized = im.pilot_done = false;
  stats_ = ForwardDrizzleV2PrototypeStats{};
  stats_.band_resets = 1;
  if (im.pending_reservation) {
    stats_.workspace_reservations = 1;
    stats_.allocations = 1;
    im.pending_reservation = false;
  }
  stats_.reserved_device_bytes = im.reserved_bytes;
  return true;
}

bool ForwardDrizzleV2MetalKernel::accumulate_frame_affine_samples(
    const double affine6[6], const ForwardDrizzleV2SourceSample *samples,
    std::size_t sample_count, bool sigma2_present,
    const ForwardDrizzleV2AlignedQuality *quality_or_null,
    std::uint64_t frame_order,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (!impl_ || impl_->failed || impl_->finalized || !affine6 || !samples ||
      sample_count == 0)
    return false;
  Impl &im = *impl_;
  const int sw = im.source_w, sh = im.source_h;
  if (im.frames >= im.cfg.stream_length ||
      frame_order >= im.cfg.stream_length ||
      sample_count > static_cast<std::size_t>(sw) * sh)
    return false;
  for (int i = 0; i < 6; ++i)
    if (!std::isfinite(affine6[i])) return false;
  if (!im.meta_valid(meta_or_null)) return false;
  const bool keep = im.frame_is_kept(frame_order);
  if (im.cfg.full_frame_estimator && keep == im.pilot_done) return false;
  const bool q_frame =
      im.cfg.emit_profiles && (keep || im.cfg.full_frame_estimator);
  const ForwardDrizzleV2AlignedQuality aq =
      (q_frame && quality_or_null) ? *quality_or_null
                                   : ForwardDrizzleV2AlignedQuality{};
  const unsigned int qmask = q_frame ? aq.presence_mask : 0u;
  const std::uint16_t *codes[4] = {aq.qc, aq.q0, aq.q1, aq.qa};
  const std::uint8_t *veto[4] = {aq.vc, aq.v0, aq.v1, aq.va};
  for (int k = 0; k < 4; ++k)
    if ((qmask & (1u << k)) && !codes[k]) return false;

  // Colour count: droplets of one colour must be at least a cell diagonal
  // apart, (k - 2*half) * sigma_min * scale >= sqrt(2).
  const double t2 = affine6[0] * affine6[0] + affine6[1] * affine6[1] +
                    affine6[3] * affine6[3] + affine6[4] * affine6[4];
  const double det =
      std::abs(affine6[0] * affine6[4] - affine6[1] * affine6[3]);
  const double disc = std::sqrt(std::max(0.0, t2 * t2 - 4.0 * det * det));
  const double sigma_min = std::sqrt(std::max(0.0, 0.5 * (t2 - disc)));
  const double sc = im.cfg.internal_scale;
  const int k = static_cast<int>(std::ceil(
      2.0 * im.cfg.half + 1.4143 / std::max(1e-9, sigma_min * sc)));
  if (k < 1 || k > 8) return false;

  // Canonical order check and colour histogram.
  std::vector<std::size_t> start(static_cast<std::size_t>(k) * k + 1, 0);
  std::uint64_t span_rows = 0;
  std::uint32_t prev_y = 0, prev_x = 0;
  for (std::size_t i = 0; i < sample_count; ++i) {
    const auto &s = samples[i];
    if (s.source_x >= static_cast<std::uint32_t>(sw) ||
        s.source_y >= static_cast<std::uint32_t>(sh) ||
        (i > 0 && (s.source_y < prev_y ||
                   (s.source_y == prev_y && s.source_x <= prev_x))))
      return false;
    if (i == 0 || s.source_y != prev_y) ++span_rows;
    prev_y = s.source_y;
    prev_x = s.source_x;
    ++start[(s.source_y % k) * k + s.source_x % k + 1];
  }
  for (std::size_t c = 1; c < start.size(); ++c) start[c] += start[c - 1];

  @autoreleasepool {
    const auto t0 = std::chrono::steady_clock::now();
    Impl::Slot &sl = im.slot[im.next_slot];
    if (!im.drain(sl, stats_)) return false;
    const int tiles_x = (sw + TC_METAL_SRC_TILE - 1) / TC_METAL_SRC_TILE;
    const int tiles_y = (sh + TC_METAL_SRC_TILE - 1) / TC_METAL_SRC_TILE;
    if (!ensure(sl.items, sample_count * sizeof(TcMetalItem)) ||
        !ensure(sl.tiles, static_cast<std::size_t>(tiles_x) * tiles_y *
                              sizeof(TcMetalSrcTile)))
      return false;
    TcMetalItem *items = static_cast<TcMetalItem *>(sl.items.contents);
    std::vector<std::size_t> cursor(start.begin(), start.end() - 1);
    for (std::size_t i = 0; i < sample_count; ++i) {
      const auto &s = samples[i];
      TcMetalItem &it = items[cursor[(s.source_y % k) * k + s.source_x % k]++];
      it.sx = static_cast<unsigned short>(s.source_x);
      it.sy = static_cast<unsigned short>(s.source_y);
      it.value = s.value;
      it.s2 = sigma2_present ? s.sigma2 : 0.0f;
      for (int q = 0; q < 4; ++q)
        it.qv[q] = (qmask & (1u << q))
                       ? decode_code(codes[q][i], veto[q] && veto[q][i])
                       : 0.0f;
      it.channel = im.cfg.mono
                       ? 0u
                       : static_cast<unsigned int>(cfa_channel_for_source_pixel(
                             static_cast<int>(s.source_x),
                             static_cast<int>(s.source_y),
                             static_cast<BayerPattern>(im.cfg.bayer_pattern),
                             im.cfg.cfa_origin_x, im.cfg.cfa_origin_y));
    }
    // Tile origins in fp64: integer target cell plus fraction.
    TcMetalSrcTile *tiles = static_cast<TcMetalSrcTile *>(sl.tiles.contents);
    const double box = im.cfg.band_origin_x_native;
    const double boy = im.cfg.band_origin_y_native;
    for (int j = 0; j < tiles_y; ++j)
      for (int i = 0; i < tiles_x; ++i) {
        const double ax = i * TC_METAL_SRC_TILE, ay = j * TC_METAL_SRC_TILE;
        const double x =
            (affine6[0] * ax + affine6[1] * ay + affine6[2] - box) * sc;
        const double y =
            (affine6[3] * ax + affine6[4] * ay + affine6[5] - boy) * sc;
        if (!(std::abs(x) < 1e8 && std::abs(y) < 1e8)) return false;
        TcMetalSrcTile &t = tiles[static_cast<std::size_t>(j) * tiles_x + i];
        t.origin[0] = static_cast<int>(std::floor(x));
        t.origin[1] = static_cast<int>(std::floor(y));
        t.frac[0] = static_cast<float>(x - t.origin[0]);
        t.frac[1] = static_cast<float>(y - t.origin[1]);
      }
    if (meta_or_null && im.cfg.emit_profiles)
      im.store_meta(frame_order, *meta_or_null);

    TcMetalParams p = im.params();
    p.tiles_x = tiles_x;
    p.fwd[0] = static_cast<float>(affine6[0] * sc);
    p.fwd[1] = static_cast<float>(affine6[1] * sc);
    p.fwd[2] = static_cast<float>(affine6[3] * sc);
    p.fwd[3] = static_cast<float>(affine6[4] * sc);
    p.has_s2 = im.cfg.sigma2_plane ? 1 : 0;
    p.q_frame = q_frame ? 1 : 0;
    p.qmask = qmask;
    p.frame_order = static_cast<unsigned int>(frame_order);
    p.frame_kept = keep ? 1 : 0;
    p.full_nonpilot = (im.cfg.full_frame_estimator && !keep) ? 1 : 0;
    const bool ok = im.submit_frame(
        sl, p, [&](id<MTLComputeCommandEncoder> e) {
          [e setBuffer:sl.tiles offset:0 atIndex:2];
          for (std::size_t c = 0; c + 1 < start.size(); ++c) {
            const std::size_t n = start[c + 1] - start[c];
            if (n == 0) continue;
            [e setBuffer:sl.items
                  offset:start[c] * sizeof(TcMetalItem)
                 atIndex:1];
            Impl::dispatch(e, context().scatter_affine, MTLSizeMake(n, 1, 1));
          }
        });
    if (!ok) return false;
    stats_.upload_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
  }
  im.next_slot = (im.next_slot + 1) % kSlots;
  ++im.frames;
  ++stats_.frames_processed;
  ++stats_.slot_transitions;
  stats_.source_samples_launched += sample_count;
  stats_.affine_samples_processed += sample_count;
  stats_.affine_span_rows += span_rows;
  stats_.source_bytes_uploaded +=
      static_cast<std::uint64_t>(sample_count) * sizeof(TcMetalItem);
  if (q_frame) {
    ++stats_.quality_frames_processed;
    for (int q = 0; q < 4; ++q)
      if (qmask & (1u << q))
        stats_.quality_bytes_uploaded +=
            static_cast<std::uint64_t>(sample_count) * 3u;
  }
  return true;
}

bool ForwardDrizzleV2MetalKernel::accumulate_frame_cached_leaves(
    const double affine6[6], const ForwardDrizzleV2SourceWindow &window,
    const float *source, const float *sigma2_or_null,
    const ForwardDrizzleV2Sigma2FrameModel *sigma2_model_or_null,
    const ForwardDrizzleV2CachedLeaf *leaves, std::size_t leaf_count,
    std::uint64_t unique_source_samples, std::uint64_t frame_order,
    const ForwardDrizzleV2FrameQuality *quality_or_null,
    const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (!impl_ || impl_->failed || impl_->finalized || !affine6 || !source ||
      !leaves || leaf_count == 0)
    return false;
  Impl &im = *impl_;
  if (frame_order >= im.cfg.stream_length ||
      leaf_count > im.cfg.cached_leaf_capacity)
    return false;
  if (window.x_begin < 0 || window.y_begin < 0 || window.width <= 0 ||
      window.height <= 0 || window.x_begin + window.width > im.source_w ||
      window.y_begin + window.height > im.source_h)
    return false;
  int act_x = window.active_x, act_y = window.active_y;
  int act_w = window.active_width, act_h = window.active_height;
  if (act_w == 0 && act_h == 0 && act_x == 0 && act_y == 0) {
    act_w = window.width;
    act_h = window.height;
  }
  if (act_x < 0 || act_y < 0 || act_w <= 0 || act_h <= 0 ||
      act_x + act_w > window.width || act_y + act_h > window.height)
    return false;
  const int abs_x0 = window.x_begin + act_x;
  const int abs_y0 = window.y_begin + act_y;
  const ForwardDrizzleV2Sigma2FrameModel *s2m =
      (sigma2_model_or_null && sigma2_model_or_null->enabled)
          ? sigma2_model_or_null
          : nullptr;
  if (sigma2_or_null && s2m) return false;
  if (!im.meta_valid(meta_or_null)) return false;
  const bool keep = im.frame_is_kept(frame_order);
  if (im.cfg.full_frame_estimator && keep == im.pilot_done) return false;
  const bool q_frame =
      im.cfg.emit_profiles && (keep || im.cfg.full_frame_estimator);
  ForwardDrizzleV2FrameQuality q{};
  if (q_frame && quality_or_null) q = *quality_or_null;
  const float *planes[4] = {q.q_composite, q.q_scale0, q.q_scale1,
                            q.q_artifact};
  const ForwardDrizzleV2PackedQualityPlane *packed[4] = {
      &q.qc_packed, &q.q0_packed, &q.q1_packed, &q.qa_packed};
  unsigned int qmask = 0;
  for (int k = 0; k < 4; ++k) {
    if (planes[k] && packed[k]->cells) return false;
    if (!packed_covers(*packed[k], abs_x0, abs_y0, act_w, act_h)) return false;
    if (planes[k] || packed[k]->cells) qmask |= 1u << k;
  }

  auto at = [&](int ax, int ay) -> float {
    if (ax < 0 || ay < 0 || ax >= im.source_w || ay >= im.source_h)
      return kNaN;
    const int bx = ax - window.x_begin, by = ay - window.y_begin;
    if (bx < 0 || by < 0 || bx >= window.width || by >= window.height)
      return kNaN;
    return source[static_cast<std::size_t>(by) * window.width + bx];
  };
  auto sigma2_at = [&](int sx, int sy) -> float {
    auto diff = [&](bool x_axis) -> float {
      const float vm = at(sx - (x_axis ? 1 : 0), sy - (x_axis ? 0 : 1));
      const float vp = at(sx + (x_axis ? 1 : 0), sy + (x_axis ? 0 : 1));
      const bool fm = std::isfinite(vm), fp = std::isfinite(vp);
      if (fm && fp) return (vp - vm) * 0.5f;
      const float vc = at(sx, sy);
      if (fp && std::isfinite(vc)) return vp - vc;
      if (fm && std::isfinite(vc)) return vc - vm;
      return 0.0f;
    };
    return static_cast<float>(forward_drizzle_v2_sigma2_model(
        s2m->sigma_noise, diff(true), diff(false), s2m->sigma_reg_px,
        s2m->droplet_half));
  };

  @autoreleasepool {
    Impl::Slot &sl = im.slot[im.next_slot];
    if (!im.drain(sl, stats_)) return false;
    if (!ensure(sl.leaves, leaf_count * sizeof(TcMetalLeaf))) return false;
    TcMetalLeaf *out = static_cast<TcMetalLeaf *>(sl.leaves.contents);
    const double sc = im.cfg.internal_scale;
    const double ox = im.cfg.band_origin_x_native * sc;
    const double oy = im.cfg.band_origin_y_native * sc;
    for (std::size_t li = 0; li < leaf_count; ++li) {
      const ForwardDrizzleV2CachedLeaf &L = leaves[li];
      const int sx = static_cast<int>(L.source_x);
      const int sy = static_cast<int>(L.source_y);
      if (sx < abs_x0 || sx >= abs_x0 + act_w || sy < abs_y0 ||
          sy >= abs_y0 + act_h ||
          L.channel >= static_cast<std::uint16_t>(im.channels))
        return false;
      TcMetalLeaf &d = out[li];
      double minx = 1e300, miny = 1e300;
      for (int k = 0; k < 4; ++k) {
        if (!(std::abs(L.x[k]) < 1e8 && std::abs(L.y[k]) < 1e8)) return false;
        minx = std::min(minx, L.x[k] - ox);
        miny = std::min(miny, L.y[k] - oy);
      }
      d.origin[0] = static_cast<int>(std::floor(minx));
      d.origin[1] = static_cast<int>(std::floor(miny));
      for (int k = 0; k < 4; ++k) {
        d.qx[k] = static_cast<float>(L.x[k] - ox - d.origin[0]);
        d.qy[k] = static_cast<float>(L.y[k] - oy - d.origin[1]);
      }
      const std::size_t tid =
          static_cast<std::size_t>(sy - abs_y0) * act_w + (sx - abs_x0);
      d.value = source[static_cast<std::size_t>(sy - window.y_begin) *
                           window.width +
                       (sx - window.x_begin)];
      d.s2 = !im.cfg.sigma2_plane ? 0.0f
             : sigma2_or_null     ? sigma2_or_null[tid]
             : s2m                ? sigma2_at(sx, sy)
                                  : 0.0f;
      for (int k = 0; k < 4; ++k)
        d.qv[k] = (qmask & (1u << k))
                      ? quality_sample(planes[k], *packed[k], tid, sx, sy)
                      : 0.0f;
      d.channel = L.channel;
    }
    if (meta_or_null && im.cfg.emit_profiles)
      im.store_meta(frame_order, *meta_or_null);

    TcMetalParams p = im.params();
    p.has_s2 = im.cfg.sigma2_plane ? 1 : 0;
    p.q_frame = q_frame ? 1 : 0;
    p.qmask = qmask;
    p.frame_order = static_cast<unsigned int>(frame_order);
    p.frame_kept = keep ? 1 : 0;
    p.full_nonpilot = (im.cfg.full_frame_estimator && !keep) ? 1 : 0;
    const bool ok = im.submit_frame(
        sl, p, [&](id<MTLComputeCommandEncoder> e) {
          [e setBuffer:sl.leaves offset:0 atIndex:1];
          Impl::dispatch(e, context().scatter_leaves,
                         MTLSizeMake(leaf_count, 1, 1));
        });
    if (!ok) return false;
  }
  im.next_slot = (im.next_slot + 1) % kSlots;
  ++im.frames;
  ++stats_.frames_processed;
  ++stats_.slot_transitions;
  stats_.cached_leaf_records_launched += leaf_count;
  stats_.cached_leaf_bytes_uploaded +=
      static_cast<std::uint64_t>(leaf_count) * sizeof(TcMetalLeaf);
  stats_.source_samples_launched += unique_source_samples;
  if (q_frame) ++stats_.quality_frames_processed;
  return true;
}

bool ForwardDrizzleV2MetalKernel::skip_frame(
    std::uint64_t frame_order, const ForwardDrizzleV2FrameMeta *meta_or_null) {
  if (!impl_ || impl_->failed || impl_->finalized ||
      impl_->frames >= impl_->cfg.stream_length ||
      frame_order >= impl_->cfg.stream_length ||
      !impl_->meta_valid(meta_or_null))
    return false;
  if (impl_->cfg.emit_profiles)
    impl_->store_meta(frame_order, *meta_or_null);
  ++impl_->frames;
  ++stats_.slot_transitions;
  ++stats_.frames_skipped_empty_window;
  return true;
}

bool ForwardDrizzleV2MetalKernel::end_pilot() {
  if (!impl_ || impl_->failed || impl_->finalized ||
      !impl_->cfg.full_frame_estimator || impl_->pilot_done)
    return false;
  Impl &im = *impl_;
  if (!im.drain_all(stats_)) return false;
  @autoreleasepool {
    TcMetalParams p = im.params();
    MetalContext &ctx = context();
    for (std::size_t first = 0; first < im.nplane; first += kPixelChunk) {
      const std::size_t n = std::min(kPixelChunk, im.nplane - first);
      id<MTLCommandBuffer> commands = [ctx.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
      if (!e) return false;
      im.bind_state(e, im.sync_counters);
      [e setBytes:&p length:sizeof(p) atIndex:0];
      const std::uint32_t base = static_cast<std::uint32_t>(first);
      [e setBytes:&base length:sizeof(base) atIndex:12];
      [e setComputePipelineState:ctx.end_pilot];
      [e dispatchThreads:MTLSizeMake(n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(
                                    ctx.end_pilot.threadExecutionWidth, 1, 1)];
      [e endEncoding];
      [commands commit];
      if (!im.finish(commands, stats_)) return false;
      im.harvest(im.sync_counters);
    }
  }
  im.pilot_done = true;
  return true;
}

bool ForwardDrizzleV2MetalKernel::finalize(
    ForwardDrizzleV2PixelResult *results,
    ForwardDrizzleV2ProfileResult *profiles_or_null,
    std::uint64_t *dense_overlap_count) {
  if (!impl_ || impl_->failed || impl_->finalized || !results) return false;
  Impl &im = *impl_;
  if (im.cfg.emit_profiles && !profiles_or_null) return false;
  if (im.cfg.full_frame_estimator && !im.pilot_done) return false;
  if (!im.drain_all(stats_)) return false;
  @autoreleasepool {
    TcMetalParams p = im.params();
    MetalContext &ctx = context();
    for (std::size_t first = 0; first < im.nplane; first += kPixelChunk) {
      const std::size_t n = std::min(kPixelChunk, im.nplane - first);
      id<MTLCommandBuffer> commands = [ctx.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
      if (!e) return false;
      im.bind_state(e, im.sync_counters);
      [e setBuffer:im.results offset:0 atIndex:10];
      [e setBuffer:im.profiles offset:0 atIndex:11];
      [e setBytes:&p length:sizeof(p) atIndex:0];
      const std::uint32_t base = static_cast<std::uint32_t>(first);
      [e setBytes:&base length:sizeof(base) atIndex:12];
      [e setComputePipelineState:ctx.finalize];
      [e dispatchThreads:MTLSizeMake(n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(
                                    ctx.finalize.threadExecutionWidth, 1, 1)];
      [e endEncoding];
      [commands commit];
      if (!im.finish(commands, stats_)) return false;
      im.harvest(im.sync_counters);
    }
  }
  const TcMetalResult *res =
      static_cast<const TcMetalResult *>(im.results.contents);
  const TcMetalProfile *pro =
      static_cast<const TcMetalProfile *>(im.profiles.contents);
  for (std::size_t i = 0; i < im.pc_elems; ++i) {
    const TcMetalResult &s = res[i];
    ForwardDrizzleV2PixelResult &r = results[i];
    // Padding bytes are part of the store's content hash.
    std::memset(static_cast<void *>(&r), 0, sizeof(r));
    r.value = s.value;
    r.b = s.b;
    r.n_eff = s.n_eff;
    r.confidence = s.confidence;
    r.geometry_fraction = s.geometry_fraction;
    r.source_fraction = s.source_fraction;
    r.estimator_fraction = s.source_fraction;
    r.profile_fraction = s.source_fraction;
    r.contributors = s.contributors;
    r.robust_state = static_cast<std::uint8_t>(s.robust_state);
    r.confidence_state = static_cast<std::uint8_t>(s.confidence_state);
    r.conf_degraded = s.degraded;
    if (!profiles_or_null) continue;
    const TcMetalProfile &m = pro[i];
    ForwardDrizzleV2ProfileResult &d = profiles_or_null[i];
    std::memset(static_cast<void *>(&d), 0, sizeof(d));
    ForwardDrizzleV2ProfileOutput *out[4] = {&d.uniform, &d.raw, &d.fine,
                                             &d.medium};
    for (int k = 0; k < 4; ++k) {
      out[k]->value = m.value[k];
      out[k]->weight_sum = m.weight_sum[k];
      out[k]->n_eff = m.n_eff[k];
      out[k]->support = (m.support >> k) & 1u;
    }
    d.a_separation = m.a_separation;
    d.a_artifact = m.a_artifact;
    d.a_registration = m.a_registration;
    d.artifact_applicable = m.artifact_applicable != 0;
  }
  stats_.positive_overlaps += im.counts[TC_CNT_OVERLAPS];
  stats_.candidates_streamed += im.counts[TC_CNT_CANDIDATES];
  stats_.reservoir_kept_total += im.counts[TC_CNT_KEPT];
  stats_.full_frame_rejected += im.counts[TC_CNT_FULL_REJ];
  stats_.full_frame_accepted += im.counts[TC_CNT_FULL_ACC];
  stats_.full_frame_no_bounds += im.counts[TC_CNT_NO_BOUNDS];
  stats_.full_frame_degenerate_pilot += im.counts[TC_CNT_DEGENERATE];
  stats_.bimodal_veto_rejected_candidates += im.counts[TC_CNT_BIMODAL_REJ];
  stats_.bimodal_veto_pixels += im.counts[TC_CNT_BIMODAL_PIX];
  if (dense_overlap_count) *dense_overlap_count = im.counts[TC_CNT_DENSE];
  stats_.stream_synchronizations = 1;
  stats_.result_bytes_downloaded =
      im.pc_elems * sizeof(ForwardDrizzleV2PixelResult);
  im.finalized = true;
  return true;
}

}  // namespace tile_compile::reconstruction
