// Metal kernels. Compiled with fast math off: the NaN-safe comparisons
// (!(area > 0)) must not be optimised away.
#include <metal_stdlib>
using namespace metal;

#include "forward_drizzle_metal_shared.h"

namespace {

// Same mapping as core/types.hpp cfa_channel_for_source_pixel; 0=R, 1=G, 2=B.
int cfa_channel(int sx, int sy, int bayer, int ox, int oy) {
  int rr, rc, br, bc;
  switch (bayer) {
    case 2:  rr = 1; rc = 1; br = 0; bc = 0; break;  // BGGR
    case 3:  rr = 0; rc = 1; br = 1; bc = 0; break;  // GRBG
    case 4:  rr = 1; rc = 0; br = 0; bc = 1; break;  // GBRG
    default: rr = 0; rc = 0; br = 1; bc = 1; break;  // RGGB / UNKNOWN
  }
  const int px = (sx + ox) & 1;
  const int py = (sy + oy) & 1;
  if (py == rr && px == rc) return 0;
  if (py == br && px == bc) return 2;
  return 1;
}

// Sutherland-Hodgman against one axis-aligned half plane.
// plane: 0 => x>=c, 1 => x<=c, 2 => y>=c, 3 => y<=c
int clip_plane(const thread float2 *in, int n, int plane, float c,
               thread float2 *out) {
  int out_n = 0;
  const int axis = plane >> 1;
  const bool upper = (plane & 1) != 0;
  for (int i = 0; i < n; ++i) {
    const float2 a = in[i];
    const float2 b = in[(i + 1 == n) ? 0 : i + 1];
    const bool in_a = upper ? a[axis] <= c : a[axis] >= c;
    const bool in_b = upper ? b[axis] <= c : b[axis] >= c;
    if (in_a) out[out_n++] = a;
    if (in_a != in_b) {
      const float t = (c - a[axis]) / (b[axis] - a[axis]);
      float2 p = a + t * (b - a);
      p[axis] = c;
      out[out_n++] = p;
    }
  }
  return out_n;
}

// Overlap area of a convex quad with the unit cell [0,1]^2.
float unit_cell_area(const thread float2 *q) {
  float2 lo = min(min(q[0], q[1]), min(q[2], q[3]));
  float2 hi = max(max(q[0], q[1]), max(q[2], q[3]));
  if (hi.x <= 0.0f || lo.x >= 1.0f || hi.y <= 0.0f || lo.y >= 1.0f)
    return 0.0f;
  float2 a[8], b[8];
  for (int i = 0; i < 4; ++i) a[i] = q[i];
  int n = clip_plane(a, 4, 0, 0.0f, b);
  n = clip_plane(b, n, 1, 1.0f, a);
  n = clip_plane(a, n, 2, 0.0f, b);
  n = clip_plane(b, n, 3, 1.0f, a);
  if (n < 3) return 0.0f;
  // Shoelace relative to the first vertex, which keeps the terms small.
  float s = 0.0f;
  for (int i = 1; i + 1 < n; ++i) {
    const float2 u = a[i] - a[0];
    const float2 v = a[i + 1] - a[0];
    s += u.x * v.y - v.x * u.y;
  }
  return fabs(s) * 0.5f;
}

}  // namespace

// One thread per target cell: B[c] = sum of droplet overlap areas, scanning the
// source neighbourhood in canonical (sy, sx) order like the CPU reference.
kernel void tc_affine_coverage_gather(
    constant TcMetalCoverageParams &p [[buffer(0)]],
    device const TcMetalCoverageTile *tiles [[buffer(1)]],
    device float *out_b [[buffer(2)]],
    uint2 cell [[thread_position_in_grid]]) {
  const int lx = int(cell.x), ly = int(cell.y);
  const TcMetalCoverageTile t =
      tiles[(ly / TC_METAL_COVERAGE_TILE) * p.tiles_x +
            lx / TC_METAL_COVERAGE_TILE];
  const int cx = lx % TC_METAL_COVERAGE_TILE;
  const int cy = ly % TC_METAL_COVERAGE_TILE;
  const float2 anchor_cells = float2(t.base[0], t.base[1]);
  const float2 fwd_x = float2(p.fwd[0], p.fwd[2]);  // image of source x
  const float2 fwd_y = float2(p.fwd[1], p.fwd[3]);  // image of source y
  const float2 inv_x = float2(p.inv[0], p.inv[2]);
  const float2 inv_y = float2(p.inv[1], p.inv[3]);

  float2 lo = float2(INFINITY), hi = float2(-INFINITY);
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
      const float2 s = float2(t.inv0[0], t.inv0[1]) + inv_x * float(cx + i) +
                       inv_y * float(cy + j);
      lo = min(lo, s);
      hi = max(hi, s);
    }
  const float h = p.half_size;
  const int sx0 = max(0, t.anchor[0] + int(floor(lo.x - h - 0.5f)) - 1);
  const int sx1 = min(p.source_w, t.anchor[0] + int(ceil(hi.x + h - 0.5f)) + 2);
  const int sy0 = max(0, t.anchor[1] + int(floor(lo.y - h - 0.5f)) - 1);
  const int sy1 = min(p.source_h, t.anchor[1] + int(ceil(hi.y + h - 0.5f)) + 2);

  float B[3] = {0.0f, 0.0f, 0.0f};
  const float2 origin = anchor_cells - float2(cx, cy);
  for (int sy = sy0; sy < sy1; ++sy) {
    for (int sx = sx0; sx < sx1; ++sx) {
      const float x = float(sx - t.anchor[0]) + 0.5f;
      const float y = float(sy - t.anchor[1]) + 0.5f;
      float2 q[4];
      q[0] = origin + fwd_x * (x - h) + fwd_y * (y - h);
      q[1] = origin + fwd_x * (x + h) + fwd_y * (y - h);
      q[2] = origin + fwd_x * (x + h) + fwd_y * (y + h);
      q[3] = origin + fwd_x * (x - h) + fwd_y * (y + h);
      const float area = unit_cell_area(q);
      if (!(area > 0.0f)) continue;
      B[p.mono ? 0 : cfa_channel(sx, sy, p.bayer, p.ox, p.oy)] += area;
    }
  }
  const uint n = uint(p.cols) * uint(p.rows);
  const uint local = uint(ly) * uint(p.cols) + uint(lx);
  const int channels = p.mono ? 1 : 3;
  for (int c = 0; c < channels; ++c) out_b[uint(c) * n + local] = B[c];
}

// --- FORWARD_DRIZZLE v2: float32 port of forward_drizzle_v2_cpu.cpp ---------

namespace {

inline void count_add(device atomic_uint *counters, int which, uint v) {
  if (v) atomic_fetch_add_explicit(&counters[which], v, memory_order_relaxed);
}

// Calls add(plane, index, value) for every contribution of one droplet. `quad`
// is relative to the integer cell `origin`.
template <typename Add>
uint scatter_quad(const thread float2 *quad, int2 origin,
                  constant TcMetalParams &p, uint channel, float value,
                  float s2, const thread float *qv, Add add) {
  const float2 lo = min(min(quad[0], quad[1]), min(quad[2], quad[3]));
  const float2 hi = max(max(quad[0], quad[1]), max(quad[2], quad[3]));
  const int x0 = max(0, origin.x + int(floor(lo.x)));
  const int x1 = min(p.icols, origin.x + int(ceil(hi.x)));
  const int y0 = max(0, origin.y + int(floor(lo.y)));
  const int y1 = min(p.irows, origin.y + int(ceil(hi.y)));
  const bool finite_value = isfinite(value);
  uint overlaps = 0;
  for (int ty = y0; ty < y1; ++ty)
    for (int tx = x0; tx < x1; ++tx) {
      const float2 shift = float2(tx - origin.x, ty - origin.y);
      float2 q[4];
      for (int k = 0; k < 4; ++k) q[k] = quad[k] - shift;
      const float area = unit_cell_area(q);
      if (!(area > 0.0f)) continue;
      const uint out = channel * p.iplane + uint(ty) * uint(p.icols) + uint(tx);
      add(TC_PL_BG, out, area);
      if (finite_value) {
        add(TC_PL_A, out, area * value);
        add(TC_PL_BS, out, area);
        if (p.has_s2) add(TC_PL_S2, out, area * s2);
        if (p.qmask != 0u) {
          for (int k = 0; k < 4; ++k)
            if (p.qmask & (1u << k))
              add(TC_PL_QC + k, out,
                  area * (isfinite(qv[k]) && qv[k] > 0.0f ? qv[k] : 0.0f));
          if ((p.qmask & 8u) && isfinite(qv[3])) add(TC_PL_QAF, out, area);
        }
      }
      ++overlaps;
    }
  return overlaps;
}

struct PlaneAdd {
  device float *planes;
  uint stride;
  void operator()(int plane, uint index, float v) const {
    planes[uint(plane) * stride + index] += v;
  }
};
struct AtomicPlaneAdd {
  device atomic_float *planes;
  uint stride;
  void operator()(int plane, uint index, float v) const {
    atomic_fetch_add_explicit(&planes[uint(plane) * stride + index], v,
                              memory_order_relaxed);
  }
};

struct Clip {
  float lower, upper, mad;
  bool evaluated;
  uint bimodal_rejected;
};

void sort_records(device TcMetalRecord *r, uint n) {
  for (uint i = 1; i < n; ++i) {
    const TcMetalRecord key = r[i];
    uint j = i;
    while (j > 0) {
      const TcMetalRecord prev = r[j - 1];
      if (!(prev.x > key.x || (prev.x == key.x && prev.order > key.order)))
        break;
      r[j] = prev;
      --j;
    }
    r[j] = key;
  }
}

uint bimodal_veto(device const TcMetalRecord *r, thread uchar *accepted,
                  uint n, float mad, float gap_sigma) {
  if (!(mad > 0.0f) || !(gap_sigma > 0.0f)) return 0;
  uchar on[TC_METAL_MAX_SLOTS];
  uint m = 0;
  for (uint i = 0; i < n; ++i)
    if (accepted[i]) on[m++] = uchar(i);
  if (m < 4) return 0;
  uint split = 0;
  float best_gap = -1.0f;
  for (uint k = 1; k < m; ++k) {
    const float gap = r[on[k]].x - r[on[k - 1]].x;
    if (gap > best_gap) {
      best_gap = gap;
      split = k;
    }
  }
  if (!(best_gap > gap_sigma * mad)) return 0;
  float w_lo = 0.0f, w_hi = 0.0f;
  for (uint k = 0; k < split; ++k) w_lo += r[on[k]].b;
  for (uint k = split; k < m; ++k) w_hi += r[on[k]].b;
  const bool lo_minor = w_lo < w_hi;
  const uint minor_n = lo_minor ? split : m - split;
  const float minor_w = lo_minor ? w_lo : w_hi;
  const float total = w_lo + w_hi;
  if (minor_n < 2 || !(total > 0.0f) || !(minor_w < 0.5f * total)) return 0;
  const uint from = lo_minor ? 0 : split, to = lo_minor ? split : m;
  for (uint k = from; k < to; ++k) accepted[on[k]] = 0;
  return to - from;
}

// Records sorted by (x, order).
Clip clip_passes(device const TcMetalRecord *r, thread uchar *accepted, uint n,
                 int passes, float sigma_low, float sigma_high, bool bimodal,
                 float gap_sigma) {
  Clip out = {0.0f, 0.0f, 0.0f, false, 0};
  uchar ord[TC_METAL_MAX_SLOTS];
  float dev[TC_METAL_MAX_SLOTS];
  for (int pass = 0; pass < passes; ++pass) {
    float total = 0.0f;
    uint active = 0;
    for (uint i = 0; i < n; ++i)
      if (accepted[i]) {
        total += r[i].b;
        ++active;
      }
    if (active == 0) break;
    float median = 0.0f, cum = 0.0f;
    uint last = 0;
    bool picked = false;
    for (uint i = 0; i < n; ++i) {
      if (!accepted[i]) continue;
      last = i;
      cum += r[i].b;
      if (total > 0.0f && cum >= total / 2.0f) {
        median = r[i].x;
        picked = true;
        break;
      }
    }
    if (!picked) median = r[last].x;
    uint m = 0;
    for (uint i = 0; i < n; ++i) {
      if (!accepted[i]) continue;
      const float d = fabs(r[i].x - median);
      dev[i] = d;
      uint j = m++;
      while (j > 0 &&
             (dev[ord[j - 1]] > d ||
              (dev[ord[j - 1]] == d && r[ord[j - 1]].order > r[i].order))) {
        ord[j] = ord[j - 1];
        --j;
      }
      ord[j] = uchar(i);
    }
    float mad = dev[ord[m - 1]];
    if (total > 0.0f) {
      float c = 0.0f;
      for (uint k = 0; k < m; ++k) {
        c += r[ord[k]].b;
        if (c >= total / 2.0f) {
          mad = dev[ord[k]];
          break;
        }
      }
    }
    out.lower = median - sigma_low * mad;
    out.upper = median + sigma_high * mad;
    out.mad = mad;
    out.evaluated = true;
    bool changed = false;
    for (uint k = 0; k < m; ++k) {
      const float x = r[ord[k]].x;
      if (!(x >= out.lower && x <= out.upper)) {
        accepted[ord[k]] = 0;
        changed = true;
      }
    }
    if (!changed) break;
  }
  if (bimodal && out.evaluated)
    out.bimodal_rejected = bimodal_veto(r, accepted, n, out.mad, gap_sigma);
  return out;
}

// cfg.shared_frame_rejection: reject a frame in every channel when more than
// `consensus` of the channels that saw it rejected it.
void shared_rejection(device const TcMetalRecord *const thread *rec,
                      thread uchar accepted[3][TC_METAL_MAX_SLOTS],
                      const thread uint *n, const thread bool *ok, int nch,
                      float consensus) {
  uchar original[3][TC_METAL_MAX_SLOTS];
  for (int c = 0; c < nch; ++c)
    for (uint i = 0; ok[c] && i < n[c]; ++i) original[c][i] = accepted[c][i];
  for (int c = 0; c < nch; ++c) {
    if (!ok[c]) continue;
    for (uint i = 0; i < n[c]; ++i) {
      if (original[c][i]) continue;  // only rejected frames can lose a vote
      const uint order = rec[c][i].order;
      int total = 0, rejected = 0;
      for (int d = 0; d < nch; ++d) {
        if (!ok[d]) continue;
        for (uint j = 0; j < n[d]; ++j)
          if (rec[d][j].order == order) {
            ++total;
            if (!original[d][j]) ++rejected;
            break;
          }
      }
      if (total <= 1 || !(float(rejected) / float(total) > consensus)) continue;
      for (int d = 0; d < nch; ++d) {
        if (!ok[d]) continue;
        for (uint j = 0; j < n[d]; ++j)
          if (rec[d][j].order == order) {
            accepted[d][j] = 0;
            break;
          }
      }
    }
  }
}

void full_add(thread TcMetalFull &f, float b, float x, float sigma2, float g,
              float qc, float q0, float q1, float fine_exp, float medium_exp) {
  const float wgt[4] = {b, b * g * qc, b * g * powr(q0, fine_exp),
                        b * g * powr(q1, medium_exp)};
  for (int k = 0; k < 4; ++k) {
    f.wx[k] += wgt[k] * x;
    f.w[k] += wgt[k];
    f.w2[k] += wgt[k] * wgt[k];
  }
  f.ca += b * x;
  f.cb += b;
  f.cb2 += b * b;
  if (isfinite(sigma2) && sigma2 > 0.0f) {
    f.cs += b * sqrt(sigma2);
    f.cc += b * b * sigma2;
  }
  ++f.n_acc;
}

float smoothstep_edges(float e0, float e1, float x) {
  const float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// alpha_confidence.cpp weighted_percentile (Hazen, stable on ties).
float hazen(const thread float *v, const thread float *w, uint n, float p) {
  uchar idx[TC_METAL_MAX_SLOTS];
  for (uint i = 0; i < n; ++i) {
    uint j = i;
    while (j > 0 && v[idx[j - 1]] > v[i]) {
      idx[j] = idx[j - 1];
      --j;
    }
    idx[j] = uchar(i);
  }
  float total = 0.0f;
  for (uint i = 0; i < n; ++i) total += w[idx[i]];
  if (!(total > 0.0f)) return v[idx[0]];
  float cum = 0.0f, prev_cdf = 0.0f, prev = v[idx[0]];
  for (uint k = 0; k < n; ++k) {
    const float wk = w[idx[k]];
    cum += wk;
    const float cdf = (cum - 0.5f * wk) / total;
    const float val = v[idx[k]];
    if (p <= cdf) {
      if (k == 0 || cdf <= prev_cdf) return val;
      return prev + clamp((p - prev_cdf) / (cdf - prev_cdf), 0.0f, 1.0f) *
                        (val - prev);
    }
    prev_cdf = cdf;
    prev = val;
  }
  return v[idx[n - 1]];
}

// forward_drizzle_v2_profile_reduce over the accepted set. a_separation is the
// pixel confidence (v2 contract).
TcMetalProfile reduce_profiles(device const TcMetalRecord *r,
                               const thread uchar *accepted, uint n,
                               device const TcMetalMeta *meta,
                               constant TcMetalParams &p, float confidence,
                               bool fully_degraded) {
  TcMetalProfile out = {};
  float wx[4] = {0, 0, 0, 0}, w[4] = {0, 0, 0, 0}, w2[4] = {0, 0, 0, 0};
  float art_v[TC_METAL_MAX_SLOTS], art_w[TC_METAL_MAX_SLOTS];
  float res_v[TC_METAL_MAX_SLOTS], res_w[TC_METAL_MAX_SLOTS];
  uint n_art = 0, n_res = 0;
  float b_total = 0.0f, b_direct = 0.0f;
  for (uint i = 0; i < n; ++i) {
    if (!accepted[i]) continue;
    const TcMetalRecord c = r[i];
    const TcMetalMeta m = meta[c.order];
    const float wgt[4] = {c.b, c.b * m.g_eff * c.qc,
                          c.b * m.g_eff * powr(c.q0, p.fine_exp),
                          c.b * m.g_eff * powr(c.q1, p.medium_exp)};
    for (int k = 0; k < 4; ++k) {
      wx[k] += wgt[k] * c.x;
      w[k] += wgt[k];
      w2[k] += wgt[k] * wgt[k];
    }
    if (!(c.b > 0.0f)) continue;
    res_v[n_res] = m.residual_factor;
    res_w[n_res++] = c.b;
    b_total += c.b;
    if (m.is_direct) b_direct += c.b;
    if (c.qa >= 0.0f) {
      art_v[n_art] = clamp(c.qa, 0.0f, 1.0f);
      art_w[n_art++] = c.b;
    }
  }
  for (int k = 0; k < 4; ++k) {
    out.value[k] = NAN;
    if (!(w[k] > 0.0f)) continue;
    out.value[k] = wx[k] / w[k];
    out.weight_sum[k] = w[k];
    out.n_eff[k] = w2[k] > 0.0f ? (w[k] * w[k]) / w2[k] : 0.0f;
    out.support |= 1u << k;
  }
  // An empty contribution set yields all-zero alpha factors, but
  // a_separation still follows the confidence (CPU reference).
  out.a_separation = fully_degraded ? 0.0f : clamp(confidence, 0.0f, 1.0f);
  if (n_res == 0) return out;
  if (n_art >= 8) {
    out.a_artifact = smoothstep_edges(0.25f, 0.75f,
                                      hazen(art_v, art_w, n_art, 0.10f));
    out.artifact_applicable = 1;
  }
  const float direct = b_total > 0.0f ? b_direct / b_total : 0.0f;
  out.a_registration =
      min(smoothstep_edges(0.50f, 0.85f, direct),
          smoothstep_edges(0.55f, 0.90f, hazen(res_v, res_w, n_res, 0.20f)));
  return out;
}

void set_confidence(thread TcMetalResult &r, float cb, float cs, float cc) {
  if (!(cb > 0.0f)) {
    r.confidence = 0.0f;
    r.confidence_state = 0;  // no_source_support
  } else if (cc > 0.0f && isfinite(cc)) {
    r.confidence = (cs * cs) / (cs * cs + cc);
    r.confidence_state = 2;  // modeled
  } else {
    r.confidence = r.n_eff > 0.0f ? r.n_eff / (r.n_eff + 1.0f) : 0.0f;
    r.confidence_state = 1;  // fallback_n_eff
  }
}

}  // namespace

// Affine frame: one dispatch per colour class. Droplets of one class are far
// enough apart that no two share a target cell, so plain adds are race-free
// and the accumulation order is fixed.
kernel void tc_scatter_affine(
    constant TcMetalParams &p [[buffer(0)]],
    device const TcMetalItem *items [[buffer(1)]],
    device const TcMetalSrcTile *tiles [[buffer(2)]],
    device float *planes [[buffer(3)]],
    device atomic_uint *counters [[buffer(4)]],
    uint id [[thread_position_in_grid]]) {
  const TcMetalItem it = items[id];
  const TcMetalSrcTile t =
      tiles[uint(it.sy / TC_METAL_SRC_TILE) * uint(p.tiles_x) +
            it.sx / TC_METAL_SRC_TILE];
  const float x = float(it.sx % TC_METAL_SRC_TILE) + 0.5f;
  const float y = float(it.sy % TC_METAL_SRC_TILE) + 0.5f;
  const float h = p.half_size;
  const float2 base = float2(t.frac[0], t.frac[1]);
  const float2 fx = float2(p.fwd[0], p.fwd[2]);
  const float2 fy = float2(p.fwd[1], p.fwd[3]);
  float2 q[4];
  q[0] = base + fx * (x - h) + fy * (y - h);
  q[1] = base + fx * (x + h) + fy * (y - h);
  q[2] = base + fx * (x + h) + fy * (y + h);
  q[3] = base + fx * (x - h) + fy * (y + h);
  float qv[4] = {it.qv[0], it.qv[1], it.qv[2], it.qv[3]};
  const PlaneAdd add = {planes, uint(p.channels) * p.iplane};
  count_add(counters, TC_CNT_OVERLAPS,
            scatter_quad(q, int2(t.origin[0], t.origin[1]), p, it.channel,
                         it.value, it.s2, qv, add));
}

// Cached local-warp leaves: neighbouring leaves overlap, so atomic adds.
kernel void tc_scatter_leaves(
    constant TcMetalParams &p [[buffer(0)]],
    device const TcMetalLeaf *leaves [[buffer(1)]],
    device atomic_float *planes [[buffer(3)]],
    device atomic_uint *counters [[buffer(4)]],
    uint id [[thread_position_in_grid]]) {
  const TcMetalLeaf l = leaves[id];
  float2 q[4];
  for (int k = 0; k < 4; ++k) q[k] = float2(l.qx[k], l.qy[k]);
  float qv[4] = {l.qv[0], l.qv[1], l.qv[2], l.qv[3]};
  const AtomicPlaneAdd add = {planes, uint(p.channels) * p.iplane};
  count_add(counters, TC_CNT_OVERLAPS,
            scatter_quad(q, int2(l.origin[0], l.origin[1]), p, l.channel,
                         l.value, l.s2, qv, add));
}

// fold_native_range: one thread per native pixel, all channels.
kernel void tc_fold(
    constant TcMetalParams &p [[buffer(0)]],
    device const float *planes [[buffer(3)]],
    device atomic_uint *counters [[buffer(4)]],
    device TcMetalAcc *acc [[buffer(5)]],
    device uint *footprint [[buffer(6)]],
    device TcMetalRecord *res [[buffer(7)]],
    device TcMetalFull *full [[buffer(8)]],
    device const TcMetalMeta *meta [[buffer(9)]],
    uint2 cell [[thread_position_in_grid]]) {
  const int nx = int(cell.x), ny = int(cell.y);
  const uint px = uint(ny) * uint(p.ncols) + uint(nx);
  const uint stride = uint(p.channels) * p.iplane;
  const float inv_s2 = 1.0f / float(p.scale * p.scale);
  bool any_geo = false;
  bool has[3] = {false, false, false};
  float cx[3], cb[3], cs2[3], cq[3], cq0[3], cq1[3];
  uint candidates = 0, kept_count = 0;
  for (int c = 0; c < p.channels; ++c) {
    const uint pc = uint(c) * p.nplane + px;
    float a = 0.0f, b_src = 0.0f, b_geo = 0.0f, s2w = 0.0f;
    float qc_s = 0.0f, q0_s = 0.0f, q1_s = 0.0f, qa_s = 0.0f, qaf_s = 0.0f;
    uint geo_bits = 0, src_bits = 0;
    for (int iy = 0; iy < p.scale; ++iy)
      for (int ix = 0; ix < p.scale; ++ix) {
        const uint j = uint(iy * p.scale + ix);
        const uint idx = uint(c) * p.iplane +
                         uint(ny * p.scale + iy) * uint(p.icols) +
                         uint(nx * p.scale + ix);
        const float aj = planes[TC_PL_A * stride + idx];
        const float bsj = planes[TC_PL_BS * stride + idx];
        const float bgj = planes[TC_PL_BG * stride + idx];
        a += inv_s2 * aj;
        b_src += inv_s2 * bsj;
        b_geo += inv_s2 * bgj;
        if (p.has_s2) s2w += inv_s2 * planes[TC_PL_S2 * stride + idx];
        if (p.q_frame) {
          qc_s += inv_s2 * planes[TC_PL_QC * stride + idx];
          q0_s += inv_s2 * planes[TC_PL_Q0 * stride + idx];
          q1_s += inv_s2 * planes[TC_PL_Q1 * stride + idx];
          qa_s += inv_s2 * planes[TC_PL_QA * stride + idx];
          qaf_s += inv_s2 * planes[TC_PL_QAF * stride + idx];
        }
        if (bgj > 0.0f) geo_bits |= 1u << j;
        if (bsj > 0.0f) src_bits |= 1u << j;
      }
    TcMetalAcc s = acc[pc];
    s.supp |= geo_bits | (src_bits << 4);
    if (b_geo > 0.0f) {
      s.covb += b_geo;
      s.covb2 += b_geo * b_geo;
      any_geo = true;
    }
    if (!(b_src > 0.0f)) {
      acc[pc] = s;
      continue;
    }
    const float xv = a / b_src;
    const float s2c = p.has_s2 ? s2w / b_src : 0.0f;
    s.a += a;
    s.b += b_src;
    s.b2 += b_src * b_src;
    ++s.contrib;
    ++candidates;
    if (p.has_s2 && (!isfinite(s2c) || s2c < 0.0f)) {
      ++s.degraded;
    } else if (s2c > 0.0f) {
      s.confs += b_src * sqrt(s2c);
      s.confc += b_src * b_src * s2c;
    }
    const float qc = (p.qmask & 1u) ? qc_s / b_src : 1.0f;
    const float q0 = (p.qmask & 2u) ? q0_s / b_src : 1.0f;
    const float q1 = (p.qmask & 4u) ? q1_s / b_src : 1.0f;
    if (p.full_nonpilot) {
      has[c] = true;
      cx[c] = xv;
      cb[c] = b_src;
      cs2[c] = s2c;
      cq[c] = qc;
      cq0[c] = q0;
      cq1[c] = q1;
    }
    if (p.frame_kept) {
      const uint k = s.kept++;
      ++kept_count;
      if (k < uint(p.res_slots)) {
        TcMetalRecord r = {xv, b_src, s2c, p.frame_order,
                           1.0f, 1.0f, 1.0f, -1.0f};
        if (p.q_frame) {
          r.qc = qc;
          r.q0 = q0;
          r.q1 = q1;
          r.qa = ((p.qmask & 8u) && qaf_s > 0.0f) ? qa_s / b_src : -1.0f;
        }
        res[pc * uint(p.res_slots) + k] = r;
      }
    }
    acc[pc] = s;
  }
  if (p.full_nonpilot) {
    bool rej[3] = {false, false, false};
    int voters = 0, rejected = 0;
    for (int c = 0; c < p.channels; ++c) {
      if (!has[c]) continue;
      const device TcMetalFull &f = full[uint(c) * p.nplane + px];
      if (f.state != 1) continue;
      ++voters;
      if (!(isfinite(cx[c]) && cx[c] >= f.lo && cx[c] <= f.hi)) {
        rej[c] = true;
        ++rejected;
      }
    }
    if (p.shared_rejection && voters > 1 &&
        float(rejected) / float(voters) > p.consensus) {
      for (int c = 0; c < p.channels; ++c)
        if (has[c] && full[uint(c) * p.nplane + px].state == 1) rej[c] = true;
    }
    const float g = meta[p.frame_order].g_eff;
    uint n_rej = 0, n_acc = 0;
    for (int c = 0; c < p.channels; ++c) {
      if (!has[c]) continue;
      const uint pc = uint(c) * p.nplane + px;
      TcMetalFull f = full[pc];
      if (f.state != 1) continue;
      if (rej[c]) {
        ++f.n_rej;
        ++n_rej;
      } else {
        full_add(f, cb[c], cx[c], cs2[c], g, cq[c], cq0[c], cq1[c], p.fine_exp,
                 p.medium_exp);
        ++n_acc;
      }
      full[pc] = f;
    }
    count_add(counters, TC_CNT_FULL_REJ, n_rej);
    count_add(counters, TC_CNT_FULL_ACC, n_acc);
  }
  if (any_geo) ++footprint[px];
  count_add(counters, TC_CNT_CANDIDATES, candidates);
  count_add(counters, TC_CNT_KEPT, kept_count);
}

// Full-frame pilot barrier: freeze clip bounds, fold accepted pilot records.
kernel void tc_end_pilot(
    constant TcMetalParams &p [[buffer(0)]],
    device atomic_uint *counters [[buffer(4)]],
    device const TcMetalAcc *acc [[buffer(5)]],
    device TcMetalRecord *res [[buffer(7)]],
    device TcMetalFull *full [[buffer(8)]],
    device const TcMetalMeta *meta [[buffer(9)]],
    constant uint &first [[buffer(12)]],
    uint index [[thread_position_in_grid]]) {
  const uint px = first + index;
  device const TcMetalRecord *rec[3] = {res, res, res};
  uchar accepted[3][TC_METAL_MAX_SLOTS];
  uint n[3] = {0, 0, 0};
  bool ok[3] = {false, false, false};
  Clip bounds[3];
  for (int c = 0; c < p.channels; ++c) {
    const uint pc = uint(c) * p.nplane + px;
    const TcMetalAcc s = acc[pc];
    const uint kept = s.kept;
    if (!(s.b > 0.0f) || kept > uint(p.res_slots) || kept < uint(p.min_clip)) {
      count_add(counters, TC_CNT_NO_BOUNDS, s.contrib > 0 ? 1u : 0u);
      continue;
    }
    device TcMetalRecord *r = res + pc * uint(p.res_slots);
    sort_records(r, kept);
    rec[c] = r;
    n[c] = kept;
    for (uint i = 0; i < kept; ++i) accepted[c][i] = 1;
    Clip bd = clip_passes(r, accepted[c], kept, p.robust_passes, p.sigma_low,
                          p.sigma_high, p.bimodal != 0, p.gap_sigma);
    if (bd.bimodal_rejected > 0) {
      count_add(counters, TC_CNT_BIMODAL_REJ, bd.bimodal_rejected);
      count_add(counters, TC_CNT_BIMODAL_PIX, 1u);
      // Bounds recomputed on the post-veto set; its sweep is discarded.
      uchar copy[TC_METAL_MAX_SLOTS];
      for (uint i = 0; i < kept; ++i) copy[i] = accepted[c][i];
      const Clip again = clip_passes(r, copy, kept, 1, p.sigma_low,
                                     p.sigma_high, false, 0.0f);
      bd.lower = again.lower;
      bd.upper = again.upper;
      bd.mad = again.mad;
      bd.evaluated = again.evaluated;
    }
    bounds[c] = bd;
    ok[c] = true;
  }
  if (p.shared_rejection && p.channels > 1)
    shared_rejection(rec, accepted, n, ok, p.channels, p.consensus);
  for (int c = 0; c < p.channels; ++c) {
    if (!ok[c]) continue;
    const uint pc = uint(c) * p.nplane + px;
    TcMetalFull f = full[pc];
    if (bounds[c].evaluated && bounds[c].mad > 0.0f) {
      f.state = 1;
      f.lo = bounds[c].lower;
      f.hi = bounds[c].upper;
    } else {
      f.state = 2;
      count_add(counters, TC_CNT_DEGENERATE, 1u);
    }
    for (uint i = 0; i < n[c]; ++i) {
      if (!accepted[c][i]) continue;
      const TcMetalRecord r = rec[c][i];
      full_add(f, r.b, r.x, r.s2, meta[r.order].g_eff, r.qc, r.q0, r.q1,
               p.fine_exp, p.medium_exp);
    }
    full[pc] = f;
  }
}

kernel void tc_finalize(
    constant TcMetalParams &p [[buffer(0)]],
    device atomic_uint *counters [[buffer(4)]],
    device const TcMetalAcc *acc [[buffer(5)]],
    device const uint *footprint [[buffer(6)]],
    device TcMetalRecord *res [[buffer(7)]],
    device const TcMetalFull *full [[buffer(8)]],
    device const TcMetalMeta *meta [[buffer(9)]],
    device TcMetalResult *results [[buffer(10)]],
    device TcMetalProfile *profiles [[buffer(11)]],
    constant uint &first [[buffer(12)]],
    uint index [[thread_position_in_grid]]) {
  const uint px = first + index;
  device const TcMetalRecord *rec[3] = {res, res, res};
  uchar accepted[3][TC_METAL_MAX_SLOTS];
  uint n[3] = {0, 0, 0};
  bool ok[3] = {false, false, false};
  TcMetalResult out[3];
  const float subpixels = float(p.scale * p.scale);
  if (footprint[px] == p.frames && p.frames > 0)
    count_add(counters, TC_CNT_DENSE, 1u);
  for (int c = 0; c < p.channels; ++c) {
    const uint pc = uint(c) * p.nplane + px;
    const TcMetalAcc s = acc[pc];
    TcMetalResult r = {};
    r.contributors = s.contrib;
    r.degraded = s.degraded;
    r.b = s.b;
    r.n_eff = s.b2 > 0.0f ? s.b * s.b / s.b2 : 0.0f;
    r.geometry_fraction = float(popcount(s.supp & 0xFu)) / subpixels;
    r.source_fraction = float(popcount((s.supp >> 4) & 0xFu)) / subpixels;
    const bool no_support = !(s.b > 0.0f);
    const bool overflow = s.kept > uint(p.res_slots);
    const bool too_few = s.contrib < uint(p.min_candidates) ||
                         s.kept < uint(p.min_clip);
    if (no_support || overflow || too_few) {
      if (no_support) {
        r.robust_state = 0;  // no_source_support
        set_confidence(r, 0.0f, 0.0f, 0.0f);
      } else {
        r.value = s.a / s.b;
        // reservoir_overflow_fallback : too_few_candidates_fallback
        r.robust_state = overflow ? 11u : 1u;
        set_confidence(r, s.b, s.confs, s.confc);
      }
      if (p.emit_profiles) {
        TcMetalProfile pr = {};
        for (int k = 0; k < 4; ++k) pr.value[k] = NAN;
        if (s.b > 0.0f) {
          for (int k = 0; k < 4; ++k) {
            pr.value[k] = s.a / s.b;
            pr.weight_sum[k] = s.b;
            pr.n_eff[k] = r.n_eff;
          }
          pr.support = 0xFu;
        }
        profiles[pc] = pr;
      }
      results[pc] = r;
      continue;
    }
    device TcMetalRecord *records = res + pc * uint(p.res_slots);
    sort_records(records, s.kept);
    rec[c] = records;
    n[c] = s.kept;
    for (uint i = 0; i < s.kept; ++i) accepted[c][i] = 1;
    const Clip bd = clip_passes(records, accepted[c], s.kept, p.robust_passes,
                                p.sigma_low, p.sigma_high, p.bimodal != 0,
                                p.gap_sigma);
    if (bd.bimodal_rejected > 0) {
      count_add(counters, TC_CNT_BIMODAL_REJ, bd.bimodal_rejected);
      count_add(counters, TC_CNT_BIMODAL_PIX, 1u);
    }
    out[c] = r;
    ok[c] = true;
  }
  if (p.shared_rejection && p.channels > 1)
    shared_rejection(rec, accepted, n, ok, p.channels, p.consensus);
  for (int c = 0; c < p.channels; ++c) {
    if (!ok[c]) continue;
    const uint pc = uint(c) * p.nplane + px;
    TcMetalResult r = out[c];
    float ca = 0.0f, cb = 0.0f, cs = 0.0f, cc = 0.0f;
    for (uint i = 0; i < n[c]; ++i) {
      if (!accepted[c][i]) continue;
      const TcMetalRecord rc = rec[c][i];
      ca += rc.b * rc.x;
      cb += rc.b;
      if (isfinite(rc.s2) && rc.s2 > 0.0f) {
        cs += rc.b * sqrt(rc.s2);
        cc += rc.b * rc.b * rc.s2;
      }
    }
    r.value = cb > 0.0f ? ca / cb : 0.0f;
    r.robust_state = 9;  // primary_reservoir_sigma_clip
    set_confidence(r, cb, cs, cc);
    const bool fully_degraded =
        r.contributors > 0 && r.degraded == r.contributors;
    TcMetalProfile pr = {};
    if (p.emit_profiles)
      pr = reduce_profiles(rec[c], accepted[c], n[c], meta, p, r.confidence,
                           fully_degraded);
    if (p.full_frame) {
      // Replace the pilot-only value/profiles by the all-frame sums.
      const TcMetalFull f = full[pc];
      if (f.state == 2) {
        r.robust_state = 3;  // degenerate_scale
      } else if (f.state == 1 && f.cb > 0.0f) {
        r.value = f.ca / f.cb;
        r.robust_state = 12;  // primary_reservoir_pilot_full_frame
        r.n_eff = f.cb2 > 0.0f ? f.cb * f.cb / f.cb2 : 0.0f;
        set_confidence(r, f.cb, f.cs, f.cc);
        if (p.emit_profiles) {
          pr.support = 0;
          for (int k = 0; k < 4; ++k) {
            pr.value[k] = NAN;
            pr.weight_sum[k] = 0.0f;
            pr.n_eff[k] = 0.0f;
            if (!(f.w[k] > 0.0f)) continue;
            pr.value[k] = f.wx[k] / f.w[k];
            pr.weight_sum[k] = f.w[k];
            pr.n_eff[k] =
                f.w2[k] > 0.0f ? (f.w[k] * f.w[k]) / f.w2[k] : 0.0f;
            pr.support |= 1u << k;
          }
          pr.a_separation =
              fully_degraded ? 0.0f : clamp(r.confidence, 0.0f, 1.0f);
        }
      }
    }
    results[pc] = r;
    if (p.emit_profiles) profiles[pc] = pr;
  }
}
