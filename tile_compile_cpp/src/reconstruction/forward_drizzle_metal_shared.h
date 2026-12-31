// Buffer layouts shared by the Metal host code and the shader.
#pragma once

#define TC_METAL_COVERAGE_TILE 32

// Per target tile; all floats are small offsets relative to the tile origin and
// the integer source anchor, computed in fp64 on the host (plan section 6, N1).
struct TcMetalCoverageTile {
  float base[2];     // cell coordinates of the anchor, relative to the tile
  float inv0[2];     // source position of the tile origin, relative to anchor
  int anchor[2];     // integer source anchor
};

struct TcMetalCoverageParams {
  float fwd[4];      // internal_scale * source_to_canvas linear part
  float inv[4];      // canvas_to_source linear part / internal_scale
  float half_size;
  int cols, rows, tiles_x;
  int source_w, source_h;
  int bayer, ox, oy, mono;
};

// --- FORWARD_DRIZZLE v2 kernel ---------------------------------------------

#define TC_METAL_SRC_TILE 64
#define TC_METAL_MAX_SLOTS 128
// Frame planes per (channel, internal cell).
#define TC_PL_A 0
#define TC_PL_BS 1
#define TC_PL_BG 2
#define TC_PL_S2 3
#define TC_PL_QC 4
#define TC_PL_Q0 5
#define TC_PL_Q1 6
#define TC_PL_QA 7
#define TC_PL_QAF 8
#define TC_PL_COUNT 9

// One active source sample of an affine frame (value, sigma2 and quality are
// decoded on the host). qv: NaN = veto / absent.
struct TcMetalItem {
  unsigned short sx, sy;
  float value, s2;
  float qv[4];
  unsigned int channel;
};

// One cached local-warp leaf: corners relative to the integer cell `origin`.
struct TcMetalLeaf {
  int origin[2];
  float qx[4], qy[4];
  float value, s2;
  float qv[4];
  unsigned int channel;
};

// Affine mapping of one source tile: cell = origin + frac + fwd * local_src.
struct TcMetalSrcTile {
  int origin[2];
  float frac[2];
};

struct TcMetalMeta {
  float g_eff;
  float residual_factor;
  unsigned int is_direct;
};

struct TcMetalParams {
  int icols, irows, ncols, nrows;
  int channels, scale, res_slots, tiles_x;
  unsigned int iplane, nplane;
  float fwd[4];
  float half_size;
  int has_s2, emit_profiles, q_frame;
  unsigned int qmask, frame_order, frames;
  int frame_kept, full_nonpilot, shared_rejection, bimodal;
  float consensus, gap_sigma, sigma_low, sigma_high;
  float fine_exp, medium_exp;
  int min_clip, min_candidates, robust_passes, full_frame;
};

// Band accumulators per (pixel, channel).
struct TcMetalAcc {
  float a, b, b2, covb, covb2, confs, confc;
  unsigned int contrib, kept, supp, degraded;
};

struct TcMetalRecord {
  float x, b, s2;
  unsigned int order;
  float qc, q0, q1, qa;
};

struct TcMetalFull {
  float wx[4], w[4], w2[4];
  float ca, cb, cb2, cs, cc, lo, hi;
  unsigned int n_acc, n_rej, state;
};

struct TcMetalResult {
  float value, b, n_eff, confidence;
  float geometry_fraction, source_fraction;
  unsigned int contributors, robust_state, confidence_state, degraded;
};

struct TcMetalProfile {
  float value[4], weight_sum[4], n_eff[4];
  unsigned int support;  // bit k = profile k
  float a_separation, a_artifact, a_registration;
  unsigned int artifact_applicable;
};

// Indices into the per-submission counter buffer.
#define TC_CNT_OVERLAPS 0
#define TC_CNT_CANDIDATES 1
#define TC_CNT_KEPT 2
#define TC_CNT_FULL_REJ 3
#define TC_CNT_FULL_ACC 4
#define TC_CNT_NO_BOUNDS 5
#define TC_CNT_BIMODAL_REJ 6
#define TC_CNT_BIMODAL_PIX 7
#define TC_CNT_DEGENERATE 8
#define TC_CNT_DENSE 9
#define TC_CNT_COUNT 10
