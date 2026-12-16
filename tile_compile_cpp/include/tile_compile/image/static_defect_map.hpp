#pragma once

// Cross-frame static defect map in sensor space (plan
// docs/sensor_defect_map_und_support_gate_plan_2026-12-15_de.md, part 1).
//
// Fixed single-site defects (hot and cold pixels) are found in unregistered
// sensor coordinates from K pilot frames spread over the session: a
// parity-true local residual per frame, normalized by its own robust noise,
// a temporal median, and an empirical per-parity normalization against PRNU.
// Stars are protected by motion, not by shape: hot pixels are searched only
// where the sky moved across the pilot frames (a local displacement map from
// tile phase correlation and a rigid transform per pilot pair).

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tile_compile::image {

/// One repaired sensor site. type: +1 hot, -1 cold.
struct StaticDefectPixel {
  std::int32_t y = 0;
  std::int32_t x = 0;
  std::int8_t type = 0;
  float z_score = 0.0f;
};

/// Rigid transform p' = R(theta) p + t in sensor pixel coordinates (x right,
/// y down), mapping pilot frame 0 to pilot frame k.
struct PilotTransform {
  std::size_t frame_index = 0;  // index into the session's frame list
  double theta = 0.0;           // radians
  double tx = 0.0;
  double ty = 0.0;
  int valid_tiles = 0;
  int inlier_tiles = 0;
  bool rigid = false;     // false: translation model chosen (theta == 0)
  bool direct = false;    // measured directly against pilot frame 0
  int anchor_pilot = -1;  // pilot index measured against; -1: chained pair
  bool measured = true;   // false: no valid tile, identity kept
};

/// Displacement of sensor point (x, y) under t.
double pilot_displacement(const PilotTransform &t, double x, double y);

/// Rigid / translation estimate from point correspondences a -> b, exactly as
/// the pilot drift uses it: deterministic exhaustive 2-point search, Kabsch
/// refit on the inliers, model selection translation vs rigid. Exposed for
/// tests.
struct PointPair {
  double ax = 0, ay = 0, bx = 0, by = 0;
};
PilotTransform fit_pilot_transform(const std::vector<PointPair> &pairs,
                                   double inlier_px, bool force_rigid = false);

/// Exact median and MAD (median of |v - median|) of per-group values in
/// constant memory: a two-stage 16+16 bit radix histogram over the
/// order-preserving key of each float. `sweep` is called several times; each
/// call must emit the same values in any order through the callback
/// (group, value). Non-finite values must not be emitted. The result is bit
/// equal to core::median_of / core::mad_of on the same values.
struct GroupMedianMad {
  float median = 0.0f;
  float mad = 0.0f;
  std::uint64_t count = 0;
};
using ValueSweep =
    std::function<void(const std::function<void(int, float)> &emit)>;
std::vector<GroupMedianMad> exact_median_mad_radix(const ValueSweep &sweep,
                                                   int groups);

/// Source of pilot frames. read_rows returns rows [row0, row0 + rows) of the
/// frame as a rows x width matrix.
class PilotFrameSource {
public:
  virtual ~PilotFrameSource() = default;
  virtual std::size_t count() const = 0;
  virtual int width() const = 0;
  virtual int height() const = 0;
  virtual Matrix2Df read(std::size_t k) = 0;
  virtual Matrix2Df read_rows(std::size_t k, int row0, int rows) = 0;
  /// Index of pilot k in the session's frame list (for the artifact).
  virtual std::size_t frame_index(std::size_t k) const { return k; }
};

struct StaticDefectStats {
  std::string status = "disabled";  // ok | capped | vetoed_excessive_candidates |
                                    // skipped_insufficient_frames |
                                    // skipped_memory_budget | disabled
  std::string reason;
  int pilot_frames = 0;
  int proxy_step = 0;
  int stripe_rows = 0;
  int stripes = 0;
  double d_min = 0.0;
  double d_max = 0.0;
  double rest_zone_fraction = 0.0;
  double transition_zone_fraction = 0.0;
  double moving_zone_fraction = 0.0;
  std::uint64_t candidates = 0;        // after all tests, before the cap
  std::uint64_t rest_zone_rejected = 0;
  std::uint64_t isolation_rejected = 0;
  std::uint64_t dust_rejected = 0;
  std::uint64_t presence_rejected = 0;
  std::uint64_t hot = 0;
  std::uint64_t cold = 0;
  std::array<float, 4> sigma_med{{0, 0, 0, 0}};
  std::array<float, 4> med_zmed{{0, 0, 0, 0}};
  int parities = 1;
};

struct StaticDefectMapResult {
  StaticDefectStats stats;
  std::vector<StaticDefectPixel> pixels;  // sorted by (y, x)
  std::vector<PilotTransform> transforms;  // T_{0->k}, k = 0..K-1
  std::string hash;                         // empty unless pixels are applied
};

/// Builds the map. osc selects the Bayer-parity neighbourhood (same-parity
/// neighbours at distance 2) and the green-plane drift proxy; bayer is the
/// pattern string ("RGGB", ...) used to locate the green sites.
/// memory_budget_bytes bounds the stripe buffers (z_k as int16 for all pilot
/// frames, the per-pixel temporal median and presence count).
StaticDefectMapResult build_static_defect_map(
    PilotFrameSource &source, const config::StaticDefectMapConfig &cfg,
    bool osc, const std::string &bayer, std::size_t memory_budget_bytes);

/// SHA-256 over the canonical effective config and the sorted (y, x, type)
/// list; empty when the list is empty.
std::string static_defect_map_hash(const config::StaticDefectMapConfig &cfg,
                                   const std::vector<StaticDefectPixel> &pixels);

/// Replaces every listed site by the median of its valid same-parity
/// neighbours (OSC: distance 2; mono: the 3x3 ring) that are not themselves
/// listed. A site without such a neighbour stays and is counted. `pixels`
/// must be sorted by (y, x). Returns the number of unrepaired sites.
std::size_t apply_static_defect_map_inplace(
    Matrix2Df &img, const std::vector<StaticDefectPixel> &pixels, bool osc);

}  // namespace tile_compile::image
