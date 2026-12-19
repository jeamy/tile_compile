#pragma once

// Sensor-fixed pattern from the lights themselves (calibration.sensor_pattern).
//
// A pattern that stays fixed on the sensor while the sky drifts slowly and in
// one direction is not averaged away by the stack: it is smeared along the
// drift into streaks (walking noise). A master dark from few frames, taken on
// another day and at another temperature, matches it only in part and adds
// its own pixel noise. Here the pattern is measured from the session's
// calibrated lights: per time segment, the per-pixel temporal median of the
// unregistered frames (each CFA parity plane minus its own median) keeps what
// is fixed on the sensor and rejects the sky, which moves. Only its small
// scales are kept, and extended objects and star residues that the motion did
// not remove are masked to zero. A segment is corrected only when the sky
// moved enough (no single position holds more than max_shift_density of the
// frames within star_radius_px) and when the measured pattern variance is at
// least min_gain times the noise variance its own estimate adds.

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/image/static_defect_map.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace tile_compile::image {

struct SensorPatternSegment {
  std::size_t first = 0;  // [first, last) in the source's frame order
  std::size_t last = 0;
  // applied | skipped_insufficient_motion | skipped_low_gain
  std::string status;
  double max_shift_density = 0.0;  // share of frames within star_radius_px of one position
  double shift_spread_px = 0.0;    // RMS distance of the frame offsets from their mean
  double temporal_sigma = 0.0;     // per-pixel scatter over the frames (robust)
  double pattern_sigma = 0.0;      // robust sigma of the measured pattern (unmasked)
  double estimator_sigma = 0.0;    // noise the median of the segment adds
  double gain = 0.0;               // pattern_sigma^2 / estimator_sigma^2
  double object_fraction = 0.0;    // share of pixels masked as extended object
  double star_fraction = 0.0;      // share of pixels masked as star residue
  Matrix2Df pattern;               // to subtract; empty unless applied
};

struct SensorPatternResult {
  // ok (at least one segment applied) | none_applied |
  // skipped_insufficient_frames | disabled
  std::string status = "disabled";
  std::string reason;
  std::vector<SensorPatternSegment> segments;
};

/// Contiguous segments [first, last) of n frames: cfg.segments, fewer when a
/// segment would hold less than cfg.min_frames_per_segment; empty when n is
/// below min_frames_per_segment.
std::vector<std::pair<std::size_t, std::size_t>> sensor_pattern_segments(
    std::size_t n, const config::SensorPatternConfig &cfg);

/// Largest share of the offsets that lie within `radius` of one of them.
double max_shift_density(const std::vector<std::array<double, 2>> &offsets,
                         double radius);

struct SensorPatternFromMedian {
  Matrix2Df pattern;
  double pattern_sigma = 0.0;
  double object_fraction = 0.0;
  double star_fraction = 0.0;
};

/// The small-scale, masked pattern of a temporal median (sensor layout). osc
/// treats the four 2x2 parity planes separately.
SensorPatternFromMedian sensor_pattern_from_median(
    const Matrix2Df &median, const config::SensorPatternConfig &cfg, bool osc);

/// Measures the pattern of every segment of `source` (frames in session
/// order). memory_budget_bytes bounds the row band of all frames of a segment
/// held at once.
SensorPatternResult build_sensor_pattern(PilotFrameSource &source,
                                         const config::SensorPatternConfig &cfg,
                                         bool osc,
                                         std::size_t memory_budget_bytes);

}  // namespace tile_compile::image
