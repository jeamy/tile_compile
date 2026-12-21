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
//
// The scales above smooth_px (coarse: true) cannot be told from the sky by a
// median of unmoved frames. They are measured once for the session from the
// motion itself: sky and pattern are separated in coarse cells, each frame
// placed by its measured offset. The pattern's box mean of smooth_px is added
// to the small scales of every corrected segment, and the sky found this way
// is taken out of the segment's median before the small scales are measured,
// so a galaxy is no longer left uncorrected under the object mask.

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/image/static_defect_map.hpp"

#include <opencv2/core.hpp>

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
  double coarse_sigma = 0.0;       // RMS of the coarse part of the pattern (0 without it)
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
/// treats the four 2x2 parity planes separately. threshold_from: the median
/// before a sky model was taken out of it; the object mask then uses the
/// larger of the two scatters.
SensorPatternFromMedian sensor_pattern_from_median(
    const Matrix2Df &median, const config::SensorPatternConfig &cfg, bool osc,
    const Matrix2Df *threshold_from = nullptr);

struct SensorPatternCoarse {
  cv::Mat pattern;  // fixed on the sensor, coarse cells, median 0
  cv::Mat sky;      // the sky at the key frame's position, coarse cells
  cv::Mat valid;    // CV_8U, 0 where the pattern could not be measured (set to 0)
};

/// Separates what is fixed on the sensor from what moves with the sky.
/// `frames` are one parity plane in coarse cells (level removed), `offsets`
/// the position of the sky in each of them, in cells. The sky is the median
/// of the frames moved back, the pattern the median of the frames without the
/// moved sky; starting from no pattern and stopping early keeps what the
/// motion cannot tell apart in the sky, so a sky that stands still yields no
/// pattern.
SensorPatternCoarse sensor_pattern_coarse(
    const std::vector<cv::Mat> &frames,
    const std::vector<std::array<double, 2>> &offsets);

/// Measures the pattern of every segment of `source` (frames in session
/// order). memory_budget_bytes bounds the row band of all frames of a segment
/// held at once.
SensorPatternResult build_sensor_pattern(PilotFrameSource &source,
                                         const config::SensorPatternConfig &cfg,
                                         bool osc,
                                         std::size_t memory_budget_bytes);

}  // namespace tile_compile::image
