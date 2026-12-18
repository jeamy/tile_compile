#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "tile_compile/core/types.hpp"

namespace tile_compile::runner {

struct RegistrationShiftDiagnostics {
  float shift_magnitude = 0.0f;
  bool half_turn_family = false;
};

inline RegistrationShiftDiagnostics registration_shift_diagnostics(
    const WarpMatrix &w, int width, int height) {
  constexpr float kPi = 3.14159265358979323846f;
  RegistrationShiftDiagnostics diag;

  const float angle = std::atan2(w(0, 1), w(0, 0));
  const float angle_abs = std::fabs(std::remainder(angle, 2.0f * kPi));
  diag.half_turn_family = angle_abs > (0.75f * kPi);

  if (!diag.half_turn_family) {
    diag.shift_magnitude = std::hypot(w(0, 2), w(1, 2));
    return diag;
  }

  const float cx = 0.5f * static_cast<float>(std::max(0, width - 1));
  const float cy = 0.5f * static_cast<float>(std::max(0, height - 1));
  const float expected_tx = cx - (w(0, 0) * cx + w(0, 1) * cy);
  const float expected_ty = cy - (w(1, 0) * cx + w(1, 1) * cy);

  diag.shift_magnitude = std::hypot(w(0, 2) - expected_tx, w(1, 2) - expected_ty);
  return diag;
}

// A physical meridian flip changes the orientation of a temporally coherent
// part of a session.  Isolated half-turn solutions are the common 180-degree
// ambiguity of star-pattern matching and must not be admitted as valid model
// anchors.  Allow small holes so an occasional failed registration inside a
// real flip segment does not split it.
inline std::vector<uint8_t> persistent_half_turn_support(
    const std::vector<uint8_t> &candidates, int radius = 8,
    int minimum_support = 4) {
  std::vector<uint8_t> supported(candidates.size(), 0);
  if (radius < 0 || minimum_support <= 0) {
    return supported;
  }
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (candidates[i] == 0) {
      continue;
    }
    const size_t lo = i > static_cast<size_t>(radius)
                          ? i - static_cast<size_t>(radius)
                          : 0;
    const size_t hi = std::min(candidates.size(),
                               i + static_cast<size_t>(radius) + 1);
    int count = 0;
    for (size_t j = lo; j < hi; ++j) {
      count += candidates[j] != 0 ? 1 : 0;
    }
    supported[i] = count >= minimum_support ? 1 : 0;
  }
  return supported;
}

// Local orientation consensus for the orientation-outlier check.
//
// Alt/Az field rotation is smooth within a session, but a run may hold several
// sessions (other nights, the other side of the meridian) whose orientations
// differ by anything up to 180 degrees, and the high-cc anchors may all sit in
// one of them. A single polynomial over the frame index then extrapolates far
// beyond its anchors and rejects correct frames (M16 VIS 2026-12-17: 47 anchors
// in one 45-frame group, 483 of 581 frames rejected).
//
// Instead, each frame is compared with the nearest anchors before it and,
// separately, after it (frames in index order = acquisition order). A side is
// usable with at least `min_side_anchors` anchors among the `side_window`
// nearest ones, searched at most `max_reach` indices away. The frame's
// deviation is the smaller of the usable sides' |median wrapped angle
// difference|, so a frame at a session boundary agrees with its own side,
// while an isolated false match disagrees with both. A frame without a usable
// side is not judged.
struct OrientationConsensus {
  bool judged = false;
  float deviation_rad = 0.0f;  // >= 0, in [0, pi]
};

inline std::vector<OrientationConsensus> local_orientation_consensus(
    const std::vector<float> &angle_rad, const std::vector<uint8_t> &valid,
    const std::vector<uint8_t> &anchor, int side_window = 12,
    int min_side_anchors = 4, int max_reach = 60,
    float step_rad = 0.2617994f) {
  constexpr float kTwoPi = 6.2831853071795864f;
  const int n = static_cast<int>(angle_rad.size());
  std::vector<OrientationConsensus> out(angle_rad.size());
  std::vector<float> diffs, part;
  auto median_dev = [&](size_t count) {
    part.assign(diffs.begin(), diffs.begin() + static_cast<long>(count));
    std::sort(part.begin(), part.end());
    const size_t m = part.size() / 2;
    const float med = part.size() % 2 ? part[m] : 0.5f * (part[m - 1] + part[m]);
    return std::fabs(std::remainder(med, kTwoPi));
  };
  for (int i = 0; i < n; ++i) {
    if (valid[static_cast<size_t>(i)] == 0) continue;
    for (const int dir : {-1, 1}) {
      diffs.clear();
      for (int j = i + dir; j >= 0 && j < n && std::abs(j - i) <= max_reach &&
                            static_cast<int>(diffs.size()) < side_window;
           j += dir) {
        if (valid[static_cast<size_t>(j)] == 0 || anchor[static_cast<size_t>(j)] == 0) continue;
        diffs.push_back(std::remainder(angle_rad[static_cast<size_t>(j)] -
                                           angle_rad[static_cast<size_t>(i)],
                                       kTwoPi));
      }
      if (static_cast<int>(diffs.size()) < min_side_anchors) continue;
      // Unwrap around the nearest anchor so differences near +-pi do not
      // split into two halves whose mean is ~0.
      const float d0 = diffs.front();
      for (float &d : diffs) d = d0 + std::remainder(d - d0, kTwoPi);
      // The whole window, and the run of anchors up to the first jump
      // between neighbouring anchors (a meridian flip inside the window):
      // the nearest side of a flip judges a frame on its own. Slow field
      // rotation never jumps between neighbours; a single false match
      // among agreeing neighbours still deviates in both.
      size_t run = 1;
      while (run < diffs.size() &&
             std::fabs(std::remainder(diffs[run] - diffs[run - 1], kTwoPi)) <= step_rad)
        ++run;
      float dev = median_dev(diffs.size());
      if (run < diffs.size() && static_cast<int>(run) >= min_side_anchors)
        dev = std::min(dev, median_dev(run));
      auto &o = out[static_cast<size_t>(i)];
      if (!o.judged || dev < o.deviation_rad) o.deviation_rad = dev;
      o.judged = true;
    }
  }
  return out;
}

} // namespace tile_compile::runner
