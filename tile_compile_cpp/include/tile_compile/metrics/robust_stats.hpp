#pragma once

#include <vector>

namespace tile_compile::metrics {

inline constexpr float robust_eps_rel = 1.0e-6f;

// Empty-input convention: robust_median and robust_mad return NaN on empty or
// non-finite center, signalling "no data" to callers. This differs from
// core::median_of / core::mad_of which return 0.0f. eps_scale and eps_noise
// return a positive floor value when no finite values are available.
float robust_median(std::vector<float> values);  // returns NaN if empty
float robust_mad(const std::vector<float> &values, float center);  // returns NaN if center non-finite or empty
// By value: callers handing over a temporary have it moved, not copied.
float eps_scale(std::vector<float> values);
float eps_noise(std::vector<float> values);
std::vector<float> robust_zscore_eps_scale(const std::vector<float> &values);

// Median of all-finite `values` (NaN if empty), permuting them: the
// n/2-th order statistic, for even n averaged with the (n/2-1)-th as
// 0.5f*(lo+hi) --- the value of nth_element plus max_element. Large inputs
// take a radix selection over the float bits, which orders -0 below +0 where
// nth_element treats them as equal, so the two can differ only in the sign of
// a zero median when the input holds -0. eps_scale and eps_noise use it.
float median_select_finite(std::vector<float> &values);

} // namespace tile_compile::metrics
