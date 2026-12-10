#include "tile_compile/metrics/robust_stats.hpp"
#include "tile_compile/core/utils.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tile_compile::metrics {
namespace {

std::vector<float> finite_only(const std::vector<float> &values) {
  std::vector<float> out;
  out.reserve(values.size());
  for (float v : values)
    if (std::isfinite(v)) out.push_back(v);
  return out;
}

// Drops the non-finite values in place (the medians only need the multiset).
void keep_finite(std::vector<float> &values) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](float v) { return !std::isfinite(v); }),
               values.end());
}

float positive_floor() {
  return std::nextafter(0.0f, 1.0f);
}

// Order-preserving map of a float's bits to an unsigned key (finite values;
// -0 maps just below +0).
inline std::uint32_t order_key(float v) {
  const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Radix selection of the order statistic of rank `hi` and, if want_lo, of
// rank hi-1, in three histogram passes over 11/11/10 key bits; each pass keeps
// only the elements of the bin holding rank hi, swapped to the front of `v`
// (so `v` stays a permutation of its input). Rank hi-1 either stays in that bin or is the largest element of the
// lower bins of the same pass, taken during the compaction.
void radix_select(std::vector<float> &v, std::size_t hi, bool want_lo,
                  float &out_hi, float &out_lo) {
  constexpr int kShift[3] = {21, 10, 0};
  constexpr std::uint32_t kMask[3] = {0x7ffu, 0x7ffu, 0x3ffu};
  std::array<std::size_t, 2048> hist;
  std::size_t n = v.size();
  std::size_t k = hi;
  bool lo_found = !want_lo;
  std::uint32_t lo_key = 0;
  for (int level = 0; level < 3; ++level) {
    const int sh = kShift[level];
    const std::uint32_t mask = kMask[level];
    hist.fill(0);
    for (std::size_t i = 0; i < n; ++i) ++hist[(order_key(v[i]) >> sh) & mask];
    std::size_t below = 0;
    std::uint32_t bin = 0;
    while (below + hist[bin] <= k) below += hist[bin++];
    // Rank k-1 lies below this bin iff k is the bin's first rank.
    const bool lo_below = !lo_found && k == below;
    std::size_t j = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const float x = v[i];
      const std::uint32_t key = order_key(x);
      const std::uint32_t b = (key >> sh) & mask;
      if (b == bin) {
        std::swap(v[j++], v[i]);
      } else if (lo_below && b < bin && key >= lo_key) {
        lo_key = key;
      }
    }
    if (lo_below) lo_found = true;
    n = j;
    k -= below;
  }
  // The survivors share every key bit: rank hi is any of them.
  out_hi = v[0];
  if (!want_lo) return;
  if (lo_found && lo_key != 0u) {
    const std::uint32_t u =
        (lo_key & 0x80000000u) ? (lo_key & 0x7fffffffu) : ~lo_key;
    out_lo = std::bit_cast<float>(u);
  } else {
    out_lo = out_hi;  // rank hi-1 is in the same final bin: the same value
  }
}

// Below this size nth_element is the faster selection.
constexpr std::size_t kRadixSelectMin = 4096;

} // namespace

float median_select_finite(std::vector<float> &values) {
  if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
  const size_t mid = values.size() / 2;
  const bool even = values.size() % 2 == 0;
  if (values.size() >= kRadixSelectMin) {
    float upper = 0.0f, lower = 0.0f;
    radix_select(values, mid, even, upper, lower);
    return even ? 0.5f * (lower + upper) : upper;
  }
  std::nth_element(values.begin(), values.begin() + mid, values.end());
  const float upper = values[mid];
  if (!even)
    return upper;
  const float lower =
      *std::max_element(values.begin(), values.begin() + mid);
  return 0.5f * (lower + upper);
}

namespace {

// robust_median's selection on an all-finite, non-empty buffer, in place
// (no non-finite filtering pass, no copy). Same value as robust_median.
float median_inplace_finite(std::vector<float> &values) {
  return median_select_finite(values);
}

} // namespace

float robust_median(std::vector<float> values) {
  values.erase(
      std::remove_if(values.begin(), values.end(),
                     [](float value) { return !std::isfinite(value); }),
      values.end());
  if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
  const size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + mid, values.end());
  const float upper = values[mid];
  if (values.size() % 2 != 0)
    return upper;
  const float lower =
      *std::max_element(values.begin(), values.begin() + mid);
  return 0.5f * (lower + upper);
}

float robust_mad(const std::vector<float> &values, float center) {
  if (!std::isfinite(center)) return std::numeric_limits<float>::quiet_NaN();
  std::vector<float> dev;
  dev.reserve(values.size());
  for (float v : values)
    if (std::isfinite(v)) dev.push_back(std::abs(v - center));
  return robust_median(std::move(dev));
}

float eps_scale(std::vector<float> finite) {
  keep_finite(finite);
  if (finite.empty()) return positive_floor();
  // One scratch buffer reused for all three selections instead of a fresh
  // frame-sized copy per statistic (the medians only need the multiset).
  std::vector<float> scratch;
  scratch.reserve(finite.size());
  for (float v : finite) scratch.push_back(std::abs(v));
  const float med_abs = median_inplace_finite(scratch);
  // The median is selected on `finite` itself, still in input order (as on a
  // copy before); the deviations below only need the multiset.
  const float med = median_inplace_finite(finite);
  for (std::size_t i = 0; i < finite.size(); ++i)
    finite[i] = std::abs(finite[i] - med);
  const float mad = median_inplace_finite(finite);
  return std::max(positive_floor(), robust_eps_rel * std::max(med_abs, mad));
}

float eps_noise(std::vector<float> finite) {
  keep_finite(finite);
  if (finite.empty()) return positive_floor();
  const float med = median_inplace_finite(finite);  // see eps_scale
  for (std::size_t i = 0; i < finite.size(); ++i)
    finite[i] = std::abs(finite[i] - med);
  return std::max(positive_floor(),
                  robust_eps_rel * median_inplace_finite(finite));
}

std::vector<float> robust_zscore_eps_scale(const std::vector<float> &values) {
  std::vector<float> out(values.size(), std::numeric_limits<float>::quiet_NaN());
  const auto finite = finite_only(values);
  if (finite.empty()) return out;
  const float med = robust_median(finite);
  const float mad = robust_mad(finite, med);
  if (!(mad > 0.0f) || !std::isfinite(mad)) {
    for (size_t i = 0; i < values.size(); ++i)
      if (std::isfinite(values[i])) out[i] = 0.0f;
    return out;
  }
  const float eps = std::max(positive_floor(), robust_eps_rel * std::max(std::abs(med), mad));
  const float scale = std::max(core::kMadToSigma * mad, eps);
  for (size_t i = 0; i < values.size(); ++i)
    if (std::isfinite(values[i])) out[i] = (values[i] - med) / scale;
  return out;
}

} // namespace tile_compile::metrics
