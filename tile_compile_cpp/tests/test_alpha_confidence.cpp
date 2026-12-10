// M6 tests for A_separation / A_artifact / A_registration (plan 14.4) --- the
// adaptive-alpha confidence factors derived from per-frame stripe statistics.

#include "tile_compile/reconstruction/alpha_confidence.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace tile_compile::reconstruction;
using Catch::Approx;

TEST_CASE("weighted_percentile: equal weights reduce to the ordinary Hazen "
          "percentile") {
  const std::vector<double> v{1, 2, 3, 4, 5};
  const std::vector<double> w(5, 1.0);
  REQUIRE(weighted_percentile(v, w, 0.5) == Approx(3.0));
  REQUIRE(weighted_percentile(v, w, 0.9) == Approx(5.0));
  REQUIRE(weighted_percentile(v, w, 0.0) == Approx(1.0));
  REQUIRE(weighted_percentile(v, w, 1.0) == Approx(5.0));
  REQUIRE(weighted_percentile(v, w, 0.1) == Approx(1.0));
}

TEST_CASE("weighted_percentile: weights shift the percentile toward the "
          "heavier samples") {
  const std::vector<double> v{10, 20};
  const std::vector<double> w{3, 1};  // total 4
  // Hazen CDF: 0.375 at v=10, 0.875 at v=20. p=0.5 -> 10 + 0.25*(20-10).
  REQUIRE(weighted_percentile(v, w, 0.5) == Approx(12.5));
  REQUIRE(weighted_percentile(v, w, 0.375) == Approx(10.0));
}

TEST_CASE("weighted_percentile: validation") {
  const std::vector<double> v{1, 2, 3};
  REQUIRE_THROWS(weighted_percentile(v, std::vector<double>{1, 2}, 0.5));
  REQUIRE(std::isnan(weighted_percentile({}, {}, 0.5)));
}

namespace {
AlphaFactorContribution mk(double b, double q, double art, bool direct,
                           double resid) {
  return AlphaFactorContribution{b, q, art, direct, resid};
}
}  // namespace

TEST_CASE("alpha confidence: empty contribution set -> all factors zero") {
  auto f = compute_alpha_confidence_channel({});
  REQUIRE(f.a_separation == Approx(0.0));
  REQUIRE(f.a_artifact == Approx(0.0));
  REQUIRE(f.a_registration == Approx(0.0));
  REQUIRE_FALSE(f.artifact_applicable);
}

TEST_CASE("alpha confidence: A_separation is 0 for a uniform Q population and "
          "saturates for a wide Q spread") {
  std::vector<AlphaFactorContribution> flat, wide;
  for (int i = 0; i < 12; ++i) {
    flat.push_back(mk(1.0, 0.5, 1.0, true, 1.0));
    wide.push_back(mk(1.0, i < 6 ? 0.15 : 0.85, 1.0, true, 1.0));
  }
  REQUIRE(compute_alpha_confidence_channel(flat).a_separation == Approx(0.0));
  // spread q_p90 - q_p50 ~ 0.7 >> full_quality_separation 0.20 -> ~1.
  REQUIRE(compute_alpha_confidence_channel(wide).a_separation > 0.99);
}

TEST_CASE("alpha confidence: A_artifact needs >= min_artifact_contributors "
          "valid a_f, and a low-artifact tail pulls the weighted p10 down") {
  std::vector<AlphaFactorContribution> few, clean, tail;
  for (int i = 0; i < 5; ++i) few.push_back(mk(1.0, 0.5, 0.9, true, 1.0));
  for (int i = 0; i < 10; ++i) clean.push_back(mk(1.0, 0.5, 0.95, true, 1.0));
  for (int i = 0; i < 10; ++i)
    tail.push_back(mk(1.0, 0.5, i < 8 ? 0.95 : 0.10, true, 1.0));

  auto ffew = compute_alpha_confidence_channel(few);
  REQUIRE_FALSE(ffew.artifact_applicable);
  REQUIRE(ffew.a_artifact == Approx(0.0));

  auto fclean = compute_alpha_confidence_channel(clean);
  REQUIRE(fclean.artifact_applicable);
  REQUIRE(fclean.a_artifact > 0.99);  // a_p10 ~ 0.95 -> smoothstep(0.25,0.75)=1

  auto ftail = compute_alpha_confidence_channel(tail);
  REQUIRE(ftail.artifact_applicable);
  REQUIRE(ftail.a_artifact < fclean.a_artifact);  // tail drags p10 down
}

TEST_CASE("alpha confidence: a non-finite artifact_conf is 'not applicable' "
          "and excluded from the count") {
  std::vector<AlphaFactorContribution> v;
  for (int i = 0; i < 7; ++i) v.push_back(mk(1.0, 0.5, 0.9, true, 1.0));
  for (int i = 0; i < 5; ++i)
    v.push_back(mk(1.0, 0.5, std::numeric_limits<double>::quiet_NaN(), true,
                   1.0));
  // Only 7 finite a_f < 8 -> not applicable.
  auto f = compute_alpha_confidence_channel(v);
  REQUIRE_FALSE(f.artifact_applicable);
  REQUIRE(f.a_artifact == Approx(0.0));
}

TEST_CASE("alpha confidence: A_registration = min(direct-fraction gate, "
          "residual-p20 gate)") {
  std::vector<AlphaFactorContribution> all_direct, half_direct, weak_resid;
  for (int i = 0; i < 10; ++i) {
    all_direct.push_back(mk(1.0, 0.5, 0.9, true, 1.0));
    half_direct.push_back(mk(1.0, 0.5, 0.9, i < 5, 1.0));
    weak_resid.push_back(mk(1.0, 0.5, 0.9, true, 0.55));
  }
  REQUIRE(compute_alpha_confidence_channel(all_direct).a_registration >
          0.99);
  // direct_fraction 0.5 -> smoothstep(0.50,0.85,0.5) = 0.
  REQUIRE(compute_alpha_confidence_channel(half_direct).a_registration ==
          Approx(0.0));
  // residual_p20 0.55 -> smoothstep(0.55,0.90,0.55) = 0.
  REQUIRE(compute_alpha_confidence_channel(weak_resid).a_registration ==
          Approx(0.0));
}

TEST_CASE("alpha confidence: geometric weight B skews the percentiles") {
  // Nine light contributions at high Q + one very heavy one at low Q: the
  // weighted p50 is dragged down toward the heavy sample.
  std::vector<AlphaFactorContribution> v;
  for (int i = 0; i < 9; ++i) v.push_back(mk(0.1, 0.9, 0.9, true, 1.0));
  v.push_back(mk(10.0, 0.1, 0.9, true, 1.0));
  auto f = compute_alpha_confidence_channel(v);
  // p50 near 0.1 (heavy), p90 near 0.9 -> large separation -> saturates.
  REQUIRE(f.a_separation > 0.99);
}

namespace {
// The device's weighted Hazen percentile (d_hazen_percentile in
// forward_drizzle_cuda_device.cu): a stable insertion sort by value, then the
// same CDF walk.
double insertion_hazen(std::vector<double> v, std::vector<double> w,
                       double p) {
  const int n = static_cast<int>(v.size());
  for (int i = 1; i < n; ++i) {
    const double x = v[i], y = w[i];
    int j = i;
    while (j > 0 && v[j - 1] > x) {
      v[j] = v[j - 1];
      w[j] = w[j - 1];
      --j;
    }
    v[j] = x;
    w[j] = y;
  }
  double total = 0.0;
  for (double x : w) total += x;
  if (!(total > 0.0)) return v[0];
  double cum = 0.0, prev_cdf = 0.0, prev_val = v[0];
  for (int k = 0; k < n; ++k) {
    cum += w[k];
    const double cdf = (cum - 0.5 * w[k]) / total;
    if (p <= cdf) {
      if (k == 0 || cdf <= prev_cdf) return v[k];
      const double frac = std::clamp((p - prev_cdf) / (cdf - prev_cdf), 0.0, 1.0);
      return prev_val + frac * (v[k] - prev_val);
    }
    prev_cdf = cdf;
    prev_val = v[k];
  }
  return v[n - 1];
}
}  // namespace

// Real frame metadata repeats residual factors (many frames share one), and
// the reservoir weights differ: where the percentile lands next to a tied
// group, the weight of the group's last entry moves the interpolation. The
// host must order ties like the device for any count (std::sort is stable
// only below 16 elements). Observed on IC434a (2026-12-10) as a_registration
// differing between cpu_v2 and cuda_v2 in 3.8 % of the profile records.
TEST_CASE("weighted_percentile orders tied values like the device's "
          "insertion sort for any count") {
  std::uint64_t s = 0x9e3779b97f4a7c15ULL;
  auto next = [&]() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  };
  int mismatches_possible = 0;
  for (int trial = 0; trial < 400; ++trial) {
    const int n = 5 + static_cast<int>(next() % 120);
    std::vector<double> v(n), w(n);
    for (int i = 0; i < n; ++i) {
      v[i] = 0.25 * static_cast<double>(next() % 6);  // heavy ties
      w[i] = 0.05 + static_cast<double>(next() % 1000) / 1000.0;
    }
    for (const double p : {0.10, 0.20, 0.50, 0.90}) {
      const double ref = insertion_hazen(v, w, p);
      REQUIRE(weighted_percentile(v, w, p) == ref);
      const auto both = weighted_percentiles(v, w, std::vector<double>{p, 0.5});
      REQUIRE(both[0] == ref);
    }
    if (n > 16) ++mismatches_possible;
  }
  REQUIRE(mismatches_possible > 100);
}
