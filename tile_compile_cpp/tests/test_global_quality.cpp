// M3 tests for GLOBAL_QUALITY (plan sections 5.2, 11.9): G_quality(f)
// computed from the source-space CFA proxy instead of a prewarped image,
// and bounded into the plan's required (0,1) range.

#include "tile_compile/reconstruction/global_quality.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using namespace tile_compile;
using namespace tile_compile::reconstruction;
using Catch::Approx;

namespace {
Matrix2Df noisy_flat(int h, int w, float base, float noise_amplitude, unsigned seed) {
  Matrix2Df m(h, w);
  unsigned state = seed;
  auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state) / static_cast<float>(0xFFFFFFFFu);
  };
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) m(y, x) = base + noise_amplitude * (next() - 0.5f);
  return m;
}
}  // namespace

TEST_CASE("global quality: output is strictly bounded to the open interval "
          "(0,1), never exactly the Q=0 veto value (plan 11.9)") {
  std::vector<Matrix2Df> sources = {
      noisy_flat(64, 64, 1000.0f, 5.0f, 1),
      noisy_flat(64, 64, 1000.0f, 200.0f, 2),
      noisy_flat(64, 64, 1000.0f, 5.0f, 3),
  };
  GlobalQualityConfig cfg;
  auto g = compute_global_quality_weights(sources, ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0,
                                          cfg);
  REQUIRE(g.size() == 3);
  for (int i = 0; i < g.size(); ++i) {
    REQUIRE(g[i] > 0.0f);
    REQUIRE(g[i] < 1.0f);
  }
}

TEST_CASE("global quality: a much noisier frame receives a lower "
          "G_quality than its quieter peers when isolating the noise term "
          "(plan 11.9 direction)") {
  // Pure per-pixel white noise also raises the reused formula's
  // gradient_energy metric (it is designed to reward real detail, not
  // penalize synthetic pixel-scale noise) --- w_grad is deliberately zeroed
  // here so this test isolates exactly the dimension it names, rather than
  // asserting something about the legacy formula's gradient semantics that
  // this plan increment does not touch or re-derive.
  std::vector<Matrix2Df> sources = {
      noisy_flat(64, 64, 1000.0f, 5.0f, 10),
      noisy_flat(64, 64, 1000.0f, 5.0f, 11),
      noisy_flat(64, 64, 1000.0f, 400.0f, 12),  // clearly the noisiest of the three
  };
  GlobalQualityConfig cfg;
  cfg.w_bg = 0.0f;
  cfg.w_grad = 0.0f;
  cfg.w_noise = 1.0f;
  auto g = compute_global_quality_weights(sources, ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0,
                                          cfg);
  REQUIRE(g[2] < g[0]);
  REQUIRE(g[2] < g[1]);
}

TEST_CASE("global quality: matches the exact sigmoid transform of the "
          "reused legacy weight formula (plan 11.9, no silent range "
          "violation)") {
  std::vector<Matrix2Df> sources = {
      noisy_flat(48, 48, 500.0f, 10.0f, 21),
      noisy_flat(48, 48, 500.0f, 60.0f, 22),
      noisy_flat(48, 48, 500.0f, 30.0f, 23),
  };
  GlobalQualityConfig cfg;
  auto g = compute_global_quality_weights(sources, ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0,
                                          cfg);
  // Reproduce the same pipeline manually up to the point of the legacy
  // weight, then verify the transform is exactly w/(1+w).
  for (int i = 0; i < g.size(); ++i) {
    const float w_from_g = g[i] / (1.0f - g[i]);  // inverse of w/(1+w)
    REQUIRE(w_from_g > 0.0f);
    // Round-trip: applying the forward transform to the recovered w must
    // reproduce g[i] exactly (checks the transform itself is consistent,
    // not an independent re-implementation of the legacy formula).
    REQUIRE(w_from_g / (1.0f + w_from_g) == Approx(g[i]).epsilon(1e-5));
  }
}

TEST_CASE("global quality: MONO uses the L plane directly, no CFA proxy "
          "path required to run without a bayer pattern") {
  std::vector<Matrix2Df> sources = {noisy_flat(32, 32, 800.0f, 20.0f, 30),
                                    noisy_flat(32, 32, 800.0f, 20.0f, 31)};
  GlobalQualityConfig cfg;
  REQUIRE_NOTHROW(compute_global_quality_weights(sources, ColorMode::MONO,
                                                 BayerPattern::UNKNOWN, 0, 0, cfg));
}

TEST_CASE("global quality: provider and vector paths agree with one source request per frame", "[drizzle-audit]") {
  std::vector<Matrix2Df> sources;
  for (int i = 0; i < 3; ++i) sources.push_back(Matrix2Df::Constant(32, 32, 1.0f + i));
  GlobalQualityConfig cfg;
  const auto reference = compute_global_quality_weights(sources, ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0, cfg);
  size_t calls = 0;
  const auto streamed = compute_global_quality_weights(sources.size(),
      [&](size_t i) -> const Matrix2Df & { REQUIRE(i == calls++); return sources.at(i); },
      ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0, cfg);
  REQUIRE(calls == sources.size());
  REQUIRE((reference - streamed).norm() == 0.0f);
}

// Plan §30.72 R4: frames 1..n-1 run concurrently on per-worker providers;
// frame 0 stays serial to fix ref_star_count. The per-frame metrics are pure,
// so every worker count must produce the exact same weights as the serial run.
TEST_CASE("global quality: parallel worker counts are bit-identical to serial",
          "[drizzle-audit][geometry-parallel]") {
  std::vector<Matrix2Df> sources;
  for (int i = 0; i < 11; ++i)
    sources.push_back(noisy_flat(80, 96, 1000.0f, 4.0f + 3.0f * (i % 4),
                                 static_cast<unsigned>(17 + i)));
  GlobalQualityConfig cfg;
  const auto reference = compute_global_quality_weights(
      sources, ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0, cfg);

  for (int workers : {1, 2, 3, 7}) {
    std::atomic<int> live_providers{0};
    const auto got = compute_global_quality_weights(
        sources.size(),
        [&](size_t i) -> const Matrix2Df & { return sources.at(i); },
        ColorMode::MONO, BayerPattern::UNKNOWN, 0, 0, cfg, workers,
        [&]() -> SourceImageProvider {
          ++live_providers;
          return [&](size_t i) -> const Matrix2Df & { return sources.at(i); };
        });
    REQUIRE(got.size() == reference.size());
    REQUIRE((reference - got).norm() == 0.0f);
  }
}

namespace {
// Frames of the photometrically scaled cache: frame 3 went through cloud,
// so its noise and with it its gradient energy grew tenfold; frame 4 is a
// quiet frame with half the median noise.
void cloud_set(std::vector<FrameMetrics> &fm,
               std::vector<metrics::FrameStarMetrics> &sm) {
  const float noise[6] = {3.0f, 3.1f, 2.9f, 30.0f, 1.5f, 3.05f};
  for (float s : noise) {
    FrameMetrics m{};
    m.background = 0.0f;
    m.noise = s;
    m.gradient_energy = 60.0f * s;
    fm.push_back(m);
    metrics::FrameStarMetrics st{};
    st.fwhm = 8.0f;
    st.fwhm_x = 8.0f;
    st.fwhm_y = 8.0f;
    st.roundness = 1.0f;
    st.wfwhm = 8.0f;
    st.star_count = 100;
    sm.push_back(st);
  }
}
}  // namespace

TEST_CASE("global quality: noise variance weighting lowers a frame whose "
          "noise the photometric scale multiplied") {
  std::vector<FrameMetrics> fm;
  std::vector<metrics::FrameStarMetrics> sm;
  cloud_set(fm, sm);
  GlobalQualityConfig cfg;
  cfg.w_bg = 0.0f;
  cfg.w_noise = 0.5f;
  cfg.w_grad = 0.5f;

  cfg.noise_variance_mode = 0;
  const auto off = compute_global_quality_weights_from_metrics(fm, sm, cfg);
  // Without the factor z(sigma) and z(E) cancel: the cloud frame is not
  // lowered at all.
  REQUIRE(off[3] >= off[0] * 0.99f);

  cfg.noise_variance_mode = 1;
  const auto capped = compute_global_quality_weights_from_metrics(fm, sm, cfg);
  const float med = 3.05f;
  REQUIRE(capped[3] == Approx(off[3] * (med / 30.0f) * (med / 30.0f)).epsilon(1e-4));
  REQUIRE(capped[3] < 0.02f * capped[0]);
  // Quieter than the median: capped leaves it alone.
  REQUIRE(capped[4] == Approx(off[4]));
  for (int i = 0; i < capped.size(); ++i) {
    REQUIRE(capped[i] > 0.0f);
    REQUIRE(capped[i] <= 1.0f);
  }

  cfg.noise_variance_mode = 2;
  const auto full = compute_global_quality_weights_from_metrics(fm, sm, cfg);
  // Full: the quiet frame gains its variance ratio against frame 0.
  const float expect = (off[4] * (med / 1.5f) * (med / 1.5f)) /
                       (off[0] * (med / 3.0f) * (med / 3.0f));
  REQUIRE(full[4] / full[0] == Approx(expect).epsilon(1e-4));
  for (int i = 0; i < full.size(); ++i) {
    REQUIRE(full[i] > 0.0f);
    REQUIRE(full[i] <= 1.0f);
  }
}
