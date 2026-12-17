// luma_denoise with wavelet.noise_source "effective_support" (plan part 2,
// §2.2.3): bit-identical to "global" in the fully covered core beyond
// guard_band_px, harder thresholds at the under-covered edge.
#include "tile_compile/config/configuration.hpp"
#include "tile_compile/image/support_maps.hpp"
#include "tile_compile/reconstruction/luma_denoise.hpp"

#include <catch2/catch_test_macros.hpp>

#include <opencv2/imgproc.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using tile_compile::Matrix2Df;
namespace rec = tile_compile::reconstruction;
namespace img = tile_compile::image;

namespace {
constexpr int W = 256, H = 192, kEdge = 48;

struct Scene {
  Matrix2Df r, g, b;           // noisy input
  Matrix2Df clean;             // noiseless luma
  Matrix2Df n_eff;
  Matrix2Df starlight;         // star part of clean
};

bool invalid_corner(int x, int y) { return x + y < 20; }

Scene make_scene(std::uint32_t seed = 4711) {
  Scene s{Matrix2Df(H, W), Matrix2Df(H, W), Matrix2Df(H, W), Matrix2Df(H, W),
          Matrix2Df(H, W), Matrix2Df(H, W)};
  std::mt19937 rng(seed);
  std::normal_distribution<float> n(0.0f, 1.0f);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  std::vector<std::array<float, 3>> stars;
  for (int i = 0; i < 70; ++i)
    stars.push_back({4.0f + u(rng) * (W - 8), 4.0f + u(rng) * (H - 8),
                     0.05f + 0.5f * u(rng)});
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const float dx = x - 160.0f, dy = y - 100.0f;
      float v = 0.1f + 0.0002f * x + 0.06f * std::exp(-(dx * dx + dy * dy) / 1800.0f);
      float star = 0.0f;
      for (auto &st : stars) {
        const float ex = x - st[0], ey = y - st[1];
        star += st[2] * std::exp(-(ex * ex + ey * ey) / 3.0f);
      }
      v += star;
      s.starlight(y, x) = star;
      const bool edge = x < kEdge;
      const float sigma = 0.004f * (edge ? 3.0f : 1.0f);
      s.clean(y, x) = v;
      s.r(y, x) = v + sigma * n(rng);
      s.g(y, x) = v + sigma * n(rng);
      s.b(y, x) = v + sigma * n(rng);
      s.n_eff(y, x) = edge ? 30.0f / 9.0f : 30.0f;
      if (invalid_corner(x, y)) {
        // Outside the canvas: 0, with the canvas mask passed separately, as
        // the downstream inputs are.
        s.r(y, x) = s.g(y, x) = s.b(y, x) = 0.0f;
        s.n_eff(y, x) = 0.0f;
      }
    }
  return s;
}

struct Out {
  Matrix2Df r, g, b;
  rec::LumaDenoiseStats stats;
};

Out run(const Scene &s, tile_compile::config::LumaDenoiseConfig cfg,
        const std::string &source, const Matrix2Df *scale) {
  Out o{s.r, s.g, s.b, {}};
  cfg.enabled = true;
  cfg.wavelet.noise_source = source;
  std::vector<std::uint8_t> canvas(static_cast<size_t>(W) * H, 1);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      if (invalid_corner(x, y)) canvas[static_cast<size_t>(y) * W + x] = 0;
  o.stats = rec::luma_denoise_rgb_inplace(o.r, o.g, o.b, cfg, nullptr, &canvas,
                                          nullptr, scale);
  return o;
}

bool same_bits(float a, float b) {
  return (std::isnan(a) && std::isnan(b)) || a == b;
}

// Pixels within `band` (Chebyshev) of a pixel with s > 1.
cv::Mat near_low_support(const Matrix2Df &s, int band) {
  cv::Mat low(H, W, CV_8U, cv::Scalar(0));
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      if (s(y, x) > 1.0f) low.at<std::uint8_t>(y, x) = 255;
  cv::Mat near;
  cv::dilate(low, near,
             cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * band + 1, 2 * band + 1)));
  return near;
}

// Error against the noiseless scene in the edge strip; `sky`: star-free
// pixels only (noise), else star pixels only (bias on stars).
double edge_rms(const Out &o, const Scene &s, int part = 0) {
  double acc = 0.0;
  int n = 0;
  for (int y = 30; y < H - 5; ++y)
    for (int x = 5; x < kEdge - 16; ++x) {
      if (part == 1 && s.starlight(y, x) > 1.0e-4f) continue;
      if (part == 2 && s.starlight(y, x) < 0.02f) continue;
      const float yv = 0.25f * o.r(y, x) + 0.5f * o.g(y, x) + 0.25f * o.b(y, x);
      const double d = yv - s.clean(y, x);
      acc += d * d;
      ++n;
    }
  return std::sqrt(acc / n);
}

img::SupportMaps maps_for(const Scene &s) {
  return img::build_support_maps_from_neff(s.n_eff, nullptr, nullptr);
}
} // namespace

TEST_CASE("luma denoise guard band follows OpenCV's kernel radii",
          "[luma-denoise][effective-support]") {
  tile_compile::config::LumaDenoiseConfig c;
  REQUIRE(rec::luma_denoise_guard_band_px(c) == 12);  // structure 8 + final 4
  c.structure_protection.enabled = false;
  REQUIRE(rec::luma_denoise_guard_band_px(c) == 0);
  c.star_protection.local_background_px = 4;           // dilate 8: 8 + 11 + 4
  REQUIRE(rec::luma_denoise_guard_band_px(c) == 23);
  c.star_protection.dilate_px = 4;                     // 4 + 6 + 4
  REQUIRE(rec::luma_denoise_guard_band_px(c) == 14);
  c.star_protection.enabled = false;
  c.bilateral.enabled = true;                          // radius 2 + fill 6
  REQUIRE(rec::luma_denoise_guard_band_px(c) == 8);
}

TEST_CASE("effective support with s == 1 everywhere equals global bit for bit",
          "[luma-denoise][effective-support]") {
  const Scene s = make_scene();
  const Matrix2Df ones = Matrix2Df::Constant(H, W, 1.0f);
  for (int variant = 0; variant < 3; ++variant) {
    tile_compile::config::LumaDenoiseConfig cfg;
    if (variant >= 1) {
      cfg.star_protection.local_background_px = 4;
      cfg.bilateral.enabled = true;
    }
    if (variant == 2) {
      cfg.sharpness_guard.enabled = true;
      cfg.sharpness_guard.min_matched_stars = 5;
    }
    const Out global = run(s, cfg, "global", nullptr);
    const Out eff = run(s, cfg, "effective_support", &ones);
    REQUIRE(eff.stats.noise_source_used == "effective_support");
    REQUIRE(eff.stats.edge_guard_reason == "no_low_support");
    REQUIRE(eff.stats.applied == global.stats.applied);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        REQUIRE(same_bits(eff.r(y, x), global.r(y, x)));
        REQUIRE(same_bits(eff.g(y, x), global.g(y, x)));
        REQUIRE(same_bits(eff.b(y, x), global.b(y, x)));
      }
  }
}

TEST_CASE("effective support keeps the core and denoises the edge harder",
          "[luma-denoise][effective-support]") {
  const Scene s = make_scene();
  const img::SupportMaps maps = maps_for(s);
  REQUIRE(maps.available());
  REQUIRE(maps.s(100, 10) > 2.0f);
  for (int variant = 0; variant < 3; ++variant) {
    tile_compile::config::LumaDenoiseConfig cfg;
    if (variant == 1) {
      cfg.star_protection.local_background_px = 4;
      cfg.bilateral.enabled = true;
    }
    if (variant == 2) {
      cfg.bilateral.enabled = true;
      cfg.structure_protection.enabled = false;
      cfg.star_protection.dilate_px = 4;
    }
    const Out global = run(s, cfg, "global", nullptr);
    const Out eff = run(s, cfg, "effective_support", &maps.s);
    REQUIRE(eff.stats.noise_source_used == "effective_support");
    REQUIRE(eff.stats.edge_guard_reason == "disabled");
    const int band = rec::luma_denoise_guard_band_px(cfg);
    REQUIRE(eff.stats.guard_band_px == band);
    const cv::Mat near = near_low_support(maps.s, band);
    int differing_inside = 0;
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        const bool same = same_bits(eff.r(y, x), global.r(y, x)) &&
                          same_bits(eff.g(y, x), global.g(y, x)) &&
                          same_bits(eff.b(y, x), global.b(y, x));
        if (near.at<std::uint8_t>(y, x) == 0) {
          INFO("variant " << variant << " x " << x << " y " << y);
          REQUIRE(same);
        } else if (!same) ++differing_inside;
      }
    REQUIRE(differing_inside > 0);
    // The under-covered edge's sky is closer to the noiseless scene.
    // Measured: sky 0.0055 -> 0.0033 with the defaults, 0.0038 -> 0.0034
    // and 0.0021 -> 0.0019 with the bilateral variants. Star wings at the
    // edge may lose more without structure_protection (variant 2, guard
    // off): that is what the edge guard judges.
    REQUIRE(edge_rms(eff, s, 1) < edge_rms(global, s, 1));
    if (variant == 0) REQUIRE(edge_rms(eff, s, 1) < 0.7 * edge_rms(global, s, 1));
  }
}

TEST_CASE("effective support edge guard never touches the core",
          "[luma-denoise][effective-support]") {
  const Scene s = make_scene();
  const img::SupportMaps maps = maps_for(s);
  tile_compile::config::LumaDenoiseConfig cfg;
  cfg.sharpness_guard.enabled = true;
  cfg.sharpness_guard.min_matched_stars = 5;
  // Tight limit: the edge guard is likely to back off to the global result.
  cfg.sharpness_guard.max_fwhm_increase_pct = 0.01f;
  const Out global = run(s, cfg, "global", nullptr);
  const Out eff = run(s, cfg, "effective_support", &maps.s);
  REQUIRE(eff.stats.guard_reason == global.stats.guard_reason);
  REQUIRE(eff.stats.backoff_steps == global.stats.backoff_steps);
  REQUIRE(eff.stats.applied == global.stats.applied);
  const std::string reason = eff.stats.edge_guard_reason;
  REQUIRE((reason == "passed" || reason == "insufficient_stars" ||
           reason == "global_fallback" || reason.empty()));
  const cv::Mat near = near_low_support(maps.s, eff.stats.guard_band_px);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const bool same = same_bits(eff.g(y, x), global.g(y, x));
      if (reason == "global_fallback" || reason.empty() ||
          near.at<std::uint8_t>(y, x) == 0)
        REQUIRE(same);
    }
}

TEST_CASE("effective support without a map keeps the global result",
          "[luma-denoise][effective-support]") {
  const Scene s = make_scene();
  tile_compile::config::LumaDenoiseConfig cfg;
  REQUIRE(cfg.wavelet.noise_source == "effective_support");  // the default
  const Out global = run(s, cfg, "global", nullptr);
  const Out fallback = run(s, cfg, "effective_support", nullptr);
  REQUIRE(global.stats.noise_source_used == "global");
  REQUIRE(fallback.stats.noise_source_used == "global_fallback");
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) REQUIRE(same_bits(global.g(y, x), fallback.g(y, x)));
  // local_noise: true is "image" whatever noise_source says, as before.
  const Out image = run(s, cfg, "image", nullptr);
  REQUIRE(image.stats.noise_source_used == "image");
  cfg.wavelet.local_noise = true;
  for (const char *source : {"global", "effective_support"}) {
    const Out legacy = run(s, cfg, source, nullptr);
    REQUIRE(legacy.stats.noise_source_used == "image");
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) REQUIRE(same_bits(image.g(y, x), legacy.g(y, x)));
  }
}
