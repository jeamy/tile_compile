#include "tile_compile/image/support_maps.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using tile_compile::Matrix2Df;
using namespace tile_compile::image;

TEST_CASE("support noise scale has an exact dead zone", "[support-maps]") {
  REQUIRE(support_noise_scale(1.0f, 0.85f) == 1.0f);
  REQUIRE(support_noise_scale(0.85f, 0.85f) == 1.0f);
  REQUIRE(support_noise_scale(0.85f * 0.25f, 0.85f) == Catch::Approx(2.0f));
  REQUIRE(support_noise_scale(0.0f, 0.85f) == 4.0f);
}

TEST_CASE("homogeneous n_eff gives s == 1 up to the canvas edge",
          "[support-maps]") {
  constexpr int W = 120, H = 80;
  Matrix2Df n = Matrix2Df::Constant(H, W, 24.0f);
  std::vector<std::uint8_t> canvas(static_cast<size_t>(W) * H, 1);
  // A rotated-frame corner outside the canvas.
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      if (x + y < 30) {
        canvas[static_cast<size_t>(y) * W + x] = 0;
        n(y, x) = 0.0f;
      }
  const SupportMaps m = build_support_maps_from_neff(n, &canvas, nullptr);
  REQUIRE(m.available());
  REQUIRE(m.source == "effective_support");
  REQUIRE(m.reference == Catch::Approx(24.0f));
  REQUIRE(m.low_support_pixel_fraction == 0.0);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      REQUIRE(m.s(y, x) == 1.0f);
      if (x + y < 30) REQUIRE(m.u(y, x) == 0.0f);
      else REQUIRE(m.u(y, x) > 0.99f);
    }
}

TEST_CASE("an under-covered strip raises s only there", "[support-maps]") {
  constexpr int W = 160, H = 80;
  Matrix2Df n = Matrix2Df::Constant(H, W, 30.0f);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < 30; ++x) n(y, x) = 3.0f;  // u = 0.1
  const SupportMaps m = build_support_maps_from_neff(n, nullptr, nullptr);
  REQUIRE(m.available());
  REQUIRE(m.reference == Catch::Approx(30.0f));
  // Deep in the strip: u ~ 0.1, s = sqrt(0.85 / 0.1).
  REQUIRE(m.s(40, 2) == Catch::Approx(std::sqrt(0.85f / 0.1f)).margin(0.02));
  // Far from it: exactly 1.
  for (int y = 0; y < H; ++y)
    for (int x = 70; x < W; ++x) REQUIRE(m.s(y, x) == 1.0f);
  REQUIRE(m.low_support_pixel_fraction > 0.15);
  REQUIRE(m.low_support_pixel_fraction < 0.35);
}

TEST_CASE("the common overlap sets N_ref", "[support-maps]") {
  constexpr int W = 100, H = 60;
  Matrix2Df n = Matrix2Df::Constant(H, W, 10.0f);
  std::vector<std::uint8_t> overlap(static_cast<size_t>(W) * H, 0);
  for (int y = 0; y < H; ++y)
    for (int x = 50; x < W; ++x) {
      n(y, x) = 40.0f;
      overlap[static_cast<size_t>(y) * W + x] = 1;
    }
  const SupportMaps m = build_support_maps_from_neff(n, nullptr, &overlap);
  REQUIRE(m.reference == Catch::Approx(40.0f));
  REQUIRE(m.s(30, 5) == Catch::Approx(std::sqrt(0.85f / 0.25f)).margin(0.02));
  REQUIRE(m.s(30, 95) == 1.0f);
}

TEST_CASE("image fallback finds a noisier edge", "[support-maps]") {
  constexpr int W = 256, H = 192;
  Matrix2Df y(H, W);
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0.0f, 1.0f);
  for (int r = 0; r < H; ++r)
    for (int c = 0; c < W; ++c)
      y(r, c) = 0.1f + 0.002f * (c < 64 ? 3.0f : 1.0f) * g(rng);
  const SupportMaps m = build_support_maps_from_image(y, nullptr, nullptr);
  REQUIRE(m.available());
  REQUIRE(m.source == "local_sky_noise");
  REQUIRE(m.s(96, 10) > 2.0f);
  int ones = 0, total = 0;
  for (int r = 0; r < H; ++r)
    for (int c = 140; c < W; ++c) {
      ++total;
      ones += m.s(r, c) == 1.0f;
    }
  REQUIRE(ones > total * 9 / 10);
}

TEST_CASE("support maps without data are disabled", "[support-maps]") {
  Matrix2Df n = Matrix2Df::Zero(20, 20);
  REQUIRE_FALSE(build_support_maps_from_neff(n, nullptr, nullptr).available());
  Matrix2Df flat = Matrix2Df::Constant(20, 20, 0.5f);
  REQUIRE_FALSE(build_support_maps_from_image(flat, nullptr, nullptr).available());
}
