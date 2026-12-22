#include "tile_compile/core/types.hpp"
#include "tile_compile/image/dark_scale.hpp"

#include <cmath>
#include <random>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace {

using tile_compile::Matrix2Df;
namespace image = tile_compile::image;

// A sensor with a level, a thermal glow toward one corner and hot pixels.
// The dark holds glow and hot pixels `warmth` times as strong as the lights.
struct Scene {
  Matrix2Df thermal;  // glow + hot pixels as the lights have them, without level
  Matrix2Df dark;
  float level = 200.0f;
};

Scene make_scene(int h, int w, float warmth, int hot_pixels, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 2.0f);
  Scene s;
  s.thermal = Matrix2Df(h, w);
  s.dark = Matrix2Df(h, w);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      s.thermal(y, x) = 3.0f * std::exp(-(x * x + y * y) / (2.0f * 90.0f * 90.0f));
  std::uniform_int_distribution<int> py(8, h - 9), px(8, w - 9);
  for (int i = 0; i < hot_pixels; ++i) s.thermal(py(rng), px(rng)) += 30.0f;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) s.dark(y, x) = s.level + warmth * s.thermal(y, x) + noise(rng);
  return s;
}

Matrix2Df make_light(const Scene &s, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 15.0f);
  Matrix2Df l(s.thermal.rows(), s.thermal.cols());
  for (Eigen::Index i = 0; i < l.size(); ++i)
    l.data()[i] = s.level + 20.0f + s.thermal.data()[i] + noise(rng);
  // a star that sits somewhere else in every frame
  const int cy = 20 + static_cast<int>(seed * 7 % static_cast<unsigned>(l.rows() - 40));
  const int cx = 20 + static_cast<int>(seed * 13 % static_cast<unsigned>(l.cols() - 40));
  for (int dy = -2; dy <= 2; ++dy)
    for (int dx = -2; dx <= 2; ++dx)
      l(cy + dy, cx + dx) += 3000.0f * std::exp(-(dx * dx + dy * dy) / 2.0f);
  return l;
}

// RMS of (dark - level) - thermal: what a light keeps of the dark's error.
double thermal_error(const Matrix2Df &dark, const Scene &s) {
  double sum = 0;
  for (Eigen::Index i = 0; i < dark.size(); ++i) {
    const double d = dark.data()[i] - s.level - s.thermal.data()[i];
    sum += d * d;
  }
  return std::sqrt(sum / static_cast<double>(dark.size()));
}

}  // namespace

TEST_CASE("dark_scale: a dark three times too warm is scaled to the lights") {
  for (bool osc : {true, false}) {
    Scene s = make_scene(256, 256, 3.0f, 800, 5);
    Matrix2Df dark = s.dark;
    const double before = thermal_error(dark, s);
    const image::DarkScaleResult r = image::scale_master_dark(
        dark, osc, 60, [&](std::size_t k) { return make_light(s, static_cast<unsigned>(k + 1)); });
    CHECK(r.status == "applied");
    CHECK(r.light_samples == 40);
    CHECK(r.scale_pixels >= image::kDarkScaleMinPixels);
    CHECK(r.scale == Catch::Approx(1.0 / 3.0).margin(0.04));
    CHECK(r.noise_sigma == Catch::Approx(2.0).margin(0.4));
    REQUIRE(r.parity.size() == (osc ? 4u : 1u));
    std::size_t count = 0;
    for (const auto &plane : r.parity) count += plane.pixels;
    CHECK(count == static_cast<std::size_t>(r.scale_pixels));
    REQUIRE(r.ratio_p16);
    REQUIRE(r.ratio_p84);
    CHECK(*r.ratio_p16 <= r.measured);
    CHECK(*r.ratio_p84 >= r.measured);
    for (int half = 0; half < 2; ++half) {
      CHECK(r.chronological_lights[half] == 20);
      REQUIRE(r.chronological[half].factor);
      CHECK(*r.chronological[half].factor == Catch::Approx(1.0 / 3.0).margin(0.06));
    }
    // glow and hot pixels now match the lights, the dark's noise shrank with them
    CHECK(thermal_error(dark, s) < 0.35 * before);
    // the level stays
    CHECK(dark(200, 200) == Catch::Approx(s.level).margin(2.5));
  }
}

TEST_CASE("dark_scale: a matching dark keeps its strength") {
  Scene s = make_scene(256, 256, 1.0f, 800, 9);
  Matrix2Df dark = s.dark;
  const image::DarkScaleResult r = image::scale_master_dark(
      dark, true, 40, [&](std::size_t k) { return make_light(s, static_cast<unsigned>(k + 1)); });
  CHECK(r.status == "applied");
  CHECK(r.scale == Catch::Approx(1.0).margin(0.1));
}

TEST_CASE("dark_scale: without enough lights or hot pixels the dark is left as it is") {
  Scene s = make_scene(128, 128, 3.0f, 800, 3);
  Matrix2Df dark = s.dark;
  image::DarkScaleResult r = image::scale_master_dark(
      dark, true, 4, [&](std::size_t k) { return make_light(s, static_cast<unsigned>(k + 1)); });
  CHECK(r.status == "skipped_few_lights");
  CHECK(r.scale == 1.0);
  CHECK((dark - s.dark).cwiseAbs().maxCoeff() == 0.0f);

  Scene t = make_scene(128, 128, 3.0f, 20, 4);
  Matrix2Df dark2 = t.dark;
  r = image::scale_master_dark(
      dark2, true, 40, [&](std::size_t k) { return make_light(t, static_cast<unsigned>(k + 1)); });
  CHECK(r.status == "skipped_few_hot_pixels");
  CHECK((dark2 - t.dark).cwiseAbs().maxCoeff() == 0.0f);
}

TEST_CASE("dark_scale: chronological diagnostics detect changing thermal strength") {
  Scene s = make_scene(256, 256, 2.0f, 800, 21);
  Matrix2Df dark = s.dark;
  const auto r = image::scale_master_dark(dark, true, 48, [&](std::size_t k) {
    Matrix2Df light = make_light(s, static_cast<unsigned>(k + 1));
    if (k >= 24) light.array() += 0.25f * (s.dark.array() - s.level);
    return light;
  });
  REQUIRE(r.status == "applied");
  REQUIRE(r.chronological[0].factor);
  REQUIRE(r.chronological[1].factor);
  CHECK(*r.chronological[1].factor - *r.chronological[0].factor ==
        Catch::Approx(0.25).margin(0.07));
}
