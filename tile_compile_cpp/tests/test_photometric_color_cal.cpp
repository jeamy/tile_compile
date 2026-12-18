#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "tile_compile/astrometry/detail/photometric_color_cal_detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using tile_compile::Matrix2Df;
using tile_compile::astrometry::ColorMatrix;

namespace {

float median(Matrix2Df channel) {
  std::vector<float> values(channel.data(), channel.data() + channel.size());
  const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

struct TestImage {
  Matrix2Df R = Matrix2Df(64, 64);
  Matrix2Df G = Matrix2Df(64, 64);
  Matrix2Df B = Matrix2Df(64, 64);
  std::vector<uint8_t> mask = std::vector<uint8_t>(64 * 64, 1);

  TestImage() {
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const float noise = 0.01f * static_cast<float>((x + 3 * y) % 7 - 3);
        R(y, x) = 24.0f + noise;
        G(y, x) = 25.0f + noise;
        B(y, x) = 17.0f + noise;
      }
    }
    R(32, 32) += 10.0f;
    G(32, 32) += 10.0f;
    B(32, 32) += 10.0f;
  }
};

const ColorMatrix kDiagonalMatrix = {{{1.2, 0.0, 0.0},
                                      {0.0, 1.0, 0.0},
                                      {0.0, 0.0, 1.6}}};

} // namespace

TEST_CASE("diagonal PCC keeps channel backgrounds when neutralization is off") {
  TestImage image;

  tile_compile::astrometry::detail::apply_diagonal_color_correction(
      image.R, image.G, image.B, kDiagonalMatrix, 0.5, "off", image.mask);

  REQUIRE(median(image.R) == Catch::Approx(24.0f).margin(0.02f));
  REQUIRE(median(image.G) == Catch::Approx(25.0f).margin(0.02f));
  REQUIRE(median(image.B) == Catch::Approx(17.0f).margin(0.02f));
  REQUIRE(image.R(32, 32) - 24.0f == Catch::Approx(11.0f).margin(0.04f));
  REQUIRE(image.G(32, 32) - 25.0f == Catch::Approx(10.0f).margin(0.04f));
  REQUIRE(image.B(32, 32) - 17.0f == Catch::Approx(13.0f).margin(0.04f));
}

TEST_CASE("diagonal PCC always neutralizes independently of chroma strength") {
  TestImage image;

  tile_compile::astrometry::detail::apply_diagonal_color_correction(
      image.R, image.G, image.B, kDiagonalMatrix, 0.5, "always", image.mask);

  const float expected_background = (24.0f + 25.0f + 17.0f) / 3.0f;
  REQUIRE(median(image.R) == Catch::Approx(expected_background).margin(0.02f));
  REQUIRE(median(image.G) == Catch::Approx(expected_background).margin(0.02f));
  REQUIRE(median(image.B) == Catch::Approx(expected_background).margin(0.02f));
  REQUIRE(image.R(32, 32) - expected_background ==
          Catch::Approx(11.0f).margin(0.04f));
  REQUIRE(image.G(32, 32) - expected_background ==
          Catch::Approx(10.0f).margin(0.04f));
  REQUIRE(image.B(32, 32) - expected_background ==
          Catch::Approx(13.0f).margin(0.04f));
}

TEST_CASE("diagonal PCC auto neutralizes stable low-chroma background") {
  TestImage image;

  tile_compile::astrometry::detail::apply_diagonal_color_correction(
      image.R, image.G, image.B, kDiagonalMatrix, 0.5, "auto", image.mask);

  const float expected_background = (24.0f + 25.0f + 17.0f) / 3.0f;
  REQUIRE(median(image.R) == Catch::Approx(expected_background).margin(0.02f));
  REQUIRE(median(image.G) == Catch::Approx(expected_background).margin(0.02f));
  REQUIRE(median(image.B) == Catch::Approx(expected_background).margin(0.02f));
}

TEST_CASE("diagonal PCC auto neutralizes realistic noisy background with green color cast") {
  Matrix2Df R(128, 128);
  Matrix2Df G(128, 128);
  Matrix2Df B(128, 128);
  std::vector<uint8_t> mask(128 * 128, 1);

  // Realistic OSC noisy background: G=15.4, R=8.2, B=6.0 with ~0.6 ADU noise
  for (int y = 0; y < 128; ++y) {
    for (int x = 0; x < 128; ++x) {
      const float noise = 0.35f * static_cast<float>((x * 7 + y * 13) % 11 - 5) / 5.0f;
      R(y, x) = 8.2f + noise;
      G(y, x) = 15.4f + noise;
      B(y, x) = 6.0f + noise;
    }
  }

  tile_compile::astrometry::detail::apply_diagonal_color_correction(
      R, G, B, kDiagonalMatrix, 0.85, "auto", mask);

  const float expected_bg = (8.2f + 15.4f + 6.0f) / 3.0f;
  REQUIRE(median(R) == Catch::Approx(expected_bg).margin(0.15f));
  REQUIRE(median(G) == Catch::Approx(expected_bg).margin(0.15f));
  REQUIRE(median(B) == Catch::Approx(expected_bg).margin(0.15f));
}

TEST_CASE("PCC aperture flux accepts a valid star on a low sloped background") {
  Matrix2Df image(64, 64);
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x)
      image(y, x) = 0.1f + 0.03f * static_cast<float>(x);
  image(32, 32) += 10.0f;
  std::vector<uint8_t> mask(64 * 64, 1);

  const double flux =
      tile_compile::astrometry::detail::measure_aperture_flux(
          image, 32.0, 32.0, 4.0, 10.0, 20.0, "plane", &mask);

  REQUIRE(flux > 0.0);
  REQUIRE(flux == Catch::Approx(10.0).margin(0.05));
}

namespace {

// 200x200 frame: background 100 with a little noise, 3000 pixels of a
// falling stellar tail (log-uniform 150..3900) and, where `clip` is set for
// a channel, 300 pixels at the white level 4000 (+-0.1 %).
struct SaturationImage {
  Matrix2Df R = Matrix2Df(200, 200);
  Matrix2Df G = Matrix2Df(200, 200);
  Matrix2Df B = Matrix2Df(200, 200);

  // `reach`: channels without a plateau still reach the white level with
  // 40 pixels spread over 0.975..1.01 of it, as in a stack of shifted frames.
  explicit SaturationImage(std::array<bool, 3> clip, bool reach = false) {
    unsigned state = 12345u;
    auto next = [&]() {
      state = state * 1664525u + 1013904223u;
      return static_cast<float>(state >> 8) / static_cast<float>(1u << 24);
    };
    Matrix2Df *ch[3] = {&R, &G, &B};
    for (int y = 0; y < 200; ++y)
      for (int x = 0; x < 200; ++x)
        for (int c = 0; c < 3; ++c)
          (*ch[c])(y, x) = 100.0f + 4.0f * (next() - 0.5f);
    for (int i = 0; i < 3000; ++i) {
      const int p = 1000 + i;
      const float v = 150.0f * std::pow(3900.0f / 150.0f, next());
      for (int c = 0; c < 3; ++c) (*ch[c])(p / 200, p % 200) = v * (0.8f + 0.1f * c);
    }
    for (int i = 0; i < 300; ++i) {
      const int p = 20000 + i;
      for (int c = 0; c < 3; ++c) {
        if (clip[c]) (*ch[c])(p / 200, p % 200) = 4000.0f * (1.0f + 0.002f * (next() - 0.5f));
        else if (reach && i < 40) (*ch[c])(p / 200, p % 200) = 4000.0f * (0.975f + 0.035f * next());
      }
    }
  }
};

} // namespace

TEST_CASE("PCC highlight protection finds the white level as a plateau in every channel") {
  SaturationImage img({true, true, true});
  std::vector<uint8_t> mask(200 * 200, 1);
  const auto white =
      tile_compile::astrometry::detail::detect_white_level(img.R, img.G, img.B, &mask);
  REQUIRE(white.found);
  REQUIRE(white.channels_detected == 3);
  REQUIRE(white.channels_agreeing == 3);
  for (int c = 0; c < 3; ++c) {
    REQUIRE(white.level[c] == Catch::Approx(4000.0).epsilon(0.005));
    REQUIRE(white.plateau_pixels[c] >= 300);
  }
}

TEST_CASE("PCC highlight protection finds no white level without clipping or with one channel only") {
  std::vector<uint8_t> mask(200 * 200, 1);
  SaturationImage none({false, false, false});
  REQUIRE_FALSE(tile_compile::astrometry::detail::detect_white_level(
                    none.R, none.G, none.B, &mask)
                    .found);
  SaturationImage one({false, true, false});
  const auto white = tile_compile::astrometry::detail::detect_white_level(
      one.R, one.G, one.B, &mask);
  REQUIRE_FALSE(white.found);
  REQUIRE(white.channels_detected == 1);
  REQUIRE(white.channels_reaching == 0);
}

TEST_CASE("PCC highlight protection takes a single plateau when another channel reaches its level") {
  std::vector<uint8_t> mask(200 * 200, 1);
  SaturationImage one({false, true, false}, true);
  const auto white = tile_compile::astrometry::detail::detect_white_level(
      one.R, one.G, one.B, &mask);
  REQUIRE(white.found);
  REQUIRE(white.channels_detected == 1);
  REQUIRE(white.channels_reaching == 2);
  REQUIRE(white.level[1] == Catch::Approx(4000.0).epsilon(0.005));
  REQUIRE(white.level[0] == white.level[1]);
  REQUIRE(white.level[2] == white.level[1]);
}

TEST_CASE("PCC highlight protection does not take a single plateau the other channels pass by far") {
  std::vector<uint8_t> mask(200 * 200, 1);
  SaturationImage one({false, true, false});
  // A bump in G's tail at 4000 while R and B run on up to 6000 (a ramp,
  // no plateau of their own): not a common clip.
  for (int i = 0; i < 40; ++i) {
    const int p = 30000 + i;
    one.R(p / 200, p % 200) = 3900.0f + 52.5f * static_cast<float>(i);
    one.B(p / 200, p % 200) = 3950.0f + 51.0f * static_cast<float>(i);
  }
  const auto white = tile_compile::astrometry::detail::detect_white_level(
      one.R, one.G, one.B, &mask);
  REQUIRE_FALSE(white.found);
  REQUIRE(white.channels_reaching == 0);
}

TEST_CASE("PCC highlight protection takes the agreeing channels' level for a channel without a plateau") {
  std::vector<uint8_t> mask(200 * 200, 1);
  SaturationImage two({true, true, false});
  const auto white = tile_compile::astrometry::detail::detect_white_level(
      two.R, two.G, two.B, &mask);
  REQUIRE(white.found);
  REQUIRE(white.channels_agreeing == 2);
  REQUIRE(white.level[2] == Catch::Approx(0.5 * (white.level[0] + white.level[1])));
}

namespace {

// 40x40: a uniform unclipped field (input t = 0.5) of colour (1.2, 0.9, 1.1)
// relative to its luminance, with a clipped 12x12 block in the middle (input
// green at the white level) that the PCC gains turned magenta.
struct ClippedBlock {
  Matrix2Df R_in = Matrix2Df(40, 40), G_in = Matrix2Df(40, 40), B_in = Matrix2Df(40, 40);
  Matrix2Df R = Matrix2Df(40, 40), G = Matrix2Df(40, 40), B = Matrix2Df(40, 40);
  ClippedBlock() {
    for (int y = 0; y < 40; ++y)
      for (int x = 0; x < 40; ++x) {
        const bool clipped = y >= 14 && y < 26 && x >= 14 && x < 26;
        G_in(y, x) = clipped ? 4000.0f : 2000.0f;
        R_in(y, x) = clipped ? 3000.0f : 2000.0f * 1.2f / 0.9f / 1.31f;
        B_in(y, x) = clipped ? 2600.0f : 2000.0f * 1.1f / 0.9f / 1.56f;
        R(y, x) = R_in(y, x) * 1.31f;
        G(y, x) = G_in(y, x);
        B(y, x) = B_in(y, x) * 1.56f;
      }
  }
};

tile_compile::astrometry::WhiteLevel white_4000() {
  tile_compile::astrometry::WhiteLevel white;
  white.found = true;
  white.level = {{4000.0, 4000.0, 4000.0}};
  return white;
}

} // namespace

TEST_CASE("PCC highlight protection neutralizes clipped pixels at their luminance and leaves the rest bit-identical") {
  ClippedBlock img;
  const Matrix2Df R0 = img.R, G0 = img.G, B0 = img.B;
  long long changed = 0, full = 0;
  tile_compile::astrometry::detail::protect_saturated_highlights(
      img.R, img.G, img.B, img.R_in, img.G_in, img.B_in, white_4000(), 0.85,
      nullptr, &changed, &full, "neutral");
  REQUIRE(changed > 144);   // the block and its smoothed edge
  REQUIRE(full >= 144);     // the whole block, its rim included
  for (int y = 0; y < 40; ++y)
    for (int x = 0; x < 40; ++x) {
      const bool far = y < 9 || y >= 31 || x < 9 || x >= 31;
      if (far) {
        REQUIRE(img.R(y, x) == R0(y, x));
        REQUIRE(img.G(y, x) == G0(y, x));
        REQUIRE(img.B(y, x) == B0(y, x));
      }
      // Luminance kept everywhere.
      const float Y0 = 0.2126f * R0(y, x) + 0.7152f * G0(y, x) + 0.0722f * B0(y, x);
      REQUIRE(0.2126f * img.R(y, x) + 0.7152f * img.G(y, x) + 0.0722f * img.B(y, x) ==
              Catch::Approx(Y0).epsilon(1e-5));
    }
  const float Yc = 0.2126f * R0(20, 20) + 0.7152f * G0(20, 20) + 0.0722f * B0(20, 20);
  REQUIRE(img.R(20, 20) == Catch::Approx(Yc));
  REQUIRE(img.G(20, 20) == Catch::Approx(Yc));
  REQUIRE(img.B(20, 20) == Catch::Approx(Yc));
}

TEST_CASE("PCC highlight protection gives clipped pixels the chroma of the unclipped ring around them") {
  ClippedBlock img;
  const Matrix2Df R0 = img.R, G0 = img.G, B0 = img.B;
  tile_compile::astrometry::detail::protect_saturated_highlights(
      img.R, img.G, img.B, img.R_in, img.G_in, img.B_in, white_4000(), 0.85,
      nullptr, nullptr, nullptr, "ring");
  // The ring's colour relative to its luminance.
  const float Yr = 0.2126f * R0(2, 2) + 0.7152f * G0(2, 2) + 0.0722f * B0(2, 2);
  const float cr = R0(2, 2) / Yr, cg = G0(2, 2) / Yr, cb = B0(2, 2) / Yr;
  const float Yc = 0.2126f * R0(20, 20) + 0.7152f * G0(20, 20) + 0.0722f * B0(20, 20);
  REQUIRE(img.R(20, 20) == Catch::Approx(Yc * cr).epsilon(1e-4));
  REQUIRE(img.G(20, 20) == Catch::Approx(Yc * cg).epsilon(1e-4));
  REQUIRE(img.B(20, 20) == Catch::Approx(Yc * cb).epsilon(1e-4));
  REQUIRE(img.R(2, 2) == R0(2, 2));
}

TEST_CASE("PCC highlight protection rejects a plateau with more pixels above it than on it") {
  // A bump at 1000 in the stellar tail with the tail continuing to 3900 above
  // it, in two channels: not a white level.
  Matrix2Df R(200, 200), G(200, 200), B(200, 200);
  unsigned state = 777u;
  auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / static_cast<float>(1u << 24);
  };
  for (int y = 0; y < 200; ++y)
    for (int x = 0; x < 200; ++x) {
      R(y, x) = G(y, x) = B(y, x) = 100.0f + 4.0f * (next() - 0.5f);
    }
  for (int i = 0; i < 3000; ++i) {
    const int p = 1000 + i;
    const float v = 150.0f * std::pow(3900.0f / 150.0f, next());
    R(p / 200, p % 200) = G(p / 200, p % 200) = B(p / 200, p % 200) = v;
  }
  for (int i = 0; i < 60; ++i) {
    const int p = 20000 + i;
    R(p / 200, p % 200) = G(p / 200, p % 200) = 1000.0f * (1.0f + 0.002f * (next() - 0.5f));
  }
  std::vector<uint8_t> mask(200 * 200, 1);
  REQUIRE(tile_compile::astrometry::detail::detect_channel_white_plateau(R, &mask) == 0.0);
  REQUIRE_FALSE(tile_compile::astrometry::detail::detect_white_level(R, G, B, &mask).found);
}
