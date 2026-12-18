#include "tile_compile/runner/registration_outlier_utils.hpp"

#if __has_include(<catch2/catch_test_macros.hpp>)
#include <catch2/catch_test_macros.hpp>

#include <cmath>

namespace tile_compile::runner {

TEST_CASE("registration shift diagnostics keep genuine 180 degree flips plausible") {
  WarpMatrix half_turn = WarpMatrix::Zero();
  half_turn(0, 0) = -1.0f;
  half_turn(1, 1) = -1.0f;
  half_turn(0, 2) = 5201.0f;
  half_turn(1, 2) = 3463.0f;

  const auto diag = registration_shift_diagnostics(half_turn, 5202, 3464);
  REQUIRE(diag.half_turn_family);
  REQUIRE(std::fabs(diag.shift_magnitude) < 1.0e-4f);
}

TEST_CASE("registration shift diagnostics preserve normal translation behaviour") {
  WarpMatrix translate = WarpMatrix::Identity();
  translate(0, 2) = 24.0f;
  translate(1, 2) = -18.0f;

  const auto diag = registration_shift_diagnostics(translate, 5202, 3464);
  REQUIRE_FALSE(diag.half_turn_family);
  REQUIRE(std::fabs(diag.shift_magnitude - 30.0f) < 1.0e-4f);
}

TEST_CASE("isolated half-turn matches are not treated as meridian flips") {
  std::vector<uint8_t> candidates(40, 0);
  candidates[5] = 1;
  candidates[17] = 1;
  candidates[18] = 1;
  candidates[33] = 1;

  const auto supported = persistent_half_turn_support(candidates);
  REQUIRE(std::count(supported.begin(), supported.end(), uint8_t{1}) == 0);
}

TEST_CASE("temporally coherent half-turn matches support a meridian flip") {
  std::vector<uint8_t> candidates(40, 0);
  candidates[15] = 1;
  candidates[16] = 1;
  candidates[18] = 1; // tolerate one failed frame inside the segment
  candidates[19] = 1;

  const auto supported = persistent_half_turn_support(candidates);
  REQUIRE(supported[15] == 1);
  REQUIRE(supported[16] == 1);
  REQUIRE(supported[18] == 1);
  REQUIRE(supported[19] == 1);
}

namespace {
constexpr float kDeg = 3.14159265358979323846f / 180.0f;
}

TEST_CASE("orientation consensus keeps sessions at different orientations and "
          "rejects isolated false matches") {
  // Three sessions in index order: drifting around -170°, +17°, +2°; all
  // frames anchors except where noted.
  std::vector<float> ang;
  for (int i = 0; i < 60; ++i) ang.push_back((-165.0f - 0.15f * i) * kDeg);
  for (int i = 0; i < 40; ++i) ang.push_back((17.0f - 0.02f * i) * kDeg);
  for (int i = 0; i < 80; ++i) ang.push_back((2.0f - 0.05f * i) * kDeg);
  std::vector<uint8_t> valid(ang.size(), 1), anchor(ang.size(), 1);
  // False matches: a 90° one inside session 1, a 180° one inside session 3.
  ang[30] += 90.0f * kDeg;
  ang[140] += 180.0f * kDeg;
  const auto c = local_orientation_consensus(ang, valid, anchor);
  for (size_t i = 0; i < ang.size(); ++i) {
    REQUIRE(c[i].judged);
    const float dev_deg = c[i].deviation_rad / kDeg;
    if (i == 30) REQUIRE(std::fabs(dev_deg - 90.0f) < 2.0f);
    else if (i == 140) REQUIRE(std::fabs(dev_deg - 180.0f) < 2.0f);
    else REQUIRE(dev_deg < 3.0f);  // session boundaries agree with their own side
  }
}

TEST_CASE("orientation consensus judges nothing without enough anchors on a side") {
  std::vector<float> ang(30, 0.0f);
  std::vector<uint8_t> valid(30, 1), anchor(30, 0);
  anchor[0] = anchor[1] = anchor[2] = 1;  // three anchors < four needed
  ang[15] = 90.0f * kDeg;
  const auto c = local_orientation_consensus(ang, valid, anchor);
  for (const auto &o : c) REQUIRE_FALSE(o.judged);
}

TEST_CASE("orientation consensus: a half-turn frame among even anchors near "
          "+-180 degrees is not averaged to zero") {
  std::vector<float> ang = {0.5f * kDeg, -0.5f * kDeg, 0.5f * kDeg, -0.5f * kDeg,
                            180.0f * kDeg, 0.5f * kDeg, -0.5f * kDeg, 0.5f * kDeg,
                            -0.5f * kDeg};
  std::vector<uint8_t> valid(ang.size(), 1), anchor(ang.size(), 1);
  const auto c = local_orientation_consensus(ang, valid, anchor);
  REQUIRE(c[4].judged);
  REQUIRE(c[4].deviation_rad / kDeg > 170.0f);
}

TEST_CASE("orientation consensus: a meridian flip inside the window keeps the "
          "short side near the start of the sequence") {
  // Canon pattern: 9 frames at 180° before the flip, 21 at 0° after it.
  // Frame 2 has only two anchors to its left; to its right the 12-anchor
  // window holds six of each orientation, so its median sits on the jump.
  std::vector<float> ang;
  for (int i = 0; i < 9; ++i) ang.push_back((180.0f - 0.1f * i) * kDeg);
  for (int i = 0; i < 21; ++i) ang.push_back((0.2f - 0.05f * i) * kDeg);
  ang[22] += 90.0f * kDeg;  // one false match after the flip
  std::vector<uint8_t> valid(ang.size(), 1), anchor(ang.size(), 1);
  const auto c = local_orientation_consensus(ang, valid, anchor, 12, 4, 60,
                                             15.0f * kDeg);
  for (size_t i = 0; i < ang.size(); ++i) {
    REQUIRE(c[i].judged);
    const float dev_deg = c[i].deviation_rad / kDeg;
    if (i == 22) REQUIRE(std::fabs(dev_deg - 90.0f) < 2.0f);
    else REQUIRE(dev_deg < 3.0f);
  }
}

} // namespace tile_compile::runner
#endif
