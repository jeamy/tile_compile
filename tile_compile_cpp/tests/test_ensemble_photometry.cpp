// Ensemble star-flux photometric scaling (Methodik v3.3.9 §5.2 step 3a).

#include "tile_compile/image/ensemble_photometry.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

using namespace tile_compile;
using namespace tile_compile::image;
using Catch::Approx;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

struct Star {
  double x, y;     // canvas (edge convention)
  double flux[3];  // per channel, before a frame's scale
};

// A CFA frame (GBRG) of the given stars seen through canvas_to_source `a`,
// every channel multiplied by `scale[c]`, plus Gaussian noise and hot pixels.
Matrix2Df render(int w, int h, const std::vector<Star> &stars, const WarpMatrix &a,
                 const float scale[3], double fwhm, std::mt19937 &rng, float noise = 2.0f) {
  const auto layout = PhotometryChannelLayout::osc("GBRG");
  Matrix2Df img = Matrix2Df::Zero(h, w);
  const double sigma = fwhm / 2.3548;
  for (const auto &s : stars) {
    const double sx = a(0, 0) * s.x + a(0, 1) * s.y + a(0, 2);
    const double sy = a(1, 0) * s.x + a(1, 1) * s.y + a(1, 2);
    const int r = static_cast<int>(std::ceil(5 * sigma));
    for (int y = std::max(0, static_cast<int>(sy) - r); y <= std::min(h - 1, static_cast<int>(sy) + r); ++y)
      for (int x = std::max(0, static_cast<int>(sx) - r); x <= std::min(w - 1, static_cast<int>(sx) + r); ++x) {
        const double dx = x + 0.5 - sx, dy = y + 0.5 - sy;
        const int c = layout.channel_of(y, x);
        // Each channel site samples the full PSF; its flux over the channel's
        // sites is flux * (sites of c per pixel).
        const double g = std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)) /
                         (2 * M_PI * sigma * sigma);
        img(y, x) += static_cast<float>(s.flux[c] * scale[c] * g);
      }
  }
  std::normal_distribution<float> n(0.0f, noise);
  for (Eigen::Index i = 0; i < img.size(); ++i) img.data()[i] += n(rng);
  std::uniform_int_distribution<int> ux(0, w - 1), uy(0, h - 1);
  for (int k = 0; k < 40; ++k) img(uy(rng), ux(rng)) = 5000.0f;  // hot pixels
  return img;
}

WarpMatrix rigid(double deg, double tx, double ty) {
  const double t = deg * M_PI / 180.0;
  WarpMatrix a;
  a << static_cast<float>(std::cos(t)), static_cast<float>(-std::sin(t)), static_cast<float>(tx),
      static_cast<float>(std::sin(t)), static_cast<float>(std::cos(t)), static_cast<float>(ty);
  return a;
}

}  // namespace

TEST_CASE("photometry layout: GBRG puts R on odd rows, B on even rows, G elsewhere") {
  const auto l = PhotometryChannelLayout::osc("GBRG");
  REQUIRE(l.channels == 3);
  REQUIRE(l.channel_of(0, 0) == 1);
  REQUIRE(l.channel_of(0, 1) == 2);
  REQUIRE(l.channel_of(1, 0) == 0);
  REQUIRE(l.channel_of(1, 1) == 1);
  REQUIRE(PhotometryChannelLayout::mono().channel_of(1, 0) == 0);
}

TEST_CASE("ensemble solve: exact multiplicative fluxes give the scales back, median 1") {
  const std::vector<float> truth = {1.0f, 2.0f, 0.5f, 1.0f, 4.0f};
  const std::vector<float> star = {100, 250, 40, 900, 75, 60, 300, 120, 500, 80, 220, 140, 330, 95};
  std::vector<std::vector<float>> flux(truth.size(), std::vector<float>(star.size()));
  for (size_t f = 0; f < truth.size(); ++f)
    for (size_t s = 0; s < star.size(); ++s) flux[f][s] = truth[f] * star[s];
  flux[1][3] = kNaN;  // a missing measurement changes nothing
  flux[4][0] = -5.0f;
  EnsemblePhotometryParams p;
  const auto sol = solve_ensemble_scales(flux, p);
  REQUIRE(sol.ok);
  REQUIRE(sol.measured_frames == 5);
  // median of the truth is 1 -> scales equal the truth
  for (size_t f = 0; f < truth.size(); ++f) REQUIRE(sol.scale[f] == Approx(truth[f]).epsilon(1e-5));
}

TEST_CASE("ensemble solve: a frame with too few stars stays unmeasured and is filled") {
  std::vector<std::vector<float>> flux(4, std::vector<float>(14));
  for (size_t f = 0; f < 4; ++f)
    for (size_t s = 0; s < 14; ++s) flux[f][s] = static_cast<float>((f + 1) * (s + 10));
  for (size_t s = 3; s < 14; ++s) flux[2][s] = kNaN;  // frame 2: 3 stars < 8
  EnsemblePhotometryParams p;
  auto sol = solve_ensemble_scales(flux, p);
  REQUIRE(sol.ok);
  REQUIRE(std::isnan(sol.scale[2]));
  REQUIRE(sol.measured_frames == 3);
  std::vector<float> s = sol.scale;
  REQUIRE(fill_unmeasured_scales(s) == 1);
  REQUIRE(s[2] == Approx(sol.scale[1]));  // tie between 1 and 3 takes the earlier
}

TEST_CASE("ensemble solve: too few stars is reported, not guessed") {
  std::vector<std::vector<float>> flux(5, std::vector<float>(5, 100.0f));
  EnsemblePhotometryParams p;
  const auto sol = solve_ensemble_scales(flux, p);
  REQUIRE_FALSE(sol.ok);
  REQUIRE(sol.reason == "too_few_stars");
}

TEST_CASE("fill_unmeasured_scales: nearest measured frame by index") {
  std::vector<float> s = {kNaN, 2.0f, kNaN, kNaN, kNaN, 5.0f, kNaN};
  REQUIRE(fill_unmeasured_scales(s) == 5);
  REQUIRE(s == std::vector<float>{2.0f, 2.0f, 2.0f, 2.0f, 5.0f, 5.0f, 5.0f});
  std::vector<float> none = {kNaN, kNaN};
  REQUIRE(fill_unmeasured_scales(none) == 0);
}

TEST_CASE("ensemble photometry end to end: mixed groups on rotated, shifted frames "
          "are put on one scale per channel; hot pixels are not stars") {
  const int w = 640, h = 480;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> ux(60, w - 60), uy(60, h - 60), uf(3000, 30000);
  std::vector<Star> stars;
  for (int k = 0; k < 60; ++k) {
    Star s{ux(rng), uy(rng), {0, 0, 0}};
    const double f = uf(rng);
    s.flux[0] = f * 0.8;
    s.flux[1] = f;
    s.flux[2] = f * 0.6;
    stars.push_back(s);
  }
  // Group A (6 frames) at scale 1, group B (6 frames) like an Astro filter.
  const float group_b[3] = {11.8f, 7.8f, 13.0f};
  const float unit[3] = {1.0f, 1.0f, 1.0f};
  std::vector<Matrix2Df> frames;
  std::vector<WarpMatrix> warps;
  for (int i = 0; i < 12; ++i) {
    const WarpMatrix a = rigid(0.4 * i - 2.0, 3.0 * std::sin(i), 2.0 * std::cos(i));
    warps.push_back(a);
    frames.push_back(render(w, h, stars, a, i < 6 ? unit : group_b, 6.0 + 0.3 * (i % 4), rng));
  }

  EnsemblePhotometryParams p;
  p.aperture_radius_px = 12.0f;
  p.annulus_inner_px = 16.0f;
  p.annulus_outer_px = 24.0f;
  p.detection_sigma = 10.0f;
  // Stars from frame 0, mapped to the canvas through its inverse warp.
  auto det = detect_photometry_stars(frames[0], p);
  REQUIRE(det.size() >= 20);
  const WarpMatrix &a0 = warps[0];
  size_t within_2px = 0;
  const float d = a0(0, 0) * a0(1, 1) - a0(0, 1) * a0(1, 0);
  for (auto &s : det) {
    const double x = s.x - a0(0, 2), y = s.y - a0(1, 2);
    s.x = (a0(1, 1) * x - a0(0, 1) * y) / d;
    s.y = (-a0(1, 0) * x + a0(0, 0) * y) / d;
    double best = 1e9;
    for (const auto &t : stars) best = std::min(best, std::hypot(t.x - s.x, t.y - s.y));
    INFO("detection at " << s.x << "," << s.y << " value " << s.detection_value);
    // Every detection is a real star (blends may sit between two), no hot pixel.
    REQUIRE(best < 5.0);
    within_2px += best < 2.0 ? 1 : 0;
  }

  REQUIRE(within_2px * 10 >= det.size() * 9);

  const auto layout = PhotometryChannelLayout::osc("GBRG");
  std::vector<std::vector<std::vector<float>>> flux(3, std::vector<std::vector<float>>(12));
  for (int i = 0; i < 12; ++i) {
    const auto f = measure_aperture_fluxes(frames[static_cast<size_t>(i)], warps[static_cast<size_t>(i)],
                                           det, layout, p);
    for (int c = 0; c < 3; ++c) {
      auto &row = flux[static_cast<size_t>(c)][static_cast<size_t>(i)];
      for (const auto &v : f) row.push_back(v[static_cast<size_t>(c)]);
    }
  }
  for (int c = 0; c < 3; ++c) {
    const auto sol = solve_ensemble_scales(flux[static_cast<size_t>(c)], p);
    REQUIRE(sol.ok);
    REQUIRE(sol.measured_frames == 12);
    for (int i = 0; i < 6; ++i)
      for (int j = 6; j < 12; ++j)
        REQUIRE(sol.scale[static_cast<size_t>(j)] / sol.scale[static_cast<size_t>(i)] ==
                Approx(group_b[c]).epsilon(0.02));
  }
}
