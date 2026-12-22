#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "tile_compile/astrometry/annotation.hpp"
#include "tile_compile/image/star_profile.hpp"

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <limits>
#include <vector>

namespace fs = std::filesystem;
using tile_compile::Matrix2Df;
namespace astro = tile_compile::astrometry;

namespace {

fs::path fresh_dir(const std::string &name) {
  const fs::path d = fs::temp_directory_path() / ("tc_annotation_" + name);
  fs::remove_all(d);
  fs::create_directories(d);
  return d;
}

void write_file(const fs::path &p, const std::string &text) {
  std::ofstream f(p);
  f << text;
}

// A 2 arcsec/px, north-up-ish TAN header centred on RA 56.9, Dec +24.
tile_compile::io::FitsHeader test_header(int w, int h) {
  tile_compile::io::FitsHeader hdr;
  hdr.set("CRVAL1", 56.9);
  hdr.set("CRVAL2", 24.0);
  hdr.set("CRPIX1", (w + 1) / 2.0);
  hdr.set("CRPIX2", (h + 1) / 2.0);
  hdr.set("CD1_1", -2.0 / 3600.0);
  hdr.set("CD1_2", 0.0);
  hdr.set("CD2_1", 0.0);
  hdr.set("CD2_2", 2.0 / 3600.0);
  hdr.set("OBJECT", std::string("TEST"));
  return hdr;
}

// Background 100 with Gaussian noise sigma 2 and Gaussian stars (FWHM 3 px).
struct StarField {
  Matrix2Df L;
  std::vector<std::pair<int, int>> stars;
  StarField(int w, int h, unsigned seed = 7) : L(h, w) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 2.0f);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) L(y, x) = 100.0f + noise(rng);
    const double s = 3.0 / 2.3548;
    for (int i = 0; i < 12; ++i) {
      const int x = 30 + (i % 4) * 60, y = 30 + (i / 4) * 60;
      stars.push_back({x, y});
      for (int dy = -10; dy <= 10; ++dy)
        for (int dx = -10; dx <= 10; ++dx)
          L(y + dy, x + dx) += static_cast<float>(
              400.0 * std::exp(-(dx * dx + dy * dy) / (2 * s * s)));
    }
  }
};

}  // namespace

TEST_CASE("annotation reads Siril catalogue CSVs with any column order and empty fields") {
  const auto d = fresh_dir("csv");
  write_file(d / "messier.csv",
             "name,ra,dec,diameter,mag,alias\n"
             "M45,56.75,24.1167,110,1.6,Pleiades/Mel22\n"
             "M99,bad,1,,,\n"
             "M1,83.63322,22.014467,6,,Crab nebula/NGC1952\n");
  write_file(d / "stars.csv",
             "name,ra,dec,pmra,pmdec,mag,alias\n"
             "eta Tau,56.871152,24.105136,19.34,-43.67,2.87,Alcyone\n");
  const auto m = astro::detail::read_siril_catalog_csv(d / "messier.csv");
  REQUIRE(m.size() == 2);
  REQUIRE(m[0].name == "M45");
  REQUIRE(m[0].diameter == Catch::Approx(110.0));
  REQUIRE(m[0].alias == "Pleiades/Mel22");
  REQUIRE(m[1].mag == Catch::Approx(99.0));
  const auto s = astro::detail::read_siril_catalog_csv(d / "stars.csv");
  REQUIRE(s.size() == 1);
  REQUIRE(s[0].mag == Catch::Approx(2.87));
  REQUIRE(s[0].alias == "Alcyone");
  REQUIRE(astro::detail::read_siril_catalog_csv(d / "missing.csv").empty());
}

TEST_CASE("annotation builds the WCS from a FITS header and maps sky to pixel") {
  const auto hdr = test_header(301, 201);
  const auto w = astro::wcs_from_fits_header(hdr, 301, 201);
  REQUIRE(w.valid());
  double px = 0, py = 0;
  REQUIRE(w.sky_to_pixel(56.9, 24.0, px, py));
  REQUIRE(px == Catch::Approx(150.0).margin(1e-6));
  REQUIRE(py == Catch::Approx(100.0).margin(1e-6));
  // 20 arcsec north is 10 px up (FITS row order).
  REQUIRE(w.sky_to_pixel(56.9, 24.0 + 20.0 / 3600.0, px, py));
  REQUIRE(py == Catch::Approx(110.0).margin(0.01));
  REQUIRE_FALSE(astro::wcs_from_fits_header(tile_compile::io::FitsHeader{}, 301, 201).valid());
}

TEST_CASE("annotation detects stars, background, noise and FWHM on a synthetic field") {
  StarField f(256, 192);
  const auto det = astro::detail::detect_stars(f.L, nullptr, 5.0);
  REQUIRE(det.stars.size() == f.stars.size());
  for (const auto &s : f.stars) {
    bool found = false;
    for (const auto &d : det.stars) found |= std::abs(d.x - s.first) <= 1 && std::abs(d.y - s.second) <= 1;
    REQUIRE(found);
  }
  REQUIRE(det.background == Catch::Approx(100.0).margin(0.5));
  REQUIRE(det.sigma == Catch::Approx(2.0).margin(0.2));
  // Uncorrelated noise: the flux noise is close to sigma * sqrt(81 + 81^2/88).
  REQUIRE(det.flux_noise == Catch::Approx(2.0 * std::sqrt(81.0 + 81.0 * 81.0 / 88.0)).epsilon(0.15));
  for (const auto &d : det.stars) {
    REQUIRE(std::abs(d.cx - std::lround(d.cx)) < 0.6);
  }
  REQUIRE(det.fwhm_px == Catch::Approx(3.0).margin(0.4));
}

TEST_CASE("annotation places labels inside the bounds and away from taken areas") {
  std::vector<std::array<int, 4>> taken;
  bool collided = true;
  const auto a = astro::detail::place_label(50, 50, 40, 10, 4, 200, 100, taken, &collided);
  REQUIRE_FALSE(collided);
  REQUIRE(a.first == 54);
  REQUIRE(a.second == 36);
  // Same anchor again: the upper right is taken, the next free spot is used.
  const auto b = astro::detail::place_label(50, 50, 40, 10, 4, 200, 100, taken, &collided);
  REQUIRE_FALSE(collided);
  REQUIRE(!(b.first == a.first && b.second == a.second));
  // Ten labels at one anchor: the crowded ones step up or down, none overlap.
  std::vector<std::array<int, 4>> crowd;
  for (int i = 0; i < 10; ++i) {
    astro::detail::place_label(100, 100, 30, 8, 3, 400, 300, crowd, &collided);
    REQUIRE_FALSE(collided);
  }
  for (size_t i = 0; i < crowd.size(); ++i)
    for (size_t j = i + 1; j < crowd.size(); ++j) {
      const auto &p = crowd[i], &q = crowd[j];
      REQUIRE_FALSE((p[0] < q[0] + q[2] && q[0] < p[0] + p[2] && p[1] < q[1] + q[3] && q[1] < p[1] + p[3]));
    }
  // At the right edge the label goes to the left.
  const auto c = astro::detail::place_label(195, 50, 40, 10, 4, 200, 100, taken, &collided);
  REQUIRE(c.first + 40 <= 200);
  REQUIRE(c.first >= 0);
}

TEST_CASE("annotation renders a JPEG with objects and named stars, and reports no_wcs without one") {
  const int W = 256, H = 192;
  StarField f(W, H);
  Matrix2Df R(H, W), G(H, W), B(H, W);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const float v = std::clamp((f.L(y, x) - 90.0f) / 400.0f, 0.0f, 1.0f);
      R(y, x) = G(y, x) = B(y, x) = v;
    }
  const auto d = fresh_dir("render");
  const auto hdr = test_header(W, H);
  const auto wcs = astro::wcs_from_fits_header(hdr, W, H);
  // An object and a named star at the first synthetic star.
  double ra = 0, dec = 0;
  wcs.pixel_to_sky(f.stars[0].first, f.stars[0].second, ra, dec);
  write_file(d / "messier.csv", "name,ra,dec,diameter,mag,alias\nM999," + std::to_string(56.9) +
                                    "," + std::to_string(24.0) + ",2,8.0,Test nebula\n");
  write_file(d / "ngc.csv", "name,ra,dec,diameter,mag,alias\nNGC9999,56.9,24.0,2,8.0,M999\n");
  // A brighter named star where the image has none: not listed.
  double ra_e = 0, dec_e = 0;
  wcs.pixel_to_sky(240, 170, ra_e, dec_e);
  write_file(d / "stars.csv", "name,ra,dec,pmra,pmdec,mag,alias\nalf Tst," + std::to_string(ra) +
                                  "," + std::to_string(dec) + ",0,0,3.1,Testar\n" +
                                  "bet Tst," + std::to_string(ra_e) + "," + std::to_string(dec_e) +
                                  ",0,0,2.0,Ghost\n");

  astro::AnnotationInputs in;
  in.R = &R; in.G = &G; in.B = &B;
  in.linear_luminance = &f.L;
  in.title = "TEST";
  in.info_rows.push_back({"Instrument", "unit test"});
  astro::AnnotationOptions opt;
  opt.max_width = 800;
  opt.object_catalog_dir = d.string();
  opt.gaia_catalog_dir = (d / "no_gaia").string();

  const auto no = astro::render_annotated_preview(in, opt, d / "a.jpg");
  REQUIRE(no.status == "no_wcs");
  REQUIRE_FALSE(fs::exists(d / "a.jpg"));

  in.wcs = wcs;
  const auto res = astro::render_annotated_preview(in, opt, d / "a.jpg");
  REQUIRE(res.status == "ok");
  REQUIRE(fs::exists(d / "a.jpg"));
  REQUIRE(res.objects.size() == 1);  // NGC9999 is M999's alias: listed once
  REQUIRE(res.objects[0].name == "M999");
  REQUIRE(res.bright.size() == 1);
  REQUIRE(res.bright[0].name == "Testar");
  REQUIRE(res.bright_unconfirmed == 1);
  REQUIRE(res.bright[0].band == "V");
  REQUIRE(res.bright[0].offset_px < 1.0);  // a star at the catalog position
  REQUIRE(res.stars_verified == 0);  // no Gaia catalog
  REQUIRE(res.faint.empty());
  const cv::Mat img = cv::imread((d / "a.jpg").string());
  REQUIRE(img.rows == H);
  REQUIRE(img.cols == W + static_cast<int>(0.36 * W));
}

TEST_CASE("annotation confirms a saturated star on its noisy plateau, not in a neighbour's wing") {
  StarField f(256, 192);
  // A saturated star at (120, 100): a plateau of radius 6 at 4000 with a
  // little noise, its maximum off centre, and a wide Gaussian halo.
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> jitter(-15.0f, 15.0f);
  for (int dy = -25; dy <= 25; ++dy)
    for (int dx = -25; dx <= 25; ++dx) {
      const double r2 = dx * dx + dy * dy;
      float &v = f.L(100 + dy, 120 + dx);
      if (r2 <= 36) v = 4000.0f + jitter(rng);
      else v += static_cast<float>(3000.0 * std::exp(-r2 / (2 * 8.0 * 8.0)));
    }
  f.L(96, 125) = 4060.0f;  // the plateau's maximum, 6.4 px from the centre
  const auto det = astro::detail::detect_stars(f.L, nullptr, 5.0);
  const double off = astro::detail::confirm_bright_star(det, 120.0, 100.0);
  REQUIRE(off >= 0.0);
  REQUIRE(off < 1.0);
  // 10 px out, in the halo: far below half the core.
  REQUIRE(astro::detail::confirm_bright_star(det, 130.0, 100.0) < 0.0);
  // Empty sky.
  REQUIRE(astro::detail::confirm_bright_star(det, 15.0, 150.0) < 0.0);
}

TEST_CASE("star profile measures the core on the linear image and rejects invalid support") {
    Matrix2Df star(27, 27);
    for (int y = 0; y < star.rows(); ++y)
        for (int x = 0; x < star.cols(); ++x)
            star(y, x) = 400 + 200 * std::exp(-((x - 13) * (x - 13) +
                                                (y - 13) * (y - 13)) / 8.0);
    const auto p = tile_compile::image::measure_star_profile(star, 13, 13);
    REQUIRE(p);
    CHECK(p->halfmax_px == Catch::Approx(4.71).margin(0.25));
    // The finite window and its ring background reduce the measured second moment.
    CHECK(p->moment_fwhm_px == Catch::Approx(4.496).margin(0.02));
    const Matrix2Df rescaled = 2 * star.array() + 55;
    const auto q = tile_compile::image::measure_star_profile(rescaled, 13, 13);
    REQUIRE(q);
    CHECK(q->halfmax_px == p->halfmax_px);
    CHECK(q->moment_fwhm_px == Catch::Approx(p->moment_fwhm_px));
    CHECK(q->aperture_flux == Catch::Approx(2 * p->aperture_flux));
    CHECK_FALSE(tile_compile::image::measure_star_profile(star, 2, 13));
    star(13, 13) = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(tile_compile::image::measure_star_profile(star, 13, 13));
}
