#include "../apps/runner_forward_drizzle.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/registration/registration_sampling_plan.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/static_defect_map.hpp"
#include "tile_compile/io/fits_io.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <set>
#include <sstream>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace {

using tile_compile::Matrix2Df;
namespace image = tile_compile::image;
namespace config = tile_compile::config;
namespace core = tile_compile::core;

class MemorySource : public image::PilotFrameSource {
public:
  explicit MemorySource(std::vector<Matrix2Df> frames) : frames_(std::move(frames)) {}
  std::size_t count() const override { return frames_.size(); }
  int width() const override { return static_cast<int>(frames_.front().cols()); }
  int height() const override { return static_cast<int>(frames_.front().rows()); }
  Matrix2Df read(std::size_t k) override {
    ++full_reads;
    return frames_[k];
  }
  Matrix2Df read_rows(std::size_t k, int row0, int rows) override {
    ++row_reads;
    max_rows_read = std::max(max_rows_read, rows);
    return frames_[k].block(row0, 0, rows, frames_[k].cols());
  }
  int full_reads = 0;
  int row_reads = 0;
  int max_rows_read = 0;

private:
  std::vector<Matrix2Df> frames_;
};

struct Site {
  int y, x;
  float excess;  // per frame, in units of the frame noise
};

struct Scene {
  int W = 384, H = 384;
  int K = 16;
  float sky = 1000.0f;
  float noise = 10.0f;
  int stars = 140;
  float star_sigma = 1.0f;
  // Drift of frame k: (dx_total * k / (K-1), dy_total * k / (K-1)).
  float dx_total = 4.0f, dy_total = 0.0f;
  double rot_total = 0.0;  // radians about the image centre
  std::vector<Site> sites;
  unsigned seed = 7;
};

std::vector<Matrix2Df> render(const Scene &s, std::vector<std::pair<double, double>> *star_pos = nullptr) {
  std::mt19937 rng(s.seed);
  std::uniform_real_distribution<double> ux(8.0, s.W - 8.0), uy(8.0, s.H - 8.0);
  std::uniform_real_distribution<double> ua(300.0, 3000.0);
  std::normal_distribution<float> n01(0.0f, 1.0f);
  std::vector<std::array<double, 3>> stars;
  for (int i = 0; i < s.stars; ++i) stars.push_back({ux(rng), uy(rng), ua(rng)});
  if (star_pos)
    for (const auto &st : stars) star_pos->emplace_back(st[0], st[1]);
  std::vector<Matrix2Df> frames;
  const double cx = (s.W - 1) / 2.0, cy = (s.H - 1) / 2.0;
  for (int k = 0; k < s.K; ++k) {
    const double f = s.K > 1 ? static_cast<double>(k) / (s.K - 1) : 0.0;
    const double th = s.rot_total * f;
    const double c = std::cos(th), sn = std::sin(th);
    Matrix2Df img(s.H, s.W);
    for (int y = 0; y < s.H; ++y)
      for (int x = 0; x < s.W; ++x) img(y, x) = s.sky + s.noise * n01(rng);
    const int r = static_cast<int>(std::ceil(4.0 * s.star_sigma)) + 1;
    for (const auto &st : stars) {
      const double px = c * (st[0] - cx) - sn * (st[1] - cy) + cx + s.dx_total * f;
      const double py = sn * (st[0] - cx) + c * (st[1] - cy) + cy + s.dy_total * f;
      const int ix = static_cast<int>(std::round(px)), iy = static_cast<int>(std::round(py));
      for (int y = iy - r; y <= iy + r; ++y)
        for (int x = ix - r; x <= ix + r; ++x) {
          if (y < 0 || y >= s.H || x < 0 || x >= s.W) continue;
          const double d2 = (x - px) * (x - px) + (y - py) * (y - py);
          img(y, x) += static_cast<float>(st[2] * std::exp(-0.5 * d2 / (s.star_sigma * s.star_sigma)));
        }
    }
    for (const auto &site : s.sites) img(site.y, site.x) += site.excess * s.noise;
    frames.push_back(std::move(img));
  }
  return frames;
}

std::vector<Site> grid_sites(const Scene &s, int n, float excess, int offset, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> ux(4, s.W - 5), uy(4, s.H - 5);
  std::vector<Site> out;
  std::set<std::pair<int, int>> used;
  while (static_cast<int>(out.size()) < n) {
    const int y = uy(rng), x = ux(rng);
    bool clash = false;
    for (int dy = -3; dy <= 3 && !clash; ++dy)
      for (int dx = -3; dx <= 3; ++dx)
        if (used.count({y + dy, x + dx})) {
          clash = true;
          break;
        }
    if (clash) continue;
    used.insert({y, x});
    out.push_back({y, x, excess});
  }
  (void)offset;
  return out;
}

config::StaticDefectMapConfig enabled_cfg() {
  config::StaticDefectMapConfig c;
  c.enabled = true;
  return c;
}

bool listed(const image::StaticDefectMapResult &r, int y, int x) {
  for (const auto &p : r.pixels)
    if (p.y == y && p.x == x) return true;
  return false;
}

constexpr std::size_t kBig = std::size_t(1) << 32;

}  // namespace

TEST_CASE("static_defect_map: radix median and MAD equal median_of and mad_of") {
  std::mt19937 rng(3);
  std::normal_distribution<float> n(5.0f, 2.0f);
  auto check = [](const std::vector<std::vector<float>> &groups) {
    const image::ValueSweep sweep = [&](const std::function<void(int, float)> &emit) {
      for (std::size_t g = 0; g < groups.size(); ++g)
        for (float v : groups[g]) emit(static_cast<int>(g), v);
    };
    const auto mm = image::exact_median_mad_radix(sweep, static_cast<int>(groups.size()));
    for (std::size_t g = 0; g < groups.size(); ++g) {
      const float med = core::median_of(groups[g]);
      const float mad = core::mad_of(groups[g], med);
      REQUIRE(mm[g].median == med);
      REQUIRE(mm[g].mad == mad);
      REQUIRE(mm[g].count == groups[g].size());
    }
  };
  std::vector<float> odd, even, same(1000, 7.25f), outliers, signs;
  for (int i = 0; i < 1001; ++i) odd.push_back(n(rng));
  for (int i = 0; i < 1000; ++i) even.push_back(n(rng));
  for (int i = 0; i < 999; ++i) outliers.push_back(n(rng));
  outliers.push_back(1.0e8f);
  outliers.push_back(-3.0e7f);
  outliers.push_back(1.0e-30f);
  // Two middle values straddling a 16-bit bucket boundary and the sign.
  signs = {-1.0f, -0.5f, 0.5f, 1.0f, -2.0f, 3.0f};
  check({odd, even, same, outliers});
  check({signs, {42.0f}, {1.0f, 2.0f}});
}

TEST_CASE("static_defect_map: pilot transform fit is rigid, scale-free and selects translation") {
  // Pure translation with small noise -> translation model, theta == 0.
  std::vector<image::PointPair> pairs;
  std::mt19937 rng(5);
  std::normal_distribution<double> e(0.0, 0.2);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double ax = 1000.0 + 2000.0 * j, ay = 700.0 + 1400.0 * i;
      pairs.push_back({ax, ay, ax + 4.0 + e(rng), ay - 1.0 + e(rng)});
    }
  // One tile locked on fixed pattern: shift (0, 0).
  pairs[4].bx = pairs[4].ax;
  pairs[4].by = pairs[4].ay;
  auto t = image::fit_pilot_transform(pairs, 3.0);
  REQUIRE_FALSE(t.rigid);
  REQUIRE(t.theta == 0.0);
  REQUIRE(t.tx == Catch::Approx(4.0).margin(0.3));
  REQUIRE(t.ty == Catch::Approx(-1.0).margin(0.3));
  REQUIRE(t.inlier_tiles == 8);

  // Real rotation of 0.5 deg about (3000, 2100) -> rigid model, angle hit.
  const double th = 0.5 * M_PI / 180.0, cx = 3000.0, cy = 2100.0;
  pairs.clear();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double ax = 1000.0 + 2000.0 * j, ay = 700.0 + 1400.0 * i;
      const double bx = std::cos(th) * (ax - cx) - std::sin(th) * (ay - cy) + cx;
      const double by = std::sin(th) * (ax - cx) + std::cos(th) * (ay - cy) + cy;
      pairs.push_back({ax, ay, bx + e(rng), by + e(rng)});
    }
  t = image::fit_pilot_transform(pairs, 3.0);
  REQUIRE(t.rigid);
  REQUIRE(t.theta == Catch::Approx(th).margin(2.0e-4));
  REQUIRE(image::pilot_displacement(t, cx, cy) < 0.5);
  // Deterministic: the same input gives the same transform bit for bit.
  const auto t2 = image::fit_pilot_transform(pairs, 3.0);
  REQUIRE(t2.theta == t.theta);
  REQUIRE(t2.tx == t.tx);
  REQUIRE(t2.ty == t.ty);
}

TEST_CASE("static_defect_map: OSC drift stack finds fixed hot and cold pixels and repairs them") {
  Scene s;
  s.dx_total = 6.0f;
  s.stars = 60;  // sites next to a slow star track fail isolation by design
  auto hot = grid_sites(s, 60, 4.0f, 0, 11);
  auto cold = grid_sites(s, 30, -6.0f, 0, 12);
  // Keep hot and cold apart.
  for (auto &c : cold) c.y = std::min(s.H - 5, std::max(4, c.y));
  s.sites = hot;
  for (const auto &c : cold) {
    bool clash = false;
    for (const auto &h : hot)
      if (std::abs(h.y - c.y) <= 3 && std::abs(h.x - c.x) <= 3) clash = true;
    if (!clash) s.sites.push_back(c);
  }
  auto frames = render(s);
  MemorySource src(frames);
  const auto r = image::build_static_defect_map(src, enabled_cfg(), true, "RGGB", kBig);
  REQUIRE(r.stats.status == "ok");
  REQUIRE(r.stats.stripes == 1);
  // 6 px of true drift: the whole sensor is in the moving zone (>= 2 * 2 px).
  REQUIRE(r.stats.d_min > 4.0);
  REQUIRE(r.stats.moving_zone_fraction == 1.0);
  REQUIRE(r.stats.d_max < 8.0);
  int found = 0;
  std::ostringstream missed;
  for (const auto &site : s.sites) {
    if (listed(r, site.y, site.x)) ++found;
    else missed << "(" << site.y << "," << site.x << "," << site.excess << ") ";
  }
  INFO("missed " << missed.str() << " iso=" << r.stats.isolation_rejected << " pres="
       << r.stats.presence_rejected << " dust=" << r.stats.dust_rejected);
  // Sites right next to a moving star track are given up on purpose: the
  // isolation test (hot) and the dust test (cold, the track's negative
  // residual halo) reject them, the conservative side.
  REQUIRE(found >= static_cast<int>(0.95 * s.sites.size()));
  // Few false alarms.
  REQUIRE(r.pixels.size() <= s.sites.size() + static_cast<std::size_t>(0.0005 * s.W * s.H));
  REQUIRE(r.hash.size() == 64);
  // Repair: every listed site ends close to the sky.
  Matrix2Df img = frames[3];
  REQUIRE(image::apply_static_defect_map_inplace(img, r.pixels, true) == 0);
  for (const auto &site : s.sites)
    if (listed(r, site.y, site.x)) REQUIRE(std::fabs(img(site.y, site.x) - s.sky) < 6.0f * s.noise);
}

TEST_CASE("static_defect_map: standing undersampled stars are never taken for hot pixels") {
  for (float fwhm : {1.0f, 1.4f}) {
    Scene s;
    s.dx_total = 0.0f;
    s.dy_total = 0.0f;
    s.star_sigma = fwhm / 2.3548f;
    s.sites = grid_sites(s, 20, -6.0f, 0, 21);
    std::vector<std::pair<double, double>> stars;
    auto frames = render(s, &stars);
    MemorySource src(frames);
    const auto r = image::build_static_defect_map(src, enabled_cfg(), true, "RGGB", kBig);
    REQUIRE(r.stats.status == "ok");
    REQUIRE(r.stats.d_max < 2.0);
    REQUIRE(r.stats.rest_zone_fraction == 1.0);
    REQUIRE(r.stats.hot == 0);
    for (const auto &st : stars) {
      const int x = static_cast<int>(std::round(st.first));
      const int y = static_cast<int>(std::round(st.second));
      REQUIRE_FALSE(listed(r, y, x));
    }
    // Cold detection stays active in the rest zone.
    int found = 0;
    for (const auto &site : s.sites) found += listed(r, site.y, site.x) ? 1 : 0;
    REQUIRE(found >= 19);
  }
}

TEST_CASE("static_defect_map: rotation leaves a rest zone at the centre") {
  // Seestar-sized sensor (proxy step 2), 6 deg of field rotation over the
  // session about the image centre.
  Scene s;
  s.W = 960;
  s.H = 540;
  s.stars = 500;
  s.dx_total = 0.0f;
  s.rot_total = 6.0 * M_PI / 180.0;
  auto frames = render(s);
  MemorySource src(frames);
  const auto r = image::build_static_defect_map(src, enabled_cfg(), true, "RGGB", kBig);
  REQUIRE(r.stats.status == "ok");
  const auto &last = r.transforms.back();
  REQUIRE(last.rigid);
  REQUIRE(last.theta == Catch::Approx(s.rot_total).margin(0.3 * M_PI / 180.0));
  const double cx = (s.W - 1) / 2.0, cy = (s.H - 1) / 2.0;
  REQUIRE(image::pilot_displacement(last, cx, cy) < 2.0);
  REQUIRE(image::pilot_displacement(last, 0.0, 0.0) > 40.0);
  REQUIRE(r.stats.rest_zone_fraction > 0.0);
  REQUIRE(r.stats.moving_zone_fraction > 0.0);
}

TEST_CASE("static_defect_map: weak warm pixels are found by the temporal median") {
  Scene s;
  s.K = 32;
  // A sparser field: sites next to a slowly moving star track fail the
  // isolation test by design, which is not what this test measures.
  s.stars = 60;
  s.dx_total = 6.0f;
  s.sites = grid_sites(s, 80, 1.5f, 0, 31);
  auto frames = render(s);
  MemorySource src(frames);
  const auto r = image::build_static_defect_map(src, enabled_cfg(), true, "RGGB", kBig);
  REQUIRE(r.stats.status == "ok");
  int found = 0;
  for (const auto &site : s.sites) found += listed(r, site.y, site.x) ? 1 : 0;
  INFO("isolation_rejected=" << r.stats.isolation_rejected << " presence_rejected="
       << r.stats.presence_rejected << " rest=" << r.stats.rest_zone_rejected
       << " candidates=" << r.stats.candidates << " d_min=" << r.stats.d_min
       << " sigma_med0=" << r.stats.sigma_med[0]);
  REQUIRE(found >= static_cast<int>(0.95 * s.sites.size()));
}

TEST_CASE("static_defect_map: stripe pass gives the same list as the in-memory pass") {
  Scene s;
  s.sites = grid_sites(s, 50, 4.0f, 0, 41);
  auto frames = render(s);
  MemorySource full(frames);
  const auto a = image::build_static_defect_map(full, enabled_cfg(), true, "RGGB", kBig);
  const std::size_t N = static_cast<std::size_t>(s.W) * s.H;
  const std::size_t per_row = static_cast<std::size_t>(s.W) * (2 * s.K + 8);
  const std::size_t budget = N * 5 + s.W * 4 * 4 + 130 * per_row;
  MemorySource striped(frames);
  const auto b = image::build_static_defect_map(striped, enabled_cfg(), true, "RGGB", budget);
  REQUIRE(b.stats.stripes > 1);
  REQUIRE(striped.max_rows_read <= b.stats.stripe_rows + 4);
  REQUIRE(a.pixels.size() == b.pixels.size());
  for (std::size_t i = 0; i < a.pixels.size(); ++i) {
    REQUIRE(a.pixels[i].y == b.pixels[i].y);
    REQUIRE(a.pixels[i].x == b.pixels[i].x);
    REQUIRE(a.pixels[i].z_score == b.pixels[i].z_score);
  }
  REQUIRE(a.hash == b.hash);
  // Two identical runs: same hash.
  MemorySource again(frames);
  REQUIRE(image::build_static_defect_map(again, enabled_cfg(), true, "RGGB", kBig).hash == a.hash);
}

TEST_CASE("static_defect_map: cap keeps the strongest, area damage vetoes") {
  Scene s;
  s.K = 12;
  // 1 % scattered warm pixels -> capped to 0.5 %.
  s.sites = grid_sites(s, static_cast<int>(0.01 * s.W * s.H / 4), 5.0f, 0, 51);
  auto cfg = enabled_cfg();
  cfg.max_defect_fraction = 0.001f;  // well below the planted share
  cfg.min_frames = 8;
  {
    MemorySource src(render(s));
    const auto r = image::build_static_defect_map(src, cfg, true, "RGGB", kBig);
    REQUIRE(r.stats.status == "capped");
    REQUIRE(r.pixels.size() == static_cast<std::size_t>(std::floor(0.001 * s.W * s.H)));
  }
  // A 32x32 block densely filled with hot sites -> vetoed. Same-parity
  // sites every 4 px in x and 2 px in y: each keeps 6 clean same-parity
  // neighbours (so the residual sees it) and no hot r=1 neighbour.
  s.sites.clear();
  for (int y = 64; y < 96; y += 2)
    for (int x = 64; x < 96; x += 4) s.sites.push_back({y, x, 8.0f});
  {
    auto dense = enabled_cfg();
    dense.max_defect_density = 0.1f;  // 128 sites in 1024 px = 0.125 > 0.1
    MemorySource src(render(s));
    const auto r = image::build_static_defect_map(src, dense, true, "RGGB", kBig);
    REQUIRE(r.stats.status == "vetoed_excessive_candidates");
    REQUIRE(r.pixels.empty());
    REQUIRE(r.hash.empty());
  }
}

TEST_CASE("static_defect_map: repair uses same-parity neighbours that are not listed") {
  Matrix2Df img = Matrix2Df::Constant(12, 12, 100.0f);
  img(6, 6) = 5000.0f;
  img(6, 8) = 4000.0f;  // same parity, also listed
  std::vector<image::StaticDefectPixel> px(2);
  px[0].y = 6;
  px[0].x = 6;
  px[0].type = 1;
  px[1].y = 6;
  px[1].x = 8;
  px[1].type = 1;
  REQUIRE(image::apply_static_defect_map_inplace(img, px, true) == 0);
  REQUIRE(img(6, 6) == 100.0f);
  REQUIRE(img(6, 8) == 100.0f);
  // Disabled config: nothing is built.
  MemorySource src({img, img, img});
  const auto r = image::build_static_defect_map(src, config::StaticDefectMapConfig{}, true, "RGGB", kBig);
  REQUIRE(r.stats.status == "disabled");
  REQUIRE(r.pixels.empty());
}

TEST_CASE("static_defect_map: FITS row reader returns the requested rows") {
  namespace fs = std::filesystem;
  const fs::path path = fs::temp_directory_path() / "tile_compile_static_defect_rows.fits";
  fs::remove(path);
  Matrix2Df data(9, 5);
  for (int y = 0; y < 9; ++y)
    for (int x = 0; x < 5; ++x) data(y, x) = static_cast<float>(10 * y + x);
  tile_compile::io::write_fits_float(path, data, tile_compile::io::FitsHeader{});
  const Matrix2Df rows = tile_compile::io::read_fits_rows_float(path, 3, 4);
  REQUIRE(rows.rows() == 4);
  REQUIRE(rows.cols() == 5);
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 5; ++x) REQUIRE(rows(y, x) == data(3 + y, x));
  REQUIRE_THROWS(tile_compile::io::read_fits_rows_float(path, 7, 4));
  fs::remove(path);
}


TEST_CASE("static_defect_map: config parses, round-trips through to_yaml and validates") {
  const auto cfg = config::Config::from_yaml_text(
      "stacking:\n"
      "  static_defect_map:\n"
      "    enabled: true\n"
      "    sigma_threshold: 4.2\n"
      "    min_drift_px: 3.0\n"
      "    max_probe_frames: 24\n"
      "    correct_cold: false\n");
  const auto &d = cfg.stacking.static_defect_map;
  REQUIRE(d.enabled);
  REQUIRE(d.sigma_threshold == Catch::Approx(4.2f));
  REQUIRE(d.min_drift_px == Catch::Approx(3.0f));
  REQUIRE(d.max_probe_frames == 24);
  REQUIRE_FALSE(d.correct_cold);
  REQUIRE(d.isolation_ratio_slow_drift == Catch::Approx(8.0f));  // default kept
  REQUIRE_NOTHROW(cfg.validate());
  YAML::Emitter e;
  e << cfg.to_yaml();
  const auto back = config::Config::from_yaml_text(e.c_str());
  REQUIRE(back.stacking.static_defect_map == d);

  auto bad = cfg;
  bad.stacking.static_defect_map.isolation_ratio_slow_drift = 2.0f;  // < min 4.0
  REQUIRE_THROWS(bad.validate());
  bad = cfg;
  bad.stacking.static_defect_map.max_probe_frames = 4;  // < min_frames 8
  REQUIRE_THROWS(bad.validate());
  bad = cfg;
  bad.stacking.static_defect_map.min_presence_fraction = 0.0f;
  REQUIRE_THROWS(bad.validate());
  // Defaults: off and valid.
  REQUIRE_FALSE(config::Config{}.stacking.static_defect_map.enabled);
  REQUIRE_NOTHROW(config::StaticDefectMapConfig{}.validate("x."));
}

TEST_CASE("static_defect_map: sampling plan carries defect_map_hash only when set") {
  namespace reg = tile_compile::registration;
  reg::RegistrationSamplingPlan plan;
  plan.source_width = 64;
  plan.source_height = 48;
  plan.canvas_width_native = 64;
  plan.canvas_height_native = 48;
  plan.color_mode = tile_compile::ColorMode::MONO;
  plan.source_identity_hash = "abc";
  const std::string base_hash = reg::compute_plan_hash(plan);
  plan.plan_hash = base_hash;
  const std::string base_json = reg::serialize_to_json_string(plan);
  REQUIRE(base_json.find("defect_map_hash") == std::string::npos);

  plan.defect_map_hash = std::string(64, 'f');
  const std::string with_hash = reg::compute_plan_hash(plan);
  REQUIRE(with_hash != base_hash);
  plan.plan_hash = with_hash;
  const std::string json = reg::serialize_to_json_string(plan);
  REQUIRE(json.find("defect_map_hash") != std::string::npos);
  plan.defect_map_hash.clear();
  REQUIRE(reg::compute_plan_hash(plan) == base_hash);
}

TEST_CASE("static_defect_map: resume guard refuses a changed map") {
  config::Config a, b;
  REQUIRE_NOTHROW(tile_compile::runner::require_same_static_defect_map(a, b));
  b.stacking.static_defect_map.enabled = true;
  try {
    tile_compile::runner::require_same_static_defect_map(a, b);
    FAIL("expected a throw");
  } catch (const std::runtime_error &e) {
    REQUIRE(std::string(e.what()).rfind("STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION", 0) == 0);
  }
  a.stacking.static_defect_map.enabled = true;
  a.stacking.per_frame_cosmetic_correction_sigma = 3.0f;  // unused while correction is off
  REQUIRE_NOTHROW(tile_compile::runner::require_same_static_defect_map(a, b));
}

TEST_CASE("sensor_pattern: resume guard refuses a changed sensor pattern") {
  config::Config a, b;
  b.calibration.sensor_pattern.enabled = true;
  try {
    tile_compile::runner::require_same_static_defect_map(a, b);
    FAIL("expected a throw");
  } catch (const std::runtime_error &e) {
    REQUIRE(std::string(e.what()).rfind("SENSOR_PATTERN_REQUIRES_NEW_RUN", 0) == 0);
  }
  a.calibration.sensor_pattern.enabled = true;
  a.calibration.dark_match_use_temp = true;  // other calibration keys do not matter here
  REQUIRE_NOTHROW(tile_compile::runner::require_same_static_defect_map(a, b));
}

TEST_CASE("dark_scale: resume guard refuses a changed dark scaling") {
  config::Config a, b;
  b.calibration.dark_scale = true;
  try {
    tile_compile::runner::require_same_static_defect_map(a, b);
    FAIL("expected a throw");
  } catch (const std::runtime_error &e) {
    REQUIRE(std::string(e.what()).rfind("DARK_SCALE_REQUIRES_NEW_RUN", 0) == 0);
  }
  a.calibration.dark_scale = true;
  REQUIRE_NOTHROW(tile_compile::runner::require_same_static_defect_map(a, b));
}

TEST_CASE("resume: original config of a run started outside the GUI") {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "tile_compile_original_config_test";
  fs::remove_all(dir);
  fs::create_directories(dir / "artifacts/config_revisions");
  const std::string orig = "hypermetric_stretch:\n  target_bg: 0.12\n";
  const std::string edited = "hypermetric_stretch:\n  target_bg: 0.16\n";
  core::write_text(dir / "config.yaml", orig);
  core::json provenance = {{"config", {{"sha256", core::sha256_file(dir / "config.yaml")}}}};

  // Unchanged config.yaml and no revisions: config.yaml itself.
  REQUIRE(tile_compile::runner::verified_original_config_yaml(dir, provenance) == orig);

  // The GUI saved the original as resume_previous_config and wrote the edit.
  core::write_text(dir / "config.yaml", edited);
  REQUIRE(tile_compile::runner::verified_original_config_yaml(dir, provenance).empty());
  core::write_text(dir / "artifacts/config_revisions/prev.yaml", orig);
  core::write_text(dir / "artifacts/config_revisions/sel.yaml", edited);
  core::write_text(dir / "artifacts/config_revisions/index.json",
                   R"([{"file_name":"prev.yaml","source":"resume_previous_config"},
                       {"file_name":"sel.yaml","source":"resume_selected_config"}])");
  REQUIRE(tile_compile::runner::verified_original_config_yaml(dir, provenance) == orig);

  // A revision whose hash does not match provenance is never taken.
  core::write_text(dir / "artifacts/config_revisions/prev.yaml", edited);
  REQUIRE(tile_compile::runner::verified_original_config_yaml(dir, provenance).empty());

  // A run_start revision still wins.
  core::write_text(dir / "artifacts/config_revisions/start.yaml", "run: start\n");
  core::write_text(dir / "artifacts/config_revisions/index.json",
                   R"([{"file_name":"start.yaml","source":"run_start"}])");
  REQUIRE(tile_compile::runner::verified_original_config_yaml(dir, provenance) == "run: start\n");
  fs::remove_all(dir);
}
