#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/image/sensor_pattern.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include <opencv2/core.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace {

using tile_compile::Matrix2Df;
namespace image = tile_compile::image;
namespace config = tile_compile::config;

class MemorySource : public image::PilotFrameSource {
public:
  explicit MemorySource(std::vector<Matrix2Df> frames) : frames_(std::move(frames)) {}
  std::size_t count() const override { return frames_.size(); }
  int width() const override { return static_cast<int>(frames_.front().cols()); }
  int height() const override { return static_cast<int>(frames_.front().rows()); }
  Matrix2Df read(std::size_t k) override { return frames_[k]; }
  Matrix2Df read_rows(std::size_t k, int row0, int rows) override {
    max_rows_read = std::max(max_rows_read, rows);
    return frames_[k].block(row0, 0, rows, frames_[k].cols());
  }
  int max_rows_read = 0;

private:
  std::vector<Matrix2Df> frames_;
};

double correlation(const Matrix2Df &a, const Matrix2Df &b, int border) {
  double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, n = 0;
  for (int y = border; y < a.rows() - border; ++y)
    for (int x = border; x < a.cols() - border; ++x) {
      const double u = a(y, x), v = b(y, x);
      sa += u; sb += v; saa += u * u; sbb += v * v; sab += u * v; n += 1;
    }
  const double cov = sab / n - (sa / n) * (sb / n);
  const double va = saa / n - (sa / n) * (sa / n);
  const double vb = sbb / n - (sb / n) * (sb / n);
  return cov / std::sqrt(va * vb);
}

// A session of CFA frames: sky with a gradient, a fixed sensor pattern, stars
// that move by (dx_per_frame, dy_per_frame) per frame, and white noise.
struct Session {
  Matrix2Df pattern;
  std::vector<Matrix2Df> frames;
};

Session make_session(int n, double dx_per_frame, double dy_per_frame,
                     unsigned seed) {
  const int H = 256, W = 256;
  std::mt19937 rng(seed);
  std::normal_distribution<float> pat(0.0f, 3.0f), noise(0.0f, 10.0f);
  std::uniform_real_distribution<double> pos(20.0, 236.0);
  Session s;
  s.pattern.resize(H, W);
  for (int i = 0; i < s.pattern.size(); ++i) s.pattern.data()[i] = pat(rng);
  std::vector<std::pair<double, double>> stars(60);
  for (auto &st : stars) st = {pos(rng), pos(rng)};
  for (int k = 0; k < n; ++k) {
    Matrix2Df f(H, W);
    const double ox = dx_per_frame * k, oy = dy_per_frame * k;
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        double v = 300.0 + 0.05 * x + 2.0 * k + s.pattern(y, x) + noise(rng);
        for (const auto &st : stars) {
          const double ddx = x - std::fmod(st.first + ox, 256.0);
          const double ddy = y - std::fmod(st.second + oy, 256.0);
          const double r2 = ddx * ddx + ddy * ddy;
          if (r2 < 64.0) v += 400.0 * std::exp(-r2 / (2.0 * 1.5 * 1.5));
        }
        f(y, x) = static_cast<float>(v);
      }
    s.frames.push_back(std::move(f));
  }
  return s;
}

config::SensorPatternConfig test_config() {
  config::SensorPatternConfig c;
  c.enabled = true;
  c.segments = 1;
  c.min_frames_per_segment = 16;
  c.smooth_px = 16.0f;
  c.min_gain = 2.0f;  // the synthetic sessions reach gain ~4.7
  c.coarse = false;   // the small scales alone; the coarse stage has its own tests
  return c;
}

}  // namespace

TEST_CASE("sensor_pattern: segments split the session and respect the minimum") {
  config::SensorPatternConfig c;
  c.segments = 3;
  c.min_frames_per_segment = 60;
  auto s = image::sensor_pattern_segments(645, c);
  REQUIRE(s.size() == 3);
  CHECK(s[0].first == 0);
  CHECK(s[0].second == 215);
  CHECK(s[2].second == 645);
  CHECK(image::sensor_pattern_segments(100, c).size() == 1);
  CHECK(image::sensor_pattern_segments(59, c).empty());
  CHECK(config::SensorPatternConfig{}.min_gain == 5.0f);
}

TEST_CASE("sensor_pattern: shift density counts frames near one position") {
  std::vector<std::array<double, 2>> line;
  for (int i = 0; i < 20; ++i) line.push_back({static_cast<double>(i), 0.0});
  // radius 3 around an inner point holds i-2..i+2: 5 of 20
  CHECK(image::max_shift_density(line, 3.0) == Catch::Approx(0.25));
  std::vector<std::array<double, 2>> still(20, {0.0, 0.0});
  CHECK(image::max_shift_density(still, 3.0) == Catch::Approx(1.0));
}

TEST_CASE("sensor_pattern: drifting sky yields the fixed pattern, stars are not taken") {
  auto session = make_session(64, 0.3, 1.2, 7u);
  MemorySource source(session.frames);
  const auto r = image::build_sensor_pattern(source, test_config(), true,
                                             64u * 256u * sizeof(float) * 40u);
  REQUIRE(r.segments.size() == 1);
  const auto &seg = r.segments.front();
  CHECK(r.status == "ok");
  CHECK(seg.status == "applied");
  CHECK(seg.max_shift_density <= 0.2);
  CHECK(seg.gain > 2.0);
  CHECK(source.max_rows_read < 256);  // the budget forced row bands
  // The estimate holds the fixed pattern (up to its own noise, sigma ~1.6
  // against 3): correlation well above 0.8 away from the plane borders.
  CHECK(correlation(seg.pattern, session.pattern, 24) > 0.8);
}

TEST_CASE("sensor_pattern: a sky that stands still on the sensor is not corrected") {
  auto session = make_session(64, 0.0, 0.0, 11u);
  MemorySource source(session.frames);
  const auto r = image::build_sensor_pattern(source, test_config(), true,
                                             std::size_t{1} << 26);
  REQUIRE(r.segments.size() == 1);
  CHECK(r.segments.front().status == "skipped_insufficient_motion");
  CHECK(r.segments.front().pattern.size() == 0);
  CHECK(r.status == "none_applied");
}

TEST_CASE("sensor_pattern: a weak pattern under heavy noise is not applied") {
  auto session = make_session(16, 0.3, 1.2, 13u);
  // scale the pattern down: frames = frames - 0.9 * pattern
  for (auto &f : session.frames) f -= 0.9f * session.pattern;
  MemorySource source(session.frames);
  const auto r = image::build_sensor_pattern(source, test_config(), true,
                                             std::size_t{1} << 26);
  REQUIRE(r.segments.size() == 1);
  CHECK(r.segments.front().status == "skipped_low_gain");
}

TEST_CASE("sensor_pattern: an extended object in the median is masked") {
  config::SensorPatternConfig c = test_config();
  Matrix2Df median(256, 256);
  std::mt19937 rng(3u);
  std::normal_distribution<float> pat(0.0f, 3.0f);
  for (int y = 0; y < 256; ++y)
    for (int x = 0; x < 256; ++x) {
      const double r2 = (x - 128.0) * (x - 128.0) + (y - 128.0) * (y - 128.0);
      median(y, x) = pat(rng) + static_cast<float>(60.0 * std::exp(-r2 / (2.0 * 20.0 * 20.0)));
    }
  const auto p = image::sensor_pattern_from_median(median, c, true);
  CHECK(p.object_fraction > 0.05);
  CHECK(p.pattern(128, 128) == 0.0f);
  CHECK(p.pattern(129, 129) == 0.0f);
  CHECK(p.pattern_sigma == Catch::Approx(3.0).margin(0.4));
}

namespace {

// A session with a sensor-fixed pattern above smooth_px (blobs of 48 x 64 px)
// under the white one, and a sky that moves by (0.6, 0.9) px per frame: stars
// and an extended object of sigma 25 px.
struct CoarseSession {
  Matrix2Df blobs;
  std::vector<Matrix2Df> frames;
};

CoarseSession make_coarse_session(int n, unsigned seed) {
  const int H = 256, W = 256;
  const double pi = 3.14159265358979323846;
  std::mt19937 rng(seed);
  std::normal_distribution<float> pat(0.0f, 3.0f), noise(0.0f, 10.0f);
  std::uniform_real_distribution<double> pos(20.0, 236.0);
  CoarseSession s;
  s.blobs.resize(H, W);
  Matrix2Df white(H, W);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      s.blobs(y, x) = static_cast<float>(4.0 * std::cos(2.0 * pi * x / 48.0) *
                                         std::cos(2.0 * pi * y / 64.0));
      white(y, x) = pat(rng);
    }
  // Few stars: the coarse stage leaves out every frame near a star, and a
  // field of 256 px has room for only some.
  std::vector<std::pair<double, double>> stars(10);
  for (auto &st : stars) st = {pos(rng), pos(rng)};
  for (int k = 0; k < n; ++k) {
    Matrix2Df f(H, W);
    const double ox = 0.6 * k, oy = 0.9 * k;
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        double v = 300.0 + 2.0 * k + s.blobs(y, x) + white(y, x) + noise(rng);
        const double gx = x - (100.0 + ox), gy = y - (90.0 + oy);
        v += 40.0 * std::exp(-(gx * gx + gy * gy) / (2.0 * 25.0 * 25.0));
        for (const auto &st : stars) {
          const double ddx = x - std::fmod(st.first + ox, 256.0);
          const double ddy = y - std::fmod(st.second + oy, 256.0);
          const double r2 = ddx * ddx + ddy * ddy;
          if (r2 < 64.0) v += 100.0 * std::exp(-r2 / (2.0 * 1.5 * 1.5));
        }
        f(y, x) = static_cast<float>(v);
      }
    s.frames.push_back(std::move(f));
  }
  return s;
}

// Box mean of 17 px: what is left of a pattern above the white scales.
Matrix2Df box17(const Matrix2Df &m) {
  Matrix2Df out = Matrix2Df::Zero(m.rows(), m.cols());
  for (int y = 8; y < m.rows() - 8; ++y)
    for (int x = 8; x < m.cols() - 8; ++x) {
      double sum = 0.0;
      for (int dy = -8; dy <= 8; ++dy)
        for (int dx = -8; dx <= 8; ++dx) sum += m(y + dy, x + dx);
      out(y, x) = static_cast<float>(sum / 289.0);
    }
  return out;
}

}  // namespace

TEST_CASE("sensor_pattern: the coarse stage finds a pattern above smooth_px and leaves the moving sky") {
  auto session = make_coarse_session(97, 21u);
  const Matrix2Df held_out = std::move(session.frames.back());
  session.frames.pop_back();
  config::SensorPatternConfig c = test_config();
  const Matrix2Df want = box17(session.blobs);

  c.coarse = false;
  MemorySource plain(session.frames);
  const auto without = image::build_sensor_pattern(plain, c, true, std::size_t{1} << 28);
  REQUIRE(without.segments.size() == 1);
  REQUIRE(without.segments.front().status == "applied");
  CHECK(without.segments.front().coarse_sigma == 0.0);
  // The small scales alone hold none of the blobs.
  CHECK(std::abs(correlation(box17(without.segments.front().pattern), want, 48)) < 0.3);

  c.coarse = true;
  MemorySource source(session.frames);
  const auto with = image::build_sensor_pattern(source, c, true, std::size_t{1} << 28);
  REQUIRE(with.segments.size() == 1);
  const auto &seg = with.segments.front();
  REQUIRE(seg.status == "applied");
  // The blobs (RMS 2 before the box mean) are in the pattern, the object that
  // crossed the field (40 above the sky) is not.
  CHECK(correlation(box17(seg.pattern), want, 48) > 0.8);
  CHECK(seg.coarse_sigma > 0.5);
  CHECK(seg.coarse_sigma < 2.6);
  // The white pattern is still there.
  CHECK(seg.pattern_sigma == Catch::Approx(3.0).margin(1.0));

  // Measure the change on a separate exposure containing the same sensor
  // pattern and the moving diffuse source at a position unseen by the fit.
  const Matrix2Df before = box17(held_out);
  const Matrix2Df after = box17(held_out - seg.pattern);
  const Matrix2Df measured = before - after;
  const Matrix2Df residual = want - measured;
  const auto interior = [](const Matrix2Df &m) { return m.block(48, 48, 160, 160); };
  CHECK(interior(residual).norm() < 0.7 * interior(want).norm());
  // Recover the source contrast against an annulus in the known-input frame.
  const auto contrast = [&](const Matrix2Df &m) {
    double core = 0, ring = 0;
    int ncore = 0, nring = 0;
    for (int y = 8; y < m.rows() - 8; ++y)
      for (int x = 8; x < m.cols() - 8; ++x) {
        const double r = std::hypot(x - (100 + 0.6 * 96), y - (90 + 0.9 * 96));
        if (r < 12) { core += m(y, x); ++ncore; }
        if (r > 43 && r < 53) { ring += m(y, x); ++nring; }
      }
    return core / ncore - ring / nring;
  };
  const Matrix2Df expected_sky = before - want;
  CHECK(contrast(after) == Catch::Approx(contrast(expected_sky)).margin(1.0));
}

TEST_CASE("sensor_pattern: coarse cells of a sky that does not move yield no pattern") {
  // The same image in every frame: nothing tells sensor from sky, all of it
  // stays in the sky.
  std::vector<cv::Mat> frames;
  cv::Mat img(32, 32, CV_32F);
  for (int y = 0; y < 32; ++y)
    for (int x = 0; x < 32; ++x)
      img.at<float>(y, x) = static_cast<float>(5.0 * std::sin(0.7 * x) * std::cos(0.5 * y));
  std::vector<std::array<double, 2>> offsets;
  for (int k = 0; k < 20; ++k) { frames.push_back(img.clone()); offsets.push_back({0.0, 0.0}); }
  const auto r = image::sensor_pattern_coarse(frames, offsets);
  double worst = 0.0;
  for (int y = 0; y < 32; ++y)
    for (int x = 0; x < 32; ++x) worst = std::max<double>(worst, std::abs(r.pattern.at<float>(y, x)));
  CHECK(worst < 1e-4);
}
