// Ground-truth quality fixture for the post-stack linear denoise stages
// (luma_denoise, chroma_denoise).
//
// The other denoise tests check that noise goes down and that single
// features survive. This one knows the noise-free scene, so it measures what
// a denoiser is for: the error against the truth, before and after, in units
// of the injected noise sigma, separately on flat sky, on faint structure and
// on stars. A flat-area mean can hide a doubled error on edges, so no gate
// here averages over the classes.
//
// Scene: flat sky, a broad nebula, a thin faint filament and Gaussian stars of
// varied flux, at a fixed colour; independent Gaussian noise per channel
// (fixed seeds). The scene is analytic and independent of the denoise code.

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/reconstruction/chroma_denoise.hpp"
#include "tile_compile/reconstruction/luma_denoise.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using tile_compile::Matrix2Df;
namespace recon = tile_compile::reconstruction;
namespace config = tile_compile::config;

namespace {

constexpr int W = 320, H = 320;
constexpr double kSky = 100.0;
constexpr double kSigmaPsf = 1.7; // px, FWHM 4.0
constexpr std::array<double, 3> kColour{1.10, 1.00, 0.85}; // R, G, B

struct Star {
  double x, y, flux; // flux in G
};

// Bright (index < 6) and faint stars, kept apart and off the nebula centre.
const std::array<Star, 12> kStars{{{40.3, 52.6, 9000.0},  {276.8, 44.2, 7000.0},
                                   {58.5, 262.4, 8000.0}, {262.1, 270.7, 6000.0},
                                   {160.4, 36.9, 7500.0}, {288.6, 158.3, 6500.0},
                                   {96.2, 110.8, 600.0},  {222.7, 96.4, 450.0},
                                   {110.6, 222.3, 520.0}, {214.9, 228.1, 380.0},
                                   {30.7, 158.5, 700.0},  {160.2, 290.6, 480.0}}};

// Noise-free G plane; R and B are kColour multiples of it.
double truth_g(double x, double y, double sigma_y) {
  double v = kSky;
  // broad nebula, peak 10 luma sigma
  const double dx = x - 165.0, dy = y - 160.0;
  v += 10.0 * sigma_y * std::exp(-(dx * dx + dy * dy) / (2.0 * 34.0 * 34.0));
  // thin faint filament crossing it: a ridge of 4 luma sigma, 2 px wide
  const double along = (x - 165.0) * 0.8 + (y - 160.0) * 0.6;
  const double across = -(x - 165.0) * 0.6 + (y - 160.0) * 0.8;
  if (std::abs(along) < 90.0)
    v += 4.0 * sigma_y * std::exp(-across * across / (2.0 * 2.0 * 2.0)) *
         (0.5 + 0.5 * std::cos(along * M_PI / 90.0));
  const double norm = 1.0 / (2.0 * M_PI * kSigmaPsf * kSigmaPsf);
  for (const auto &s : kStars) {
    const double r2 = (x - s.x) * (x - s.x) + (y - s.y) * (y - s.y);
    if (r2 < 400.0)
      v += s.flux * norm * std::exp(-r2 / (2.0 * kSigmaPsf * kSigmaPsf));
  }
  return v;
}

struct Rgb {
  Matrix2Df r{H, W}, g{H, W}, b{H, W};
};

double luma_weight_sigma() { return std::sqrt(0.0625 + 0.25 + 0.0625); }

// `sigma_scale(x, y)` multiplies the per-channel noise sigma at a pixel.
template <typename Scale>
void make_scene(double sigma_ch, unsigned seed, Scale sigma_scale, Rgb &truth,
                Rgb &noisy) {
  const double sigma_y = sigma_ch * luma_weight_sigma();
  std::mt19937 rng(seed);
  std::normal_distribution<double> n(0.0, 1.0);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const double g = truth_g(x + 0.5, y + 0.5, sigma_y);
      const double s = sigma_ch * sigma_scale(x, y);
      truth.r(y, x) = float(g * kColour[0]);
      truth.g(y, x) = float(g * kColour[1]);
      truth.b(y, x) = float(g * kColour[2]);
      noisy.r(y, x) = float(g * kColour[0] + s * n(rng));
      noisy.g(y, x) = float(g * kColour[1] + s * n(rng));
      noisy.b(y, x) = float(g * kColour[2] + s * n(rng));
    }
}

double luma(const Rgb &i, int y, int x) {
  return 0.25 * i.r(y, x) + 0.5 * i.g(y, x) + 0.25 * i.b(y, x);
}

enum Class { kFlat = 0, kStructure = 1, kStar = 2, kOther = 3 };

// Classes from the TRUTH only: stars within 3 PSF sigma of a star; structure
// is the top 2 % of the truth gradient outside stars (the filament and the
// nebula flank); flat is the lower half of the gradient away from stars.
std::vector<Class> classify(const Rgb &truth) {
  std::vector<Class> cls(size_t(W) * H, kOther);
  std::vector<double> grad(size_t(W) * H, 0.0);
  std::vector<double> sorted;
  auto near_star = [](int x, int y, double r) {
    for (const auto &s : kStars)
      if (std::hypot(x + 0.5 - s.x, y + 0.5 - s.y) < r)
        return true;
    return false;
  };
  for (int y = 1; y < H - 1; ++y)
    for (int x = 1; x < W - 1; ++x) {
      if (near_star(x, y, 8.0 * kSigmaPsf))
        continue;
      const double gx = luma(truth, y, x + 1) - luma(truth, y, x - 1);
      const double gy = luma(truth, y + 1, x) - luma(truth, y - 1, x);
      grad[size_t(y) * W + x] = std::hypot(gx, gy);
      sorted.push_back(grad[size_t(y) * W + x]);
    }
  std::sort(sorted.begin(), sorted.end());
  const double g50 = sorted[sorted.size() / 2];
  const double g98 = sorted[sorted.size() * 98 / 100];
  for (int y = 8; y < H - 8; ++y)
    for (int x = 8; x < W - 8; ++x) {
      const size_t i = size_t(y) * W + x;
      if (near_star(x, y, 3.0 * kSigmaPsf))
        cls[i] = kStar;
      else if (near_star(x, y, 8.0 * kSigmaPsf))
        cls[i] = kOther;
      else if (grad[i] >= g98)
        cls[i] = kStructure;
      else if (grad[i] <= g50)
        cls[i] = kFlat;
    }
  return cls;
}

struct ClassError {
  double rms = 0.0, bias = 0.0;
  long n = 0;
};

// Error of `img` against `truth` per class, in units of `sigma`. `value`
// picks the quantity (luma or a chroma difference).
template <typename Value, typename Keep>
std::array<ClassError, 3> errors(const Rgb &img, const Rgb &truth,
                                 const std::vector<Class> &cls, double sigma,
                                 Value value, Keep keep) {
  std::array<ClassError, 3> e;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const Class c = cls[size_t(y) * W + x];
      if (c == kOther || !keep(x, y))
        continue;
      const double d = (value(img, y, x) - value(truth, y, x)) / sigma;
      e[c].rms += d * d;
      e[c].bias += d;
      ++e[c].n;
    }
  for (auto &c : e)
    if (c.n > 0) {
      c.rms = std::sqrt(c.rms / c.n);
      c.bias /= c.n;
    }
  return e;
}

auto everywhere = [](int, int) { return true; };

struct StarShape {
  double flux = 0.0, fwhm = 0.0, peak = 0.0;
};

StarShape measure(const Rgb &img, const Star &s) {
  StarShape m;
  double sum = 0.0, s2 = 0.0;
  const double r_ap = 5.0 * kSigmaPsf;
  // local background from the truth-free annulus median
  std::vector<double> ring;
  for (int y = int(s.y - 16); y <= int(s.y + 16); ++y)
    for (int x = int(s.x - 16); x <= int(s.x + 16); ++x) {
      const double d = std::hypot(x + 0.5 - s.x, y + 0.5 - s.y);
      if (d > r_ap + 2.0 && d < r_ap + 7.0)
        ring.push_back(luma(img, y, x));
    }
  std::nth_element(ring.begin(), ring.begin() + ring.size() / 2, ring.end());
  const double bg = ring[ring.size() / 2];
  for (int y = int(s.y - 10); y <= int(s.y + 10); ++y)
    for (int x = int(s.x - 10); x <= int(s.x + 10); ++x) {
      const double d = std::hypot(x + 0.5 - s.x, y + 0.5 - s.y);
      if (d > r_ap)
        continue;
      const double v = luma(img, y, x) - bg;
      m.flux += v;
      m.peak = std::max(m.peak, v);
      if (v > 0.0) {
        sum += v;
        s2 += v * d * d;
      }
    }
  m.fwhm = 2.3548200 * std::sqrt(s2 / sum / 2.0);
  return m;
}

config::LumaDenoiseConfig luma_default() {
  config::LumaDenoiseConfig cfg; // library defaults, switched on
  cfg.enabled = true;
  return cfg;
}

auto luma_of = [](const Rgb &i, int y, int x) { return luma(i, y, x); };

constexpr double kSigmaCh = 4.0; // per-channel noise sigma
constexpr std::array<unsigned, 4> kSeeds{7001, 7002, 7003, 7004};

struct LumaResult {
  std::array<ClassError, 3> before, after;
  double flux_ratio_min = 1e9, flux_ratio_max = 0.0; // bright stars, after/truth
  double fwhm_ratio_max = 0.0, peak_ratio_min = 1e9; // bright stars, after/before
  double star_protected = 0.0;                        // star_protected_fraction, mean
};

template <typename Scale, typename Keep>
LumaResult run_luma(const config::LumaDenoiseConfig &cfg, Scale scale, Keep keep) {
  LumaResult out;
  const double sigma_y = kSigmaCh * luma_weight_sigma();
  for (unsigned seed : kSeeds) {
    Rgb truth, noisy;
    make_scene(kSigmaCh, seed, scale, truth, noisy);
    const auto cls = classify(truth);
    Rgb den = noisy;
    const auto stats = recon::luma_denoise_rgb_inplace(den.r, den.g, den.b, cfg);
    REQUIRE(stats.applied);
    out.star_protected += stats.star_protected_fraction / kSeeds.size();
    const auto b = errors(noisy, truth, cls, sigma_y, luma_of, keep);
    const auto a = errors(den, truth, cls, sigma_y, luma_of, keep);
    for (int c = 0; c < 3; ++c) {
      out.before[c].rms += b[c].rms / kSeeds.size();
      out.before[c].bias += b[c].bias / kSeeds.size();
      out.after[c].rms += a[c].rms / kSeeds.size();
      out.after[c].bias += a[c].bias / kSeeds.size();
      out.before[c].n = b[c].n;
      out.after[c].n = a[c].n;
    }
    for (int i = 0; i < 6; ++i) {
      const StarShape t = measure(truth, kStars[i]);
      const StarShape n = measure(noisy, kStars[i]);
      const StarShape d = measure(den, kStars[i]);
      out.flux_ratio_min = std::min(out.flux_ratio_min, d.flux / t.flux);
      out.flux_ratio_max = std::max(out.flux_ratio_max, d.flux / t.flux);
      out.fwhm_ratio_max = std::max(out.fwhm_ratio_max, d.fwhm / n.fwhm);
      out.peak_ratio_min = std::min(out.peak_ratio_min, d.peak / n.peak);
    }
  }
  return out;
}

std::string describe(const LumaResult &r) {
  const char *cn[3] = {"flat", "structure", "star"};
  char buf[640];
  int n = 0;
  for (int c = 0; c < 3; ++c)
    n += std::snprintf(buf + n, sizeof buf - n, "%s rms %.3f -> %.3f bias %+.3f; ", cn[c],
                       r.before[c].rms, r.after[c].rms, r.after[c].bias);
  std::snprintf(buf + n, sizeof buf - n,
                "bright stars flux/truth %.4f..%.4f fwhm x%.4f peak x%.4f",
                r.flux_ratio_min, r.flux_ratio_max, r.fwhm_ratio_max, r.peak_ratio_min);
  return buf;
}

auto uniform = [](int, int) { return 1.0; };

struct ChromaResult {
  std::array<ClassError, 3> before, after; // rms over R-G and B-G
  double luma_change_max = 0.0;            // max |luma after - before| / sigma_y
  bool applied = false;
};

ChromaResult run_chroma(const config::ChromaDenoiseConfig &cfg) {
  ChromaResult out;
  const double sigma_c = kSigmaCh * std::sqrt(2.0); // sigma of a channel difference
  auto rg = [](const Rgb &i, int y, int x) { return double(i.r(y, x)) - i.g(y, x); };
  auto bg = [](const Rgb &i, int y, int x) { return double(i.b(y, x)) - i.g(y, x); };
  for (unsigned seed : kSeeds) {
    Rgb truth, noisy;
    make_scene(kSigmaCh, seed, uniform, truth, noisy);
    const auto cls = classify(truth);
    Rgb den = noisy;
    const auto stats = recon::chroma_denoise_rgb_inplace(den.r, den.g, den.b, cfg);
    out.applied = stats.applied;
    const auto b1 = errors(noisy, truth, cls, sigma_c, rg, everywhere);
    const auto b2 = errors(noisy, truth, cls, sigma_c, bg, everywhere);
    const auto a1 = errors(den, truth, cls, sigma_c, rg, everywhere);
    const auto a2 = errors(den, truth, cls, sigma_c, bg, everywhere);
    for (int c = 0; c < 3; ++c) {
      out.before[c].rms += std::hypot(b1[c].rms, b2[c].rms) / std::sqrt(2.0) / kSeeds.size();
      out.after[c].rms += std::hypot(a1[c].rms, a2[c].rms) / std::sqrt(2.0) / kSeeds.size();
      out.after[c].bias += 0.5 * (a1[c].bias + a2[c].bias) / kSeeds.size();
    }
    const double sigma_y = kSigmaCh * luma_weight_sigma();
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        out.luma_change_max = std::max(
            out.luma_change_max, std::abs(luma(den, y, x) - luma(noisy, y, x)) / sigma_y);
  }
  return out;
}

// One image half at twice the noise sigma: a stack edge with a quarter of the
// coverage. `left`/`right` keep 16 px off the boundary.
auto halves = [](int x, int) { return x < W / 2 ? 1.0 : 2.0; };
auto left_half = [](int x, int) { return x < W / 2 - 16; };
auto right_half = [](int x, int) { return x >= W / 2 + 16; };

} // namespace

// Measured values are in the comments; the gates leave room for another
// compiler or OpenCV build, not for a regression of the class they guard.

TEST_CASE("denoise ground truth: luma_denoise defaults lower the error on sky "
          "and keep structure and stars",
          "[denoise-ground-truth][luma-denoise]") {
  const LumaResult r = run_luma(luma_default(), uniform, everywhere);
  INFO(describe(r));
  // sky: 1.00 -> 0.36 sigma
  CHECK(r.before[kFlat].rms > 0.97);
  CHECK(r.after[kFlat].rms < 0.45);
  CHECK(std::abs(r.after[kFlat].bias) < 0.02);
  // faint structure (filament, nebula flank): 0.99 -> 0.83 sigma, no worse
  // than the input and without a systematic loss (bias -0.02 sigma)
  CHECK(r.after[kStructure].rms < r.before[kStructure].rms);
  CHECK(std::abs(r.after[kStructure].bias) < 0.08);
  // stars: 0.97 -> 0.93 sigma, bias +0.05
  CHECK(r.after[kStar].rms < r.before[kStar].rms * 1.02);
  CHECK(std::abs(r.after[kStar].bias) < 0.12);
  // bright stars against the truth / against the input: flux 0.994..1.014
  // (noise-limited), FWHM x1.005, peak x0.998
  CHECK(r.flux_ratio_min > 0.975);
  CHECK(r.flux_ratio_max < 1.025);
  CHECK(r.fwhm_ratio_max < 1.015);
  CHECK(r.peak_ratio_min > 0.985);
}

TEST_CASE("denoise ground truth: without star protection luma_denoise "
          "raises the error on stars",
          "[denoise-ground-truth][luma-denoise]") {
  auto cfg = luma_default();
  cfg.star_protection.enabled = false;
  cfg.structure_protection.enabled = false;
  const LumaResult off = run_luma(cfg, uniform, everywhere);
  const LumaResult on = run_luma(luma_default(), uniform, everywhere);
  INFO("protected: " << describe(on) << "\nunprotected: " << describe(off));
  // A flat-sky figure alone would prefer the unprotected run (0.30 against
  // 0.36 sigma); on stars it is worse than the noisy input (1.23 against
  // 0.97 sigma, bias +0.27, flux +3..5 %). The structure class also does
  // better unprotected (0.44 against 0.83 sigma): star_protection's 6 sigma
  // luma cut catches the 10 sigma nebula core and its filament, so with the
  // defaults that region is barely denoised (10 % of the image is
  // star-protected, the 12 stars alone need about 2 %; see the
  // local_background_px case below).
  CHECK(off.after[kFlat].rms < on.after[kFlat].rms);
  CHECK(off.after[kStar].rms > off.before[kStar].rms * 1.1);
  CHECK(off.after[kStar].bias > 0.15);
  CHECK(on.after[kStar].rms < off.after[kStar].rms * 0.85);
}

TEST_CASE("denoise ground truth: wavelet.local_noise thresholds a noisier "
          "region at its own sigma",
          "[denoise-ground-truth][luma-denoise]") {
  auto local = luma_default();
  local.wavelet.local_noise = true;
  auto global = luma_default();
  global.wavelet.local_noise = false;

  // Evenly covered image: the option changes nothing (0.357 -> 0.356 sigma).
  const LumaResult u0 = run_luma(global, uniform, everywhere);
  const LumaResult u1 = run_luma(local, uniform, everywhere);
  INFO("uniform global: " << describe(u0) << "\nuniform local: " << describe(u1));
  for (int c = 0; c < 3; ++c)
    CHECK(std::abs(u1.after[c].rms - u0.after[c].rms) < 0.02);
  CHECK(u1.fwhm_ratio_max < 1.015);
  CHECK(u1.peak_ratio_min > 0.985);

  // Noisy half, errors in units of the quiet half's sigma (input 2.0): the
  // image-wide threshold leaves 1.23, the local one 0.77; an image that is
  // uniformly this noisy reaches 0.72.
  const LumaResult g_right = run_luma(global, halves, right_half);
  const LumaResult l_right = run_luma(local, halves, right_half);
  INFO("right global: " << describe(g_right) << "\nright local: " << describe(l_right));
  CHECK(l_right.after[kFlat].rms < 0.90);
  CHECK(l_right.after[kFlat].rms < g_right.after[kFlat].rms * 0.75);
  CHECK(l_right.after[kStructure].rms < l_right.before[kStructure].rms);

  // Quiet half: 0.36 sigma, as on a uniform image. This is the price of the
  // option: the image-wide threshold, raised by the noisy half, smooths the
  // quiet sky harder and reaches 0.29 there; on flat sky that costs nothing,
  // so the truth metric shows it as a gain. Structure is unchanged (0.57).
  const LumaResult l_left = run_luma(local, halves, left_half);
  INFO("left local: " << describe(l_left));
  CHECK(l_left.after[kFlat].rms < 0.45);
  CHECK(l_left.after[kStructure].rms < l_left.before[kStructure].rms);
  CHECK(std::abs(l_left.after[kStructure].bias) < 0.08);
}

TEST_CASE("denoise ground truth: chroma_denoise lowers the colour error and "
          "leaves luma alone",
          "[denoise-ground-truth][chroma-denoise]") {
  config::ChromaDenoiseConfig cfg; // library defaults, switched on
  cfg.enabled = true;
  const ChromaResult r = run_chroma(cfg);
  REQUIRE(r.applied);
  // colour error (R-G, B-G) in units of its sigma: sky 1.00 -> 0.40,
  // structure 0.99 -> 0.82, stars 0.99 -> 0.80 (bias -0.01); luma moves by
  // less than 1e-4 sigma
  INFO("chroma rms flat " << r.before[kFlat].rms << " -> " << r.after[kFlat].rms
       << ", structure " << r.before[kStructure].rms << " -> " << r.after[kStructure].rms
       << ", star " << r.before[kStar].rms << " -> " << r.after[kStar].rms
       << " (bias " << r.after[kStar].bias << "), max luma change "
       << r.luma_change_max);
  CHECK(r.after[kFlat].rms < r.before[kFlat].rms * 0.5);
  CHECK(r.after[kStructure].rms < r.before[kStructure].rms * 0.95);
  CHECK(r.after[kStar].rms < r.before[kStar].rms * 0.95);
  CHECK(std::abs(r.after[kStar].bias) < 0.05);
  CHECK(r.luma_change_max < 0.01);
}


TEST_CASE("denoise ground truth: star_protection.local_background_px keeps the "
          "nebula core out of the star mask",
          "[denoise-ground-truth][luma-denoise]") {
  auto local = luma_default();
  local.star_protection.local_background_px = 12;
  const LumaResult l = run_luma(local, uniform, everywhere);
  const LumaResult g = run_luma(luma_default(), uniform, everywhere);
  INFO("image-wide: " << describe(g) << " star-protected " << g.star_protected
                      << "\nlocal: " << describe(l) << " star-protected " << l.star_protected);
  // star-protected share 10 % -> 5 %; structure 0.83 -> 0.55 sigma (0.52
  // without any star protection); sky 0.36 either way
  CHECK(g.star_protected > 0.09);
  CHECK(l.star_protected < 0.07);
  CHECK(l.after[kStructure].rms < 0.62);
  CHECK(l.after[kStructure].rms < g.after[kStructure].rms * 0.8);
  CHECK(std::abs(l.after[kStructure].bias) < 0.08);
  CHECK(l.after[kFlat].rms < 0.45);
  // stars as with the image-wide cut: 0.93 sigma, flux 0.994..1.013,
  // FWHM x1.006, peak x0.998
  CHECK(l.after[kStar].rms < l.before[kStar].rms * 1.02);
  CHECK(std::abs(l.after[kStar].bias) < 0.12);
  CHECK(l.flux_ratio_min > 0.975);
  CHECK(l.flux_ratio_max < 1.025);
  CHECK(l.fwhm_ratio_max < 1.015);
  CHECK(l.peak_ratio_min > 0.985);
}
