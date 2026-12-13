// M9 / plan section 21 -- independent synthetic quality fixture for the
// single-method CFA forward-drizzle + multiband pipeline.
//
// This drives the DELIVERED path (run_forward_drizzle_stages: NORMALIZED_CACHE
// .. MULTIBAND) with frames synthesised from an analytic ground-truth scene,
// then checks the plan section 3.2 synthetic gates against that ground truth:
//
//   * star centroid error < 0.1 output px on every star (bright and faint)
//   * aperture flux: per-channel systematic bounded, every bright star within
//     0.75 % of it (0.5 % with clipping off), kernel-only systematic < 0.2 %
//   * raw FWHM within 2 % of the analytic expectation; multiband is not a
//     FWHM regression against raw
// on two geometries: the native grid with pixfrac 1.0 and the production
// default (internal_scale 2, output_scale 1, pixfrac 0.8), the latter also
// with clipping off to separate kernel error from clipping bias.
//
// The synthesiser is deliberately INDEPENDENT of the reconstruction kernel
// (plan 21.2): stars are analytic Gaussians whose observed profile is obtained
// by quadrature (sigma_eff^2 = sigma_intrinsic^2 + sigma_psf^2), the per-frame
// affine is a known similarity transform, and each source pixel is box-
// integrated by 3x3 sub-sampling -- the polygon rasteriser is never called on
// the generation side.
//
// COVERAGE vs plan section 21 (this fixture is the first cut, not the whole set):
//   21.1 ground truth : analytic Gaussian stars (varied flux/colour/subpixel)
//                       on a flat sky.
//                       DEFERRED: Moffat profiles, known WCS, broad galaxy /
//                       diffuse structure, linear+curved sky (those pair with
//                       the RMS/seam/structure gates, not the point-source
//                       flux/centroid gate).
//   21.2 frames       : per-frame known affine (rotation + translation +
//                       sub-pixel dither), Poisson + read noise (fixed seed),
//                       GBRG Bayer sampling.
//                       DEFERRED: local warp field, spatially variable PSF,
//                       hotpix/cosmic rays, known-bad frames, RGGB/BGGR/GRBG,
//                       MONO one-plane fixture, output_scale 2 (the
//                       delivered v2 path rejects it).
//   21.3 metrics      : flux error, centroid error, matched FWHM (multiband vs
//                       raw).
//                       DEFERRED: MTF50, background RMS vs GT, colour difference,
//                       seam/support error, bootstrap CIs, a scene with detail
//                       for multiband to recover (here it matches raw).
// The deferred items are tracked in the M9 open list of the Entwicklungsprotokoll.

#include "../apps/runner_forward_drizzle.hpp"
#include "tile_compile/core/atomic_output.hpp"
#include "tile_compile/core/events.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/io/fits_io.hpp"
#include "tile_compile/registration/registration_sampling_plan.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <vector>

using namespace tile_compile;

namespace {

// ---- ground-truth scene -----------------------------------------------------

struct Star {
  double x, y;        // canvas coordinates (continuous, pixel centre convention)
  double flux_r, flux_g, flux_b; // integrated flux per channel (arbitrary units)
};

struct Scene {
  int W = 0, H = 0;
  std::vector<Star> stars;
  // The R/B Bayer sub-lattice samples every 2nd pixel on both axes, so the
  // observed PSF must be wide enough (here FWHM ~6.9 canvas px) that those
  // channels are not undersampled -- a sharper PSF makes the R/B aperture flux
  // depend on sub-lattice phase, which is a CFA sampling limit, not a
  // reconstruction error, and would defeat the flux gate for the wrong reason.
  double sigma_psf = 2.90;       // canvas px  (FWHM ~6.9 px)
  double sigma_intrinsic = 0.35; // canvas px (keeps stars off a pure delta)
  double sky = 5.0;              // flat

  double sigma_eff() const {
    return std::sqrt(sigma_psf * sigma_psf + sigma_intrinsic * sigma_intrinsic);
  }

  // Channel-resolved, PSF-convolved scene value at a continuous canvas point.
  double sample(double x, double y, CfaChannel ch) const {
    const double s = sigma_eff();
    const double inv2s2 = 1.0 / (2.0 * s * s);
    const double norm = 1.0 / (2.0 * M_PI * s * s);
    double star_sum = 0.0;
    for (const auto &st : stars) {
      double f = ch == CfaChannel::R ? st.flux_r
                 : ch == CfaChannel::B ? st.flux_b
                                       : st.flux_g;
      if (f == 0.0)
        continue;
      const double dx = x - st.x, dy = y - st.y;
      const double r2 = dx * dx + dy * dy;
      if (r2 * inv2s2 > 40.0)
        continue; // far tail, negligible
      star_sum += f * norm * std::exp(-r2 * inv2s2);
    }
    return star_sum + sky;
  }
};

Scene make_scene(int W, int H) {
  Scene sc;
  sc.W = W;
  sc.H = H;
  // Deterministic star field: a spread of subpixel positions, fluxes and
  // colours. Bright stars (index < 8) are the photometry/centroid sample;
  // faint ones (index >= 8) carry the centroid gate at lower SNR. They sit at
  // least 25 px from any bright star, outside its 14 px aperture; a bright
  // star's wing can still reach a faint star's background annulus (16-21 px),
  // which is why the faint flux bound is only a sanity check.
  const double px[] = {31.35, 118.7, 74.15, 46.8, 132.25, 92.6, 58.4, 104.9,
                       24.0,  140.1, 83.3,  67.75, 49.5,  123.4};
  const double py[] = {40.6,  33.25, 71.5,  118.8, 96.4,  128.15, 54.9, 88.35,
                       146.0, 121.6, 21.4,  142.3, 79.1,  61.2};
  // Bright sample (index < 8) is deliberately very high SNR: the plan 3.2
  // synthetic flux gate (< 0.5 %) is a statement about reconstruction-method
  // error, so photon shot noise on these stars must sit well below it.
  const double pf[] = {180000, 152000, 205000, 168000, 191000, 174000, 159000, 197000,
                       9000,   11000,  8200,   12500,  9600,   8800};
  const double col[][3] = {
      {1.00, 1.00, 1.00}, {1.20, 1.00, 0.72}, {0.80, 1.00, 1.28},
      {1.05, 1.00, 0.92}, {0.90, 1.00, 1.15}, {1.15, 1.00, 0.80},
      {1.00, 1.00, 1.00}, {0.95, 1.00, 1.08}, {1.10, 1.00, 0.85},
      {0.85, 1.00, 1.20}, {1.00, 1.00, 1.00}, {1.08, 1.00, 0.88},
      {0.92, 1.00, 1.12}, {1.00, 1.00, 1.00}};
  for (int i = 0; i < 14; ++i) {
    Star st;
    st.x = px[i];
    st.y = py[i];
    // OSC luma-ish split so the injected per-channel flux sums to pf[i]:
    const double wr = 0.25 * col[i][0], wg = 0.50 * col[i][1], wb = 0.25 * col[i][2];
    const double wsum = wr + wg + wb;
    st.flux_r = pf[i] * wr / wsum;
    st.flux_g = pf[i] * wg / wsum;
    st.flux_b = pf[i] * wb / wsum;
    sc.stars.push_back(st);
  }
  return sc;
}

// ---- per-frame affine (known similarity transform) -------------------------

struct Affine2x3 {
  double a, b, tx, c, d, ty; // [x'] = [a b tx][x], [y'] = [c d ty][y]
};

Affine2x3 frame_transform(int f, int nframes, double cx, double cy) {
  // Deterministic: small rotation sweep + a dither that visits sub-pixel
  // phases without a repeating lattice.
  const double frac = nframes > 1 ? double(f) / double(nframes - 1) : 0.0;
  const double theta_deg = -0.40 + 0.80 * frac;            // [-0.4, 0.4] deg
  const double theta = theta_deg * M_PI / 180.0;
  const double dith_x = 1.7 * std::sin(2.399963 * f + 0.5); // ~golden-angle walk
  const double dith_y = 1.7 * std::cos(2.399963 * f + 1.1);
  const double ct = std::cos(theta), stt = std::sin(theta);
  Affine2x3 A;
  // rotate about (cx,cy), then translate by dither
  A.a = ct;
  A.b = -stt;
  A.c = stt;
  A.d = ct;
  A.tx = cx - ct * cx + stt * cy + dith_x;
  A.ty = cy - stt * cx - ct * cy + dith_y;
  return A;
}

Affine2x3 invert(const Affine2x3 &A) {
  const double det = A.a * A.d - A.b * A.c;
  const double inv = 1.0 / det;
  Affine2x3 R;
  R.a = A.d * inv;
  R.b = -A.b * inv;
  R.c = -A.c * inv;
  R.d = A.a * inv;
  R.tx = -(R.a * A.tx + R.b * A.ty);
  R.ty = -(R.c * A.tx + R.d * A.ty);
  return R;
}

WarpMatrix to_warp(const Affine2x3 &A) {
  WarpMatrix m;
  m(0, 0) = float(A.a);
  m(0, 1) = float(A.b);
  m(0, 2) = float(A.tx);
  m(1, 0) = float(A.c);
  m(1, 1) = float(A.d);
  m(1, 2) = float(A.ty);
  return m;
}

// ---- frame synthesis ------------------------------------------------------

Matrix2Df synth_frame(const Scene &sc, const Affine2x3 &src_to_canvas, int f,
                      BayerPattern bayer) {
  Matrix2Df out(sc.H, sc.W);
  std::mt19937_64 rng(0x5eed'0000ULL + static_cast<uint64_t>(f));
  const double gain = 20.0;                // e-/ADU-ish (high SNR fixture)
  const double read_noise_adu = 1.0;
  std::normal_distribution<double> rd(0.0, read_noise_adu);
  for (int sy = 0; sy < sc.H; ++sy) {
    for (int sx = 0; sx < sc.W; ++sx) {
      const CfaChannel ch =
          cfa_channel_for_source_pixel(sx, sy, bayer, 0, 0);
      // 3x3 box integration over the source pixel area.
      double acc = 0.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          const double ssx = sx + (a + 0.5) / 3.0;
          const double ssy = sy + (b + 0.5) / 3.0;
          const double X = src_to_canvas.a * ssx + src_to_canvas.b * ssy + src_to_canvas.tx;
          const double Y = src_to_canvas.c * ssx + src_to_canvas.d * ssy + src_to_canvas.ty;
          acc += sc.sample(X, Y, ch);
        }
      }
      double signal = acc / 9.0;
      if (signal < 0.0)
        signal = 0.0;
      // Poisson shot noise in electrons, then read noise in ADU.
      const double e = signal * gain;
      double noisy;
      if (e < 1.0e7) {
        std::poisson_distribution<long long> pd(e);
        noisy = double(pd(rng)) / gain;
      } else {
        noisy = signal; // guard against absurd lambda
      }
      noisy += rd(rng);
      out(sy, sx) = float(noisy);
    }
  }
  return out;
}

// ---- measurement on the reconstructed canvas -----------------------------

struct Meas {
  double flux = 0, cx = 0, cy = 0, fwhm = 0;
  bool ok = false;
};

double annulus_background(const Matrix2Df &img, double x0, double y0, double r_in,
                          double r_out) {
  std::vector<double> vals;
  const int lo_x = std::max(0, int(std::floor(x0 - r_out)));
  const int hi_x = std::min(int(img.cols()) - 1, int(std::ceil(x0 + r_out)));
  const int lo_y = std::max(0, int(std::floor(y0 - r_out)));
  const int hi_y = std::min(int(img.rows()) - 1, int(std::ceil(y0 + r_out)));
  for (int y = lo_y; y <= hi_y; ++y)
    for (int x = lo_x; x <= hi_x; ++x) {
      const double d = std::hypot(x + 0.5 - x0, y + 0.5 - y0);
      if (d >= r_in && d <= r_out && std::isfinite(img(y, x)))
        vals.push_back(img(y, x));
    }
  if (vals.empty())
    return 0.0;
  std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
  return vals[vals.size() / 2];
}

Meas measure_star(const Matrix2Df &img, double x_true, double y_true,
                  double r_ap = 14.0) {
  Meas m;
  const double bg = annulus_background(img, x_true, y_true, r_ap + 2.0, r_ap + 7.0);
  // Flux sums every pixel (noise is symmetric about the background); the
  // centroid and second moment weight only positive residuals.
  double flux = 0, sum = 0, sx = 0, sy = 0, s2 = 0;
  const int lo_x = std::max(0, int(std::floor(x_true - r_ap)));
  const int hi_x = std::min(int(img.cols()) - 1, int(std::ceil(x_true + r_ap)));
  const int lo_y = std::max(0, int(std::floor(y_true - r_ap)));
  const int hi_y = std::min(int(img.rows()) - 1, int(std::ceil(y_true + r_ap)));
  for (int y = lo_y; y <= hi_y; ++y)
    for (int x = lo_x; x <= hi_x; ++x) {
      const double px = x + 0.5, py = y + 0.5;
      const double d = std::hypot(px - x_true, py - y_true);
      if (d > r_ap || !std::isfinite(img(y, x)))
        continue;
      const double v = double(img(y, x)) - bg;
      flux += v;
      if (v <= 0.0)
        continue;
      sum += v;
      sx += v * px;
      sy += v * py;
      s2 += v * d * d;
    }
  if (sum <= 0.0)
    return m;
  m.flux = flux;
  m.cx = sx / sum;
  m.cy = sy / sum;
  // Gaussian FWHM from the second moment: sigma^2 = <r^2>/2.
  const double sigma = std::sqrt(std::max(1.0e-9, s2 / sum / 2.0));
  m.fwhm = 2.3548200 * sigma;
  m.ok = true;
  return m;
}

double median(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct FixtureOptions {
  int internal_scale = 1;
  int output_scale = 1;
  double pixfrac = 1.0;
  std::string reconstruction_extra; // appended under `reconstruction:`
};

struct Fixture {
  core::AtomicOutput staging{fs::temp_directory_path() / "fd-synth-quality"};
  fs::path dir = staging.path();
  config::Config cfg;
  registration::RegistrationSamplingPlan plan;
  std::unique_ptr<runner::RunnerFrameCache> cache;
  Scene scene;
  int nframes = 36;
  int W = 176, H = 176;

  explicit Fixture(const FixtureOptions &opt = {}) {
    fs::create_directories(dir / "artifacts");
    fs::create_directories(dir / "logs");
    scene = make_scene(W, H);

    std::string yaml = R"(astrometry:
  enabled: false
bge:
  method: none
pcc:
  enabled: false
hypermetric_stretch:
  enabled: false
data:
  color_mode: OSC
  bayer_pattern: GBRG
runtime_limits:
  memory_budget: 64
reconstruction:
  drizzle:
    internal_scale: @IS@
    output_scale: @OS@
    pixfrac: @PF@
    memory_budget_mb: 64
    chunk_rows: 24
  coverage_gate:
    min_channel_n_eff_floor: 2.0
    min_channel_n_eff_fraction: 0.08
    min_analysis_pixels: 256
    min_supported_fraction: 0.90
  diagnostics:
    level: full
)";
    auto subst = [&yaml](const std::string &key, const std::string &val) {
      yaml.replace(yaml.find(key), key.size(), val);
    };
    subst("@IS@", std::to_string(opt.internal_scale));
    subst("@OS@", std::to_string(opt.output_scale));
    {
      std::ostringstream pf;
      pf << opt.pixfrac;
      subst("@PF@", pf.str());
    }
    yaml += opt.reconstruction_extra;
    core::write_text_atomic(dir / "config.yaml", yaml);
    cfg = config::Config::from_yaml_text(yaml);

    // Must match validate_provenance(): sha256_bytes(input_manifest ":" config).
    const std::string config_hash = core::sha256_file(dir / "config.yaml");
    const std::string identity = "synthetic-quality:" + config_hash;
    plan.source_identity_hash = core::sha256_bytes(
        std::vector<uint8_t>(identity.begin(), identity.end()));
    plan.source_width = plan.canvas_width_native = W;
    plan.source_height = plan.canvas_height_native = H;
    plan.color_mode = ColorMode::OSC;
    plan.bayer_pattern = BayerPattern::GBRG;
    plan.internal_scale = opt.internal_scale;
    plan.output_scale = opt.output_scale;

    cache = std::make_unique<runner::RunnerFrameCache>(
        dir / "cache/normalized_frames", nframes, H, W);

    const double cx = W * 0.5, cy = H * 0.5;
    for (int f = 0; f < nframes; ++f) {
      const Affine2x3 s2c = frame_transform(f, nframes, cx, cy);
      const Affine2x3 c2s = invert(s2c);
      registration::FrameSamplingTransform ft;
      ft.frame_id = plan.source_identity_hash + ":" + std::to_string(f);
      ft.source_index = static_cast<size_t>(f);
      ft.valid = true;
      ft.source_to_canvas = to_warp(s2c);
      ft.canvas_to_source = to_warp(c2s);
      ft.source_to_canvas_affine_valid = true;
      plan.frames.push_back(ft);
      cache->store_normalized(f, synth_frame(scene, s2c, f, BayerPattern::GBRG));
    }
    plan.plan_hash = registration::compute_plan_hash(plan);
    core::write_text_atomic(dir / "artifacts/registration_sampling.json",
                            registration::serialize_to_json_string(plan));
    core::write_text_atomic(
        dir / "artifacts/run_provenance.json",
        core::json({{"execution_scope", "forward_drizzle_m1_m3"},
                    {"config", {{"sha256", config_hash}}},
                    {"input_manifest", {{"sha256", "synthetic-quality"}}}})
            .dump());
  }
  ~Fixture() {
    cache.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  bool run(std::ostream &log) {
    core::EventEmitter emitter;
    return runner::run_forward_drizzle_stages("synthq", cfg, dir, plan,
                                              cache.get(), emitter, log);
  }
};

// ---- gates ------------------------------------------------------------------

// Observed FWHM the RAW candidate should reproduce: the scene PSF convolved
// with the source pixel box and a pixel-sized drop footprint (sigma^2 += 1/12
// each). Measured raw FWHM sits within 1 % of it for pixfrac 1.0 and 0.8.
double expected_raw_fwhm(const Scene &sc) {
  const double s = sc.sigma_eff();
  return 2.3548200 * std::sqrt(s * s + 2.0 / 12.0);
}

struct Gates {
  // bright sample (index < 8), per channel
  double flux_systematic;   // |median(measured/true) - 1|
  double flux_star_max_dev; // max over stars |ratio/median - 1|
  double centroid_median;   // output px, all channels
  double centroid_max;      // output px, all channels
  // faint sample (index >= 8), per channel
  double faint_centroid_max;
  double faint_flux_max_dev; // |measured/true - 1| per star
};

// Library-default clipping (3 sigma). Clipping trims the steep, dithered wings
// of a well-sampled star: about -1 % aperture flux on the sparse R/B planes and
// -0.3..-0.5 % on G at this PSF, measured on both geometries (the noclip
// case shows the kernel itself conserves flux to 0.03 %). The systematic gate
// bounds that loss; the per-star gate is the plan's 0.5 % plus the clipping's
// sub-pixel-phase dependence (measured max 0.44 %).
constexpr Gates kClippedGates{0.015, 0.0075, 0.05, 0.1, 0.1, 0.06};
// Clipping off: the drizzle kernel alone. Measured systematic <= 0.03 %,
// per-star max 0.18 %.
constexpr Gates kNoClipGates{0.002, 0.005, 0.05, 0.1, 0.1, 0.06};

const std::string kNoClipYaml = R"(  clipping:
    clip_sigma_low: 1000
    clip_sigma_high: 1000
    shared_frame_rejection: false
    bimodal_veto: false
)";

void check_quality(const FixtureOptions &opt, const Gates &g) {
  Fixture f(opt);
  std::ostringstream log;
  const bool ok = f.run(log);
  if (!ok)
    std::fprintf(stderr, "run_forward_drizzle_stages log:\n%s\n", log.str().c_str());
  REQUIRE(ok);

  REQUIRE(fs::exists(f.dir / "artifacts/reconstruction_multiband.fits"));
  const std::array<std::string, 3> ch{"R", "G", "B"};
  const std::array<CfaChannel, 3> cc{CfaChannel::R, CfaChannel::G, CfaChannel::B};

  // Flux / centroid gates are measured on the RAW forward-drizzle candidate:
  // that is the flux-faithful path (the drizzle kernel's area identity),
  // whereas multiband deliberately redistributes local detail. FWHM is checked
  // absolutely on raw and as multiband-vs-raw.
  std::vector<double> centroid_err;              // output px, all channels
  std::array<std::vector<double>, 3> flux_ratio; // per channel: measured/true
  std::vector<double> fwhm_raw, fwhm_mb;

  for (int c = 0; c < 3; ++c) {
    const auto raw = io::read_fits_pixels_float(
        f.dir / ("outputs/forward_drizzle_raw_" + ch[c] + ".fit"));
    const auto mb = io::read_fits_pixels_float(
        f.dir / ("outputs/forward_drizzle_multiband_" + ch[c] + ".fit"));
    REQUIRE(raw.rows() == f.H);
    REQUIRE(raw.cols() == f.W);
    REQUIRE(mb.rows() == f.H);
    REQUIRE(mb.cols() == f.W);

    for (size_t si = 0; si < f.scene.stars.size(); ++si) {
      const auto &st = f.scene.stars[si];
      const double f_true = cc[c] == CfaChannel::R   ? st.flux_r
                            : cc[c] == CfaChannel::B ? st.flux_b
                                                     : st.flux_g;
      const Meas mraw = measure_star(raw, st.x, st.y);
      REQUIRE(mraw.ok);
      const double cerr = std::hypot(mraw.cx - st.x, mraw.cy - st.y);
      if (si >= 8) {
        // Faint sample: the plan's centroid gate at lower SNR, and a flux
        // sanity bound (background/noise-limited, not a photometry gate).
        INFO(ch[c] << " faint star " << si << " centroid=" << cerr
                   << " flux ratio=" << mraw.flux / f_true);
        CHECK(cerr < g.faint_centroid_max);
        CHECK(std::abs(mraw.flux / f_true - 1.0) < g.faint_flux_max_dev);
        continue;
      }
      const Meas mmb = measure_star(mb, st.x, st.y);
      REQUIRE(mmb.ok);
      flux_ratio[c].push_back(mraw.flux / f_true);
      centroid_err.push_back(cerr);
      fwhm_raw.push_back(mraw.fwhm);
      fwhm_mb.push_back(mmb.fwhm);
    }
  }

  // ---- centroid: plan 3.2 gate (< 0.1 output px) on every star -------------
  const double centroid_med = median(centroid_err);
  const double centroid_max = *std::max_element(centroid_err.begin(), centroid_err.end());
  INFO("centroid error (output px) median=" << centroid_med << " max=" << centroid_max);
  CHECK(centroid_med < g.centroid_median);
  CHECK(centroid_max < g.centroid_max);

  // ---- flux: systematic per channel and every star's deviation from it -----
  for (int c = 0; c < 3; ++c) {
    REQUIRE(flux_ratio[c].size() == 8u);
    const double med = median(flux_ratio[c]);
    double max_dev = 0.0;
    for (double r : flux_ratio[c])
      max_dev = std::max(max_dev, std::abs(r / med - 1.0));
    INFO(ch[c] << " flux ratio median=" << med << " max star deviation=" << max_dev);
    CHECK(std::abs(med - 1.0) < g.flux_systematic);
    CHECK(max_dev < g.flux_star_max_dev);
  }

  // ---- FWHM: raw against the analytic expectation, multiband against raw ---
  // Plan 3.2 asks for multiband >= 5 % better on matched real stars; that
  // comparison needs the prewarp uniform/raw reference. On this smooth
  // analytic set multiband has nothing to recover (it matches raw to 0.1 %),
  // so the fixture only guards against a regression; it cannot tell a working
  // multiband from a pass-through.
  const double med_raw = median(fwhm_raw), med_mb = median(fwhm_mb);
  const double expected = expected_raw_fwhm(f.scene);
  INFO("median FWHM raw=" << med_raw << " multiband=" << med_mb
                          << " expected raw=" << expected);
  CHECK(std::abs(med_raw / expected - 1.0) < 0.02);
  CHECK(med_mb <= med_raw * 1.02);
}

} // namespace

// Output scale 2 is not covered: the delivered v2 path rejects it
// (FDV2_PROD_OUTPUT_SCALE_UNSUPPORTED), although the config accepts it.

TEST_CASE("forward drizzle synthetic quality: native grid, pixfrac 1.0 "
          "(plan 3.2 / 21)",
          "[synthetic-quality]") {
  check_quality({1, 1, 1.0, ""}, kClippedGates);
}

TEST_CASE("forward drizzle synthetic quality: production geometry, internal "
          "scale 2, pixfrac 0.8 (plan 3.2 / 21)",
          "[synthetic-quality]") {
  check_quality({2, 1, 0.8, ""}, kClippedGates);
}

TEST_CASE("forward drizzle synthetic quality: clipping off, the kernel "
          "conserves aperture flux (plan 3.2 / 21)",
          "[synthetic-quality]") {
  check_quality({2, 1, 0.8, kNoClipYaml}, kNoClipGates);
}
