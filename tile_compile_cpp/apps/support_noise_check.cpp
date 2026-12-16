// support_noise_check: does the effective sample count n_eff of the
// uniform profile in a run's v2 store predict the noise of its
// multiband-fused linear image? (plan
// docs/sensor_defect_map_und_support_gate_plan_2026-12-15_de.md, step 3,
// "ohne Run"). It derives n_eff from artifacts/forward_drizzle_v2, builds the
// support maps from it and from the image (luma 0.25 R + 0.5 G + 0.25 B of
// outputs/forward_drizzle_multiband_*.fit), and compares the predicted noise
// ratio sqrt(1/u) with the measured local sky noise at 64-px block centres,
// on the finest detail and on a coarse band (Gauss sigma 2 minus sigma 8).
// The run directory is only read.
//
//   support_noise_check <run dir> [image prefix]
#include "tile_compile/image/support_maps.hpp"
#include "tile_compile/image/masked_blur.hpp"
#include "tile_compile/io/fits_io.hpp"
#include "tile_compile/reconstruction/forward_drizzle_v2_store.hpp"
#include "tile_compile/reconstruction/source_quality_artifact.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;
using namespace tile_compile;

static std::vector<std::uint8_t> mask(const fs::path& p, int h, int w) {
  std::vector<std::uint8_t> m;
  if (!fs::exists(p)) return m;
  const auto f = io::read_fits_pixels_float(p);
  if (f.rows() != h || f.cols() != w) return m;
  m.resize(static_cast<size_t>(h) * w);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) m[static_cast<size_t>(y) * w + x] = f(y, x) > 0.5f;
  return m;
}

static double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

static double pearson(const std::vector<double>& a, const std::vector<double>& b) {
  const size_t n = a.size();
  if (n < 3) return NAN;
  double ma = 0, mb = 0;
  for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  double sab = 0, saa = 0, sbb = 0;
  for (size_t i = 0; i < n; ++i) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) * (a[i] - ma);
    sbb += (b[i] - mb) * (b[i] - mb);
  }
  return sab / std::sqrt(saa * sbb);
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s RUN_DIR [image_prefix]\n", argv[0]); return 2; }
  const fs::path run = argv[1];
  const std::string prefix = argc > 2 ? argv[2] : "forward_drizzle_multiband_";
  reconstruction::ForwardDrizzleV2RunPlan plan;
  std::string err;
  if (!reconstruction::load_forward_drizzle_v2_published_plan(run / "artifacts/forward_drizzle_v2", plan, err)) {
    std::fprintf(stderr, "no v2 store: %s\n", err.c_str());
    return 1;
  }
  const int W = plan.native_width, H = plan.native_height;
  std::printf("store %dx%d frames=%llu\n", W, H, (unsigned long long)plan.frame_count);
  const auto v = reconstruction::extract_forward_drizzle_v2_effective_support(run / "artifacts/forward_drizzle_v2", plan);
  Matrix2Df neff(H, W);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) neff(y, x) = v[static_cast<size_t>(y) * W + x];

  const auto R = io::read_fits_pixels_float(run / "outputs" / (prefix + "R.fit"));
  const auto G = io::read_fits_pixels_float(run / "outputs" / (prefix + "G.fit"));
  const auto B = io::read_fits_pixels_float(run / "outputs" / (prefix + "B.fit"));
  if (R.rows() != H || R.cols() != W) {
    std::fprintf(stderr, "image %ldx%ld != store\n", (long)R.cols(), (long)R.rows());
    return 1;
  }
  auto canvas = mask(run / "outputs/canvas_mask.fits", H, W);
  auto overlap = mask(run / "outputs/common_overlap_mask.fits", H, W);
  if (canvas.empty()) {
    canvas.resize(static_cast<size_t>(H) * W);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) canvas[static_cast<size_t>(y) * W + x] = neff(y, x) > 0;
  }
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      if (!canvas[static_cast<size_t>(y) * W + x]) neff(y, x) = 0.0f;
  Matrix2Df luma = (0.25f * R + 0.5f * G + 0.25f * B).eval();
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      if (!canvas[static_cast<size_t>(y) * W + x] || !std::isfinite(luma(y, x))) luma(y, x) = 0.0f;

  const auto* ov = overlap.empty() ? nullptr : &overlap;
  const auto mn = image::build_support_maps_from_neff(neff, &canvas, ov);
  const auto mi = image::build_support_maps_from_image(luma, &canvas, ov);
  std::printf("neff maps: N_ref=%.2f low_frac=%.4f | image maps: S_med=%.4g low_frac=%.4f source=%s\n",
              mn.reference, mn.low_support_pixel_fraction, mi.reference,
              mi.low_support_pixel_fraction, mi.source.c_str());

  cv::Mat y(H, W, CV_32F), valid(H, W, CV_8U);
  for (int r = 0; r < H; ++r)
    for (int c = 0; c < W; ++c) {
      y.at<float>(r, c) = luma(r, c);
      valid.at<std::uint8_t>(r, c) = canvas[static_cast<size_t>(r) * W + c];
    }
  const cv::Mat S = image::sky_noise_scale(y, valid);
  if (S.empty()) { std::fprintf(stderr, "sky noise not measurable\n"); return 1; }
  cv::Mat Sc;
  {
    const float med = image::percentile_masked(y, 50.0f, valid);
    const float sig = image::robust_sigma_mad_masked(y, valid);
    cv::Mat sky;
    cv::compare(y, med + 3.0f * sig, sky, cv::CMP_LE);
    sky.setTo(0, valid == 0);
    Sc = image::local_noise_scale(image::masked_gaussian_blur(y, valid, 2.0) -
                                  image::masked_gaussian_blur(y, valid, 8.0), sky);
  }
  std::vector<double> scov;
  for (int r = 0; r < H; r += 16)
    for (int c = 0; c < W; c += 16)
      if (valid.at<std::uint8_t>(r, c) && (!ov || overlap[static_cast<size_t>(r) * W + c]))
        scov.push_back(Sc.at<float>(r, c));
  const double scmed = median(scov);
  std::vector<double> sov;
  for (int r = 0; r < H; r += 16)
    for (int c = 0; c < W; c += 16)
      if (valid.at<std::uint8_t>(r, c) && (!ov || overlap[static_cast<size_t>(r) * W + c]))
        sov.push_back(S.at<float>(r, c));
  const double smed = median(sov);

  // Sample at the 64-px block centres (the resolution of the measurement).
  std::vector<double> lp_low, lm_low, lp_all, lm_all, ratio_low, ratio_core, sn_low, si_low, sratio_low;
  size_t core_n = 0, core_si_gt1 = 0;
  const double bins[] = {0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.01};
  std::vector<std::vector<double>> bm(7), bp(7), bsi(7), bc(7);
  std::vector<double> lc_low, lpc_low;
  for (int r = 32; r < H; r += 64)
    for (int c = 32; c < W; c += 64) {
      if (!valid.at<std::uint8_t>(r, c)) continue;
      const double u = mn.u(r, c);
      if (!(u > 0.0)) continue;
      const double pred = std::sqrt(1.0 / std::max(u, 1e-3));
      const double meas = S.at<float>(r, c) / smed;
      lp_all.push_back(std::log(pred));
      lm_all.push_back(std::log(meas));
      for (int b = 0; b < 7; ++b)
        if (u >= bins[b] && u < bins[b + 1]) {
          bm[b].push_back(meas); bp[b].push_back(pred); bsi[b].push_back(mi.s(r, c));
          bc[b].push_back(Sc.at<float>(r, c) / scmed);
        }
      if (u < mn.full_support_fraction) {
        lp_low.push_back(std::log(pred));
        lm_low.push_back(std::log(meas));
        ratio_low.push_back(meas / pred);
        lc_low.push_back(std::log(Sc.at<float>(r, c) / scmed));
        lpc_low.push_back(std::log(pred));
        sn_low.push_back(mn.s(r, c));
        si_low.push_back(mi.s(r, c));
        sratio_low.push_back(mi.s(r, c) / mn.s(r, c));
      } else {
        ratio_core.push_back(meas / pred);
        ++core_n;
        if (mi.s(r, c) > 1.0f) ++core_si_gt1;
      }
    }
  std::printf("blocks: all=%zu low=%zu core=%zu\n", lp_all.size(), lp_low.size(), core_n);
  std::printf("corr log(pred) vs log(meas): all=%.3f low=%.3f\n", pearson(lp_all, lm_all), pearson(lp_low, lm_low));
  std::printf("median meas/pred: low=%.3f core=%.3f\n", median(ratio_low), median(ratio_core));
  std::printf("maps in low zone: corr(s_neff, s_img)=%.3f median s_img/s_neff=%.3f median s_neff=%.3f s_img=%.3f\n",
              pearson(sn_low, si_low), median(sratio_low), median(sn_low), median(si_low));
  std::printf("core blocks with s_img > 1: %.4f\n", core_n ? double(core_si_gt1) / core_n : NAN);
  std::printf("coarse (sigma 2..8): corr log(pred) vs log(meas_coarse) low=%.3f\n", pearson(lpc_low, lc_low));
  std::printf("u bin        n   med(meas)  med(pred)  med(s_img)  med(coarse)\n");
  for (int b = 0; b < 7; ++b)
    std::printf("[%.2f,%.2f) %5zu  %8.3f  %8.3f  %8.3f  %8.3f\n", bins[b], std::min(bins[b + 1], 1.0), bm[b].size(),
                median(bm[b]), median(bp[b]), median(bsi[b]), median(bc[b]));
  return 0;
}
