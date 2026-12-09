#include "tile_compile/reconstruction/multiband_fusion.hpp"

#include "tile_compile/reconstruction/atrous_decomposition.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tile_compile::reconstruction {
namespace {

float nanf_() { return std::numeric_limits<float>::quiet_NaN(); }

// What the fusion reads of each profile's decomposition (analysis 2026-12-08
// A4): Uniform only C_U,L; Raw every detail band and M_R,L; Fine only D1;
// Medium only D2. Fine and Medium therefore stop at level 1 and 2, Uniform
// keeps no band. The kept fields are bit-identical to a full decomposition.
struct DecompositionSpec {
  int levels;
  AtrousKeep keep;
};
DecompositionSpec uniform_spec(int L) { return {L, {L + 1, true}}; }
DecompositionSpec raw_spec(int L) { return {L, {1, true}}; }
DecompositionSpec fine_spec() { return {1, {1, false}}; }
DecompositionSpec medium_spec() { return {2, {2, false}}; }

AtrousDecomposition decompose_plane(const ProfilePlane &p, int w, int h,
                                    const DecompositionSpec &spec,
                                    const char *which) {
  if (p.width != w || p.height != h ||
      p.value.size() != static_cast<std::size_t>(w) * h ||
      p.support.size() != static_cast<std::size_t>(w) * h)
    throw std::invalid_argument(std::string("MULTIBAND_PROFILE_GEOMETRY: ") +
                                which);
  return atrous_decompose(p.value, p.support, w, h, spec.levels, spec.keep);
}

// Geometry of a decomposition and of its band j (1-based), checked before
// any pixel of it is read.
bool decomposition_shape_ok(const AtrousDecomposition &d, int w, int h) {
  return d.width == w && d.height == h && d.levels >= 1 && d.levels <= 4 &&
         d.bands.size() == static_cast<std::size_t>(d.levels);
}
bool band_ok(const AtrousDecomposition &d, int j, std::size_t n) {
  if (j < 1 || static_cast<std::size_t>(j) > d.bands.size()) return false;
  const auto &b = d.bands[static_cast<std::size_t>(j - 1)];
  return b.level == j && b.detail.size() == n && b.support.size() == n;
}

// Which profile's detail band feeds level j (1-based), plan 14.3.
enum class BandSource { kFine, kMedium, kRaw };
BandSource band_source(int level, int levels) {
  if (level == 1) return BandSource::kFine;
  if (level == 2 && levels >= 2) return BandSource::kMedium;
  return BandSource::kRaw;
}

}  // namespace

MultibandChannelResult fuse_multiband_channel(
    const MultibandChannelInput &in, int width, int height,
    const MultibandFusionParams &params,
    const std::vector<std::vector<float>> &alpha_by_band) {
  const int L = params.levels;
  if (L < 1 || L > 4) throw std::invalid_argument("MULTIBAND_LEVELS_RANGE");
  if (!in.uniform || !in.raw)
    throw std::invalid_argument("MULTIBAND_MISSING_U_OR_R");
  if (!in.fine) throw std::invalid_argument("MULTIBAND_MISSING_FINE");
  if (L >= 2 && !in.medium)
    throw std::invalid_argument("MULTIBAND_MISSING_MEDIUM");
  const std::size_t n = static_cast<std::size_t>(width) * height;
  if (!alpha_by_band.empty() &&
      static_cast<int>(alpha_by_band.size()) != L)
    throw std::invalid_argument("MULTIBAND_ALPHA_BAND_COUNT");
  for (const auto &a : alpha_by_band)
    if (!a.empty() && a.size() != n)
      throw std::invalid_argument("MULTIBAND_ALPHA_MAP_SIZE");

  const auto du =
      decompose_plane(*in.uniform, width, height, uniform_spec(L), "uniform");
  const auto dr = decompose_plane(*in.raw, width, height, raw_spec(L), "raw");
  const auto df = decompose_plane(*in.fine, width, height, fine_spec(), "fine");
  const bool have_m = L >= 2;
  const AtrousDecomposition dm =
      have_m ? decompose_plane(*in.medium, width, height, medium_spec(),
                               "medium")
             : AtrousDecomposition{};
  return fuse_multiband_channel(
      MultibandChannelDecompositions{&du, &dr, &df, have_m ? &dm : nullptr},
      width, height, params, alpha_by_band);
}

MultibandChannelResult fuse_multiband_channel(
    const MultibandChannelDecompositions &dec, int width, int height,
    const MultibandFusionParams &params,
    const std::vector<std::vector<float>> &alpha_by_band) {
  const int L = params.levels;
  if (L < 1 || L > 4) throw std::invalid_argument("MULTIBAND_LEVELS_RANGE");
  if (!dec.uniform || !dec.raw)
    throw std::invalid_argument("MULTIBAND_MISSING_U_OR_R");
  if (!dec.fine) throw std::invalid_argument("MULTIBAND_MISSING_FINE");
  if (L >= 2 && !dec.medium)
    throw std::invalid_argument("MULTIBAND_MISSING_MEDIUM");
  const std::size_t n = static_cast<std::size_t>(width) * height;
  if (!alpha_by_band.empty() &&
      static_cast<int>(alpha_by_band.size()) != L)
    throw std::invalid_argument("MULTIBAND_ALPHA_BAND_COUNT");
  for (const auto &a : alpha_by_band)
    if (!a.empty() && a.size() != n)
      throw std::invalid_argument("MULTIBAND_ALPHA_MAP_SIZE");
  const AtrousDecomposition &du = *dec.uniform;
  const AtrousDecomposition &dr = *dec.raw;
  const AtrousDecomposition &df = *dec.fine;
  static const AtrousDecomposition kNoMedium{};
  const AtrousDecomposition &dm = dec.medium ? *dec.medium : kNoMedium;
  // Each profile is checked for exactly what the loop below reads of it
  // (A4): Uniform C_U,L and M_U,L; Raw M_R,L and D_R,1..L; Fine D1; Medium
  // D2. Uniform and Raw must be decomposed to exactly L (their coarse depends
  // on it); Fine and Medium to at least the band they supply.
  bool shape_ok = decomposition_shape_ok(du, width, height) &&
                  du.levels == L && du.coarse.size() == n &&
                  du.coarse_support.size() == n &&
                  decomposition_shape_ok(dr, width, height) &&
                  dr.levels == L && dr.coarse_support.size() == n &&
                  decomposition_shape_ok(df, width, height) &&
                  band_ok(df, 1, n);
  for (int j = 1; shape_ok && j <= L; ++j) shape_ok = band_ok(dr, j, n);
  if (L >= 2)  // Medium is neither read nor checked for L == 1
    shape_ok = shape_ok && decomposition_shape_ok(dm, width, height) &&
               band_ok(dm, 2, n);
  if (!shape_ok)
    throw std::invalid_argument("MULTIBAND_DECOMPOSITION_GEOMETRY");

  MultibandChannelResult out;
  out.width = width;
  out.height = height;
  out.value.assign(n, nanf_());
  out.support.assign(n, 0u);

  auto alpha_at = [&](int band_index /*0-based*/, std::size_t i) -> double {
    if (alpha_by_band.empty()) return 1.0;
    const auto &a = alpha_by_band[static_cast<std::size_t>(band_index)];
    if (a.empty()) return 1.0;
    const double v = a[i];
    return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : 0.0;
  };

  // Hoisted out of the per-pixel loop (redundant-reload analysis C3):
  // band_source(j, L) and the fine/medium profile choice depend only on
  // (j, L), which are invariant across pixels.
  std::array<BandSource, 4> band_src_by_level{};
  std::array<const AtrousDecomposition *, 4> band_profile_by_level{};
  for (int j = 1; j <= L; ++j) {
    band_src_by_level[j - 1] = band_source(j, L);
    band_profile_by_level[j - 1] =
        band_src_by_level[j - 1] == BandSource::kFine ? &df : &dm;
  }

  for (std::size_t i = 0; i < n; ++i) {
    // Missing Raw coarse or any Raw band => whole multi-band pixel invalid
    // (plan 14.2). Uniform coarse must also be valid (it supplies C_U,L).
    if (!du.coarse_support[i] || !dr.coarse_support[i]) continue;
    bool raw_bands_ok = true;
    for (const auto &b : dr.bands)
      if (!b.support[i]) { raw_bands_ok = false; break; }
    if (!raw_bands_ok) continue;

    double x = static_cast<double>(du.coarse[i]);
    for (int j = 1; j <= L; ++j) {
      const std::size_t bj = static_cast<std::size_t>(j - 1);
      const double d_r = dr.bands[bj].detail[i];
      const BandSource src = band_src_by_level[bj];
      if (src == BandSource::kRaw) {
        x += d_r;  // alpha ineffective for R bands (plan 14.3)
        continue;
      }
      const AtrousDecomposition &pd = *band_profile_by_level[bj];
      double alpha = alpha_at(j - 1, i);
      double d_p = d_r;  // default: invalid detail profile => alpha 0
      if (pd.bands[bj].support[i] && std::isfinite(pd.bands[bj].detail[i]))
        d_p = pd.bands[bj].detail[i];
      else
        alpha = 0.0;
      x += d_r + alpha * (d_p - d_r);
    }

    out.value[i] = static_cast<float>(x);
    out.support[i] = 1u;
    ++out.pixels_supported;
  }
  return out;
}

// ---- Orchestrator ------------------------------------------------------------

namespace {

std::array<const ProfilePlane *, 3> chans(const ForwardDrizzleUniformResult &p,
                                          ColorMode mode) {
  if (mode == ColorMode::MONO) return {&p.L, nullptr, nullptr};
  return {&p.R, &p.G, &p.B};
}

// B2: decompose each profile's channels ONCE per fusion call; the per-band
// luminance combination below then only gathers band `band0` from the cached
// decompositions instead of re-running atrous_decompose for every band.
std::array<AtrousDecomposition, 3> decompose_channels(
    const ForwardDrizzleUniformResult &profile, ColorMode mode, int w, int h,
    const DecompositionSpec &spec) {
  std::array<AtrousDecomposition, 3> dec;
  const auto ch = chans(profile, mode);
  const int nch = mode == ColorMode::MONO ? 1 : 3;
  for (int c = 0; c < nch; ++c)
    dec[c] = decompose_plane(*ch[c], w, h, spec, "profile");
  return dec;
}

// Luminance-combined detail for band j (0-based) of pre-decomposed channel
// decompositions: MONO -> D_L,j, OSC -> 0.25 D_R,j + 0.5 D_G,j + 0.25 D_B,j
// (plan 14.5). Valid only where every contributing channel band is valid.
void luma_band(const std::array<AtrousDecomposition, 3> &dec, ColorMode mode,
               int w, int h, int band0, std::vector<float> &out_detail,
               std::vector<uint8_t> &out_support) {
  const std::size_t n = static_cast<std::size_t>(w) * h;
  out_detail.assign(n, std::numeric_limits<float>::quiet_NaN());
  out_support.assign(n, 0u);
  const int nch = mode == ColorMode::MONO ? 1 : 3;
  const double wgt[3] = {mode == ColorMode::MONO ? 1.0 : kWorkingLumaWeightsOsc[0],
                         kWorkingLumaWeightsOsc[1], kWorkingLumaWeightsOsc[2]};
  for (std::size_t i = 0; i < n; ++i) {
    double acc = 0.0;
    bool ok = true;
    for (int c = 0; c < nch; ++c) {
      const auto &b = dec[c].bands[static_cast<std::size_t>(band0)];
      if (!b.support[i] || !std::isfinite(b.detail[i])) { ok = false; break; }
      acc += wgt[c] * b.detail[i];
    }
    if (ok) {
      out_detail[i] = static_cast<float>(acc);
      out_support[i] = 1u;
    }
  }
}

}  // namespace

MultibandResult fuse_multiband(
    const ForwardDrizzleUniformResult &uniform,
    const ForwardDrizzleUniformResult &raw,
    const ForwardDrizzleUniformResult &fine,
    const ForwardDrizzleUniformResult &medium, ColorMode mode, int width,
    int height, const config::ReconstructionMultibandConfig &mb_cfg,
    const AdaptiveAlphaParams &alpha_params,
    const EnergyGuardParams &guard_params,
    const std::vector<float> &a_separation, const std::vector<float> &a_artifact,
    const std::vector<float> &a_registration,
    const std::vector<double> &background_band_floor) {
  const int L = mb_cfg.levels;
  if (L < 1 || L > 4) throw std::invalid_argument("MULTIBAND_LEVELS_RANGE");
  if (!background_band_floor.empty() &&
      static_cast<int>(background_band_floor.size()) != L)
    throw std::invalid_argument("MULTIBAND_FLOOR_BAND_COUNT");

  // 1. adaptive alpha (F/M bands only; Raw bands empty).
  auto alpha = compute_adaptive_alpha(uniform, fine, medium, mode, width, height,
                                      L, alpha_params, a_separation, a_artifact,
                                      a_registration);

  // 2. energy guard + 3. B3 smoothing, per Fine/Medium band, on luma.
  // B2: decompose each profile once; the band loop below only combines and
  // the per-channel blend in step 4 reuses the same decompositions.
  // A4: each profile only as deep as the fusion reads it (DecompositionSpec).
  const auto uniform_dec =
      decompose_channels(uniform, mode, width, height, uniform_spec(L));
  const auto raw_dec = decompose_channels(raw, mode, width, height, raw_spec(L));
  const auto fine_dec =
      decompose_channels(fine, mode, width, height, fine_spec());
  const auto medium_dec =
      L >= 2 ? decompose_channels(medium, mode, width, height, medium_spec())
             : std::array<AtrousDecomposition, 3>{};
  MultibandResult out;
  out.alpha_final.assign(static_cast<std::size_t>(L), {});
  for (int j = 1; j <= L; ++j) {
    const std::size_t bj = static_cast<std::size_t>(j - 1);
    if (alpha[bj].empty()) continue;  // Raw-sourced band
    const auto &profile_dec = (j == 1) ? fine_dec : medium_dec;
    std::vector<float> dr_luma, dp_luma;
    std::vector<uint8_t> sr, sp;
    luma_band(raw_dec, mode, width, height, j - 1, dr_luma, sr);
    luma_band(profile_dec, mode, width, height, j - 1, dp_luma, sp);
    std::vector<uint8_t> support(sr.size(), 0u);
    for (std::size_t i = 0; i < support.size(); ++i)
      support[i] = (sr[i] && sp[i]) ? 1u : 0u;
    const double floor_j =
        background_band_floor.empty() ? 0.0 : background_band_floor[bj];
    auto guarded = apply_energy_guard(alpha[bj], dr_luma, dp_luma, support,
                                      width, height,
                                      energy_guard_window_radius(j), floor_j,
                                      guard_params);
    out.alpha_final[bj] =
        smooth_alpha_b3(guarded, support, width, height);
  }

  // 4. per-channel band blend with the shared, guarded, smoothed alpha.
  MultibandFusionParams fp{L};
  const int nch = mode == ColorMode::MONO ? 1 : 3;
  std::vector<float> *outv[3] = {&out.R, &out.G, &out.B};
  std::vector<uint8_t> *outs[3] = {&out.support_R, &out.support_G,
                                   &out.support_B};
  if (mode == ColorMode::MONO) { outv[0] = &out.L; outs[0] = &out.support_L; }
  for (int c = 0; c < nch; ++c) {
    const MultibandChannelDecompositions in{
        &uniform_dec[c], &raw_dec[c], &fine_dec[c],
        L >= 2 ? &medium_dec[c] : nullptr};
    auto r = fuse_multiband_channel(in, width, height, fp, out.alpha_final);
    *outv[c] = std::move(r.value);
    *outs[c] = std::move(r.support);
    out.pixels_supported += r.pixels_supported;
  }
  out.width = width;
  out.height = height;
  out.mode = mode;
  return out;
}

// ---- Streamed fusion ------------------------------------------------------

namespace {

ProfilePlane slice_plane(const ProfilePlane &src, int w, int ys, int ye) {
  ProfilePlane p;
  if (src.empty()) return p;
  const int sub_h = ye - ys;
  p.width = w;
  p.height = sub_h;
  const std::size_t off = static_cast<std::size_t>(ys) * w;
  const std::size_t cnt = static_cast<std::size_t>(sub_h) * w;
  auto cut = [&](const auto &v, auto &dst) {
    if (v.empty()) return;
    dst.assign(v.begin() + off, v.begin() + off + cnt);
  };
  cut(src.value, p.value);
  cut(src.weight_sum, p.weight_sum);
  cut(src.n_eff, p.n_eff);
  cut(src.support, p.support);
  return p;
}

ForwardDrizzleUniformResult slice_profiles(const ForwardDrizzleUniformResult &s,
                                           ColorMode mode, int w, int ys,
                                           int ye) {
  ForwardDrizzleUniformResult o;
  o.color_mode = s.color_mode;
  o.internal_width = w;
  o.internal_height = ye - ys;
  if (mode == ColorMode::MONO) {
    o.L = slice_plane(s.L, w, ys, ye);
  } else {
    o.R = slice_plane(s.R, w, ys, ye);
    o.G = slice_plane(s.G, w, ys, ye);
    o.B = slice_plane(s.B, w, ys, ye);
  }
  return o;
}

std::vector<float> slice_vec(const std::vector<float> &v, int w, int ys,
                             int ye) {
  if (v.empty()) return {};
  const std::size_t off = static_cast<std::size_t>(ys) * w;
  const std::size_t cnt = static_cast<std::size_t>(ye - ys) * w;
  return {v.begin() + off, v.begin() + off + cnt};
}

}  // namespace

int multiband_fusion_halo_rows(int levels) {
  if (levels < 1) levels = 1;
  if (levels > 4) levels = 4;
  const int atrous_reach = 2 * ((1 << levels) - 1);
  return atrous_reach + energy_guard_window_radius(levels) + 2;
}

MultibandResult fuse_multiband_streamed(
    const ForwardDrizzleUniformResult &uniform,
    const ForwardDrizzleUniformResult &raw,
    const ForwardDrizzleUniformResult &fine,
    const ForwardDrizzleUniformResult &medium, ColorMode mode, int width,
    int height, const config::ReconstructionMultibandConfig &mb_cfg,
    int chunk_rows, const AdaptiveAlphaParams &alpha_params,
    const EnergyGuardParams &guard_params,
    const std::vector<float> &a_separation, const std::vector<float> &a_artifact,
    const std::vector<float> &a_registration,
    const std::vector<double> &background_band_floor) {
  const int L = mb_cfg.levels;
  if (L < 1 || L > 4) throw std::invalid_argument("MULTIBAND_LEVELS_RANGE");
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("MULTIBAND_STREAM_DIMENSIONS");
  if (chunk_rows <= 0 || chunk_rows >= height) {
    return fuse_multiband(uniform, raw, fine, medium, mode, width, height,
                          mb_cfg, alpha_params, guard_params, a_separation,
                          a_artifact, a_registration, background_band_floor);
  }
  const int halo = multiband_fusion_halo_rows(L);
  const std::size_t n = static_cast<std::size_t>(width) * height;

  MultibandResult out;
  out.width = width;
  out.height = height;
  out.mode = mode;
  std::vector<float> *outv[3];
  std::vector<uint8_t> *outs[3];
  int nch;
  if (mode == ColorMode::MONO) {
    out.L.assign(n, nanf_());
    out.support_L.assign(n, 0u);
    outv[0] = &out.L;
    outs[0] = &out.support_L;
    nch = 1;
  } else {
    out.R.assign(n, nanf_());
    out.G.assign(n, nanf_());
    out.B.assign(n, nanf_());
    out.support_R.assign(n, 0u);
    out.support_G.assign(n, 0u);
    out.support_B.assign(n, 0u);
    outv[0] = &out.R; outv[1] = &out.G; outv[2] = &out.B;
    outs[0] = &out.support_R; outs[1] = &out.support_G; outs[2] = &out.support_B;
    nch = 3;
  }
  out.alpha_final.assign(static_cast<std::size_t>(L), {});

  for (int y0 = 0; y0 < height; y0 += chunk_rows) {
    const int y1 = std::min(height, y0 + chunk_rows);
    const int ys = std::max(0, y0 - halo);
    const int ye = std::min(height, y1 + halo);
    const int sub_h = ye - ys;

    const auto su = slice_profiles(uniform, mode, width, ys, ye);
    const auto sr = slice_profiles(raw, mode, width, ys, ye);
    const auto sf = slice_profiles(fine, mode, width, ys, ye);
    const auto sm = L >= 2 ? slice_profiles(medium, mode, width, ys, ye)
                           : ForwardDrizzleUniformResult{};

    auto stripe = fuse_multiband(
        su, sr, sf, sm, mode, width, sub_h, mb_cfg, alpha_params, guard_params,
        slice_vec(a_separation, width, ys, ye),
        slice_vec(a_artifact, width, ys, ye),
        slice_vec(a_registration, width, ys, ye), background_band_floor);

    const std::size_t core = static_cast<std::size_t>(y1 - y0) * width;
    const std::size_t src_off = static_cast<std::size_t>(y0 - ys) * width;
    const std::size_t dst_off = static_cast<std::size_t>(y0) * width;

    std::vector<float> *sv[3];
    std::vector<uint8_t> *ss[3];
    if (mode == ColorMode::MONO) { sv[0] = &stripe.L; ss[0] = &stripe.support_L; }
    else {
      sv[0] = &stripe.R; sv[1] = &stripe.G; sv[2] = &stripe.B;
      ss[0] = &stripe.support_R; ss[1] = &stripe.support_G; ss[2] = &stripe.support_B;
    }
    for (int c = 0; c < nch; ++c) {
      std::copy(sv[c]->begin() + src_off, sv[c]->begin() + src_off + core,
                outv[c]->begin() + dst_off);
      std::copy(ss[c]->begin() + src_off, ss[c]->begin() + src_off + core,
                outs[c]->begin() + dst_off);
    }
    for (int b = 0; b < L; ++b) {
      if (stripe.alpha_final[static_cast<std::size_t>(b)].empty()) continue;
      auto &dst = out.alpha_final[static_cast<std::size_t>(b)];
      if (dst.empty()) dst.assign(n, nanf_());
      const auto &s = stripe.alpha_final[static_cast<std::size_t>(b)];
      std::copy(s.begin() + src_off, s.begin() + src_off + core,
                dst.begin() + dst_off);
    }
  }

  for (int c = 0; c < nch; ++c)
    for (std::size_t i = 0; i < n; ++i)
      if ((*outs[c])[i]) ++out.pixels_supported;
  return out;
}

}  // namespace tile_compile::reconstruction
