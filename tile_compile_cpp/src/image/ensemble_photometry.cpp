#include "tile_compile/image/ensemble_photometry.hpp"

#include "tile_compile/image/cfa_processing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tile_compile::image {

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

double median_in_place(std::vector<double> &v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  const double hi = v[mid];
  if (v.size() % 2 == 1) return hi;
  const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (lo + hi);
}

float median_in_place(std::vector<float> &v) {
  if (v.empty()) return kNaN;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  const float hi = v[mid];
  if (v.size() % 2 == 1) return hi;
  const float lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5f * (lo + hi);
}

double percentile_of(std::vector<double> v, double pct) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(v.begin(), v.end());
  const double pos = std::clamp(pct, 0.0, 100.0) / 100.0 * static_cast<double>(v.size() - 1);
  const size_t i0 = static_cast<size_t>(std::floor(pos));
  const size_t i1 = std::min(v.size() - 1, i0 + 1);
  const double t = pos - static_cast<double>(i0);
  return v[i0] * (1.0 - t) + v[i1] * t;
}

// Mean over a (2r+1)^2 box with edge clamping, by an integral image.
Matrix2Df box_mean(const Matrix2Df &in, int r) {
  const int h = static_cast<int>(in.rows()), w = static_cast<int>(in.cols());
  Matrix2Dd integral = Matrix2Dd::Zero(h + 1, w + 1);
  for (int y = 0; y < h; ++y) {
    double row = 0.0;
    for (int x = 0; x < w; ++x) {
      const float v = in(y, x);
      row += std::isfinite(v) ? v : 0.0;
      integral(y + 1, x + 1) = integral(y, x + 1) + row;
    }
  }
  Matrix2Df out(h, w);
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - r), y1 = std::min(h - 1, y + r);
    for (int x = 0; x < w; ++x) {
      const int x0 = std::max(0, x - r), x1 = std::min(w - 1, x + r);
      const double s = integral(y1 + 1, x1 + 1) - integral(y0, x1 + 1) -
                       integral(y1 + 1, x0) + integral(y0, x0);
      out(y, x) = static_cast<float>(s / static_cast<double>((y1 - y0 + 1) * (x1 - x0 + 1)));
    }
  }
  return out;
}

}  // namespace

PhotometryChannelLayout PhotometryChannelLayout::mono() { return {}; }

PhotometryChannelLayout PhotometryChannelLayout::osc(const std::string &bayer_pattern) {
  PhotometryChannelLayout l;
  l.channels = 3;
  bayer_offsets(bayer_pattern, l.r_row, l.r_col, l.b_row, l.b_col);
  return l;
}

int PhotometryChannelLayout::channel_of(int y, int x) const {
  if (channels == 1) return 0;
  const int py = y & 1, px = x & 1;
  if (py == r_row && px == r_col) return 0;
  if (py == b_row && px == b_col) return 2;
  return 1;
}

std::vector<CanvasStar> detect_photometry_stars(const Matrix2Df &frame,
                                                const EnsemblePhotometryParams &params) {
  const int bh = static_cast<int>(frame.rows()) / 2, bw = static_cast<int>(frame.cols()) / 2;
  if (bh < 16 || bw < 16) return {};
  Matrix2Df binned(bh, bw);
  for (int y = 0; y < bh; ++y)
    for (int x = 0; x < bw; ++x)
      binned(y, x) = 0.25f * (frame(2 * y, 2 * x) + frame(2 * y, 2 * x + 1) +
                              frame(2 * y + 1, 2 * x) + frame(2 * y + 1, 2 * x + 1));
  const Matrix2Df smooth = box_mean(binned, 2);

  std::vector<float> values;
  values.reserve(static_cast<size_t>(bh) * bw);
  for (Eigen::Index i = 0; i < smooth.size(); ++i)
    if (std::isfinite(smooth.data()[i])) values.push_back(smooth.data()[i]);
  if (values.size() < 64) return {};
  std::vector<float> tmp = values;
  const float bg = median_in_place(tmp);
  tmp = values;
  const size_t k16 = tmp.size() * 16 / 100;
  std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(k16), tmp.end());
  float sigma = bg - tmp[k16];
  if (!(sigma > 0.0f)) {
    std::vector<float> dev;
    dev.reserve(values.size());
    for (float v : values) dev.push_back(std::fabs(v - bg));
    sigma = 1.4826f * median_in_place(dev);
  }
  if (!(sigma > 0.0f)) sigma = 1e-6f;
  const float threshold = bg + params.detection_sigma * sigma;

  // Stay clear of the edge by the sky annulus (source px -> binned px).
  const int margin = static_cast<int>(std::ceil(params.annulus_outer_px / 2.0f)) + 2;
  constexpr int kWin = 7;  // 15x15 local-maximum window
  std::vector<CanvasStar> found;
  for (int y = std::max(margin, kWin); y < bh - std::max(margin, kWin); ++y) {
    for (int x = std::max(margin, kWin); x < bw - std::max(margin, kWin); ++x) {
      const float v = smooth(y, x);
      if (!(v > threshold)) continue;
      bool is_max = true;
      for (int dy = -kWin; dy <= kWin && is_max; ++dy)
        for (int dx = -kWin; dx <= kWin; ++dx) {
          const float n = smooth(y + dy, x + dx);
          // Strictly greater neighbours win; on a plateau the first in raster order wins.
          if (n > v || (n == v && (dy < 0 || (dy == 0 && dx < 0)))) {
            is_max = false;
            break;
          }
        }
      if (is_max)
        found.push_back({2.0 * x + 1.0, 2.0 * y + 1.0, v - bg});
    }
  }
  std::sort(found.begin(), found.end(), [](const CanvasStar &a, const CanvasStar &b) {
    if (a.detection_value != b.detection_value) return a.detection_value > b.detection_value;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
  });
  const size_t drop = static_cast<size_t>(
      std::floor(static_cast<double>(found.size()) * std::max(0.0f, params.drop_brightest_fraction)));
  std::vector<CanvasStar> out;
  const double min_sep2 = static_cast<double>(params.aperture_radius_px) * params.aperture_radius_px;
  for (size_t i = drop; i < found.size() && static_cast<int>(out.size()) < params.max_stars; ++i) {
    bool close = false;
    for (const auto &o : out) {
      const double dx = o.x - found[i].x, dy = o.y - found[i].y;
      if (dx * dx + dy * dy < min_sep2) { close = true; break; }
    }
    if (!close) out.push_back(found[i]);
  }
  // Refine each position to the background-subtracted centroid on the full
  // frame (a 2x2 bin alone is off by up to ~1.5 px, the same in every frame,
  // which would bias the aperture flux with the seeing).
  const int fh = static_cast<int>(frame.rows()), fw = static_cast<int>(frame.cols());
  const int half = std::max(3, static_cast<int>(std::ceil(params.aperture_radius_px * 0.4f)));
  std::vector<CanvasStar> refined;
  refined.reserve(out.size());
  for (auto &st : out) {
    bool extended = true;
    for (int it = 0; it < 3; ++it) {
      const int cx = static_cast<int>(std::floor(st.x)), cy = static_cast<int>(std::floor(st.y));
      if (cx - half < 0 || cy - half < 0 || cx + half >= fw || cy + half >= fh) break;
      std::vector<float> ring;
      for (int y = cy - half; y <= cy + half; ++y)
        for (int x = cx - half; x <= cx + half; ++x)
          if (y == cy - half || y == cy + half || x == cx - half || x == cx + half)
            if (std::isfinite(frame(y, x))) ring.push_back(frame(y, x));
      const float sky = median_in_place(ring);
      double sw = 0.0, sx = 0.0, sy = 0.0, peak = 0.0;
      for (int y = cy - half; y <= cy + half; ++y)
        for (int x = cx - half; x <= cx + half; ++x) {
          const float v = frame(y, x) - sky;
          if (!(v > 0.0f)) continue;
          sw += v;
          sx += v * (x + 0.5);
          sy += v * (y + 0.5);
          peak = std::max(peak, static_cast<double>(v));
        }
      // A star spreads its flux over many pixels; a hot pixel or a cosmic
      // keeps nearly all of it in one.
      if (!(sw > 0.0) || sw - peak < 2.0 * peak) { extended = false; break; }
      st.x = sx / sw;
      st.y = sy / sw;
    }
    if (extended) refined.push_back(st);
  }
  return refined;
}

std::vector<std::array<float, 3>> measure_aperture_fluxes(
    const Matrix2Df &frame, const WarpMatrix &canvas_to_source,
    const std::vector<CanvasStar> &stars, const PhotometryChannelLayout &layout,
    const EnsemblePhotometryParams &params) {
  const int h = static_cast<int>(frame.rows()), w = static_cast<int>(frame.cols());
  std::array<float, 3> chmax{-std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()};
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const float v = frame(y, x);
      if (std::isfinite(v)) {
        float &m = chmax[static_cast<size_t>(layout.channel_of(y, x))];
        m = std::max(m, v);
      }
    }
  const double r_ap = params.aperture_radius_px, r_in = params.annulus_inner_px,
               r_out = params.annulus_outer_px;
  std::vector<std::array<float, 3>> result(stars.size(), {kNaN, kNaN, kNaN});
  std::array<std::vector<float>, 3> annulus;
  for (size_t s = 0; s < stars.size(); ++s) {
    const double cx = stars[s].x, cy = stars[s].y;
    const double sx = canvas_to_source(0, 0) * cx + canvas_to_source(0, 1) * cy + canvas_to_source(0, 2);
    const double sy = canvas_to_source(1, 0) * cx + canvas_to_source(1, 1) * cy + canvas_to_source(1, 2);
    if (!std::isfinite(sx) || !std::isfinite(sy)) continue;
    const int x0 = static_cast<int>(std::floor(sx - r_out)), x1 = static_cast<int>(std::ceil(sx + r_out));
    const int y0 = static_cast<int>(std::floor(sy - r_out)), y1 = static_cast<int>(std::ceil(sy + r_out));
    if (x0 < 0 || y0 < 0 || x1 >= w || y1 >= h) continue;
    std::array<double, 3> sum{0, 0, 0};
    std::array<int, 3> count{0, 0, 0};
    std::array<float, 3> peak{-std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()};
    for (auto &a : annulus) a.clear();
    bool bad = false;
    for (int y = y0; y <= y1 && !bad; ++y) {
      const double dy = y + 0.5 - sy;
      for (int x = x0; x <= x1; ++x) {
        const double dx = x + 0.5 - sx;
        const double d = std::sqrt(dx * dx + dy * dy);
        const float v = frame(y, x);
        const size_t c = static_cast<size_t>(layout.channel_of(y, x));
        if (d <= r_ap) {
          if (!std::isfinite(v)) { bad = true; break; }
          sum[c] += v;
          ++count[c];
          peak[c] = std::max(peak[c], v);
        } else if (d >= r_in && d <= r_out && std::isfinite(v)) {
          annulus[c].push_back(v);
        }
      }
    }
    if (bad) continue;
    for (int c = 0; c < layout.channels; ++c) {
      const size_t ci = static_cast<size_t>(c);
      if (count[ci] == 0 || annulus[ci].size() < 10) continue;
      if (std::isfinite(chmax[ci]) && chmax[ci] > 0.0f &&
          peak[ci] >= params.saturation_fraction * chmax[ci])
        continue;
      const float sky = median_in_place(annulus[ci]);
      result[s][ci] = static_cast<float>(sum[ci] - static_cast<double>(sky) * count[ci]);
    }
  }
  return result;
}

EnsembleChannelSolution solve_ensemble_scales(const std::vector<std::vector<float>> &flux,
                                              const EnsemblePhotometryParams &params) {
  EnsembleChannelSolution sol;
  const size_t nf = flux.size();
  sol.scale.assign(nf, kNaN);
  sol.residual.assign(nf, kNaN);
  sol.stars_used_per_frame.assign(nf, 0);
  if (nf == 0) { sol.reason = "no_frames"; return sol; }
  const size_t ns = flux.front().size();
  for (const auto &row : flux)
    if (row.size() != ns) throw std::invalid_argument("ENSEMBLE_PHOTOMETRY_RAGGED_FLUX");

  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> L(nf * ns, nan);
  for (size_t f = 0; f < nf; ++f)
    for (size_t s = 0; s < ns; ++s) {
      const float v = flux[f][s];
      if (std::isfinite(v) && v > 0.0f) L[f * ns + s] = std::log(static_cast<double>(v));
    }

  std::vector<size_t> stars;
  for (size_t s = 0; s < ns; ++s) {
    size_t present = 0;
    for (size_t f = 0; f < nf; ++f) present += std::isfinite(L[f * ns + s]) ? 1 : 0;
    if (static_cast<double>(present) >= params.min_star_presence * static_cast<double>(nf))
      stars.push_back(s);
  }

  std::vector<double> sf(nf, 0.0), Fs(ns, nan);
  std::vector<double> buf;
  auto fit = [&](const std::vector<size_t> &use) {
    std::fill(sf.begin(), sf.end(), 0.0);
    for (int it = 0; it < std::max(1, params.iterations); ++it) {
      for (size_t s : use) {
        buf.clear();
        for (size_t f = 0; f < nf; ++f) {
          const double l = L[f * ns + s];
          if (std::isfinite(l) && std::isfinite(sf[f])) buf.push_back(l - sf[f]);
        }
        Fs[s] = median_in_place(buf);
      }
      for (size_t f = 0; f < nf; ++f) {
        buf.clear();
        for (size_t s : use) {
          const double l = L[f * ns + s];
          if (std::isfinite(l) && std::isfinite(Fs[s])) buf.push_back(l - Fs[s]);
        }
        sf[f] = buf.empty() ? nan : median_in_place(buf);
      }
      buf.clear();
      for (double v : sf) if (std::isfinite(v)) buf.push_back(v);
      const double m = median_in_place(buf);
      if (std::isfinite(m))
        for (double &v : sf) if (std::isfinite(v)) v -= m;
    }
  };
  auto star_scatter = [&](size_t s) {
    buf.clear();
    for (size_t f = 0; f < nf; ++f) {
      const double l = L[f * ns + s];
      if (std::isfinite(l) && std::isfinite(sf[f])) buf.push_back(std::fabs(l - sf[f] - Fs[s]));
    }
    return median_in_place(buf);
  };

  if (static_cast<int>(stars.size()) < params.min_stars_total) {
    sol.reason = "too_few_stars";
    sol.stars_in_fit = static_cast<int>(stars.size());
    return sol;
  }
  fit(stars);
  {
    std::vector<double> scatter;
    scatter.reserve(stars.size());
    for (size_t s : stars) scatter.push_back(star_scatter(s));
    const double cut = percentile_of(scatter, params.star_scatter_keep_percentile);
    std::vector<size_t> keep;
    for (size_t i = 0; i < stars.size(); ++i)
      if (std::isfinite(scatter[i]) && scatter[i] <= cut) keep.push_back(stars[i]);
    if (static_cast<int>(keep.size()) >= params.min_stars_total) stars.swap(keep);
  }
  fit(stars);
  sol.stars_in_fit = static_cast<int>(stars.size());

  std::vector<double> measured;
  for (size_t f = 0; f < nf; ++f) {
    int used = 0;
    buf.clear();
    for (size_t s : stars) {
      const double l = L[f * ns + s];
      if (std::isfinite(l) && std::isfinite(Fs[s])) {
        ++used;
        buf.push_back(std::fabs(l - sf[f] - Fs[s]));
      }
    }
    sol.stars_used_per_frame[f] = used;
    if (used >= params.min_stars_per_frame && std::isfinite(sf[f])) {
      sol.residual[f] = static_cast<float>(median_in_place(buf));
      measured.push_back(sf[f]);
    } else {
      sf[f] = nan;
    }
  }
  sol.measured_frames = static_cast<int>(measured.size());
  const double center = median_in_place(measured);
  for (size_t f = 0; f < nf; ++f)
    if (std::isfinite(sf[f])) sol.scale[f] = static_cast<float>(std::exp(sf[f] - center));
  if (static_cast<double>(sol.measured_frames) <
      params.min_measured_frame_fraction * static_cast<double>(nf)) {
    sol.reason = "too_few_measured_frames";
    return sol;
  }
  sol.ok = true;
  return sol;
}

int fill_unmeasured_scales(std::vector<float> &scale) {
  const int n = static_cast<int>(scale.size());
  std::vector<int> measured;
  for (int i = 0; i < n; ++i)
    if (std::isfinite(scale[static_cast<size_t>(i)])) measured.push_back(i);
  if (measured.empty()) return 0;
  int filled = 0;
  const std::vector<float> src = scale;
  for (int i = 0; i < n; ++i) {
    if (std::isfinite(src[static_cast<size_t>(i)])) continue;
    auto it = std::lower_bound(measured.begin(), measured.end(), i);
    int best;
    if (it == measured.end()) best = measured.back();
    else if (it == measured.begin()) best = *it;
    else {
      const int after = *it, before = *(it - 1);
      best = (i - before <= after - i) ? before : after;
    }
    scale[static_cast<size_t>(i)] = src[static_cast<size_t>(best)];
    ++filled;
  }
  return filled;
}

}  // namespace tile_compile::image
