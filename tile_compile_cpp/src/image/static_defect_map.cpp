#include "tile_compile/image/static_defect_map.hpp"

#include "tile_compile/core/utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <opencv2/opencv.hpp>
#include <stdexcept>

namespace tile_compile::image {

namespace {

constexpr std::int16_t kMissingZ = std::numeric_limits<std::int16_t>::min();
constexpr std::int32_t kMissingZmed = std::numeric_limits<std::int32_t>::min();
constexpr int kZMax = 32767;            // |q| <= kZMax, q = round(z * 64)
constexpr int kZmed2Max = 2 * kZMax;    // z_med in units of 1/128
constexpr int kResidualBlockRows = 64;  // rows of residuals computed at once
// z_score that the strongest of eight pure-noise neighbours reaches often
// (P(max of 8 N(0,1) > 2) ~ 0.17); subtracted before the isolation ratio.
constexpr float kIsolationNoiseAllowance = 2.0f;

// ---------------------------------------------------------------------------
// Order-preserving float key for the radix histogram.

inline std::uint32_t float_key(float v) {
  if (v == 0.0f) v = 0.0f;  // -0 -> +0
  std::uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

inline float key_float(std::uint32_t k) {
  const std::uint32_t b = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  float v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

// Values of the given ranks (ascending, at most two) of each group, exactly,
// from two sweeps: the upper 16 key bits, then the lower 16 bits only for the
// winning buckets. transform(group, value) gives the value ranked.
using Transform = std::function<float(int, float)>;

std::vector<std::array<float, 2>> select_two_ranks(
    const ValueSweep &sweep, const Transform &transform, int groups,
    const std::vector<std::uint64_t> &counts, std::vector<std::uint64_t> &out_counts) {
  constexpr std::size_t kBins = 65536;
  std::vector<std::array<float, 2>> result(static_cast<std::size_t>(groups),
                                           std::array<float, 2>{{0.0f, 0.0f}});
  // Stage 1.
  std::vector<std::uint32_t> hi(static_cast<std::size_t>(groups) * kBins, 0u);
  out_counts.assign(static_cast<std::size_t>(groups), 0u);
  sweep([&](int g, float v) {
    const std::uint32_t key = float_key(transform(g, v));
    ++hi[static_cast<std::size_t>(g) * kBins + (key >> 16)];
    ++out_counts[static_cast<std::size_t>(g)];
  });
  // Ranks per group: n/2 and (for even n) n/2 - 1.
  struct Want {
    std::uint64_t rank[2] = {0, 0};
    int nranks = 0;
    std::uint32_t bucket[2] = {0, 0};
    std::uint64_t below[2] = {0, 0};  // count strictly below the bucket
  };
  std::vector<Want> want(static_cast<std::size_t>(groups));
  for (int g = 0; g < groups; ++g) {
    const std::uint64_t n = out_counts[static_cast<std::size_t>(g)];
    (void)counts;
    if (n == 0) continue;
    Want &w = want[static_cast<std::size_t>(g)];
    if (n % 2 == 1) {
      w.rank[0] = n / 2;
      w.nranks = 1;
    } else {
      w.rank[0] = n / 2 - 1;
      w.rank[1] = n / 2;
      w.nranks = 2;
    }
    for (int r = 0; r < w.nranks; ++r) {
      std::uint64_t cum = 0;
      const std::uint32_t *h = &hi[static_cast<std::size_t>(g) * kBins];
      for (std::uint32_t b = 0; b < kBins; ++b) {
        if (cum + h[b] > w.rank[r]) {
          w.bucket[r] = b;
          w.below[r] = cum;
          break;
        }
        cum += h[b];
      }
    }
  }
  hi.clear();
  hi.shrink_to_fit();
  // Stage 2: lower 16 bits for the (at most two) winning buckets.
  std::vector<std::uint32_t> lo(static_cast<std::size_t>(groups) * 2 * kBins, 0u);
  sweep([&](int g, float v) {
    const Want &w = want[static_cast<std::size_t>(g)];
    if (w.nranks == 0) return;
    const std::uint32_t key = float_key(transform(g, v));
    const std::uint32_t b = key >> 16;
    for (int r = 0; r < w.nranks; ++r) {
      if (b == w.bucket[r]) {
        ++lo[(static_cast<std::size_t>(g) * 2 + static_cast<std::size_t>(r)) * kBins +
             (key & 0xFFFFu)];
        break;  // equal buckets share slot 0
      }
    }
  });
  for (int g = 0; g < groups; ++g) {
    const Want &w = want[static_cast<std::size_t>(g)];
    for (int r = 0; r < w.nranks; ++r) {
      // When both ranks fall into the same bucket, slot 0 holds it.
      int slot = r;
      if (r == 1 && w.bucket[1] == w.bucket[0]) slot = 0;
      const std::uint32_t *h =
          &lo[(static_cast<std::size_t>(g) * 2 + static_cast<std::size_t>(slot)) * kBins];
      std::uint64_t cum = w.below[r];
      for (std::uint32_t b = 0; b < kBins; ++b) {
        if (cum + h[b] > w.rank[r]) {
          result[static_cast<std::size_t>(g)][static_cast<std::size_t>(r)] =
              key_float((w.bucket[r] << 16) | b);
          break;
        }
        cum += h[b];
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Parity-true local residual r = I - median(neighbours).

inline int parity_group(int y, int x, bool osc) {
  return osc ? (((y & 1) << 1) | (x & 1)) : 0;
}

// Median of n (<= 8) floats with the convention of core::median_of.
inline float small_median(float *v, int n) {
  std::sort(v, v + n);
  const int mid = n / 2;
  if (n % 2 == 1) return v[mid];
  return 0.5f * (v[mid - 1] + v[mid]);
}

// Residuals of image rows [y0, y1) (absolute) from a buffer holding absolute
// rows [buf_row0, buf_row0 + buf.rows()). Neighbours outside the image are
// skipped; the buffer must hold every in-image neighbour row. Invalid
// residuals are NaN.
void compute_residual_rows(const Matrix2Df &buf, int buf_row0, int H, bool osc,
                           int y0, int y1, Matrix2Df &out) {
  const int W = static_cast<int>(buf.cols());
  out.resize(y1 - y0, W);
  const int step = osc ? 2 : 1;
  cv::parallel_for_(cv::Range(y0, y1), [&](const cv::Range &range) {
    float nb[8];
    for (int y = range.start; y < range.end; ++y) {
      const float *row = buf.data() + static_cast<std::size_t>(y - buf_row0) * W;
      float *o = out.data() + static_cast<std::size_t>(y - y0) * W;
      for (int x = 0; x < W; ++x) {
        const float v = row[x];
        if (!std::isfinite(v)) {
          o[x] = std::numeric_limits<float>::quiet_NaN();
          continue;
        }
        int n = 0;
        for (int dy = -step; dy <= step; dy += step) {
          const int yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          const float *nrow = buf.data() + static_cast<std::size_t>(yy - buf_row0) * W;
          for (int dx = -step; dx <= step; dx += step) {
            if (dy == 0 && dx == 0) continue;
            const int xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            const float u = nrow[xx];
            if (std::isfinite(u)) nb[n++] = u;
          }
        }
        o[x] = n > 0 ? v - small_median(nb, n)
                     : std::numeric_limits<float>::quiet_NaN();
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Drift proxy and tile phase correlation.

int proxy_step_for(int W, int H) { return std::min(W, H) <= 2400 ? 2 : 4; }

void green_offsets(const std::string &bayer, int &gy1, int &gx1, int &gy2, int &gx2) {
  std::vector<std::pair<int, int>> g;
  if (bayer.size() >= 4) {
    for (int i = 0; i < 4; ++i)
      if (bayer[static_cast<std::size_t>(i)] == 'G' || bayer[static_cast<std::size_t>(i)] == 'g')
        g.emplace_back(i / 2, i % 2);
  }
  if (g.size() != 2) g = {{0, 1}, {1, 0}};  // RGGB
  gy1 = g[0].first;
  gx1 = g[0].second;
  gy2 = g[1].first;
  gx2 = g[1].second;
}

cv::Mat build_drift_proxy(const Matrix2Df &img, bool osc, const std::string &bayer,
                          int step) {
  const int H = static_cast<int>(img.rows());
  const int W = static_cast<int>(img.cols());
  cv::Mat full(H, W, CV_32F, const_cast<float *>(img.data()));
  cv::Mat clean;
  full.copyTo(clean);
  cv::patchNaNs(clean, 0.0);
  cv::Mat base;
  int reduce = step;
  if (osc) {
    int gy1, gx1, gy2, gx2;
    green_offsets(bayer, gy1, gx1, gy2, gx2);
    const int h2 = H / 2, w2 = W / 2;
    cv::Mat g1(h2, w2, CV_32F), g2(h2, w2, CV_32F);
    for (int i = 0; i < h2; ++i) {
      float *p1 = g1.ptr<float>(i);
      float *p2 = g2.ptr<float>(i);
      const float *r1 = clean.ptr<float>(2 * i + gy1);
      const float *r2 = clean.ptr<float>(2 * i + gy2);
      for (int j = 0; j < w2; ++j) {
        p1[j] = r1[2 * j + gx1];
        p2[j] = r2[2 * j + gx2];
      }
    }
    cv::medianBlur(g1, g1, 3);
    cv::medianBlur(g2, g2, 3);
    base = 0.5f * (g1 + g2);
    reduce = step / 2;
  } else {
    cv::medianBlur(clean, base, 3);
  }
  if (reduce <= 1) return base;
  const int rh = base.rows / reduce, rw = base.cols / reduce;
  cv::Mat cropped = base(cv::Rect(0, 0, rw * reduce, rh * reduce));
  cv::Mat out;
  cv::resize(cropped, out, cv::Size(rw, rh), 0, 0, cv::INTER_AREA);
  return out;
}

struct ProxyTiles {
  std::vector<cv::Mat> tiles;  // 3x3, high-passed
  std::vector<double> cx, cy;  // tile centres in sensor coordinates
  cv::Mat window;
  int step = 2;
};

ProxyTiles make_tiles(const cv::Mat &proxy, int step) {
  ProxyTiles t;
  t.step = step;
  const int tw = proxy.cols / 3, th = proxy.rows / 3;
  if (tw < 16 || th < 16) return t;
  t.window = cv::Mat();
  cv::createHanningWindow(t.window, cv::Size(tw, th), CV_32F);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      cv::Mat tile = proxy(cv::Rect(j * tw, i * th, tw, th)).clone();
      cv::Mat low;
      cv::GaussianBlur(tile, low, cv::Size(0, 0), 8.0, 8.0, cv::BORDER_REFLECT_101);
      t.tiles.push_back(tile - low);
      const double pcx = j * tw + (tw - 1) / 2.0;
      const double pcy = i * th + (th - 1) / 2.0;
      t.cx.push_back(step * pcx + (step - 1) / 2.0);
      t.cy.push_back(step * pcy + (step - 1) / 2.0);
    }
  }
  return t;
}

// Minimum phase-correlation response of a tile. Two independent noise tiles
// (high-passed, Hanning-windowed) reach 0.30 at 64x64, 0.20 at 128x128 and
// 0.10 at 256x256 (300 draws each), real star fields 0.75 and more; the bound
// scales like the noise peak, 1/sqrt(area).
double min_tile_response(const cv::Mat &tile) {
  const double side = std::sqrt(static_cast<double>(tile.rows) * tile.cols);
  return std::max(0.12, 26.0 / side);
}

PilotTransform measure_pair(const ProxyTiles &a, const ProxyTiles &b, bool force_rigid) {
  std::vector<PointPair> pairs;
  if (!a.tiles.empty() && a.tiles.size() == b.tiles.size()) {
    const double min_response = min_tile_response(a.tiles.front());
    for (std::size_t i = 0; i < a.tiles.size(); ++i) {
      double response = 0.0;
      const cv::Point2d s = cv::phaseCorrelate(a.tiles[i], b.tiles[i], a.window, &response);
      if (!(response >= min_response) || !std::isfinite(s.x) || !std::isfinite(s.y)) continue;
      PointPair p;
      p.ax = a.cx[i];
      p.ay = a.cy[i];
      p.bx = a.cx[i] + a.step * s.x;
      p.by = a.cy[i] + a.step * s.y;
      pairs.push_back(p);
    }
  }
  return fit_pilot_transform(pairs, 1.5 * a.step, force_rigid);
}

PilotTransform compose(const PilotTransform &second, const PilotTransform &first) {
  // second o first: p -> R2 (R1 p + t1) + t2
  PilotTransform c = second;
  const double c2 = std::cos(second.theta), s2 = std::sin(second.theta);
  c.theta = first.theta + second.theta;
  c.tx = c2 * first.tx - s2 * first.ty + second.tx;
  c.ty = s2 * first.tx + c2 * first.ty + second.ty;
  c.rigid = first.rigid || second.rigid;
  c.measured = first.measured && second.measured;
  c.direct = false;
  return c;
}

double max_corner_displacement(const PilotTransform &t, int W, int H) {
  double m = 0.0;
  for (double x : {0.0, static_cast<double>(W - 1)})
    for (double y : {0.0, static_cast<double>(H - 1)})
      m = std::max(m, pilot_displacement(t, x, y));
  return m;
}

double median_of_doubles(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const std::size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  const double hi = v[mid];
  if (v.size() % 2 == 1) return hi;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid - 1), v.end());
  return 0.5 * (v[mid - 1] + hi);
}

double max_displacement(const std::vector<PilotTransform> &ts, double x, double y) {
  double d = 0.0;
  for (const auto &t : ts) d = std::max(d, pilot_displacement(t, x, y));
  return d;
}

void append_u32(std::vector<std::uint8_t> &out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

}  // namespace

// ---------------------------------------------------------------------------

double pilot_displacement(const PilotTransform &t, double x, double y) {
  const double c = std::cos(t.theta), s = std::sin(t.theta);
  const double xp = c * x - s * y + t.tx;
  const double yp = s * x + c * y + t.ty;
  return std::hypot(xp - x, yp - y);
}

namespace {
PilotTransform fit_pilot_transform_raw(const std::vector<PointPair> &pairs,
                                       double inlier_px, bool force_rigid) {
  PilotTransform out;
  const int n = static_cast<int>(pairs.size());
  out.valid_tiles = n;
  if (n == 0) {
    out.measured = false;
    return out;
  }
  // Translation model: each pair's shift as a hypothesis.
  int best_i = -1, best_count = -1;
  double best_res = 0.0;
  for (int i = 0; i < n; ++i) {
    const double sx = pairs[i].bx - pairs[i].ax, sy = pairs[i].by - pairs[i].ay;
    int count = 0;
    double res = 0.0;
    for (int j = 0; j < n; ++j) {
      const double e = std::hypot(pairs[j].bx - pairs[j].ax - sx, pairs[j].by - pairs[j].ay - sy);
      if (e < inlier_px) {
        ++count;
        res += e;
      }
    }
    if (count > best_count || (count == best_count && res < best_res)) {
      best_i = i;
      best_count = count;
      best_res = res;
    }
  }
  std::vector<int> t_inliers;
  {
    const double sx = pairs[best_i].bx - pairs[best_i].ax;
    const double sy = pairs[best_i].by - pairs[best_i].ay;
    for (int j = 0; j < n; ++j)
      if (std::hypot(pairs[j].bx - pairs[j].ax - sx, pairs[j].by - pairs[j].ay - sy) < inlier_px)
        t_inliers.push_back(j);
  }
  auto median_shift = [&](const std::vector<int> &idx, double &tx, double &ty) {
    std::vector<double> xs, ys;
    for (int j : idx) {
      xs.push_back(pairs[j].bx - pairs[j].ax);
      ys.push_back(pairs[j].by - pairs[j].ay);
    }
    tx = median_of_doubles(xs);
    ty = median_of_doubles(ys);
  };
  double ttx = 0.0, tty = 0.0;
  median_shift(t_inliers, ttx, tty);
  out.tx = ttx;
  out.ty = tty;
  out.theta = 0.0;
  out.rigid = false;
  out.inlier_tiles = static_cast<int>(t_inliers.size());
  if (n < 3) return out;

  // Rigid model: every pair (i < j) as a 2-point hypothesis, fixed order.
  auto residual = [&](double th, double tx, double ty, const PointPair &p) {
    const double c = std::cos(th), s = std::sin(th);
    return std::hypot(c * p.ax - s * p.ay + tx - p.bx, s * p.ax + c * p.ay + ty - p.by);
  };
  int rb_count = -1;
  double rb_res = 0.0, rb_th = 0.0, rb_tx = 0.0, rb_ty = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double dax = pairs[j].ax - pairs[i].ax, day = pairs[j].ay - pairs[i].ay;
      const double dbx = pairs[j].bx - pairs[i].bx, dby = pairs[j].by - pairs[i].by;
      if (std::hypot(dax, day) < 1.0e-6) continue;
      const double th = std::atan2(dax * dby - day * dbx, dax * dbx + day * dby);
      const double c = std::cos(th), s = std::sin(th);
      const double max = 0.5 * (pairs[i].ax + pairs[j].ax), may = 0.5 * (pairs[i].ay + pairs[j].ay);
      const double mbx = 0.5 * (pairs[i].bx + pairs[j].bx), mby = 0.5 * (pairs[i].by + pairs[j].by);
      const double tx = mbx - (c * max - s * may), ty = mby - (s * max + c * may);
      int count = 0;
      double res = 0.0;
      for (int k = 0; k < n; ++k) {
        const double e = residual(th, tx, ty, pairs[k]);
        if (e < inlier_px) {
          ++count;
          res += e;
        }
      }
      if (count > rb_count || (count == rb_count && res < rb_res)) {
        rb_count = count;
        rb_res = res;
        rb_th = th;
        rb_tx = tx;
        rb_ty = ty;
      }
    }
  }
  if (rb_count < 3) return out;
  std::vector<int> r_inliers;
  for (int k = 0; k < n; ++k)
    if (residual(rb_th, rb_tx, rb_ty, pairs[k]) < inlier_px) r_inliers.push_back(k);
  // Kabsch refit (no scale) on the inliers.
  double ax = 0, ay = 0, bx = 0, by = 0;
  for (int k : r_inliers) {
    ax += pairs[k].ax;
    ay += pairs[k].ay;
    bx += pairs[k].bx;
    by += pairs[k].by;
  }
  const double m = static_cast<double>(r_inliers.size());
  ax /= m;
  ay /= m;
  bx /= m;
  by /= m;
  double sxx = 0, syy = 0, sxy = 0, cross = 0, dot = 0;
  for (int k : r_inliers) {
    const double px = pairs[k].ax - ax, py = pairs[k].ay - ay;
    const double qx = pairs[k].bx - bx, qy = pairs[k].by - by;
    sxx += px * px;
    syy += py * py;
    sxy += px * py;
    cross += px * qy - py * qx;
    dot += px * qx + py * qy;
  }
  // Non-collinear: the spread across the weaker axis must be real.
  const double tr = sxx + syy;
  const double det = sxx * syy - sxy * sxy;
  if (!(tr > 0.0) || det <= 1.0e-6 * tr * tr) return out;
  const double th = std::atan2(cross, dot);
  const double c = std::cos(th), s = std::sin(th);
  const double tx = bx - (c * ax - s * ay), ty = by - (s * ax + c * ay);
  double s_rigid = 0.0, ss_rigid = 0.0;
  for (int k : r_inliers) {
    const double e = residual(th, tx, ty, pairs[k]);
    s_rigid += e;
    ss_rigid += e * e;
  }
  double mtx = 0.0, mty = 0.0;
  median_shift(r_inliers, mtx, mty);
  double s_trans = 0.0;
  for (int k : r_inliers)
    s_trans += std::hypot(pairs[k].bx - pairs[k].ax - mtx, pairs[k].by - pairs[k].ay - mty);
  const double dof = std::max(1.0, 2.0 * m - 3.0);
  const double sigma_r = std::sqrt(ss_rigid / dof);
  const double sigma_theta = sigma_r / std::sqrt(tr);
  if (force_rigid || (std::fabs(th) > 3.0 * sigma_theta && s_rigid < 0.7 * s_trans)) {
    out.theta = th;
    out.tx = tx;
    out.ty = ty;
    out.rigid = true;
    out.inlier_tiles = static_cast<int>(r_inliers.size());
  }
  return out;
}
}  // namespace

PilotTransform fit_pilot_transform(const std::vector<PointPair> &pairs,
                                   double inlier_px, bool force_rigid) {
  PilotTransform t = fit_pilot_transform_raw(pairs, inlier_px, force_rigid);
  // Tiles must agree: shifts of pure noise (a proxy without usable stars,
  // e.g. undersampled stars removed by the 3x3 median) scatter at random and
  // must not become a drift. Too few agreeing tiles keep the identity.
  if (t.measured && (t.inlier_tiles < 2 || 2 * t.inlier_tiles < t.valid_tiles)) {
    PilotTransform u;
    u.valid_tiles = t.valid_tiles;
    u.inlier_tiles = t.inlier_tiles;
    u.measured = false;
    return u;
  }
  return t;
}

std::vector<GroupMedianMad> exact_median_mad_radix(const ValueSweep &sweep, int groups) {
  std::vector<GroupMedianMad> out(static_cast<std::size_t>(groups));
  std::vector<std::uint64_t> counts;
  const auto med_ranks = select_two_ranks(
      sweep, [](int, float v) { return v; }, groups, {}, counts);
  std::vector<float> med(static_cast<std::size_t>(groups), 0.0f);
  for (int g = 0; g < groups; ++g) {
    const std::uint64_t n = counts[static_cast<std::size_t>(g)];
    out[static_cast<std::size_t>(g)].count = n;
    if (n == 0) continue;
    const auto &r = med_ranks[static_cast<std::size_t>(g)];
    med[static_cast<std::size_t>(g)] = (n % 2 == 1) ? r[0] : 0.5f * (r[0] + r[1]);
    out[static_cast<std::size_t>(g)].median = med[static_cast<std::size_t>(g)];
  }
  std::vector<std::uint64_t> counts2;
  const auto mad_ranks = select_two_ranks(
      sweep,
      [&](int g, float v) { return std::fabs(v - med[static_cast<std::size_t>(g)]); },
      groups, {}, counts2);
  for (int g = 0; g < groups; ++g) {
    const std::uint64_t n = counts2[static_cast<std::size_t>(g)];
    if (n == 0) continue;
    const auto &r = mad_ranks[static_cast<std::size_t>(g)];
    out[static_cast<std::size_t>(g)].mad = (n % 2 == 1) ? r[0] : 0.5f * (r[0] + r[1]);
  }
  return out;
}

std::string static_defect_map_hash(const config::StaticDefectMapConfig &cfg,
                                   const std::vector<StaticDefectPixel> &pixels) {
  if (pixels.empty()) return std::string();
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "static_defect_map.v1;enabled=%d;sigma_threshold=%.9g;"
                "min_presence_fraction=%.9g;isolation_ratio_min=%.9g;"
                "isolation_ratio_slow_drift=%.9g;min_drift_px=%.9g;min_frames=%d;"
                "max_probe_frames=%d;max_defect_fraction=%.9g;"
                "max_defect_density=%.9g;correct_cold=%d;",
                cfg.enabled ? 1 : 0, static_cast<double>(cfg.sigma_threshold),
                static_cast<double>(cfg.min_presence_fraction),
                static_cast<double>(cfg.isolation_ratio_min),
                static_cast<double>(cfg.isolation_ratio_slow_drift),
                static_cast<double>(cfg.min_drift_px), cfg.min_frames,
                cfg.max_probe_frames, static_cast<double>(cfg.max_defect_fraction),
                static_cast<double>(cfg.max_defect_density), cfg.correct_cold ? 1 : 0);
  std::vector<std::uint8_t> bytes(buf, buf + std::strlen(buf));
  append_u32(bytes, static_cast<std::uint32_t>(pixels.size()));
  for (const auto &p : pixels) {
    append_u32(bytes, static_cast<std::uint32_t>(p.y));
    append_u32(bytes, static_cast<std::uint32_t>(p.x));
    bytes.push_back(static_cast<std::uint8_t>(p.type));
  }
  return core::sha256_bytes(bytes);
}

std::size_t apply_static_defect_map_inplace(Matrix2Df &img,
                                            const std::vector<StaticDefectPixel> &pixels,
                                            bool osc) {
  const int H = static_cast<int>(img.rows());
  const int W = static_cast<int>(img.cols());
  auto listed = [&](int y, int x) {
    StaticDefectPixel key;
    key.y = y;
    key.x = x;
    return std::binary_search(pixels.begin(), pixels.end(), key,
                              [](const StaticDefectPixel &a, const StaticDefectPixel &b) {
                                return a.y != b.y ? a.y < b.y : a.x < b.x;
                              });
  };
  const int step = osc ? 2 : 1;
  std::vector<std::pair<std::size_t, float>> repl;
  repl.reserve(pixels.size());
  std::size_t unrepaired = 0;
  float nb[8];
  for (const auto &p : pixels) {
    if (p.y < 0 || p.y >= H || p.x < 0 || p.x >= W) {
      ++unrepaired;
      continue;
    }
    int n = 0;
    for (int dy = -step; dy <= step; dy += step) {
      for (int dx = -step; dx <= step; dx += step) {
        if (dy == 0 && dx == 0) continue;
        const int yy = p.y + dy, xx = p.x + dx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        const float u = img(yy, xx);
        if (!std::isfinite(u) || listed(yy, xx)) continue;
        nb[n++] = u;
      }
    }
    if (n == 0) {
      ++unrepaired;
      continue;
    }
    repl.emplace_back(static_cast<std::size_t>(p.y) * W + p.x, small_median(nb, n));
  }
  for (const auto &[idx, v] : repl) img.data()[idx] = v;
  return unrepaired;
}

StaticDefectMapResult build_static_defect_map(PilotFrameSource &source,
                                              const config::StaticDefectMapConfig &cfg,
                                              bool osc, const std::string &bayer,
                                              std::size_t memory_budget_bytes) {
  StaticDefectMapResult result;
  StaticDefectStats &st = result.stats;
  st.parities = osc ? 4 : 1;
  if (!cfg.enabled) return result;
  const std::size_t K = source.count();
  st.pilot_frames = static_cast<int>(K);
  if (K < static_cast<std::size_t>(std::max(3, cfg.min_frames))) {
    st.status = "skipped_insufficient_frames";
    st.reason = "fewer pilot frames than min_frames";
    return result;
  }
  const int W = source.width();
  const int H = source.height();
  const std::size_t N = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  const int groups = osc ? 4 : 1;
  const std::size_t frame_bytes = N * sizeof(float);
  if (frame_bytes > memory_budget_bytes) {
    st.status = "skipped_memory_budget";
    st.reason = "one pilot frame does not fit runtime_limits.memory_budget";
    return result;
  }

  // ---- Pre-pass: per-frame parity noise and the pilot drift. ----
  const int step = proxy_step_for(W, H);
  st.proxy_step = step;
  std::vector<std::array<float, 4>> sigma(K, std::array<float, 4>{{1, 1, 1, 1}});
  // Each frame is measured against an anchor frame (first frame 0) as long
  // as the motion from the anchor stays small (< 16 px at every corner and
  // < 2 deg), so estimation noise does not add up over a chain of pairs and a
  // slow rotation is measured over a long baseline. Beyond that the pair
  // (k-1, k) is chained onto T_{0->k-1} and frame k becomes the new anchor.
  ProxyTiles anchor, prev;
  PilotTransform chain;     // T_{0->k-1}
  PilotTransform t_anchor;  // T_{0->anchor}
  int anchor_k = 0;
  const double deg2 = 2.0 * CV_PI / 180.0;
  // Once a significant rotation was measured, later (shorter-baseline)
  // measurements use the rigid fit without model selection: it is unbiased,
  // while the translation model drops a real but small relative rotation.
  bool rotation_seen = false;
  result.transforms.reserve(K);
  for (std::size_t k = 0; k < K; ++k) {
    const Matrix2Df img = source.read(k);
    if (img.rows() != H || img.cols() != W)
      throw std::runtime_error("static_defect_map: pilot frame size mismatch");
    Matrix2Df block;
    const ValueSweep sweep = [&](const std::function<void(int, float)> &emit) {
      for (int y0 = 0; y0 < H; y0 += kResidualBlockRows) {
        const int y1 = std::min(H, y0 + kResidualBlockRows);
        compute_residual_rows(img, 0, H, osc, y0, y1, block);
        for (int y = y0; y < y1; ++y) {
          const float *o = block.data() + static_cast<std::size_t>(y - y0) * W;
          for (int x = 0; x < W; ++x)
            if (std::isfinite(o[x])) emit(parity_group(y, x, osc), o[x]);
        }
      }
    };
    const auto mm = exact_median_mad_radix(sweep, groups);
    for (int g = 0; g < groups; ++g)
      sigma[k][static_cast<std::size_t>(g)] =
          std::max(core::kMadToSigma * mm[static_cast<std::size_t>(g)].mad, 1.0e-6f);

    ProxyTiles cur = make_tiles(build_drift_proxy(img, osc, bayer, step), step);
    PilotTransform t;
    if (k == 0) {
      t.measured = !cur.tiles.empty();
      t.direct = true;
      t.anchor_pilot = 0;
      anchor = cur;
      t_anchor = t;
    } else {
      const PilotTransform from_anchor = measure_pair(anchor, cur, rotation_seen);
      if (from_anchor.measured && max_corner_displacement(from_anchor, W, H) < 16.0 &&
          std::fabs(from_anchor.theta) < deg2) {
        t = compose(from_anchor, t_anchor);
        t.measured = t_anchor.measured;
        t.direct = anchor_k == 0;
        t.anchor_pilot = anchor_k;
      } else {
        t = compose(measure_pair(prev, cur, rotation_seen), chain);
        t.anchor_pilot = -1;
        anchor = cur;
        t_anchor = t;
        anchor_k = static_cast<int>(k);
      }
    }
    if (t.rigid) rotation_seen = true;
    t.frame_index = source.frame_index(k);
    result.transforms.push_back(t);
    chain = t;
    prev = std::move(cur);
  }

  // Zone statistics on a 16 px grid.
  {
    std::uint64_t rest = 0, trans = 0, moving = 0, total = 0;
    double dmin = std::numeric_limits<double>::infinity(), dmax = 0.0;
    for (int y = 0;; y = std::min(H - 1, y + 16)) {
      for (int x = 0;; x = std::min(W - 1, x + 16)) {
        const double d = max_displacement(result.transforms, x, y);
        dmin = std::min(dmin, d);
        dmax = std::max(dmax, d);
        ++total;
        if (d < cfg.min_drift_px) ++rest;
        else if (d < 2.0 * cfg.min_drift_px) ++trans;
        else ++moving;
        if (x == W - 1) break;
      }
      if (y == H - 1) break;
    }
    st.d_min = dmin;
    st.d_max = dmax;
    st.rest_zone_fraction = static_cast<double>(rest) / static_cast<double>(total);
    st.transition_zone_fraction = static_cast<double>(trans) / static_cast<double>(total);
    st.moving_zone_fraction = static_cast<double>(moving) / static_cast<double>(total);
  }

  // ---- Stripe pass: z_k (int16) for all pilots, temporal median, presence. ----
  const int halo = 2;
  const std::size_t persistent = N * (sizeof(std::int32_t) + sizeof(std::uint8_t));
  const std::size_t per_row = static_cast<std::size_t>(W) * (2 * K + sizeof(float) * 2);
  const std::size_t fixed = static_cast<std::size_t>(W) * sizeof(float) * (2 * halo);
  if (persistent + fixed + per_row * 2 > memory_budget_bytes) {
    st.status = "skipped_memory_budget";
    st.reason = "temporal median buffers do not fit runtime_limits.memory_budget";
    return result;
  }
  std::size_t rows_fit = (memory_budget_bytes - persistent - fixed) / per_row;
  int stripe_rows;
  if (rows_fit >= static_cast<std::size_t>(H)) {
    stripe_rows = H;
  } else {
    stripe_rows = static_cast<int>(rows_fit) & ~1;
    if (stripe_rows < 128) {
      st.status = "skipped_memory_budget";
      st.reason = "stripe of 128 rows does not fit runtime_limits.memory_budget";
      return result;
    }
  }
  st.stripe_rows = stripe_rows;

  std::vector<std::int32_t> zmed2(N, kMissingZmed);
  std::vector<std::uint8_t> presence(N, 0);
  std::vector<std::int16_t> zbuf;
  Matrix2Df residual;
  int stripes = 0;
  for (int row0 = 0; row0 < H; row0 += stripe_rows) {
    ++stripes;
    const int rows = std::min(stripe_rows, H - row0);
    const int rr0 = std::max(0, row0 - halo);
    const int rr1 = std::min(H, row0 + rows + halo);
    zbuf.assign(K * static_cast<std::size_t>(rows) * W, kMissingZ);
    for (std::size_t k = 0; k < K; ++k) {
      const Matrix2Df buf = source.read_rows(k, rr0, rr1 - rr0);
      if (buf.rows() != rr1 - rr0 || buf.cols() != W)
        throw std::runtime_error("static_defect_map: stripe read size mismatch");
      for (int y0 = row0; y0 < row0 + rows; y0 += kResidualBlockRows) {
        const int y1 = std::min(row0 + rows, y0 + kResidualBlockRows);
        compute_residual_rows(buf, rr0, H, osc, y0, y1, residual);
        for (int y = y0; y < y1; ++y) {
          const float *o = residual.data() + static_cast<std::size_t>(y - y0) * W;
          std::int16_t *q = zbuf.data() +
                            (k * static_cast<std::size_t>(rows) + (y - row0)) * W;
          for (int x = 0; x < W; ++x) {
            if (!std::isfinite(o[x])) continue;
            const float z = o[x] / sigma[k][static_cast<std::size_t>(parity_group(y, x, osc))];
            const float c = std::clamp(z * 64.0f, -32767.0f, 32767.0f);
            q[x] = static_cast<std::int16_t>(std::lround(c));
          }
        }
      }
    }
    cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range &range) {
      std::vector<std::int16_t> v(K);
      for (int r = range.start; r < range.end; ++r) {
        for (int x = 0; x < W; ++x) {
          int n = 0;
          for (std::size_t k = 0; k < K; ++k) {
            const std::int16_t q = zbuf[(k * static_cast<std::size_t>(rows) + r) * W + x];
            if (q != kMissingZ) v[static_cast<std::size_t>(n++)] = q;
          }
          const std::size_t idx = static_cast<std::size_t>(row0 + r) * W + x;
          if (n == 0) continue;
          std::sort(v.begin(), v.begin() + n);
          const int mid = n / 2;
          const std::int32_t z2 = (n % 2 == 1) ? 2 * static_cast<std::int32_t>(v[mid])
                                               : static_cast<std::int32_t>(v[mid - 1]) + v[mid];
          zmed2[idx] = z2;
          int agree = 0;
          for (int i = 0; i < n; ++i)
            if ((z2 > 0 && v[i] > 0) || (z2 < 0 && v[i] < 0)) ++agree;
          presence[idx] = static_cast<std::uint8_t>(std::min(agree, 255));
        }
      }
    });
  }
  st.stripes = stripes;
  zbuf.clear();
  zbuf.shrink_to_fit();

  // ---- Per-parity normalization of z_med (exact, integer histogram). ----
  const float sigma_theo = 1.2533f / std::sqrt(static_cast<float>(K));
  std::array<float, 4> med_p{{0, 0, 0, 0}};
  std::array<float, 4> sig_p{{sigma_theo, sigma_theo, sigma_theo, sigma_theo}};
  {
    const std::size_t bins = 2 * kZmed2Max + 1;
    std::vector<std::uint32_t> hist(static_cast<std::size_t>(groups) * bins, 0u);
    std::vector<std::uint64_t> cnt(static_cast<std::size_t>(groups), 0u);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        const std::int32_t z2 = zmed2[static_cast<std::size_t>(y) * W + x];
        if (z2 == kMissingZmed) continue;
        const int g = parity_group(y, x, osc);
        ++hist[static_cast<std::size_t>(g) * bins + static_cast<std::size_t>(z2 + kZmed2Max)];
        ++cnt[static_cast<std::size_t>(g)];
      }
    for (int g = 0; g < groups; ++g) {
      const std::uint64_t n = cnt[static_cast<std::size_t>(g)];
      if (n == 0) continue;
      const std::uint32_t *h = &hist[static_cast<std::size_t>(g) * bins];
      auto value_at = [&](std::uint64_t rank) {
        std::uint64_t cum = 0;
        for (std::size_t b = 0; b < bins; ++b) {
          if (cum + h[b] > rank) return static_cast<long>(b) - kZmed2Max;
          cum += h[b];
        }
        return 0L;
      };
      // Median in units of 1/256 (twice the 1/128 grid) to stay integer.
      long m2;
      if (n % 2 == 1) m2 = 2 * value_at(n / 2);
      else m2 = value_at(n / 2 - 1) + value_at(n / 2);
      // Distances |2*v - m2| in units of 1/256.
      const std::size_t dbins = static_cast<std::size_t>(4 * kZmed2Max + 1);
      std::vector<std::uint32_t> dh(dbins, 0u);
      for (std::size_t b = 0; b < bins; ++b) {
        if (h[b] == 0) continue;
        const long v = static_cast<long>(b) - kZmed2Max;
        dh[static_cast<std::size_t>(std::labs(2 * v - m2))] += h[b];
      }
      auto dist_at = [&](std::uint64_t rank) {
        std::uint64_t cum = 0;
        for (std::size_t b = 0; b < dbins; ++b) {
          if (cum + dh[b] > rank) return static_cast<long>(b);
          cum += dh[b];
        }
        return 0L;
      };
      double mad256;
      if (n % 2 == 1) mad256 = static_cast<double>(dist_at(n / 2));
      else mad256 = 0.5 * static_cast<double>(dist_at(n / 2 - 1) + dist_at(n / 2));
      med_p[static_cast<std::size_t>(g)] = static_cast<float>(m2 / 256.0);
      sig_p[static_cast<std::size_t>(g)] =
          std::max(sigma_theo, static_cast<float>(core::kMadToSigma * mad256 / 256.0));
    }
  }
  st.med_zmed = med_p;
  st.sigma_med = sig_p;
  auto z_score = [&](int y, int x, float &out) {
    const std::int32_t z2 = zmed2[static_cast<std::size_t>(y) * W + x];
    if (z2 == kMissingZmed) return false;
    const int g = parity_group(y, x, osc);
    out = (static_cast<float>(z2) / 128.0f - med_p[static_cast<std::size_t>(g)]) /
          sig_p[static_cast<std::size_t>(g)];
    return true;
  };

  // ---- Decision. ----
  const float thr = cfg.sigma_threshold;
  const int need = static_cast<int>(std::ceil(cfg.min_presence_fraction * static_cast<float>(K) - 1.0e-6f));
  std::vector<StaticDefectPixel> cand;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      float z;
      if (!z_score(y, x, z) || std::fabs(z) < thr) continue;
      if (z < 0.0f && !cfg.correct_cold) continue;
      if (presence[static_cast<std::size_t>(y) * W + x] < need) {
        ++st.presence_rejected;
        continue;
      }
      if (z > 0.0f) {
        const double d = max_displacement(result.transforms, x, y);
        if (d < cfg.min_drift_px) {
          ++st.rest_zone_rejected;
          continue;
        }
        const float ratio = d < 2.0 * cfg.min_drift_px ? cfg.isolation_ratio_slow_drift
                                                        : cfg.isolation_ratio_min;
        float nbmax = -std::numeric_limits<float>::infinity();
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            const int yy = y + dy, xx = x + dx;
            if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            float zn;
            if (z_score(yy, xx, zn)) nbmax = std::max(nbmax, zn);
          }
        // A neighbour counts as evidence of a star only beyond what noise
        // alone gives the strongest of eight neighbours.
        if (z / std::max(nbmax - kIsolationNoiseAllowance, thr / ratio) < ratio) {
          ++st.isolation_rejected;
          continue;
        }
      } else {
        int dark = 0;
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx) {
            if (dy == 0 && dx == 0) continue;
            const int yy = y + dy, xx = x + dx;
            if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            float zn;
            if (z_score(yy, xx, zn) && zn < -0.5f * thr) ++dark;
          }
        if (dark >= 3) {
          ++st.dust_rejected;
          continue;
        }
      }
      StaticDefectPixel p;
      p.y = y;
      p.x = x;
      p.type = z > 0.0f ? 1 : -1;
      p.z_score = z;
      cand.push_back(p);
    }
  }
  st.candidates = cand.size();

  // Fail closed for area damage, cap otherwise.
  const double max_count = static_cast<double>(cfg.max_defect_fraction) * static_cast<double>(N);
  bool veto = static_cast<double>(cand.size()) > 4.0 * max_count;
  if (!veto && !cand.empty()) {
    const int bw = (W + 31) / 32, bh = (H + 31) / 32;
    std::vector<std::uint32_t> blocks(static_cast<std::size_t>(bw) * bh, 0u);
    for (const auto &p : cand) ++blocks[static_cast<std::size_t>(p.y / 32) * bw + p.x / 32];
    for (int by = 0; by < bh && !veto; ++by)
      for (int bx = 0; bx < bw; ++bx) {
        const int area = (std::min(W, (bx + 1) * 32) - bx * 32) * (std::min(H, (by + 1) * 32) - by * 32);
        if (static_cast<double>(blocks[static_cast<std::size_t>(by) * bw + bx]) >
            static_cast<double>(cfg.max_defect_density) * area) {
          veto = true;
          break;
        }
      }
  }
  if (veto) {
    st.status = "vetoed_excessive_candidates";
    st.reason = "candidate count or 32x32 density points to a damaged master, not to single defects";
    return result;
  }
  st.status = "ok";
  const std::size_t cap = static_cast<std::size_t>(std::floor(max_count));
  if (cand.size() > cap) {
    std::sort(cand.begin(), cand.end(), [](const StaticDefectPixel &a, const StaticDefectPixel &b) {
      const float fa = std::fabs(a.z_score), fb = std::fabs(b.z_score);
      if (fa != fb) return fa > fb;
      return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    cand.resize(cap);
    st.status = "capped";
    st.reason = "more candidates than max_defect_fraction; the strongest are repaired";
  }
  std::sort(cand.begin(), cand.end(), [](const StaticDefectPixel &a, const StaticDefectPixel &b) {
    return a.y != b.y ? a.y < b.y : a.x < b.x;
  });
  for (const auto &p : cand) (p.type > 0 ? st.hot : st.cold) += 1;
  result.pixels = std::move(cand);
  result.hash = static_defect_map_hash(cfg, result.pixels);
  return result;
}

}  // namespace tile_compile::image
