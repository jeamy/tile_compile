#include "tile_compile/image/sensor_pattern.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

namespace tile_compile::image {

namespace {

constexpr double kMadToSigma = 1.4826;
// Efficiency of the median against the mean for Gaussian noise: the median of
// n values scatters sqrt(pi/2) times more than their mean.
constexpr double kMedianNoiseFactor = 1.2533;
constexpr int kMadSubsample = 7;  // every 7th row and column for the scatter
// Phase-correlation responses of the motion test: below kRekeyResponse the
// key frame is replaced by the previous frame; below kMinResponse an offset is
// not trusted. Neighbouring DWARF II frames reach 0.98, frames 50 apart under
// 0.75 deg of field rotation 0.05, pure noise far below 0.1.
constexpr double kRekeyResponse = 0.3;
constexpr double kMinResponse = 0.1;

double median_inplace(std::vector<float> &v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

// Robust (MAD) sigma and median of the finite values of m where mask is 0
// (no mask: all finite values).
std::pair<double, double> robust_median_sigma(const cv::Mat &m,
                                              const cv::Mat &mask = cv::Mat()) {
  std::vector<float> v;
  v.reserve(static_cast<std::size_t>(m.total()));
  for (int y = 0; y < m.rows; ++y) {
    const float *p = m.ptr<float>(y);
    const unsigned char *q = mask.empty() ? nullptr : mask.ptr<unsigned char>(y);
    for (int x = 0; x < m.cols; ++x)
      if (std::isfinite(p[x]) && (!q || q[x] == 0)) v.push_back(p[x]);
  }
  if (v.empty()) return {0.0, 0.0};
  const double med = median_inplace(v);
  for (auto &x : v) x = static_cast<float>(std::abs(x - med));
  return {med, kMadToSigma * median_inplace(v)};
}

int odd_kernel(double k, int limit) {
  int n = std::max(3, static_cast<int>(std::lround(k)));
  if (n % 2 == 0) ++n;
  if (limit % 2 == 0) --limit;
  return std::max(1, std::min(n, limit));
}

// Downscaled, high-passed luminance proxy for the frame offset; scale is the
// sensor pixels per proxy pixel.
cv::Mat shift_proxy(const Matrix2Df &img, bool osc, int &scale) {
  const int H = static_cast<int>(img.rows());
  const int W = static_cast<int>(img.cols());
  cv::Mat full(H, W, CV_32F, const_cast<float *>(img.data()));
  cv::Mat base;
  scale = 1;
  if (osc) {
    const int h2 = H / 2, w2 = W / 2;
    base.create(h2, w2, CV_32F);
    for (int i = 0; i < h2; ++i) {
      const float *r0 = full.ptr<float>(2 * i);
      const float *r1 = full.ptr<float>(2 * i + 1);
      float *o = base.ptr<float>(i);
      for (int j = 0; j < w2; ++j) {
        const float s = r0[2 * j] + r0[2 * j + 1] + r1[2 * j] + r1[2 * j + 1];
        o[j] = std::isfinite(s) ? s : 0.0f;
      }
    }
    scale = 2;
  } else {
    full.copyTo(base);
    cv::patchNaNs(base, 0.0);
  }
  cv::medianBlur(base, base, 3);
  int f = 1;
  while (std::min(base.rows, base.cols) / (2 * f) >= 512) f *= 2;
  if (f > 1) {
    cv::Mat cropped = base(cv::Rect(0, 0, (base.cols / f) * f, (base.rows / f) * f));
    cv::Mat small;
    cv::resize(cropped, small, cv::Size(base.cols / f, base.rows / f), 0, 0,
               cv::INTER_AREA);
    base = small;
    scale *= f;
  }
  cv::Mat low;
  cv::GaussianBlur(base, low, cv::Size(0, 0), 8.0, 8.0, cv::BORDER_REFLECT_101);
  return base - low;
}

struct Plane {
  int py = 0, px = 0, stride = 1;
};

std::vector<Plane> planes_of(bool osc) {
  if (!osc) return {Plane{0, 0, 1}};
  return {Plane{0, 0, 2}, Plane{0, 1, 2}, Plane{1, 0, 2}, Plane{1, 1, 2}};
}

cv::Mat extract_plane(const Matrix2Df &m, const Plane &p) {
  const int H = static_cast<int>(m.rows()), W = static_cast<int>(m.cols());
  const int rows = (H - p.py + p.stride - 1) / p.stride;
  const int cols = (W - p.px + p.stride - 1) / p.stride;
  cv::Mat out(rows, cols, CV_32F);
  for (int i = 0; i < rows; ++i) {
    float *o = out.ptr<float>(i);
    const float *r = m.data() + static_cast<std::size_t>(p.py + i * p.stride) * W;
    for (int j = 0; j < cols; ++j) o[j] = r[p.px + j * p.stride];
  }
  return out;
}

void insert_plane(Matrix2Df &m, const Plane &p, const cv::Mat &plane) {
  const int W = static_cast<int>(m.cols());
  for (int i = 0; i < plane.rows; ++i) {
    const float *s = plane.ptr<float>(i);
    float *r = m.data() + static_cast<std::size_t>(p.py + i * p.stride) * W;
    for (int j = 0; j < plane.cols; ++j) r[p.px + j * p.stride] = s[j];
  }
}

}  // namespace

std::vector<std::pair<std::size_t, std::size_t>> sensor_pattern_segments(
    std::size_t n, const config::SensorPatternConfig &cfg) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  const std::size_t min_frames =
      static_cast<std::size_t>(std::max(1, cfg.min_frames_per_segment));
  if (n < min_frames) return out;
  const std::size_t segs = std::max<std::size_t>(
      1, std::min<std::size_t>(static_cast<std::size_t>(std::max(1, cfg.segments)),
                               n / min_frames));
  for (std::size_t s = 0; s < segs; ++s)
    out.emplace_back(s * n / segs, (s + 1) * n / segs);
  return out;
}

double max_shift_density(const std::vector<std::array<double, 2>> &offsets,
                         double radius) {
  if (offsets.empty()) return 0.0;
  const double r2 = radius * radius;
  std::size_t best = 0;
  for (const auto &a : offsets) {
    std::size_t n = 0;
    for (const auto &b : offsets) {
      const double dx = a[0] - b[0], dy = a[1] - b[1];
      if (dx * dx + dy * dy < r2) ++n;
    }
    best = std::max(best, n);
  }
  return static_cast<double>(best) / static_cast<double>(offsets.size());
}

SensorPatternFromMedian sensor_pattern_from_median(
    const Matrix2Df &median, const config::SensorPatternConfig &cfg, bool osc) {
  SensorPatternFromMedian out;
  out.pattern = Matrix2Df::Zero(median.rows(), median.cols());
  double var_sum = 0.0, obj_sum = 0.0, star_sum = 0.0, px_sum = 0.0;
  const auto planes = planes_of(osc);
  for (const auto &p : planes) {
    cv::Mat c = extract_plane(median, p);
    const auto [med, sig] = robust_median_sigma(c);
    const double s = sig > 0.0 ? sig : 1.0;
    for (int y = 0; y < c.rows; ++y) {
      float *r = c.ptr<float>(y);
      for (int x = 0; x < c.cols; ++x)
        r[x] = std::isfinite(r[x]) ? static_cast<float>(r[x] - med) : 0.0f;
    }
    cv::Mat clipped;
    cv::min(c, 3.0 * s, clipped);
    cv::max(clipped, -3.0 * s, clipped);
    const int limit = std::min(c.rows, c.cols);
    const int k = odd_kernel(cfg.smooth_px / p.stride, limit);
    const int kb = odd_kernel(4.0 * k + 1, limit);
    const int kv = odd_kernel(20.0 * k + 1, limit);
    cv::Mat smooth, big, very_big;
    cv::blur(clipped, smooth, cv::Size(k, k), cv::Point(-1, -1), cv::BORDER_REFLECT);
    cv::blur(clipped, big, cv::Size(kb, kb), cv::Point(-1, -1), cv::BORDER_REFLECT);
    cv::blur(clipped, very_big, cv::Size(kv, kv), cv::Point(-1, -1), cv::BORDER_REFLECT);

    // Extended objects: the medium scale above the large scale.
    cv::Mat excess = big - very_big;
    const auto [ex_med, ex_sig] = robust_median_sigma(excess);
    cv::Mat object = excess > (ex_med + cfg.object_sigma * std::max(ex_sig, 1e-12));
    cv::dilate(object, object, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(kb, kb)));

    // Star residues: extended (they survive a 3x3 median, single defects do not).
    cv::Mat resid = c - smooth;
    cv::Mat m3;
    cv::medianBlur(resid, m3, 3);
    const auto [m3_med, m3_sig] = robust_median_sigma(m3);
    cv::Mat star = m3 > (m3_med + 5.0 * std::max(m3_sig, 1e-12));
    cv::dilate(star, star, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

    cv::Mat masked = object | star;
    resid.setTo(0.0f, masked);
    insert_plane(out.pattern, p, resid);

    const auto [pm, ps] = robust_median_sigma(resid, masked);
    (void)pm;
    const double n = static_cast<double>(c.total());
    var_sum += ps * ps * n;
    obj_sum += cv::countNonZero(object);
    star_sum += cv::countNonZero(star & ~object);
    px_sum += n;
  }
  if (px_sum > 0) {
    out.pattern_sigma = std::sqrt(var_sum / px_sum);
    out.object_fraction = obj_sum / px_sum;
    out.star_fraction = star_sum / px_sum;
  }
  return out;
}

SensorPatternResult build_sensor_pattern(PilotFrameSource &source,
                                         const config::SensorPatternConfig &cfg,
                                         bool osc,
                                         std::size_t memory_budget_bytes) {
  SensorPatternResult result;
  const std::size_t n = source.count();
  const auto segs = sensor_pattern_segments(n, cfg);
  if (segs.empty()) {
    result.status = "skipped_insufficient_frames";
    result.reason = std::to_string(n) + " frames, min_frames_per_segment " +
                    std::to_string(cfg.min_frames_per_segment);
    return result;
  }
  const int H = source.height(), W = source.width();
  bool any = false;
  for (const auto &[first, last] : segs) {
    SensorPatternSegment seg;
    seg.first = first;
    seg.last = last;
    const std::size_t N = last - first;

    // 1. Motion of the sky on the sensor. Offsets are measured against a key
    // frame that follows the session: field rotation (alt-az) and changing
    // conditions decorrelate frames far apart, so when the response against
    // the key frame drops below kRekeyResponse the previous frame becomes the
    // key; a frame below kMinResponse against both keeps the previous offset
    // (no motion counted, the conservative choice for the density test).
    std::vector<std::array<double, 2>> offsets;
    offsets.reserve(N);
    cv::Mat key, prev, window;
    std::array<double, 2> key_offset{0.0, 0.0}, prev_offset{0.0, 0.0};
    int scale = 1;
    // Level of every parity plane of every frame (the sky changes over the night).
    std::vector<std::array<float, 4>> level(N, std::array<float, 4>{{0, 0, 0, 0}});
    for (std::size_t k = first; k < last; ++k) {
      const Matrix2Df img = source.read(k);
      for (const auto &p : planes_of(osc)) {
        std::vector<float> v;
        for (int y = p.py; y < H; y += 4 * p.stride)
          for (int x = p.px; x < W; x += 4 * p.stride) {
            const float u = img(y, x);
            if (std::isfinite(u)) v.push_back(u);
          }
        level[k - first][static_cast<std::size_t>(p.py * 2 + p.px)] =
            static_cast<float>(median_inplace(v));
      }
      cv::Mat proxy = shift_proxy(img, osc, scale);
      std::array<double, 2> offset{0.0, 0.0};
      if (key.empty()) {
        key = proxy;
        cv::createHanningWindow(window, key.size(), CV_32F);
      } else {
        double response = 0.0;
        cv::Point2d sh = cv::phaseCorrelate(key, proxy, window, &response);
        if (response < kRekeyResponse) {
          key = prev;
          key_offset = prev_offset;
          sh = cv::phaseCorrelate(key, proxy, window, &response);
        }
        offset = response >= kMinResponse
                     ? std::array<double, 2>{key_offset[0] + scale * sh.x,
                                             key_offset[1] + scale * sh.y}
                     : prev_offset;
      }
      offsets.push_back(offset);
      prev = proxy;
      prev_offset = offset;
    }
    double mx = 0, my = 0;
    for (const auto &o : offsets) { mx += o[0]; my += o[1]; }
    mx /= static_cast<double>(N);
    my /= static_cast<double>(N);
    double ss = 0;
    for (const auto &o : offsets) ss += (o[0] - mx) * (o[0] - mx) + (o[1] - my) * (o[1] - my);
    seg.shift_spread_px = std::sqrt(ss / static_cast<double>(N));
    seg.max_shift_density = max_shift_density(offsets, cfg.star_radius_px);
    if (seg.max_shift_density > cfg.max_shift_density) {
      seg.status = "skipped_insufficient_motion";
      result.segments.push_back(std::move(seg));
      continue;
    }

    // 2. Per-pixel temporal median in row bands; the temporal scatter on a grid.
    Matrix2Df median(H, W);
    const std::size_t per_row = N * static_cast<std::size_t>(W) * sizeof(float);
    const int band = static_cast<int>(std::clamp<std::size_t>(
        memory_budget_bytes / std::max<std::size_t>(per_row, 1), 1,
        static_cast<std::size_t>(H)));
    std::vector<float> buf;
    std::vector<float> scatter;
    std::mutex scatter_mutex;
    for (int row0 = 0; row0 < H; row0 += band) {
      const int rows = std::min(band, H - row0);
      buf.assign(N * static_cast<std::size_t>(rows) * W, 0.0f);
      for (std::size_t k = 0; k < N; ++k) {
        const Matrix2Df r = source.read_rows(first + k, row0, rows);
        float *dst = buf.data() + k * static_cast<std::size_t>(rows) * W;
        for (int y = 0; y < rows; ++y) {
          const int py = osc ? ((row0 + y) & 1) : 0;
          for (int x = 0; x < W; ++x) {
            const int px = osc ? (x & 1) : 0;
            dst[static_cast<std::size_t>(y) * W + x] =
                r(y, x) - level[k][static_cast<std::size_t>(py * 2 + px)];
          }
        }
      }
      cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range &range) {
        std::vector<float> v, local_scatter;
        v.reserve(N);
        for (int y = range.start; y < range.end; ++y) {
          const int yy = row0 + y;
          for (int x = 0; x < W; ++x) {
            v.clear();
            for (std::size_t k = 0; k < N; ++k) {
              const float val = buf[(k * rows + static_cast<std::size_t>(y)) * W + x];
              if (std::isfinite(val)) v.push_back(val);
            }
            if (v.empty()) {
              median(yy, x) = std::numeric_limits<float>::quiet_NaN();
              continue;
            }
            const double med = median_inplace(v);
            median(yy, x) = static_cast<float>(med);
            if (yy % kMadSubsample == 0 && x % kMadSubsample == 0 && v.size() > 2) {
              for (auto &u : v) u = static_cast<float>(std::abs(u - med));
              local_scatter.push_back(static_cast<float>(kMadToSigma * median_inplace(v)));
            }
          }
        }
        std::lock_guard<std::mutex> lock(scatter_mutex);
        scatter.insert(scatter.end(), local_scatter.begin(), local_scatter.end());
      });
    }
    seg.temporal_sigma = median_inplace(scatter);
    seg.estimator_sigma =
        kMedianNoiseFactor * seg.temporal_sigma / std::sqrt(static_cast<double>(N));

    // 3. Small scales, masked; applied only when stronger than its own noise.
    auto pat = sensor_pattern_from_median(median, cfg, osc);
    seg.pattern_sigma = pat.pattern_sigma;
    seg.object_fraction = pat.object_fraction;
    seg.star_fraction = pat.star_fraction;
    seg.gain = seg.estimator_sigma > 0.0
                   ? (seg.pattern_sigma * seg.pattern_sigma) /
                         (seg.estimator_sigma * seg.estimator_sigma)
                   : 0.0;
    if (!(seg.gain >= cfg.min_gain)) {
      seg.status = "skipped_low_gain";
    } else {
      seg.status = "applied";
      seg.pattern = std::move(pat.pattern);
      any = true;
    }
    result.segments.push_back(std::move(seg));
  }
  result.status = any ? "ok" : "none_applied";
  return result;
}

}  // namespace tile_compile::image
