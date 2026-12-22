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
// A step between neighbouring frames above this (sensor pixels) is checked
// against the previous frame before it is believed.
constexpr double kJumpPx = 32.0;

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

namespace {

// The medium scale above the large scale of a plane (median 0, clipped at 3
// sigma): where an extended object sits.
cv::Mat object_excess(const cv::Mat &plane, int kb, int kv) {
  cv::Mat c = plane.clone();
  const auto [med, sig] = robust_median_sigma(c);
  const double s = sig > 0.0 ? sig : 1.0;
  for (int y = 0; y < c.rows; ++y) {
    float *r = c.ptr<float>(y);
    for (int x = 0; x < c.cols; ++x)
      r[x] = std::isfinite(r[x])
                 ? static_cast<float>(std::clamp(r[x] - med, -3.0 * s, 3.0 * s))
                 : 0.0f;
  }
  cv::Mat big, very_big;
  cv::blur(c, big, cv::Size(kb, kb), cv::Point(-1, -1), cv::BORDER_REFLECT);
  cv::blur(c, very_big, cv::Size(kv, kv), cv::Point(-1, -1), cv::BORDER_REFLECT);
  return big - very_big;
}

}  // namespace

SensorPatternFromMedian sensor_pattern_from_median(
    const Matrix2Df &median, const config::SensorPatternConfig &cfg, bool osc,
    const Matrix2Df *threshold_from) {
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
    auto [ex_med, ex_sig] = robust_median_sigma(excess);
    // With a sky model taken out of the median the scatter of the excess is
    // that of the median as measured: against the smaller scatter left after
    // the model every faint halo would count as an object.
    if (threshold_from != nullptr)
      ex_sig = std::max(
          ex_sig, robust_median_sigma(object_excess(extract_plane(*threshold_from, p), kb, kv)).second);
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

namespace {

constexpr int kCoarseBin = 4;          // plane pixels per coarse cell
constexpr int kCoarseIterations = 2;   // more lets ambiguous structure wander from the sky into the pattern
constexpr double kCoarseClipLow = 5.0;   // frame sigma: defects below the sky
constexpr double kCoarseClipHigh = 20.0; // frame sigma: star cores

// Mean of bin x bin cells of a plane (value - level, clipped); cells without a
// finite value are NaN.
cv::Mat bin_plane(const Matrix2Df &img, const Plane &p, float level, float lo,
                  float hi) {
  const int H = static_cast<int>(img.rows()), W = static_cast<int>(img.cols());
  const int rows = (H - p.py + p.stride - 1) / p.stride;
  const int cols = (W - p.px + p.stride - 1) / p.stride;
  const int h = rows / kCoarseBin, w = cols / kCoarseBin;
  cv::Mat out(h, w, CV_32F);
  for (int i = 0; i < h; ++i) {
    float *o = out.ptr<float>(i);
    for (int j = 0; j < w; ++j) {
      double sum = 0.0;
      int n = 0;
      for (int a = 0; a < kCoarseBin; ++a)
        for (int b = 0; b < kCoarseBin; ++b) {
          const float v = img(p.py + (i * kCoarseBin + a) * p.stride,
                              p.px + (j * kCoarseBin + b) * p.stride);
          if (!std::isfinite(v)) continue;
          sum += std::clamp(v - level, lo, hi);
          ++n;
        }
      o[j] = n > 0 ? static_cast<float>(sum / n)
                   : std::numeric_limits<float>::quiet_NaN();
    }
  }
  return out;
}

// Content moved by (dx, dy); what comes from outside is NaN.
cv::Mat shifted(const cv::Mat &m, double dx, double dy) {
  // Element by element: OpenCV 5 (MSYS2 on Windows) has no comma initializer.
  cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
  M.at<double>(0, 0) = 1.0;
  M.at<double>(0, 2) = dx;
  M.at<double>(1, 1) = 1.0;
  M.at<double>(1, 2) = dy;
  cv::Mat out;
  cv::warpAffine(m, out, M, m.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                 cv::Scalar(std::numeric_limits<double>::quiet_NaN()));
  return out;
}

// Per-pixel median of the finite values of the stack; NaN where fewer than
// min_fraction of the stack are finite (and where none is).
cv::Mat stack_median(const std::vector<cv::Mat> &stack, double min_fraction = 0.0) {
  const std::size_t need = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::ceil(min_fraction * static_cast<double>(stack.size()))));
  const int h = stack.front().rows, w = stack.front().cols;
  cv::Mat out(h, w, CV_32F);
  cv::parallel_for_(cv::Range(0, h), [&](const cv::Range &range) {
    std::vector<float> v;
    v.reserve(stack.size());
    for (int y = range.start; y < range.end; ++y) {
      float *o = out.ptr<float>(y);
      for (int x = 0; x < w; ++x) {
        v.clear();
        for (const auto &m : stack) {
          const float u = m.ptr<float>(y)[x];
          if (std::isfinite(u)) v.push_back(u);
        }
        o[x] = v.size() < need ? std::numeric_limits<float>::quiet_NaN()
                         : static_cast<float>(median_inplace(v));
      }
    }
  });
  return out;
}

// NaN cells take the mean of their finite neighbours, from the finite area
// outwards, so the estimate ends without a step where the frames ended.
void fill_nan_from_neighbours(cv::Mat &m) {
  for (int pass = 0; pass < m.rows + m.cols; ++pass) {
    cv::Mat next = m.clone();
    bool open = false, filled = false;
    for (int y = 0; y < m.rows; ++y)
      for (int x = 0; x < m.cols; ++x) {
        if (std::isfinite(m.ptr<float>(y)[x])) continue;
        double sum = 0.0;
        int n = 0;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const int yy = y + dy, xx = x + dx;
            if (yy < 0 || xx < 0 || yy >= m.rows || xx >= m.cols) continue;
            const float u = m.ptr<float>(yy)[xx];
            if (std::isfinite(u)) { sum += u; ++n; }
          }
        if (n > 0) { next.ptr<float>(y)[x] = static_cast<float>(sum / n); filled = true; }
        else open = true;
      }
    m = next;
    if (!open || !filled) break;
  }
  cv::patchNaNs(m, 0.0);
}

// The sky without its compact sources: NaN cells take the median of the
// finite ones, then a median of 5 x 5 cells.
cv::Mat without_compact_sources(const cv::Mat &sky) {
  std::vector<float> v;
  for (int y = 0; y < sky.rows; ++y)
    for (int x = 0; x < sky.cols; ++x)
      if (std::isfinite(sky.ptr<float>(y)[x])) v.push_back(sky.ptr<float>(y)[x]);
  const float level = static_cast<float>(median_inplace(v));
  cv::Mat patched = sky.clone();
  for (int y = 0; y < patched.rows; ++y) {
    float *r = patched.ptr<float>(y);
    for (int x = 0; x < patched.cols; ++x)
      if (!std::isfinite(r[x])) r[x] = level;
  }
  cv::Mat out;
  cv::medianBlur(patched, out, 5);
  return out;
}

// 1 where the sky holds a compact source (more than 5 robust sigma above its
// surroundings), widened by two cells; 0 elsewhere. CV_32F, so it can be
// moved like the sky.
cv::Mat compact_sources(const cv::Mat &sky) {
  cv::Mat excess = sky - without_compact_sources(sky);
  cv::patchNaNs(excess, 0.0);
  const double sigma = robust_median_sigma(excess).second;
  cv::Mat mask = excess > (5.0 * std::max(sigma, 1e-6));
  cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  cv::Mat out;
  mask.convertTo(out, CV_32F, 1.0 / 255.0);
  return out;
}

// Coarse cells back on the plane grid (rows x cols), each cell repeated.
cv::Mat cells_to_plane(const cv::Mat &cells, int rows, int cols) {
  cv::Mat out(rows, cols, CV_32F);
  for (int i = 0; i < rows; ++i) {
    const float *s = cells.ptr<float>(std::min(i / kCoarseBin, cells.rows - 1));
    float *o = out.ptr<float>(i);
    for (int j = 0; j < cols; ++j) o[j] = s[std::min(j / kCoarseBin, cells.cols - 1)];
  }
  return out;
}

}  // namespace

SensorPatternCoarse sensor_pattern_coarse(
    const std::vector<cv::Mat> &frames,
    const std::vector<std::array<double, 2>> &offsets) {
  SensorPatternCoarse out;
  if (frames.empty()) return out;
  const std::size_t n = frames.size();
  cv::Mat P = cv::Mat::zeros(frames.front().size(), CV_32F);
  std::vector<cv::Mat> stack(n);
  for (int it = 0; it < kCoarseIterations; ++it) {
    // The sky: the frames without the pattern, each moved back to the key.
    for (std::size_t k = 0; k < n; ++k)
      stack[k] = shifted(frames[k] - P, -offsets[k][0], -offsets[k][1]);
    out.sky = stack_median(stack);
    // The pattern: what stays on the sensor once the sky is taken away. A
    // frame does not count where a star of the sky sits in it: the offsets
    // are translations only, under field rotation a star is not exactly
    // where the moved sky has it, and the difference of the two would settle
    // in the pattern as a dash along every star's path.
    cv::Mat stars = compact_sources(out.sky);
    for (std::size_t k = 0; k < n; ++k) {
      stack[k] = frames[k] - shifted(out.sky, offsets[k][0], offsets[k][1]);
      const cv::Mat near_star = shifted(stars, offsets[k][0], offsets[k][1]);
      for (int y = 0; y < stack[k].rows; ++y) {
        float *r = stack[k].ptr<float>(y);
        const float *m = near_star.ptr<float>(y);
        for (int x = 0; x < stack[k].cols; ++x)
          if (!(m[x] < 0.01f)) r[x] = std::numeric_limits<float>::quiet_NaN();
      }
    }
    // Where the sky is known for less than half of the frames (the border the
    // motion swept over) the pattern is not measured.
    P = stack_median(stack, 0.5);
    out.valid = cv::Mat(P.rows, P.cols, CV_8U);
    for (int y = 0; y < P.rows; ++y)
      for (int x = 0; x < P.cols; ++x)
        out.valid.ptr<unsigned char>(y)[x] = std::isfinite(P.ptr<float>(y)[x]) ? 255 : 0;
    std::vector<float> v;
    v.reserve(static_cast<std::size_t>(P.total()));
    for (int y = 0; y < P.rows; ++y)
      for (int x = 0; x < P.cols; ++x)
        if (std::isfinite(P.ptr<float>(y)[x])) v.push_back(P.ptr<float>(y)[x]);
    const float med = static_cast<float>(median_inplace(v));
    for (int y = 0; y < P.rows; ++y) {
      float *r = P.ptr<float>(y);
      for (int x = 0; x < P.cols; ++x) r[x] = std::isfinite(r[x]) ? r[x] - med : 0.0f;
    }
  }
  out.pattern = P;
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
  const auto planes = planes_of(osc);

  // 1. One pass over the session: the level and scatter of every parity plane
  // of every frame (the sky changes over the night), the motion of the sky on
  // the sensor, and, for the coarse pattern, every frame in coarse cells.
  //
  // Offsets are measured against a key frame that follows the session: field
  // rotation (alt-az) and changing conditions decorrelate frames far apart,
  // so when the response against the key frame drops below kRekeyResponse the
  // previous frame becomes the key; a frame below kMinResponse against both
  // keeps the previous offset (no motion counted, the conservative choice for
  // the density test). The chain runs through the whole session, so the
  // offsets of all segments share one origin.
  std::vector<std::array<double, 2>> all_offsets;
  all_offsets.reserve(n);
  std::vector<std::array<float, 4>> level(n, std::array<float, 4>{{0, 0, 0, 0}});
  std::vector<std::array<float, 4>> frame_sigma(n, std::array<float, 4>{{0, 0, 0, 0}});
  // Coarse cells of all planes of one frame; fewer frames when the budget is small.
  const std::size_t coarse_bytes_per_frame =
      static_cast<std::size_t>(H) * W * sizeof(float) /
      static_cast<std::size_t>(kCoarseBin * kCoarseBin);
  std::size_t coarse_stride = 1;
  if (cfg.coarse)
    while (n / coarse_stride * coarse_bytes_per_frame * 3 > memory_budget_bytes / 2 &&
           n / coarse_stride > 64)
      ++coarse_stride;
  std::vector<std::vector<cv::Mat>> coarse_frames(planes.size());
  std::vector<std::size_t> coarse_index;
  {
    cv::Mat key, prev, window;
    std::array<double, 2> key_offset{0.0, 0.0}, prev_offset{0.0, 0.0};
    int scale = 1;
    for (std::size_t k = 0; k < n; ++k) {
      const Matrix2Df img = source.read(k);
      for (const auto &p : planes) {
        std::vector<float> v;
        for (int y = p.py; y < H; y += 4 * p.stride)
          for (int x = p.px; x < W; x += 4 * p.stride) {
            const float u = img(y, x);
            if (std::isfinite(u)) v.push_back(u);
          }
        const std::size_t pi = static_cast<std::size_t>(p.py * 2 + p.px);
        const double med = median_inplace(v);
        level[k][pi] = static_cast<float>(med);
        for (auto &u : v) u = static_cast<float>(std::abs(u - med));
        frame_sigma[k][pi] = static_cast<float>(kMadToSigma * median_inplace(v));
      }
      if (cfg.coarse && k % coarse_stride == 0) {
        for (std::size_t pl = 0; pl < planes.size(); ++pl) {
          const auto &p = planes[pl];
          const std::size_t pi = static_cast<std::size_t>(p.py * 2 + p.px);
          const float s = frame_sigma[k][pi] > 0.0f ? frame_sigma[k][pi] : 1.0f;
          coarse_frames[pl].push_back(
              bin_plane(img, p, level[k][pi], static_cast<float>(-kCoarseClipLow * s),
                        static_cast<float>(kCoarseClipHigh * s)));
        }
        coarse_index.push_back(k);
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
        // A jump against the key frame is checked against the previous
        // frame: two bright objects can give the correlation a second peak
        // at their separation, which wins now and then and would stay in
        // every later offset. Neighbouring frames correlate best, so their
        // step decides; where both agree the jump is a real re-pointing.
        const double jx = offset[0] - prev_offset[0];
        const double jy = offset[1] - prev_offset[1];
        if (response >= kMinResponse && key.data != prev.data &&
            jx * jx + jy * jy > kJumpPx * kJumpPx) {
          double step_response = 0.0;
          const cv::Point2d step =
              cv::phaseCorrelate(prev, proxy, window, &step_response);
          if (step_response >= kMinResponse) {
            const std::array<double, 2> by_step{prev_offset[0] + scale * step.x,
                                                prev_offset[1] + scale * step.y};
            const double ex = by_step[0] - offset[0];
            const double ey = by_step[1] - offset[1];
            if (ex * ex + ey * ey > kJumpPx * kJumpPx) {
              offset = by_step;
              key = prev;
              key_offset = prev_offset;
            }
          }
        }
      }
      all_offsets.push_back(offset);
      prev = proxy;
      prev_offset = offset;
    }
  }

  // 2. The coarse pattern of the session, per parity plane: the scales above
  // smooth_px, which the temporal median alone cannot tell from the sky.
  std::vector<SensorPatternCoarse> coarse(planes.size());
  std::vector<std::vector<std::array<double, 2>>> coarse_offsets(planes.size());
  if (cfg.coarse) {
    for (std::size_t pl = 0; pl < planes.size(); ++pl) {
      const double cell = static_cast<double>(planes[pl].stride * kCoarseBin);
      for (const std::size_t k : coarse_index)
        coarse_offsets[pl].push_back(
            {all_offsets[k][0] / cell, all_offsets[k][1] / cell});
      coarse[pl] = sensor_pattern_coarse(coarse_frames[pl], coarse_offsets[pl]);
      coarse_frames[pl].clear();
      coarse_frames[pl].shrink_to_fit();
    }
  }

  bool any = false;
  for (const auto &[first, last] : segs) {
    SensorPatternSegment seg;
    seg.first = first;
    seg.last = last;
    const std::size_t N = last - first;

    const std::vector<std::array<double, 2>> offsets(
        all_offsets.begin() + static_cast<std::ptrdiff_t>(first),
        all_offsets.begin() + static_cast<std::ptrdiff_t>(last));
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

    // Per-pixel temporal median in row bands; the temporal scatter on a grid.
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
                r(y, x) - level[first + k][static_cast<std::size_t>(py * 2 + px)];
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

    // 3. With the coarse stage: the sky as the segment's median saw it (its
    // estimate at every position of the segment) leaves the median, so an
    // extended object no longer has to be masked as a whole, and the coarse
    // pattern is added to the small scales.
    Matrix2Df coarse_pattern;
    Matrix2Df median_as_measured;
    if (cfg.coarse) {
      median_as_measured = median;
      coarse_pattern = Matrix2Df::Zero(H, W);
      for (std::size_t pl = 0; pl < planes.size(); ++pl) {
        const auto &p = planes[pl];
        const auto &c = coarse[pl];
        if (c.sky.empty()) continue;
        std::vector<cv::Mat> stack;
        float sigma_sum = 0.0f;
        std::size_t sigma_n = 0;
        for (std::size_t ci = 0; ci < coarse_index.size(); ++ci) {
          const std::size_t k = coarse_index[ci];
          if (k < first || k >= last) continue;
          stack.push_back(shifted(c.sky, coarse_offsets[pl][ci][0], coarse_offsets[pl][ci][1]));
          sigma_sum += frame_sigma[k][static_cast<std::size_t>(p.py * 2 + p.px)];
          ++sigma_n;
        }
        if (stack.empty()) continue;
        cv::Mat sky_cells = stack_median(stack);
        // Where the segment never saw the sky (the border the motion swept
        // over) the model continues what is extended, not the stars next to
        // it: a star written on along the border would be taken out of a
        // median that does not hold it.
        {
          cv::Mat extended_only = without_compact_sources(sky_cells);
          for (int y = 0; y < sky_cells.rows; ++y)
            for (int x = 0; x < sky_cells.cols; ++x)
              if (!std::isfinite(sky_cells.ptr<float>(y)[x]))
                extended_only.ptr<float>(y)[x] = std::numeric_limits<float>::quiet_NaN();
          fill_nan_from_neighbours(extended_only);
          for (int y = 0; y < sky_cells.rows; ++y)
            for (int x = 0; x < sky_cells.cols; ++x)
              if (!std::isfinite(sky_cells.ptr<float>(y)[x]))
                sky_cells.ptr<float>(y)[x] = extended_only.ptr<float>(y)[x];
        }
        // The object is smooth at this scale; the mean of 3 x 3 cells keeps
        // the noise of the estimate out of the small scales.
        cv::Mat extended;
        cv::blur(sky_cells, extended, cv::Size(3, 3), cv::Point(-1, -1), cv::BORDER_REPLICATE);
        cv::Mat plane = extract_plane(median, p);
        cv::Mat sky_plane;
        cv::resize(extended, sky_plane,
                   cv::Size(sky_cells.cols * kCoarseBin, sky_cells.rows * kCoarseBin),
                   0, 0, cv::INTER_LINEAR);
        cv::copyMakeBorder(sky_plane, sky_plane, 0, plane.rows - sky_plane.rows, 0,
                           plane.cols - sky_plane.cols, cv::BORDER_REPLICATE);
        plane -= sky_plane;
        insert_plane(median, p, plane);

        // The coarse pattern on the plane grid: clipped, not taken where the
        // sky is bright (a star's wings do not cancel there), box mean of
        // smooth_px, the complement of the small scales below.
        const float frame_s = sigma_n > 0 ? sigma_sum / static_cast<float>(sigma_n) : 1.0f;
        cv::Mat bright = sky_cells > (3.0f * frame_s);
        cv::dilate(bright, bright, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
        bright |= ~c.valid;
        const auto [pm, ps] = robust_median_sigma(c.pattern, bright);
        cv::Mat clipped = c.pattern - static_cast<float>(pm);
        cv::min(clipped, 4.0 * ps, clipped);
        cv::max(clipped, -4.0 * ps, clipped);
        cv::Mat weight = cv::Mat::ones(clipped.size(), CV_32F);
        weight.setTo(0.0f, bright);
        clipped.setTo(0.0f, bright);
        cv::Mat num = cells_to_plane(clipped, plane.rows, plane.cols);
        cv::Mat den = cells_to_plane(weight, plane.rows, plane.cols);
        const int k = odd_kernel(cfg.smooth_px / p.stride, std::min(plane.rows, plane.cols));
        cv::blur(num, num, cv::Size(k, k), cv::Point(-1, -1), cv::BORDER_REFLECT);
        cv::blur(den, den, cv::Size(k, k), cv::Point(-1, -1), cv::BORDER_REFLECT);
        cv::Mat part(plane.rows, plane.cols, CV_32F);
        for (int y = 0; y < part.rows; ++y)
          for (int x = 0; x < part.cols; ++x) {
            const float d = den.ptr<float>(y)[x];
            part.ptr<float>(y)[x] = d > 0.5f ? num.ptr<float>(y)[x] / d : 0.0f;
          }
        insert_plane(coarse_pattern, p, part);
      }
      double sq = 0.0;
      for (Eigen::Index i = 0; i < coarse_pattern.size(); ++i)
        sq += static_cast<double>(coarse_pattern.data()[i]) * coarse_pattern.data()[i];
      seg.coarse_sigma = std::sqrt(sq / static_cast<double>(coarse_pattern.size()));
    }

    // 4. Small scales, masked; applied only when stronger than its own noise.
    auto pat = sensor_pattern_from_median(median, cfg, osc,
                                          cfg.coarse ? &median_as_measured : nullptr);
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
      if (cfg.coarse) seg.pattern += coarse_pattern;
      any = true;
    }
    result.segments.push_back(std::move(seg));
  }
  result.status = any ? "ok" : "none_applied";
  return result;
}

}  // namespace tile_compile::image
