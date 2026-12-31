#include "tile_compile/reconstruction/normalized_source_cache.hpp"
#include "runner_shared.hpp"
#include <stdexcept>
#include <cerrno>

#include "tile_compile/core/utils.hpp"
#include "tile_compile/astrometry/gaia_catalog.hpp"
#include "tile_compile/image/cfa_processing.hpp"
#include "tile_compile/io/fits_io.hpp"
#include "tile_compile/metrics/metrics.hpp"
#include "tile_compile/registration/global_registration.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <locale>
#include <optional>
#include <regex>
#include <opencv2/core/utility.hpp>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <unordered_map>

#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#include <fileapi.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tile_compile::runner {

namespace fs = std::filesystem;
namespace core = tile_compile::core;
namespace image = tile_compile::image;
namespace config = tile_compile::config;
namespace astrometry = tile_compile::astrometry;
namespace registration = tile_compile::registration;
namespace metrics = tile_compile::metrics;
namespace io = tile_compile::io;

namespace {

/// @brief Implements bge value stats to json.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
core::json bge_value_stats_to_json(const image::BGEValueStats &s) {
  return core::json{{"n", s.n},
                    {"min", s.min},
                    {"max", s.max},
                    {"median", s.median},
                    {"mean", s.mean},
                    {"std", s.std}};
}

/// @brief Implements unmap view.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void unmap_view(void *ptr, size_t bytes) {
  if (ptr == nullptr) {
    return;
  }
#ifdef _WIN32
  UnmapViewOfFile(ptr);
#else
  ::munmap(ptr, bytes);
#endif
}

/// @brief Implements sample average file bytes.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
size_t sample_average_file_bytes(const std::vector<fs::path> &paths,
                                 size_t max_samples) {
  if (paths.empty() || max_samples == 0) {
    return 0;
  }
  const size_t sample_count = std::min(max_samples, paths.size());
  const size_t stride = std::max<size_t>(1, paths.size() / sample_count);
  uint64_t total = 0;
  size_t used = 0;
  for (size_t i = 0; i < paths.size() && used < sample_count; i += stride) {
    std::error_code ec;
    const auto sz = fs::file_size(paths[i], ec);
    if (ec || sz <= 0) {
      continue;
    }
    total += static_cast<uint64_t>(sz);
    ++used;
  }
  if (used == 0 && !paths.empty()) {
    std::error_code ec;
    const auto sz = fs::file_size(paths.front(), ec);
    if (!ec && sz > 0) {
      return static_cast<size_t>(sz);
    }
  }
  return (used > 0) ? static_cast<size_t>(total / used) : 0;
}

/// @brief Implements cap workers for io profile.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int cap_workers_for_io_profile(size_t avg_frame_bytes, size_t task_count,
                               WorkerParallelProfile profile) {
  constexpr size_t MiB = 1024u * 1024u;

  int io_cap = std::numeric_limits<int>::max();
  if (profile == WorkerParallelProfile::IoHeavy) {
    if (avg_frame_bytes >= 96u * MiB) {
      io_cap = 2;
    } else if (avg_frame_bytes >= 64u * MiB) {
      io_cap = 3;
    } else if (avg_frame_bytes >= 32u * MiB) {
      io_cap = 4;
    } else if (avg_frame_bytes >= 16u * MiB) {
      io_cap = 6;
    }
  } else if (profile == WorkerParallelProfile::MixedIo) {
    if (avg_frame_bytes >= 96u * MiB) {
      io_cap = 3;
    } else if (avg_frame_bytes >= 64u * MiB) {
      io_cap = 4;
    } else if (avg_frame_bytes >= 32u * MiB) {
      io_cap = 6;
    } else if (avg_frame_bytes >= 16u * MiB) {
      io_cap = 8;
    }
  }

  if (task_count >= 1000) {
    io_cap = std::min(io_cap,
                      profile == WorkerParallelProfile::IoHeavy ? 4 : 6);
  } else if (task_count >= 400) {
    io_cap = std::min(io_cap,
                      profile == WorkerParallelProfile::IoHeavy ? 5 : 8);
  }
  return io_cap;
}

} // namespace

std::optional<double> estimate_astap_sensor_fov_deg(const io::FitsHeader &header,
                                                    int image_height) {
  if (image_height <= 0) {
    return std::nullopt;
  }

  std::optional<double> pixel_size_um = header.get_double("YPIXSZ");
  if (!pixel_size_um || !std::isfinite(*pixel_size_um) || *pixel_size_um <= 0.0) {
    pixel_size_um = header.get_double("XPIXSZ");
  }
  const std::optional<double> focal_len_mm = header.get_double("FOCALLEN");
  if (!pixel_size_um || !focal_len_mm ||
      !std::isfinite(*pixel_size_um) || !std::isfinite(*focal_len_mm) ||
      *pixel_size_um <= 0.0 || *focal_len_mm <= 0.0) {
    return std::nullopt;
  }

  const double sensor_height_mm =
      static_cast<double>(image_height) * (*pixel_size_um) * 1.0e-3;
  const double fov_rad =
      2.0 * std::atan(sensor_height_mm / (2.0 * (*focal_len_mm)));
  const double fov_deg = fov_rad * 180.0 / std::acos(-1.0);
  if (!std::isfinite(fov_deg) || fov_deg < 0.05 || fov_deg > 60.0) {
    return std::nullopt;
  }
  return fov_deg;
}

ScopedOpenCvThreadLimit::ScopedOpenCvThreadLimit(int outer_workers) noexcept {
#if defined(__APPLE__)
  // OpenCV's GCD backend does not support positive thread limits. More
  // importantly, cv::setNumThreads() is process-global and must never be
  // called concurrently by the application-level workers used on macOS.
  (void)outer_workers;
#else
  try {
    previous_threads_ = cv::getNumThreads();
    const unsigned int hardware_threads = std::thread::hardware_concurrency();
    const int available_threads =
        hardware_threads == 0 ? 1 : static_cast<int>(hardware_threads);
    const int target_threads =
        std::max(1, available_threads / std::max(1, outer_workers));
    if (target_threads != previous_threads_) {
      cv::setNumThreads(target_threads);
      changed_ = true;
    }
  } catch (...) {
    changed_ = false;
  }
#endif
}

ScopedOpenCvThreadLimit::~ScopedOpenCvThreadLimit() noexcept {
#if !defined(__APPLE__)
  if (!changed_) {
    return;
  }
  try {
    cv::setNumThreads(previous_threads_);
  } catch (...) {
  }
#endif
}

/// @brief Inverts affine warp.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool invert_affine_warp(const WarpMatrix &w, WarpMatrix &inv) {
  const float a = w(0, 0);
  const float b = w(0, 1);
  const float c = w(1, 0);
  const float d = w(1, 1);
  const float tx = w(0, 2);
  const float ty = w(1, 2);
  const float det = a * d - b * c;
  if (std::fabs(det) < 1.0e-12f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  inv(0, 0) = d * inv_det;
  inv(0, 1) = -b * inv_det;
  inv(1, 0) = -c * inv_det;
  inv(1, 1) = a * inv_det;
  inv(0, 2) = -(inv(0, 0) * tx + inv(0, 1) * ty);
  inv(1, 2) = -(inv(1, 0) * tx + inv(1, 1) * ty);
  return true;
}

namespace {

constexpr double kRadiansPerDegree = 0.017453292519943295769;

double normalized_ra_delta_deg(double ra_deg, double reference_ra_deg) {
  double delta = ra_deg - reference_ra_deg;
  while (delta > 180.0) delta -= 360.0;
  while (delta < -180.0) delta += 360.0;
  return delta;
}

bool project_tan_arcsec(double ra_deg, double dec_deg, double center_ra_deg,
                        double center_dec_deg, double &xi_arcsec,
                        double &eta_arcsec) {
  const double ra = (center_ra_deg + normalized_ra_delta_deg(ra_deg, center_ra_deg)) *
                    kRadiansPerDegree;
  const double dec = dec_deg * kRadiansPerDegree;
  const double ra0 = center_ra_deg * kRadiansPerDegree;
  const double dec0 = center_dec_deg * kRadiansPerDegree;
  const double cos_delta_ra = std::cos(ra - ra0);
  const double denominator = std::sin(dec) * std::sin(dec0) +
                             std::cos(dec) * std::cos(dec0) * cos_delta_ra;
  if (!std::isfinite(denominator) || denominator <= 1.0e-9) {
    return false;
  }
  const double xi = std::cos(dec) * std::sin(ra - ra0) / denominator;
  const double eta = (std::sin(dec) * std::cos(dec0) -
                      std::cos(dec) * std::sin(dec0) * cos_delta_ra) / denominator;
  xi_arcsec = xi / kRadiansPerDegree * 3600.0;
  eta_arcsec = eta / kRadiansPerDegree * 3600.0;
  return std::isfinite(xi_arcsec) && std::isfinite(eta_arcsec);
}

int count_catalog_inliers(const std::vector<registration::StarPoint> &image_stars,
                          const std::vector<registration::StarPoint> &catalog_stars,
                          const WarpMatrix &image_to_catalog,
                          float max_residual_px) {
  const float max_residual_sq = max_residual_px * max_residual_px;
  int inliers = 0;
  for (const auto &image_star : image_stars) {
    const float x = image_to_catalog(0, 0) * image_star.x +
                    image_to_catalog(0, 1) * image_star.y +
                    image_to_catalog(0, 2);
    const float y = image_to_catalog(1, 0) * image_star.x +
                    image_to_catalog(1, 1) * image_star.y +
                    image_to_catalog(1, 2);
    float best_sq = std::numeric_limits<float>::infinity();
    for (const auto &catalog_star : catalog_stars) {
      const float dx = x - catalog_star.x;
      const float dy = y - catalog_star.y;
      best_sq = std::min(best_sq, dx * dx + dy * dy);
    }
    if (best_sq <= max_residual_sq) {
      ++inliers;
    }
  }
  return inliers;
}

bool refine_similarity_transform(const std::vector<registration::StarPoint> &image_stars,
                                 const std::vector<registration::StarPoint> &catalog_stars,
                                 WarpMatrix &image_to_catalog,
                                 float max_residual_px) {
  struct Pair {
    float x, y, u, v;
  };
  std::vector<Pair> pairs;
  const float max_residual_sq = max_residual_px * max_residual_px;
  for (const auto &image_star : image_stars) {
    const float x = image_to_catalog(0, 0) * image_star.x +
                    image_to_catalog(0, 1) * image_star.y +
                    image_to_catalog(0, 2);
    const float y = image_to_catalog(1, 0) * image_star.x +
                    image_to_catalog(1, 1) * image_star.y +
                    image_to_catalog(1, 2);
    const registration::StarPoint *nearest = nullptr;
    float best_sq = max_residual_sq;
    for (const auto &catalog_star : catalog_stars) {
      const float dx = x - catalog_star.x;
      const float dy = y - catalog_star.y;
      const float residual_sq = dx * dx + dy * dy;
      if (residual_sq <= best_sq) {
        best_sq = residual_sq;
        nearest = &catalog_star;
      }
    }
    if (nearest) pairs.push_back({image_star.x, image_star.y, nearest->x, nearest->y});
  }
  if (pairs.size() < 12) return false;

  double mean_x = 0.0, mean_y = 0.0, mean_u = 0.0, mean_v = 0.0;
  for (const auto &pair : pairs) {
    mean_x += pair.x;
    mean_y += pair.y;
    mean_u += pair.u;
    mean_v += pair.v;
  }
  const double count = static_cast<double>(pairs.size());
  mean_x /= count;
  mean_y /= count;
  mean_u /= count;
  mean_v /= count;

  double denominator = 0.0, a_numerator = 0.0, b_numerator = 0.0;
  for (const auto &pair : pairs) {
    const double dx = pair.x - mean_x;
    const double dy = pair.y - mean_y;
    const double du = pair.u - mean_u;
    const double dv = pair.v - mean_v;
    denominator += dx * dx + dy * dy;
    a_numerator += dx * du + dy * dv;
    b_numerator += dx * dv - dy * du;
  }
  if (!std::isfinite(denominator) || denominator <= 1.0e-6) return false;
  const double a = a_numerator / denominator;
  const double b = b_numerator / denominator;
  if (!std::isfinite(a) || !std::isfinite(b) || std::hypot(a, b) < 0.8 ||
      std::hypot(a, b) > 1.2) {
    return false;
  }
  image_to_catalog(0, 0) = static_cast<float>(a);
  image_to_catalog(0, 1) = static_cast<float>(-b);
  image_to_catalog(1, 0) = static_cast<float>(b);
  image_to_catalog(1, 1) = static_cast<float>(a);
  image_to_catalog(0, 2) = static_cast<float>(mean_u - a * mean_x + b * mean_y);
  image_to_catalog(1, 2) = static_cast<float>(mean_v - b * mean_x - a * mean_y);
  return true;
}

bool pair_vote_similarity_match(const std::vector<registration::StarPoint> &image_stars,
                                const std::vector<registration::StarPoint> &catalog_stars,
                                WarpMatrix &best_transform, int &best_inliers) {
  struct StarPair {
    int first = 0;
    int second = 0;
    float distance = 0.0f;
  };
  struct Vote {
    int count = 0;
    double a = 0.0, b = 0.0, tx = 0.0, ty = 0.0;
  };
  constexpr int kCandidateStars = 160;
  constexpr float kMinPairDistance = 80.0f;
  constexpr float kMinScale = 0.85f;
  constexpr float kMaxScale = 1.15f;
  constexpr float kAngleBinRad = 0.5f * static_cast<float>(kRadiansPerDegree);
  constexpr float kTranslationBinPx = 24.0f;

  const int image_count = std::min(kCandidateStars, static_cast<int>(image_stars.size()));
  const int catalog_count = std::min(kCandidateStars, static_cast<int>(catalog_stars.size()));
  if (image_count < 16 || catalog_count < 16) return false;
  auto build_pairs = [](const std::vector<registration::StarPoint> &stars, int count) {
    std::vector<StarPair> pairs;
    pairs.reserve(static_cast<size_t>(count * (count - 1) / 2));
    for (int first = 0; first < count; ++first) {
      for (int second = first + 1; second < count; ++second) {
        const float dx = stars[second].x - stars[first].x;
        const float dy = stars[second].y - stars[first].y;
        const float distance = std::hypot(dx, dy);
        if (distance >= kMinPairDistance) pairs.push_back({first, second, distance});
      }
    }
    return pairs;
  };
  const auto image_pairs = build_pairs(image_stars, image_count);
  auto catalog_pairs = build_pairs(catalog_stars, catalog_count);
  if (image_pairs.empty() || catalog_pairs.empty()) return false;
  std::sort(catalog_pairs.begin(), catalog_pairs.end(),
            [](const StarPair &lhs, const StarPair &rhs) { return lhs.distance < rhs.distance; });

  std::unordered_map<uint64_t, Vote> votes;
  votes.reserve(image_pairs.size() * 4);
  auto add_vote = [&](const registration::StarPoint &image_first,
                      const registration::StarPoint &image_second,
                      const registration::StarPoint &catalog_first,
                      const registration::StarPoint &catalog_second) {
    const float image_dx = image_second.x - image_first.x;
    const float image_dy = image_second.y - image_first.y;
    const float catalog_dx = catalog_second.x - catalog_first.x;
    const float catalog_dy = catalog_second.y - catalog_first.y;
    const float image_distance = std::hypot(image_dx, image_dy);
    const float catalog_distance = std::hypot(catalog_dx, catalog_dy);
    const float scale = catalog_distance / image_distance;
    if (scale < kMinScale || scale > kMaxScale) return;
    const float angle = std::atan2(catalog_dy, catalog_dx) -
                        std::atan2(image_dy, image_dx);
    const float a = scale * std::cos(angle);
    const float b = scale * std::sin(angle);
    const float tx = catalog_first.x - a * image_first.x + b * image_first.y;
    const float ty = catalog_first.y - b * image_first.x - a * image_first.y;
    const int angle_bin = static_cast<int>(std::lround(angle / kAngleBinRad));
    const int tx_bin = static_cast<int>(std::lround(tx / kTranslationBinPx));
    const int ty_bin = static_cast<int>(std::lround(ty / kTranslationBinPx));
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(angle_bin + 32768) & 0xffffU) << 32U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(tx_bin + 32768) & 0xffffU) << 16U) |
        static_cast<uint64_t>(static_cast<uint32_t>(ty_bin + 32768) & 0xffffU);
    auto &vote = votes[key];
    ++vote.count;
    vote.a += a;
    vote.b += b;
    vote.tx += tx;
    vote.ty += ty;
  };

  for (const auto &image_pair : image_pairs) {
    const float lower_distance = image_pair.distance * kMinScale;
    const float upper_distance = image_pair.distance * kMaxScale;
    const auto begin = std::lower_bound(
        catalog_pairs.begin(), catalog_pairs.end(), lower_distance,
        [](const StarPair &pair, float distance) { return pair.distance < distance; });
    const auto end = std::upper_bound(
        begin, catalog_pairs.end(), upper_distance,
        [](float distance, const StarPair &pair) { return distance < pair.distance; });
    for (auto it = begin; it != end; ++it) {
      add_vote(image_stars[image_pair.first], image_stars[image_pair.second],
               catalog_stars[it->first], catalog_stars[it->second]);
      add_vote(image_stars[image_pair.first], image_stars[image_pair.second],
               catalog_stars[it->second], catalog_stars[it->first]);
    }
  }
  std::vector<Vote> ranked_votes;
  ranked_votes.reserve(votes.size());
  for (const auto &[key, vote] : votes) {
    (void)key;
    if (vote.count >= 3) ranked_votes.push_back(vote);
  }
  std::sort(ranked_votes.begin(), ranked_votes.end(),
            [](const Vote &lhs, const Vote &rhs) { return lhs.count > rhs.count; });

  best_inliers = 0;
  const size_t attempts = std::min<size_t>(24, ranked_votes.size());
  for (size_t index = 0; index < attempts; ++index) {
    const auto &vote = ranked_votes[index];
    const double count = static_cast<double>(vote.count);
    WarpMatrix candidate;
    candidate << static_cast<float>(vote.a / count), static_cast<float>(-vote.b / count),
        static_cast<float>(vote.tx / count), static_cast<float>(vote.b / count),
        static_cast<float>(vote.a / count), static_cast<float>(vote.ty / count);
    if (!refine_similarity_transform(image_stars, catalog_stars, candidate, 14.0f)) continue;
    refine_similarity_transform(image_stars, catalog_stars, candidate, 6.0f);
    const int inliers = count_catalog_inliers(image_stars, catalog_stars, candidate, 4.0f);
    if (inliers > best_inliers) {
      best_inliers = inliers;
      best_transform = candidate;
    }
  }
  return best_inliers >= 16;
}

bool wcs_from_catalog_transform(const WarpMatrix &image_to_catalog,
                                double center_ra_deg, double center_dec_deg,
                                double nominal_scale_arcsec,
                                bool reflected_catalog, int width, int height,
                                astrometry::WCS &wcs) {
  const double a = image_to_catalog(0, 0);
  const double b = image_to_catalog(0, 1);
  const double c = image_to_catalog(1, 0);
  const double d = image_to_catalog(1, 1);
  const double determinant = a * d - b * c;
  if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-10) {
    return false;
  }

  const double center_x = 0.5 * static_cast<double>(width - 1);
  const double center_y = 0.5 * static_cast<double>(height - 1);
  const double du = center_x - image_to_catalog(0, 2);
  const double dv = center_y - image_to_catalog(1, 2);
  const double reference_x = (d * du - b * dv) / determinant;
  const double reference_y = (-c * du + a * dv) / determinant;
  const double scale_deg = nominal_scale_arcsec / 3600.0;
  const double eta_sign = reflected_catalog ? 1.0 : -1.0;

  wcs.crpix1 = reference_x + 1.0;
  wcs.crpix2 = reference_y + 1.0;
  wcs.crval1 = center_ra_deg;
  wcs.crval2 = center_dec_deg;
  wcs.cd1_1 = scale_deg * a;
  wcs.cd1_2 = scale_deg * b;
  wcs.cd2_1 = eta_sign * scale_deg * c;
  wcs.cd2_2 = eta_sign * scale_deg * d;
  wcs.naxis1 = width;
  wcs.naxis2 = height;
  return wcs.valid() && std::isfinite(wcs.pixel_scale_arcsec()) &&
         wcs.pixel_scale_arcsec() > 0.1 && wcs.pixel_scale_arcsec() < 30.0;
}

} // namespace

LocalGaiaPlateSolveResult solve_with_local_gaia_catalog(const io::RGBImage &rgb) {
  LocalGaiaPlateSolveResult out;
  const int width = rgb.width > 0 ? rgb.width : static_cast<int>(rgb.R.cols());
  const int height = rgb.height > 0 ? rgb.height : static_cast<int>(rgb.R.rows());
  if (width <= 32 || height <= 32 || rgb.R.rows() != height || rgb.R.cols() != width ||
      rgb.G.rows() != height || rgb.G.cols() != width ||
      rgb.B.rows() != height || rgb.B.cols() != width) {
    out.error_message = "invalid_rgb_dimensions";
    return out;
  }

  auto ra_opt = rgb.header.get_double("RA");
  const auto dec_opt = rgb.header.get_double("DEC");
  const auto focal_opt = rgb.header.get_double("FOCALLEN");
  auto pixel_size_opt = rgb.header.get_double("XPIXSZ");
  if (!pixel_size_opt) pixel_size_opt = rgb.header.get_double("YPIXSZ");
  if (!ra_opt || !dec_opt || !focal_opt || !pixel_size_opt ||
      !std::isfinite(*ra_opt) || !std::isfinite(*dec_opt) ||
      !std::isfinite(*focal_opt) || !std::isfinite(*pixel_size_opt) ||
      *focal_opt <= 0.0 || *pixel_size_opt <= 0.0) {
    out.error_message = "missing_pointing_or_optics_metadata";
    return out;
  }

  double center_ra_deg = *ra_opt;
  if (center_ra_deg >= 0.0 && center_ra_deg <= 24.0) {
    center_ra_deg *= 15.0;
  }
  if (center_ra_deg < 0.0 || center_ra_deg >= 360.0 || *dec_opt < -90.0 ||
      *dec_opt > 90.0) {
    out.error_message = "invalid_pointing_metadata";
    return out;
  }
  const double nominal_scale_arcsec = 206.26480624709636 * *pixel_size_opt / *focal_opt;
  if (!std::isfinite(nominal_scale_arcsec) || nominal_scale_arcsec < 0.1 ||
      nominal_scale_arcsec > 30.0) {
    out.error_message = "invalid_optical_scale";
    return out;
  }

  const std::string catalog_dir = astrometry::default_siril_gaia_catalog_dir();
  if (!astrometry::is_siril_gaia_catalog_available(catalog_dir)) {
    out.error_message = "local_gaia_catalog_unavailable";
    return out;
  }

  Matrix2Df luma = (rgb.R + rgb.G + rgb.B) / 3.0f;
  auto image_stars = registration::detect_stars_simple(luma, 2000, true);
  out.image_stars = static_cast<int>(image_stars.size());
  if (image_stars.size() < 24) {
    out.error_message = "too_few_image_stars";
    return out;
  }

  const double diagonal_radius_deg = 0.5 * std::hypot(width, height) *
                                     nominal_scale_arcsec / 3600.0 + 0.5;
  auto gaia_stars = astrometry::siril_gaia_cone_search(
      catalog_dir, center_ra_deg, *dec_opt, diagonal_radius_deg, 12.5);
  std::sort(gaia_stars.begin(), gaia_stars.end(),
            [](const astrometry::GaiaStar &lhs, const astrometry::GaiaStar &rhs) {
              return lhs.mag < rhs.mag;
            });
  if (gaia_stars.size() > 2000) gaia_stars.resize(2000);
  out.catalog_stars = static_cast<int>(gaia_stars.size());
  if (gaia_stars.size() < 24) {
    out.error_message = "too_few_local_gaia_stars";
    return out;
  }

  const float center_x = 0.5f * static_cast<float>(width - 1);
  const float center_y = 0.5f * static_cast<float>(height - 1);
  for (const bool reflected : {false, true}) {
    std::vector<registration::StarPoint> catalog_points;
    catalog_points.reserve(gaia_stars.size());
    for (const auto &gaia_star : gaia_stars) {
      double xi_arcsec = 0.0;
      double eta_arcsec = 0.0;
      if (!project_tan_arcsec(gaia_star.ra, gaia_star.dec, center_ra_deg, *dec_opt,
                              xi_arcsec, eta_arcsec)) {
        continue;
      }
      const float x = center_x + static_cast<float>(xi_arcsec / nominal_scale_arcsec);
      const float y_north_down = center_y -
                                 static_cast<float>(eta_arcsec / nominal_scale_arcsec);
      const float y = reflected ? static_cast<float>(height - 1) - y_north_down
                                : y_north_down;
      if (x < -0.25f * width || x > 1.25f * width || y < -0.25f * height ||
          y > 1.25f * height) {
        continue;
      }
      catalog_points.push_back({x, y, -gaia_star.mag});
    }
    if (catalog_points.size() < 24) continue;

    const auto registration_result = registration::triangle_star_matching(
        luma, luma, true, 2000, 8, 4.0f, "similarity", true,
        static_cast<float>(std::hypot(width, height)), &image_stars, &catalog_points);
    WarpMatrix image_to_catalog;
    int inliers = 0;
    if (registration_result.success &&
        invert_affine_warp(registration_result.warp, image_to_catalog)) {
      inliers = count_catalog_inliers(image_stars, catalog_points,
                                      image_to_catalog, 5.0f);
    }
    // The generic triangle matcher deliberately limits itself to the 60
    // brightest stars.  A stacked wide-field image can order detections and
    // Gaia magnitudes differently, so independently vote for a similarity
    // transform from pair distances across 160 stars before giving up.
    WarpMatrix pair_vote_transform;
    int pair_vote_inliers = 0;
    if (pair_vote_similarity_match(image_stars, catalog_points,
                                   pair_vote_transform, pair_vote_inliers) &&
        pair_vote_inliers > inliers) {
      image_to_catalog = pair_vote_transform;
      inliers = pair_vote_inliers;
    }
    if (inliers < 16 || inliers <= out.inlier_stars) continue;

    astrometry::WCS candidate_wcs;
    if (!wcs_from_catalog_transform(image_to_catalog, center_ra_deg, *dec_opt,
                                    nominal_scale_arcsec, reflected, width, height,
                                    candidate_wcs)) {
      continue;
    }
    out.success = true;
    out.wcs = candidate_wcs;
    out.inlier_stars = inliers;
    out.reflected_solution = reflected;
    out.error_message.clear();
  }

  if (!out.success) {
    out.error_message = "local_gaia_match_failed";
  }
  return out;
}

bool write_wcs_sidecar(const astrometry::WCS &wcs, const fs::path &path) {
  if (!wcs.valid()) return false;
  std::ofstream out(path, std::ios::trunc);
  if (!out.is_open()) return false;
  out.imbue(std::locale::classic());
  out << std::setprecision(15)
      << "NAXIS1  = " << wcs.naxis1 << '\n'
      << "NAXIS2  = " << wcs.naxis2 << '\n'
      << "CRPIX1  = " << wcs.crpix1 << '\n'
      << "CRPIX2  = " << wcs.crpix2 << '\n'
      << "CRVAL1  = " << wcs.crval1 << '\n'
      << "CRVAL2  = " << wcs.crval2 << '\n'
      << "CD1_1   = " << wcs.cd1_1 << '\n'
      << "CD1_2   = " << wcs.cd1_2 << '\n'
      << "CD2_1   = " << wcs.cd2_1 << '\n'
      << "CD2_2   = " << wcs.cd2_2 << '\n'
      << "CTYPE1  = 'RA---TAN'" << '\n'
      << "CTYPE2  = 'DEC--TAN'" << '\n'
      << "CUNIT1  = 'deg'" << '\n'
      << "CUNIT2  = 'deg'" << '\n'
      << "EQUINOX = 2000.0" << '\n';
  return out.good();
}

/// @brief Computes warps bounds.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
WarpBounds compute_warps_bounds(int width, int height,
                                const std::vector<WarpMatrix> &warps) {
  WarpBounds b;
  if (width <= 0 || height <= 0 || warps.empty()) {
    b.max_x = std::max(0, width);
    b.max_y = std::max(0, height);
    return b;
  }

  const float corners_x[4] = {0.0f, static_cast<float>(width), 0.0f,
                               static_cast<float>(width)};
  const float corners_y[4] = {0.0f, 0.0f, static_cast<float>(height),
                               static_cast<float>(height)};

  bool init = false;
  float min_xf = 0.0f;
  float min_yf = 0.0f;
  float max_xf = 0.0f;
  float max_yf = 0.0f;
  for (const auto &w : warps) {
    WarpMatrix fwd;
    if (!invert_affine_warp(w, fwd)) {
      continue;
    }
    for (int i = 0; i < 4; ++i) {
      const float x = corners_x[i];
      const float y = corners_y[i];
      const float tx = fwd(0, 0) * x + fwd(0, 1) * y + fwd(0, 2);
      const float ty = fwd(1, 0) * x + fwd(1, 1) * y + fwd(1, 2);
      if (!init) {
        min_xf = max_xf = tx;
        min_yf = max_yf = ty;
        init = true;
      } else {
        min_xf = std::min(min_xf, tx);
        min_yf = std::min(min_yf, ty);
        max_xf = std::max(max_xf, tx);
        max_yf = std::max(max_yf, ty);
      }
    }
  }

  if (!init) {
    std::cout << "[compute_warps_bounds] WARNING: all " << warps.size()
              << " warp(s) are singular — falling back to identity canvas "
              << width << "x" << height << std::endl;
    b.max_x = std::max(0, width);
    b.max_y = std::max(0, height);
    return b;
  }

  b.min_x = static_cast<int>(std::floor(min_xf));
  b.min_y = static_cast<int>(std::floor(min_yf));
  b.max_x = static_cast<int>(std::ceil(max_xf));
  b.max_y = static_cast<int>(std::ceil(max_yf));
  return b;
}

/// @brief Resolves pcc auto fwhm px.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
double resolve_pcc_auto_fwhm_px(const Matrix2Df &R, const Matrix2Df &G,
                                const Matrix2Df &B,
                                bool have_fallback_fwhm,
                                double fallback_fwhm_px,
                                std::string *source_out) {
  auto try_channel = [&](const Matrix2Df &img, const char *label) -> double {
    const double f = static_cast<double>(metrics::measure_fwhm_from_image(img));
    if (std::isfinite(f) && f > 0.0) {
      if (source_out != nullptr) {
        *source_out = label;
      }
      return f;
    }
    return 0.0;
  };

  if (const double f = try_channel(G, "current_rgb.G"); f > 0.0) {
    return f;
  }
  if (const double f = try_channel(R, "current_rgb.R"); f > 0.0) {
    return f;
  }
  if (const double f = try_channel(B, "current_rgb.B"); f > 0.0) {
    return f;
  }
  if (have_fallback_fwhm && std::isfinite(fallback_fwhm_px) &&
      fallback_fwhm_px > 0.0) {
    if (source_out != nullptr) {
      *source_out = "tile_grid.seeing_fwhm_median";
    }
    return fallback_fwhm_px;
  }
  if (source_out != nullptr) {
    *source_out = "fallback_F=0";
  }
  return 0.0;
}

/// @brief Formats bytes.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
std::string format_bytes(uint64_t bytes) {
  static const char *kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  double value = static_cast<double>(bytes);
  size_t unit = 0;
  while (value >= 1024.0 && unit + 1 < (sizeof(kUnits) / sizeof(kUnits[0]))) {
    value /= 1024.0;
    ++unit;
  }
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(unit == 0 ? 0 : 2) << value << " "
      << kUnits[unit];
  return oss.str();
}

/// @brief Estimates total file bytes.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
uint64_t estimate_total_file_bytes(const std::vector<fs::path> &paths) {
  uint64_t total = 0;
  for (const auto &p : paths) {
    std::error_code ec;
    const auto sz = fs::file_size(p, ec);
    if (ec) {
      continue;
    }
    if (sz > 0 &&
        total <= std::numeric_limits<uint64_t>::max() -
                     static_cast<uint64_t>(sz)) {
      total += static_cast<uint64_t>(sz);
    } else {
      total = std::numeric_limits<uint64_t>::max();
      break;
    }
  }
  return total;
}

/// @brief Computes adaptive worker count.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int compute_adaptive_worker_count(
    const config::Config &cfg, size_t task_count,
    const std::vector<std::filesystem::path> &frames,
    WorkerParallelProfile profile) {
  int workers = cfg.runtime_limits.parallel_workers;
  if (workers < 1) {
    workers = 1;
  }
  const int cpu_cores = static_cast<int>(std::thread::hardware_concurrency());
  if (cpu_cores > 0) {
    workers = std::min(workers, cpu_cores);
  }
  if (task_count > 0) {
    workers =
        std::min(workers, static_cast<int>(std::max<size_t>(1, task_count)));
  }
  workers = std::max(1, workers);
  if (workers <= 1 || frames.empty()) {
    return workers;
  }

  const size_t avg_frame_bytes = sample_average_file_bytes(frames, 24);
  if (avg_frame_bytes == 0) {
    return workers;
  }

  const int io_cap =
      cap_workers_for_io_profile(avg_frame_bytes, task_count, profile);
  if (io_cap <= 0 || io_cap == std::numeric_limits<int>::max()) {
    return workers;
  }
  return std::max(1, std::min(workers, io_cap));
}

FrameSubBatchPlan compute_memory_capped_frame_sub_batch(
    size_t frame_count,
    size_t pixels_per_worker,
    int channels,
    int requested_workers,
    int memory_budget_mb) {
  FrameSubBatchPlan plan;
  plan.frame_sub_batch_size = frame_count;
  plan.effective_workers = std::max(1, requested_workers);
  plan.memory_budget_bytes =
      static_cast<uint64_t>(std::max(1, memory_budget_mb)) * 1024ull * 1024ull;
  plan.bytes_per_frame_per_worker =
      static_cast<uint64_t>(pixels_per_worker) *
      static_cast<uint64_t>(std::max(1, channels)) * sizeof(float);

  if (frame_count == 0 || pixels_per_worker == 0 ||
      plan.bytes_per_frame_per_worker == 0) {
    plan.frame_sub_batch_size = 0;
    return plan;
  }

  const uint64_t denominator =
      plan.bytes_per_frame_per_worker *
      static_cast<uint64_t>(std::max(1, plan.effective_workers));
  if (denominator == 0) return plan;

  const size_t total_frame_budget =
      static_cast<size_t>((plan.memory_budget_bytes * 8ull / 10ull) / denominator);
  if (total_frame_budget < 1) {
    plan.effective_workers = 1;
    plan.frame_sub_batch_size = frame_count;
    plan.budget_too_small_for_requested_workers = true;
    return plan;
  }

  if (total_frame_budget < frame_count) {
    plan.frame_sub_batch_size = total_frame_budget;
    plan.sub_batch_limited = true;
  }
  return plan;
}

/// @brief Implements message indicates disk full.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool message_indicates_disk_full(const std::string &message) {
  const std::string m = core::to_lower(message);
  return (m.find("no space left on device") != std::string::npos) ||
         (m.find("disk full") != std::string::npos) ||
         (m.find("not enough space") != std::string::npos) ||
         (m.find("enospc") != std::string::npos);
}

/// @brief Loads canvas mask fits.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool load_canvas_mask_fits(const fs::path &mask_path, int rows, int cols,
                           std::vector<uint8_t> &out_mask,
                           std::string &error_out) {
  if (rows <= 0 || cols <= 0) {
    error_out = "invalid target image size for canvas mask";
    return false;
  }
  if (!fs::exists(mask_path)) {
    error_out = "missing canvas mask: " + mask_path.string();
    return false;
  }
  try {
    const auto mask_img = tile_compile::io::read_fits_pixels_float(mask_path);
    if (mask_img.rows() != rows || mask_img.cols() != cols) {
      error_out = "canvas mask size mismatch: got " +
                  std::to_string(mask_img.cols()) + "x" +
                  std::to_string(mask_img.rows()) + ", expected " +
                  std::to_string(cols) + "x" + std::to_string(rows);
      return false;
    }

    out_mask.assign(static_cast<size_t>(rows * cols), static_cast<uint8_t>(0));
    int valid_count = 0;
    for (int y = 0; y < rows; ++y) {
      for (int x = 0; x < cols; ++x) {
        if (mask_img(y, x) > 0.5f) {
          out_mask[static_cast<size_t>(y * cols + x)] = 1;
          ++valid_count;
        }
      }
    }
    if (valid_count <= 0) {
      error_out = "canvas mask contains zero valid pixels";
      return false;
    }
    return true;
  } catch (const std::exception &e) {
    error_out = std::string("cannot read canvas mask: ") + e.what();
    return false;
  }
}

/// @brief Loads canvas mask for rgb.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool load_canvas_mask_for_rgb(const fs::path &mask_path, const Matrix2Df &R,
                              const Matrix2Df &G, const Matrix2Df &B,
                              std::vector<uint8_t> &out_mask, int &rows_out,
                              int &cols_out, std::string &error_out) {
  rows_out = 0;
  cols_out = 0;
  if (R.rows() <= 0 || R.cols() <= 0 || R.rows() != G.rows() ||
      R.rows() != B.rows() || R.cols() != G.cols() || R.cols() != B.cols()) {
    error_out = "invalid RGB dimensions";
    return false;
  }
  rows_out = R.rows();
  cols_out = R.cols();
  return load_canvas_mask_fits(mask_path, rows_out, cols_out, out_mask,
                               error_out);
}

/// @brief Converts image bge config.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
image::HyperMetricStretchConfig to_image_hms_config(
    const config::HyperMetricStretchConfig &src) {
  // image::HyperMetricStretchConfig is an alias of the config struct.
  return src;
}

image::BGEConfig to_image_bge_config(const config::BGEConfig &src) {
  image::BGEConfig dst;
  static_cast<config::BGEConfig &>(dst) = src;
  // config::BGEConfig has no `enabled` field of its own (method == "none"
  // is the sole on/off switch); image::BGEConfig still has a real,
  // load-bearing `enabled` gate used deep in the BGE algorithm itself
  // (background_extraction.cpp), so derive it here.
  dst.enabled = (src.method != "none");
  return dst;
}

void apply_autobge_exclusion_polygons(
    const config::BGEConfig &src, int rows, int cols,
    image::BGEConfig &dst) {
  dst.sampling_valid_mask.clear();
  dst.sampling_mask_rows = 0;
  dst.sampling_mask_cols = 0;
  if (rows <= 0 || cols <= 0 || src.autobge.exclusion_polygons.empty())
    return;
  dst.sampling_valid_mask.assign(static_cast<size_t>(rows * cols), 1u);
  dst.sampling_mask_rows = rows;
  dst.sampling_mask_cols = cols;
  for (const auto &polygon : src.autobge.exclusion_polygons) {
    if (polygon.size() < 3) continue;
    for (int y = 0; y < rows; ++y) {
      const float py = (static_cast<float>(y) + 0.5f) / static_cast<float>(rows);
      for (int x = 0; x < cols; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) / static_cast<float>(cols);
        bool inside = false;
        for (size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
          const float xi = polygon[i][0], yi = polygon[i][1];
          const float xj = polygon[j][0], yj = polygon[j][1];
          if (((yi > py) != (yj > py)) &&
              px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-20f) + xi)
            inside = !inside;
        }
        if (inside)
          dst.sampling_valid_mask[static_cast<size_t>(y * cols + x)] = 0u;
      }
    }
  }
}

/// @brief Converts astrometry pcc config.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
astrometry::PCCConfig to_astrometry_pcc_config(const config::PCCConfig &src) {
  astrometry::PCCConfig dst;
  dst.aperture_radius_px = src.aperture_radius_px;
  dst.annulus_inner_px = src.annulus_inner_px;
  dst.annulus_outer_px = src.annulus_outer_px;
  dst.mag_limit = src.mag_limit;
  dst.mag_bright_limit = src.mag_bright_limit;
  dst.min_stars = src.min_stars;
  dst.sigma_clip = src.sigma_clip;
  dst.background_model = src.background_model;
  dst.max_condition_number = src.max_condition_number;
  dst.max_residual_rms = src.max_residual_rms;
  dst.radii_mode = src.radii_mode;
  dst.aperture_fwhm_mult = src.aperture_fwhm_mult;
  dst.annulus_inner_fwhm_mult = src.annulus_inner_fwhm_mult;
  dst.annulus_outer_fwhm_mult = src.annulus_outer_fwhm_mult;
  dst.min_aperture_px = src.min_aperture_px;
  dst.apply_attenuation = false;  // the fit is diagonal; no config key
  dst.chroma_strength = src.chroma_strength;
  dst.k_max = src.k_max;
  dst.background_neutralization_mode = src.background_neutralization_mode;
  dst.highlight_protection = src.highlight_protection;
  dst.highlight_knee = src.highlight_knee;
  dst.highlight_color = src.highlight_color;
  dst.saturation_rule = src.saturation_rule;
  dst.saturation_white_fraction = src.saturation_white_fraction;
  return dst;
}

core::json pcc_saturation_json(const astrometry::PCCConfig &config,
                               const astrometry::SaturationGuard &guard,
                               const astrometry::PccWhiteLevel *white) {
  core::json out = {
      {"rule", guard.rule},
      {"rule_requested", config.saturation_rule},
      {"fallback_reason", guard.fallback_reason},
      {"threshold", guard.threshold},
      {"stars_rejected", guard.stars_rejected}};
  if (guard.rule == "white_level") {
    out["white_fraction"] = config.saturation_white_fraction;
    out["white_level"] = config.saturation_white_level;
  }
  if (white) {
    out["evidence"] = {{"raw_max", white->raw_max},
                       {"clip_evidence", white->clip_evidence},
                       {"raw_frames", white->raw_frames},
                       {"dark_level", white->dark_level},
                       {"dark_source", white->dark_source},
                       {"sensor_white_level", white->level},
                       {"low_frame_fraction", white->low_frame_fraction}};
  }
  return out;
}

/// @brief Builds registration proxy.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
Matrix2Df build_registration_proxy(const Matrix2Df &img, ColorMode detected_mode,
                                   const std::string &detected_bayer_str) {
  if (img.size() <= 0) {
    return Matrix2Df();
  }
  return (detected_mode == ColorMode::OSC)
             ? image::cfa_green_proxy_downsample2x2(img, detected_bayer_str)
             : core::downsample2x2_mean(img);
}

/// @brief Implements bge diag to json.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
core::json bge_diag_to_json(const image::BGEDiagnostics &diag,
                            bool requested,
                            bool have_tile_data,
                            bool metrics_tiles_match) {
  auto bge_profile_to_json = [](const image::BGEProfileTiming &profile) {
    return core::json{
        {"total_seconds", profile.total_seconds},
        {"modeled_prepass_seconds", profile.modeled_prepass_seconds},
        {"autotune_total_seconds", profile.autotune_total_seconds},
        {"autotune_prep_seconds", profile.autotune_prep_seconds},
        {"autotune_eval_seconds", profile.autotune_eval_seconds},
        {"autotune_eval_model_select_seconds",
         profile.autotune_eval_model_select_seconds},
        {"autotune_eval_surface_sample_seconds",
         profile.autotune_eval_surface_sample_seconds},
        {"autotune_eval_metric_seconds", profile.autotune_eval_metric_seconds},
        {"tile_sampling_seconds", profile.tile_sampling_seconds},
        {"coarse_grid_seconds", profile.coarse_grid_seconds},
        {"final_fit_total_seconds", profile.final_fit_total_seconds},
        {"final_fit_select_seconds", profile.final_fit_select_seconds},
        {"final_fit_render_seconds", profile.final_fit_render_seconds},
        {"apply_correction_seconds", profile.apply_correction_seconds},
        {"guard_seconds", profile.guard_seconds},
        {"autotune_prep_builds", profile.autotune_prep_builds},
        {"autotune_candidate_jobs", profile.autotune_candidate_jobs},
    };
  };

  core::json out;
  out["requested"] = requested;
  out["attempted"] = diag.attempted;
  out["success"] = diag.success;
  out["failure_reason"] = diag.failure_reason;
  out["guard_override"] = diag.guard_override;
  out["have_tile_data"] = have_tile_data;
  out["metrics_tiles_match"] = metrics_tiles_match;
  out["image_width"] = diag.image_width;
  out["image_height"] = diag.image_height;
  out["grid_spacing"] = diag.grid_spacing;
  out["bge_method"] = diag.bge_method;
  out["auto_detect"] = {
      {"gradient_strength", diag.auto_gradient_strength},
      {"gradient_threshold", diag.auto_gradient_threshold},
      {"sky_median", diag.auto_sky_median},
      {"sky_sigma", diag.auto_sky_sigma},
      {"extended_source_threshold", diag.auto_extended_source_threshold},
      {"extended_source_blocks", diag.auto_extended_source_blocks},
      {"extended_source_excluded_fraction",
       diag.auto_extended_source_excluded_fraction},
  };
  out["method"] = diag.method;
  out["robust_loss"] = diag.robust_loss;
  out["insufficient_cell_strategy"] = diag.insufficient_cell_strategy;
  out["timings"] = bge_profile_to_json(diag.profile);
  out["autotune"] = {
      {"enabled", diag.autotune_enabled},
      {"strategy", diag.autotune_strategy},
      {"max_evals", diag.autotune_max_evals},
      {"evals_performed", diag.autotune_evals},
      {"fallback_used", diag.autotune_fallback_used},
      {"best",
       {
           {"fit_method", diag.autotune_selected_fit_method},
           {"sample_estimator", diag.autotune_selected_sample_estimator},
           {"sample_quantile", diag.autotune_selected_sample_quantile},
           {"structure_thresh_percentile",
            diag.autotune_selected_structure_thresh_percentile},
           {"rbf_mu_factor", diag.autotune_selected_rbf_mu_factor},
           {"objective", diag.autotune_best_objective},
           {"objective_raw", diag.autotune_best_objective_raw},
           {"objective_normalized", diag.autotune_best_objective_normalized},
           {"cv_rms", diag.autotune_best_cv_rms},
           {"flatness", diag.autotune_best_flatness},
           {"roughness", diag.autotune_best_roughness},
       }},
      // Backward-compatible flat aliases
      {"evals", diag.autotune_evals},
      {"best_objective", diag.autotune_best_objective},
      {"best_objective_raw", diag.autotune_best_objective_raw},
      {"best_objective_normalized", diag.autotune_best_objective_normalized},
      {"best_cv_rms", diag.autotune_best_cv_rms},
      {"best_flatness", diag.autotune_best_flatness},
      {"best_roughness", diag.autotune_best_roughness},
      {"selected_fit_method", diag.autotune_selected_fit_method},
      {"selected_sample_estimator", diag.autotune_selected_sample_estimator},
      {"selected_sample_quantile", diag.autotune_selected_sample_quantile},
      {"selected_structure_thresh_percentile",
       diag.autotune_selected_structure_thresh_percentile},
      {"selected_rbf_mu_factor", diag.autotune_selected_rbf_mu_factor},
  };
  out["safety_fallback"] = {
      {"triggered", diag.safety_fallback_triggered},
      {"method", diag.safety_fallback_method},
      {"reason", diag.safety_fallback_reason},
  };
  out["channels"] = core::json::array();

  int channels_applied = 0;
  int channels_fit_success = 0;
  int tile_samples_valid_total = 0;
  int tile_samples_total_total = 0;
  int grid_cells_valid_total = 0;

  for (const auto &ch : diag.channels) {
    if (ch.applied)
      ++channels_applied;
    if (ch.fit_success)
      ++channels_fit_success;
    tile_samples_valid_total += ch.tile_samples_valid;
    tile_samples_total_total += ch.tile_samples_total;
    grid_cells_valid_total += ch.grid_cells_valid;

    core::json ch_json;
    ch_json["channel"] = ch.channel_name;
    ch_json["applied"] = ch.applied;
    ch_json["fit_success"] = ch.fit_success;
    ch_json["autotune"] = {
        {"enabled", ch.autotune_enabled},
        {"evals_performed", ch.autotune_evals},
        {"fallback_used", ch.autotune_fallback_used},
        {"selected_fit_method", ch.autotune_selected_fit_method},
        {"selected_sample_estimator", ch.autotune_selected_sample_estimator},
        {"selected_grid_spacing", ch.autotune_selected_grid_spacing},
        {"best",
         {
             {"fit_method", ch.autotune_selected_fit_method},
             {"sample_estimator", ch.autotune_selected_sample_estimator},
             {"sample_quantile", ch.autotune_selected_sample_quantile},
             {"structure_thresh_percentile",
              ch.autotune_selected_structure_thresh_percentile},
             {"rbf_mu_factor", ch.autotune_selected_rbf_mu_factor},
             {"objective", ch.autotune_best_objective},
             {"objective_raw", ch.autotune_best_objective_raw},
             {"objective_normalized", ch.autotune_best_objective_normalized},
             {"cv_rms", ch.autotune_best_cv_rms},
             {"flatness", ch.autotune_best_flatness},
             {"roughness", ch.autotune_best_roughness},
         }},
    };
    ch_json["tile_samples_total"] = ch.tile_samples_total;
    ch_json["tile_samples_valid"] = ch.tile_samples_valid;
    ch_json["grid_cells_valid"] = ch.grid_cells_valid;
    ch_json["fit_rms_residual"] = ch.fit_rms_residual;
    ch_json["mean_shift"] = ch.mean_shift;
    ch_json["guard_flat_pre"] = ch.guard_flat_pre;
    ch_json["guard_flat_post"] = ch.guard_flat_post;
    ch_json["guard_slope_pre"] = ch.guard_slope_pre;
    ch_json["guard_slope_post"] = ch.guard_slope_post;
    ch_json["guard_rejected"] = ch.guard_rejected;
    ch_json["guard_reason"] = ch.guard_reason;
    ch_json["timings"] = bge_profile_to_json(ch.profile);
    ch_json["input_stats"] = bge_value_stats_to_json(ch.input_stats);
    ch_json["output_stats"] = bge_value_stats_to_json(ch.output_stats);
    ch_json["model_stats"] = bge_value_stats_to_json(ch.model_stats);
    ch_json["sample_bg_stats"] = bge_value_stats_to_json(ch.sample_bg_stats);
    ch_json["sample_weight_stats"] = bge_value_stats_to_json(ch.sample_weight_stats);
    ch_json["residual_stats"] = bge_value_stats_to_json(ch.residual_stats);
    ch_json["sample_bg_values"] = ch.sample_bg_values;
    ch_json["sample_weight_values"] = ch.sample_weight_values;
    ch_json["residual_values"] = ch.residual_values;
    ch_json["grid_cells"] = core::json::array();
    for (const auto &gc : ch.grid_cells) {
      ch_json["grid_cells"].push_back({
          {"cell_x", gc.cell_x},
          {"cell_y", gc.cell_y},
          {"center_x", gc.center_x},
          {"center_y", gc.center_y},
          {"bg_value", gc.bg_value},
          {"weight", gc.weight},
          {"n_samples", gc.n_samples},
          {"valid", gc.valid},
      });
    }

    out["channels"].push_back(std::move(ch_json));
  }

  out["summary"] = {
      {"channels_total", static_cast<int>(diag.channels.size())},
      {"channels_applied", channels_applied},
      {"channels_fit_success", channels_fit_success},
      {"tile_samples_total", tile_samples_total_total},
      {"tile_samples_valid", tile_samples_valid_total},
      {"grid_cells_valid", grid_cells_valid_total},
  };
  return out;
}

/// @brief Queries pcc catalog stars.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
PCCCatalogQueryResult query_pcc_catalog_stars(const astrometry::WCS &wcs,
                                              const config::PCCConfig &cfg,
                                              std::ostream &log_stream,
                                              const std::string &log_prefix) {
  PCCCatalogQueryResult out;
  const double search_r = wcs.search_radius_deg();

  auto try_siril = [&]() -> bool {
    std::string cat_dir = cfg.siril_catalog_dir;
    if (cat_dir.empty() || !astrometry::is_siril_gaia_catalog_available(cat_dir)) {
      cat_dir = astrometry::default_siril_gaia_catalog_dir();
    }
    if (!astrometry::is_siril_gaia_catalog_available(cat_dir)) {
      return false;
    }
    log_stream << log_prefix << " Querying Siril Gaia catalog at RA="
               << wcs.crval1 << " Dec=" << wcs.crval2
               << " r=" << search_r << " deg" << std::endl;
    out.stars = astrometry::siril_gaia_cone_search(
        cat_dir, wcs.crval1, wcs.crval2, search_r, cfg.mag_limit);
    if (!out.stars.empty()) {
      out.used_source = "siril";
      return true;
    }
    return false;
  };

  auto try_vizier_gaia = [&]() -> bool {
    log_stream << log_prefix << " Querying VizieR Gaia DR3 at RA="
               << wcs.crval1 << " Dec=" << wcs.crval2
               << " r=" << search_r << " deg" << std::endl;
    out.stars = astrometry::vizier_gaia_cone_search(
        wcs.crval1, wcs.crval2, search_r, cfg.mag_limit);
    if (!out.stars.empty()) {
      out.used_source = "vizier_gaia";
      return true;
    }
    return false;
  };

  auto try_vizier_apass = [&]() -> bool {
    log_stream << log_prefix << " Querying VizieR APASS DR9 at RA="
               << wcs.crval1 << " Dec=" << wcs.crval2
               << " r=" << search_r << " deg" << std::endl;
    out.stars = astrometry::vizier_apass_cone_search(
        wcs.crval1, wcs.crval2, search_r, cfg.mag_limit);
    if (!out.stars.empty()) {
      out.used_source = "vizier_apass";
      return true;
    }
    return false;
  };

  if (cfg.source == "siril") {
    try_siril();
  } else if (cfg.source == "vizier_gaia") {
    try_vizier_gaia();
  } else if (cfg.source == "vizier_apass") {
    try_vizier_apass();
  } else {
    if (!try_siril()) {
      log_stream << log_prefix
                 << " Siril catalog not available, trying VizieR Gaia..."
                 << std::endl;
      if (!try_vizier_gaia()) {
        log_stream << log_prefix
                   << " VizieR Gaia failed, trying VizieR APASS..."
                   << std::endl;
        try_vizier_apass();
      }
    }
  }

  log_stream << log_prefix << " Found " << out.stars.size() << " catalog stars"
             << " (source: " << (out.used_source.empty() ? "none" : out.used_source)
             << ")" << std::endl;
  return out;
}

/// @brief Implements TeeBuf.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
TeeBuf::TeeBuf(std::streambuf *a, std::streambuf *b) : a_(a), b_(b) {}

/// @brief Implements overflow.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int TeeBuf::overflow(int c) {
  if (c == EOF)
    return EOF;
  const char ch = static_cast<char>(c);
  if (a_ && std::streambuf::traits_type::eq_int_type(a_->sputc(ch), std::streambuf::traits_type::eof()))
    a_ = nullptr;
  if (b_ && std::streambuf::traits_type::eq_int_type(b_->sputc(ch), std::streambuf::traits_type::eof()))
    return EOF;
  return std::streambuf::traits_type::to_int_type(ch);
}

/// @brief Implements sync.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int TeeBuf::sync() {
  if (a_ && a_->pubsync() != 0)
    a_ = nullptr;
  return b_ && b_->pubsync() != 0 ? -1 : 0;
}

DiskCacheFrameStore::DiskCacheFrameStore() = default;

/// @brief Implements DiskCacheFrameStore.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
DiskCacheFrameStore::DiskCacheFrameStore(const fs::path &cache_dir,
                                         size_t n_frames, int rows, int cols,
                                         bool attach_existing)
    : cache_dir_(cache_dir), rows_(rows), cols_(cols),
      frame_bytes_(static_cast<size_t>(rows) * static_cast<size_t>(cols) *
                   sizeof(float)),
      has_data_(n_frames, static_cast<uint8_t>(0)),
      mapped_views_(n_frames, nullptr), preserve_files_(attach_existing) {
  fs::create_directories(cache_dir_);
  if (attach_existing) {
    for (size_t fi = 0; fi < n_frames; ++fi) {
      std::error_code ec;
      const auto p = frame_path(fi);
      if (fs::is_regular_file(p, ec) && !ec &&
          fs::file_size(p, ec) == frame_bytes_ && !ec)
        has_data_[fi] = 1u;
    }
  }
}

/// @brief Implements ~DiskCacheFrameStore.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
DiskCacheFrameStore::~DiskCacheFrameStore() { cleanup(); }

/// @brief Implements DiskCacheFrameStore.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
DiskCacheFrameStore::DiskCacheFrameStore(DiskCacheFrameStore &&o) noexcept
    : cache_dir_(std::move(o.cache_dir_)), rows_(o.rows_), cols_(o.cols_),
      frame_bytes_(o.frame_bytes_), has_data_(std::move(o.has_data_)),
      mapped_views_(std::move(o.mapped_views_)) {
  preserve_files_ = o.preserve_files_;
  o.rows_ = 0;
  o.cols_ = 0;
  o.frame_bytes_ = 0;
  o.cache_dir_.clear();
  o.has_data_.clear();
  o.mapped_views_.clear();
  o.preserve_files_ = false;
}

DiskCacheFrameStore &DiskCacheFrameStore::operator=(DiskCacheFrameStore &&o) noexcept {
  if (this != &o) {
    cleanup();
    cache_dir_ = std::move(o.cache_dir_);
    rows_ = o.rows_;
    cols_ = o.cols_;
    frame_bytes_ = o.frame_bytes_;
    has_data_ = std::move(o.has_data_);
    mapped_views_ = std::move(o.mapped_views_);
    preserve_files_ = o.preserve_files_;
    o.rows_ = 0;
    o.cols_ = 0;
    o.frame_bytes_ = 0;
    o.cache_dir_.clear();
    o.has_data_.clear();
    o.mapped_views_.clear();
    o.preserve_files_ = false;
  }
  return *this;
}

/// @brief Implements store.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void DiskCacheFrameStore::store(size_t fi, const Matrix2Df &frame) {
  if (fi >= has_data_.size()) {
    return;
  }
  if (frame.rows() != rows_ || frame.cols() != cols_) {
    std::cout << "[DiskCache] Frame " << fi << " size mismatch: got " 
              << frame.rows() << "x" << frame.cols() << ", expected " 
              << rows_ << "x" << cols_ << std::endl;
    has_data_[fi] = static_cast<uint8_t>(0);
    return;
  }
  // Drop a stale mapping before rewriting the file.
  invalidate_mapping(fi);
  fs::path p = frame_path(fi);
#ifdef _WIN32
  // A failed write (disk full, I/O error) is an error of the run, not a
  // missing frame: losing frames silently would change the stack.
  auto fail = [&](const std::string &why) {
    has_data_[fi] = static_cast<uint8_t>(0);
    std::error_code ec;
    fs::remove(p, ec);
    throw std::runtime_error("DISK_CACHE_WRITE_FAILED: frame " + std::to_string(fi) +
                             " (" + p.string() + "): " + why);
  };
  HANDLE hFile = CreateFileW(p.c_str(), GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  if (hFile == INVALID_HANDLE_VALUE) fail("cannot create file");
  size_t total = 0;
  const char *src = reinterpret_cast<const char *>(frame.data());
  bool ok = true;
  while (total < frame_bytes_) {
    const DWORD chunk = static_cast<DWORD>(std::min<size_t>(frame_bytes_ - total, 1u << 30));
    DWORD written = 0;
    if (!WriteFile(hFile, src + total, chunk, &written, NULL) || written == 0) { ok = false; break; }
    total += written;
  }
  CloseHandle(hFile);
  if (!ok) fail("write failed");
  has_data_[fi] = static_cast<uint8_t>(1);
#else
  auto fail = [&](int err) {
    has_data_[fi] = static_cast<uint8_t>(0);
    std::error_code ec;
    fs::remove(p, ec);
    throw std::runtime_error("DISK_CACHE_WRITE_FAILED: frame " + std::to_string(fi) +
                             " (" + p.string() + "): " + std::strerror(err));
  };
  int fd;
  do {
    fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) fail(errno);
  size_t written = 0;
  const char *src = reinterpret_cast<const char *>(frame.data());
  while (written < frame_bytes_) {
    ssize_t n = ::write(fd, src + written, frame_bytes_ - written);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      const int err = n < 0 ? errno : ENOSPC;
      ::close(fd);
      fail(err);
    }
    written += static_cast<size_t>(n);
  }
  if (::close(fd) != 0 && errno != EINTR) fail(errno);
  has_data_[fi] = static_cast<uint8_t>(1);
#endif
}

/// @brief Implements load.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
Matrix2Df DiskCacheFrameStore::load(size_t fi) const {
  const float *src = mapped_frame_ptr(fi);
  if (src == nullptr)
    return Matrix2Df();
  Matrix2Df out(rows_, cols_);
  std::memcpy(out.data(), src, frame_bytes_);
  return out;
}

/// @brief Implements frame data.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
const float *DiskCacheFrameStore::frame_data(size_t fi) const {
  return mapped_frame_ptr(fi);
}

/// @brief Implements mapped frame ptr.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
const float *DiskCacheFrameStore::mapped_frame_ptr(size_t fi) const {
  if (fi >= has_data_.size() || has_data_[fi] == 0) {
    return nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(mapped_mutex_);
    if (fi < mapped_views_.size() && mapped_views_[fi] != nullptr) {
      return static_cast<const float *>(mapped_views_[fi]);
    }
  }

  fs::path p = frame_path(fi);
  void *new_view = nullptr;
#ifdef _WIN32
  HANDLE hFile = CreateFileW(p.c_str(), GENERIC_READ, 0, NULL, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, NULL);
  if (hFile == INVALID_HANDLE_VALUE) {
    return nullptr;
  }
  HANDLE hMapping = CreateFileMappingW(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
  if (!hMapping) {
    CloseHandle(hFile);
    return nullptr;
  }
  new_view = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, frame_bytes_);
  CloseHandle(hMapping);
  CloseHandle(hFile);
  if (!new_view) {
    return nullptr;
  }
#else
  int fd = ::open(p.c_str(), O_RDONLY);
  if (fd < 0) {
    return nullptr;
  }
  new_view = ::mmap(nullptr, frame_bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (new_view == MAP_FAILED) {
    return nullptr;
  }
#endif

  void *existing_view = nullptr;
  {
    std::lock_guard<std::mutex> lock(mapped_mutex_);
    if (fi >= mapped_views_.size()) {
      unmap_view(new_view, frame_bytes_);
      return nullptr;
    }
    if (mapped_views_[fi] == nullptr) {
      mapped_views_[fi] = new_view;
      return static_cast<const float *>(new_view);
    }
    existing_view = mapped_views_[fi];
  }

  // Another worker installed the mapping first.
  unmap_view(new_view, frame_bytes_);
  return static_cast<const float *>(existing_view);
}

/// @brief Implements invalidate mapping.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void DiskCacheFrameStore::invalidate_mapping(size_t fi) const {
  void *view = nullptr;
  {
    std::lock_guard<std::mutex> lock(mapped_mutex_);
    if (fi >= mapped_views_.size()) {
      return;
    }
    view = mapped_views_[fi];
    mapped_views_[fi] = nullptr;
  }
  unmap_view(view, frame_bytes_);
}

/// @brief Implements clear mappings.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void DiskCacheFrameStore::clear_mappings() const {
  std::vector<void *> views;
  {
    std::lock_guard<std::mutex> lock(mapped_mutex_);
    views.swap(mapped_views_);
    mapped_views_.assign(has_data_.size(), nullptr);
  }
  for (void *view : views) {
    unmap_view(view, frame_bytes_);
  }
}

/// @brief Implements has data.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool DiskCacheFrameStore::has_data(size_t fi) const {
  return fi < has_data_.size() && has_data_[fi] != 0;
}

/// @brief Implements size.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
size_t DiskCacheFrameStore::size() const { return has_data_.size(); }

/// @brief Implements rows.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int DiskCacheFrameStore::rows() const { return rows_; }

/// @brief Implements cols.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int DiskCacheFrameStore::cols() const { return cols_; }

/// @brief Implements cleanup.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void DiskCacheFrameStore::cleanup() {
  clear_mappings();
  if (!preserve_files_ && !cache_dir_.empty() && fs::exists(cache_dir_)) {
    std::error_code ec;
    fs::remove_all(cache_dir_, ec);
  }
  has_data_.clear();
  mapped_views_.clear();
  cache_dir_.clear();
  rows_ = 0;
  cols_ = 0;
  frame_bytes_ = 0;
}

void DiskCacheFrameStore::set_preserve_files(bool preserve) {
  preserve_files_ = preserve;
}

/// @brief Implements frame path.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
fs::path DiskCacheFrameStore::frame_path(size_t fi) const {
  return cache_dir_ / (std::to_string(fi) + ".raw");
}

RunnerFrameCache::RunnerFrameCache() = default;

/// @brief Implements RunnerFrameCache.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
RunnerFrameCache::RunnerFrameCache(const fs::path &cache_dir, size_t n_frames,
                                   int rows, int cols)
    : normalized_cache_dir_(cache_dir), normalized_frames_(cache_dir, n_frames, rows, cols),
      has_registration_proxy_(n_frames, static_cast<uint8_t>(0)),
      registration_proxies_(n_frames) {}

/// @brief Implements store normalized.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void RunnerFrameCache::release_registration_proxies() {
  std::lock_guard<std::mutex> lock(proxy_mutex_);
  std::vector<Matrix2Df>().swap(registration_proxies_);
  std::vector<uint8_t>().swap(has_registration_proxy_);
}

void RunnerFrameCache::seal_normalized_cache(const registration::RegistrationSamplingPlan &plan) {
  if (plan.source_width != cols() || plan.source_height != rows() || plan.frames.size() != size())
    throw std::runtime_error("NORMALIZED_CACHE_PLAN_MISMATCH");
  for (const auto &f : plan.frames)
    if (f.source_index >= size() || !has_normalized(f.source_index))
      throw std::runtime_error("NORMALIZED_CACHE_INCOMPLETE");
  normalized_frames_.clear_mappings();
  reconstruction::publish_normalized_source_manifest(normalized_cache_dir_, plan);
  normalized_frames_.set_preserve_files(true);
  normalized_cache_sealed_ = true;
  release_registration_proxies();
}

void RunnerFrameCache::store_normalized(size_t fi, const Matrix2Df &frame) {
  if (normalized_cache_sealed_) throw std::runtime_error("NORMALIZED_CACHE_IS_SEALED");
  normalized_frames_.store(fi, frame);
}

/// @brief Loads normalized.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
Matrix2Df RunnerFrameCache::load_normalized(size_t fi) const {
  return normalized_frames_.load(fi);
}

void RunnerFrameCache::release_normalized_mapping(size_t fi) const {
  normalized_frames_.invalidate_mapping(fi);
}

/// @brief Implements try load normalized.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool RunnerFrameCache::try_load_normalized(size_t fi, Matrix2Df &out) const {
  if (!has_normalized(fi)) {
    return false;
  }
  out = load_normalized(fi);
  return true;
}

/// @brief Implements has normalized.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool RunnerFrameCache::has_normalized(size_t fi) const {
  return normalized_frames_.has_data(fi);
}

/// @brief Implements store registration proxy.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void RunnerFrameCache::store_registration_proxy(size_t fi,
                                                const Matrix2Df &proxy) {
  std::lock_guard<std::mutex> lock(proxy_mutex_);
  if (fi >= has_registration_proxy_.size()) {
    return;
  }
  registration_proxies_[fi] = proxy;
  has_registration_proxy_[fi] = static_cast<uint8_t>(proxy.size() > 0 ? 1 : 0);
}

/// @brief Implements try load registration proxy.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
bool RunnerFrameCache::try_load_registration_proxy(size_t fi,
                                                   Matrix2Df &out) const {
  std::lock_guard<std::mutex> lock(proxy_mutex_);
  if (fi >= has_registration_proxy_.size() || has_registration_proxy_[fi] == 0) {
    return false;
  }
  out = registration_proxies_[fi];
  return out.size() > 0;
}

/// @brief Implements size.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
size_t RunnerFrameCache::size() const { return normalized_frames_.size(); }

/// @brief Implements rows.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int RunnerFrameCache::rows() const { return normalized_frames_.rows(); }

/// @brief Implements cols.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
int RunnerFrameCache::cols() const { return normalized_frames_.cols(); }

/// @brief Implements cleanup.
/// @details Part of shared runner utilities for caching, masking, catalog lookup, canvas geometry, and output diagnostics; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void RunnerFrameCache::cleanup() {
  normalized_frames_.cleanup();
  std::lock_guard<std::mutex> lock(proxy_mutex_);
  has_registration_proxy_.clear();
  registration_proxies_.clear();
}

int default_parallel_workers(size_t items, int requested_workers) {
  const unsigned hw = std::thread::hardware_concurrency();
  const int hardware_limit = hw == 0 ? 4 : static_cast<int>(std::max(1u, hw / 2u));
  const int requested = requested_workers > 0 ? requested_workers : hardware_limit;
  const int limit = std::min(hardware_limit, requested);
  return std::max(1, std::min<int>(limit, static_cast<int>(std::max<size_t>(1, items))));
}

/// @brief Wrap a command for execution via std::system (cmd /c "..." on Windows).
std::string system_cmd(const std::string &cmd) {
#ifdef _WIN32
  return "cmd /c \"" + cmd + "\"";
#else
  return cmd;
#endif
}

/// @brief Platform-aware shell quoting for external commands.
std::string shell_quote(const std::string &s) {
#ifdef _WIN32
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
#else
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('\'');
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out.push_back(c);
  }
  out.push_back('\'');
  return out;
#endif
}


bool run_path_preflight(const std::string &run_id, const config::Config &cfg,
                        const fs::path &project_root,
                        const config::PathCheckScope &scope,
                        const fs::path &run_dir, core::EventEmitter &emitter,
                        std::ostream &log, bool write_artifact) {
  return emit_path_preflight(
      run_id, config::check_config_paths(cfg, project_root, scope),
      write_artifact ? run_dir / "artifacts" / "path_check.json" : fs::path(),
      emitter, log);
}

bool emit_path_preflight(const std::string &run_id,
                         const std::vector<config::PathIssue> &issues,
                         const fs::path &artifact_path,
                         core::EventEmitter &emitter, std::ostream &log) {
  if (issues.empty()) return true;
  const core::json issues_json = config::path_issues_to_json(issues);
  if (!artifact_path.empty()) {
    try {
      core::write_text(artifact_path, core::json{{"issues", issues_json}}.dump(2));
    } catch (const std::exception &) {
      // The events below still carry every finding.
    }
  }
  std::string blocking_msg;
  for (const auto &issue : issues) {
    emitter.warning(run_id, "Config path " + issue.key + ": " + issue.message, log);
    if (issue.blocking) {
      if (!blocking_msg.empty()) blocking_msg += "; ";
      blocking_msg += issue.key + ": " + issue.message;
    }
  }
  if (blocking_msg.empty()) return true;
  const std::string message =
      "missing config path(s) needed by this run: " + blocking_msg;
  emitter.run_end(run_id, false, "error", log,
                  {{"message", message}, {"path_issues", issues_json}});
  std::cerr << "Error: " << message << std::endl;
  return false;
}

std::vector<fs::path> discover_calibration_frames(const fs::path &dir,
                                                  const std::string &pattern) {
  auto frames = core::discover_frames(dir, pattern);
  frames.erase(
      std::remove_if(frames.begin(), frames.end(),
                     [](const fs::path &p) { return !io::is_fits_image_path(p); }),
      frames.end());
  return frames;  // discover_frames sorts and lists each file once
}

bool average_calibration_frames(const std::vector<fs::path> &paths,
                                int expected_rows, int expected_cols,
                                Matrix2Df &out, std::string &error_out) {
  if (paths.empty()) {
    error_out = "no calibration frames found";
    return false;
  }
  const size_t n = static_cast<size_t>(std::max(0, expected_rows)) *
                   static_cast<size_t>(std::max(0, expected_cols));
  std::vector<double> sum(n, 0.0);
  std::vector<std::uint32_t> count(n, 0);
  for (const auto &path : paths) {
    Matrix2Df img;
    try {
      img = io::read_fits_pixels_float(path);
    } catch (const std::exception &e) {
      error_out = "failed to read calibration frame '" + path.string() +
                  "': " + e.what();
      return false;
    }
    if (img.rows() != expected_rows || img.cols() != expected_cols) {
      error_out = "calibration frame dimension mismatch for '" + path.string() +
                  "': expected " + std::to_string(expected_cols) + "x" +
                  std::to_string(expected_rows) + ", got " +
                  std::to_string(img.cols()) + "x" + std::to_string(img.rows());
      return false;
    }
    const float *data = img.data();
    for (size_t i = 0; i < n; ++i) {
      if (std::isfinite(data[i])) {
        sum[i] += static_cast<double>(data[i]);
        ++count[i];
      }
    }
  }
  out.resize(expected_rows, expected_cols);
  float *dst = out.data();
  for (size_t i = 0; i < n; ++i)
    dst[i] = count[i] > 0
                 ? static_cast<float>(sum[i] / static_cast<double>(count[i]))
                 : 0.0f;
  return true;
}

std::optional<double> header_exposure_seconds(const io::FitsHeader &header) {
  for (const char *key : {"EXPTIME", "EXPOSURE", "EXPOSURETIME",
                           "EXPOSURE_TIME", "EXP_TIME", "DURATION", "EXPOS"}) {
    if (auto value = header.get_double(key);
        value && std::isfinite(*value) && *value > 0.0)
      return value;
    if (auto value = header.get_int(key); value && *value > 0)
      return static_cast<double>(*value);
    if (auto value = header.get_string(key)) {
      const auto first = value->find_first_not_of(" \t");
      if (first == std::string::npos) continue;
      const std::string text =
          value->substr(first, value->find_last_not_of(" \t") - first + 1);
      char *end = nullptr;
      errno = 0;
      const double d = std::strtod(text.c_str(), &end);
      if (errno == 0 && end != text.c_str() && *end == '\0' &&
          std::isfinite(d) && d > 0.0)
        return d;
    }
  }
  return std::nullopt;
}

namespace {

// The web backend pre-claims a run directory before launching `reconstruct`:
// it writes the immutable config snapshot plus the run-start claim/provenance
// artifacts, then points --config at that snapshot. A run directory containing
// only those pre-start files is still fresh; any other entry means a prior run
// or foreign content already occupies it.
bool run_dir_contains_only_backend_claim(const fs::path &run_dir) {
  std::error_code ec;
  if (!fs::is_directory(run_dir, ec) || ec) return false;
  static const std::unordered_set<std::string> kAllowedTopLevel = {
      "config.yaml", ".config.yaml.pending", "artifacts",
      ".run_start_config_claim.lock"};
  static const std::unordered_set<std::string> kAllowedArtifacts = {
      "run_start_config_claim.json", ".run_start_config_claim.json.pending",
      "pi_run_provenance.json", "config_revisions"};
  for (const auto &entry : fs::directory_iterator(run_dir, ec)) {
    const std::string name = entry.path().filename().string();
    if (!kAllowedTopLevel.count(name)) return false;
    if (name != "artifacts") continue;
    std::error_code art_ec;
    for (const auto &artifact :
         fs::directory_iterator(entry.path(), art_ec)) {
      if (!kAllowedArtifacts.count(artifact.path().filename().string()))
        return false;
    }
    if (art_ec) return false;
  }
  return !ec;
}

bool is_queue_part(const std::string &part) {
  if (part.empty() || part == "." || part == "..") return false;
  return std::all_of(part.begin(), part.end(), [](unsigned char c) {
    return (c < 128 && std::isalnum(c)) || c == '.' || c == '_' || c == '-';
  });
}

/// Whether `queue` is new, or holds nothing that says it is a run itself: a run would take the queue's runs with it
/// when it is deleted. A link may lead anywhere.
bool is_free_for_queue(const fs::path &queue) {
  std::error_code ec;
  const auto status = fs::symlink_status(queue, ec);
  if (status.type() == fs::file_type::not_found) return true;
  if (status.type() != fs::file_type::directory) return false;
  for (const auto &entry : fs::directory_iterator(queue)) {
    const std::string name = entry.path().filename().string();
    if (entry.is_symlink()) return false;
    if (name == "logs" || name == "outputs" || name == "cache") return false;
    if (name == "artifacts") {
      for (const auto &artifact : fs::directory_iterator(entry.path()))
        if (artifact.path().filename() != "config_revisions") return false;
    } else if (!entry.is_directory() && name != "config.yaml") {
      return false;
    }
  }
  return true;
}

} // namespace

bool is_valid_run_id(const std::string &run_id) {
  const auto slash = run_id.find('/');
  if (slash != std::string::npos)
    return is_queue_part(run_id.substr(0, slash)) && is_queue_part(run_id.substr(slash + 1));
  return !run_id.empty() && run_id != "." && run_id != ".." &&
         std::filesystem::path(run_id).filename() == run_id;
}

std::string create_run_directory(const std::filesystem::path &runs, const std::string &run_id,
                                 const std::filesystem::path &run_dir) {
  namespace fs = std::filesystem;
  if (!is_valid_run_id(run_id)) return "FORWARD_RUN_INVALID_ID";
  fs::create_directories(runs);
  if (run_id.find('/') != std::string::npos) {
    const fs::path queue = run_dir.parent_path();
    if (!is_free_for_queue(queue)) return "FORWARD_RUN_REQUIRES_FRESH_DIRECTORY";
    fs::create_directories(queue);
  }
  if (!fs::create_directory(run_dir) && !run_dir_contains_only_backend_claim(run_dir))
    return "FORWARD_RUN_REQUIRES_FRESH_DIRECTORY";
  return "";
}

std::string run_id_of_directory(const std::filesystem::path &run_dir) {
  std::filesystem::path dir = std::filesystem::absolute(run_dir).lexically_normal();
  // "runs/run_001/" has an empty filename().
  if (dir.filename().empty()) dir = dir.parent_path();
  const std::string name = dir.filename().string();
  const std::string nested = dir.parent_path().filename().string() + "/" + name;
  std::ifstream log(dir / "logs" / "run_events.jsonl");
  for (std::string line; std::getline(log, line);) {
    const auto event = nlohmann::json::parse(line, nullptr, false);
    if (!event.is_object() || !event.contains("run_id") || !event["run_id"].is_string()) continue;
    return event["run_id"] == nested && is_valid_run_id(nested) ? nested : name;
  }
  return name;
}

std::string filter_name(const std::string &header_value) {
  // The bandwidth of a narrowband filter says nothing about which light it lets through.
  static const std::regex bandwidth(R"(\d+([.,]\d+)?\s*nm)", std::regex::icase);
  std::string out;
  for (const unsigned char c : std::regex_replace(header_value, bandwidth, "")) {
    if (std::isspace(c) || c == '_' || c == '-') continue;
    out.push_back(static_cast<char>(std::toupper(c)));
  }
  static const std::unordered_map<std::string, std::string> kSame = {
      {"LUMINANCE", "L"}, {"LUM", "L"}, {"RED", "R"}, {"GREEN", "G"}, {"BLUE", "B"},
      {"HALPHA", "HA"},   {"O3", "OIII"},  {"S2", "SII"}, {"NONE", ""}};
  const auto same = kSame.find(out);
  return same == kSame.end() ? out : same->second;
}

std::string check_flat_filters(const std::vector<std::filesystem::path> &lights,
                               const std::vector<std::filesystem::path> &flats, std::string &warning) {
  warning.clear();
  // The first file of each filter, and the first without one.
  const auto filters_of = [](const std::vector<std::filesystem::path> &paths, std::string &unnamed) {
    std::map<std::string, std::filesystem::path> found;
    for (const auto &path : paths) {
      std::string name;
      try {
        if (const auto value = io::read_fits_header(path).get_string("FILTER")) name = filter_name(*value);
      } catch (const std::exception &) {
        continue; // reading the frame itself tells what is wrong with it
      }
      if (!name.empty()) found.emplace(name, path);
      else if (unnamed.empty()) unnamed = path.string();
    }
    return found;
  };
  const auto name_all = [](const std::map<std::string, std::filesystem::path> &filters) {
    std::string out;
    for (const auto &[name, path] : filters)
      out += (out.empty() ? "" : ", ") + name + " (" + path.filename().string() + ")";
    return out;
  };
  std::string light_without, flat_without;
  const auto of_lights = filters_of(lights, light_without);
  const auto of_flats = filters_of(flats, flat_without);
  if (of_lights.empty() || of_flats.empty()) {
    warning = std::string("flat filter not checked: no FILTER header in the ") +
              (of_lights.empty() ? "lights" : "flats");
    return "";
  }
  for (const auto &[name, path] : of_flats) {
    if (of_lights.count(name) && of_lights.size() == 1) continue;
    return "FLAT_FILTER_MISMATCH: lights have FILTER " + name_all(of_lights) + ", flats have FILTER " +
           name_all(of_flats) + "; give each filter its own flats, or make the FILTER headers agree where they do belong "
           "together (calibration.use_flat: false leaves flats out)";
  }
  if (!light_without.empty() || !flat_without.empty())
    warning = "flat filter checked only in part: no FILTER header in " +
              (light_without.empty() ? flat_without : light_without);
  return "";
}

std::string run_id_file_token(std::string run_id) {
  std::replace(run_id.begin(), run_id.end(), '/', '_');
  return run_id;
}

} // namespace tile_compile::runner
