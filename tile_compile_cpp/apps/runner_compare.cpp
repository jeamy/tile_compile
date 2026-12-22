#include "runner_compare.hpp"

#include "tile_compile/astrometry/annotation.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/star_profile.hpp"
#include "tile_compile/io/fits_io.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using tile_compile::Matrix2Df;
namespace astro = tile_compile::astrometry;
namespace core = tile_compile::core;
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct RunImage {
  std::array<Matrix2Df, 3> rgb;
  Matrix2Df luminance;
  astro::WCS wcs;
  std::vector<uint8_t> support;
};

fs::path channel(const fs::path &run, const std::string &stage, char c) {
  return run / "outputs" / (stage + "_" + c + ".fit");
}

bool has_stage(const fs::path &run, const std::string &stage) {
  return fs::is_regular_file(channel(run, stage, 'R')) &&
         fs::is_regular_file(channel(run, stage, 'G')) &&
         fs::is_regular_file(channel(run, stage, 'B'));
}

RunImage read_image(const fs::path &run, const std::string &stage) {
  RunImage result;
  for (std::size_t k = 0; k < result.rgb.size(); ++k) {
    auto [img, header] = tile_compile::io::read_fits_float(channel(run, stage, "RGB"[k]));
    if (k == 0) {
      result.wcs = astro::wcs_from_fits_header(header, img.cols(), img.rows());
    } else if (img.rows() != result.rgb[0].rows() || img.cols() != result.rgb[0].cols()) {
      throw std::runtime_error("RGB channel dimensions differ in " + run.string());
    }
    result.rgb[k] = std::move(img);
  }
  result.luminance = (result.rgb[0] + result.rgb[1] + result.rgb[2]) / 3.0f;
  result.support.resize(result.luminance.size());
  for (Eigen::Index k = 0; k < result.luminance.size(); ++k) {
    bool valid = std::isfinite(result.luminance.data()[k]) &&
                 result.luminance.data()[k] > 0;
    for (const auto &img : result.rgb) valid &= std::isfinite(img.data()[k]);
    result.support[k] = valid;
  }
  return result;
}

bool supported(const RunImage &im, int x, int y, int border = 0) {
  const int w = im.luminance.cols(), h = im.luminance.rows();
  if (x < border || y < border || x >= w - border || y >= h - border) return false;
  for (int j = y - border; j <= y + border; ++j)
    for (int i = x - border; i <= x + border; ++i)
      if (!im.support[static_cast<std::size_t>(j) * w + i]) return false;
  return true;
}

template <class T>
Json optional_json(const T &v) {
  return v ? Json(*v) : Json(nullptr);
}

Json distribution(std::vector<float> v) {
  if (v.empty()) return nullptr;
  std::sort(v.begin(), v.end());
  return {{"p05", core::percentile_from_sorted(v, 5)}, {"median", core::median_of(v)},
          {"p95", core::percentile_from_sorted(v, 95)},
          {"p99", core::percentile_from_sorted(v, 99)}, {"max", v.back()}};
}

std::optional<Json> read_artifact(const fs::path &run, const char *name) {
  std::ifstream in(run / "artifacts" / name);
  if (!in) return std::nullopt;
  return Json::parse(in);
}

Json config_value(const YAML::Node &node) {
  if (node.IsMap()) {
    auto result = Json::object();
    for (const auto &entry : node)
      result[entry.first.as<std::string>()] = config_value(entry.second);
    return result;
  }
  if (node.IsSequence()) {
    auto result = Json::array();
    for (const auto &entry : node) result.push_back(config_value(entry));
    return result;
  }
  return node.IsScalar() ? Json(node.Scalar()) : Json(nullptr);
}

std::pair<std::string, Json> read_config(const fs::path &run) {
  if (const auto artifact = read_artifact(run, "effective_config.json")) {
    if (artifact->contains("expanded_yaml"))
      return {"effective_config.json",
              config_value(YAML::Load(artifact->at("expanded_yaml").get<std::string>()))};
  }
  const auto path = run / "config.yaml";
  if (fs::exists(path)) return {"config.yaml", config_value(YAML::LoadFile(path.string()))};
  return {"missing", nullptr};
}

struct Match {
  std::size_t right;
  double error_px;
};

cv::Point2d project(const RunImage &a, const RunImage &b, double x, double y) {
  if (!a.wcs.valid() || !b.wcs.valid()) return {x, y};
  double ra, dec, u, v;
  a.wcs.pixel_to_sky(x, y, ra, dec);
  if (!b.wcs.sky_to_pixel(ra, dec, u, v)) return {-1e9, -1e9};
  return {u, v};
}

std::vector<std::optional<Match>> nearest(const RunImage &a, const RunImage &b,
                  const std::vector<astro::detail::DetectedStar> &left,
                  const std::vector<astro::detail::DetectedStar> &right) {
  // At most a few detections per row on a typical field.
  std::vector<std::vector<std::size_t>> rows(b.luminance.rows());
  for (std::size_t i = 0; i < right.size(); ++i) rows[right[i].y].push_back(i);
  std::vector<std::optional<Match>> result(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) {
    const auto p = project(a, b, left[i].cx, left[i].cy);
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.y < -4 ||
        p.y > b.luminance.rows() + 4 || p.x < -4 || p.x > b.luminance.cols() + 4)
      continue;
    double best = 2.0;
    const int y = std::lround(p.y);
    for (int yr = std::max(y - 5, 0); yr <= std::min(y + 5, int(rows.size()) - 1); ++yr) {
      for (auto j : rows[yr]) {
        const double d = std::hypot(p.x - right[j].cx, p.y - right[j].cy);
        if (d < best) {
          result[i] = Match{j, d};
          best = d;
        }
      }
    }
  }
  return result;
}

std::optional<cv::Point> common_grid(const RunImage &a, const RunImage &b) {
  if (!a.wcs.valid() || !b.wcs.valid()) {
    if (a.luminance.rows() == b.luminance.rows() && a.luminance.cols() == b.luminance.cols())
      return cv::Point(0, 0);
    return std::nullopt;
  }
  const auto p = project(a, b, 0, 0);
  if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::abs(p.x) > b.luminance.cols() ||
      std::abs(p.y) > b.luminance.rows()) return std::nullopt;
  const cv::Point offset(std::lround(p.x), std::lround(p.y));
  for (int x : {0, static_cast<int>(a.luminance.cols()) - 1})
    for (int y : {0, static_cast<int>(a.luminance.rows()) - 1}) {
      const auto q = project(a, b, x, y);
      if (!std::isfinite(q.x) || !std::isfinite(q.y) ||
          std::hypot(q.x - x - offset.x, q.y - y - offset.y) > 0.15)
        return std::nullopt;
    }
  return offset;
}

std::optional<cv::Rect> parse_region(const std::string &arg, const RunImage &im) {
  if (arg.empty()) return std::nullopt;
  std::istringstream input(arg);
  int x, y, w, h;
  char a, b, c;
  if (!(input >> x >> a >> y >> b >> w >> c >> h) || a != ',' || b != ',' ||
      c != ',' || (input >> std::ws && !input.eof()) || x < 0 || y < 0 ||
      w < 8 || h < 8 || w > im.luminance.cols() - x || h > im.luminance.rows() - y)
    throw std::runtime_error("--region expects x,y,width,height inside the reference image (at least 8x8)");
  return cv::Rect(x, y, w, h);
}

std::optional<std::array<float, 3>> sample_candidate(
    const RunImage &a, const RunImage &b, const std::optional<cv::Point> &offset,
    int x, int y) {
  if (offset) {
    const int u = x + offset->x, v = y + offset->y;
    if (!supported(b, u, v)) return std::nullopt;
    return std::array<float, 3>{b.rgb[0](v, u), b.rgb[1](v, u), b.rgb[2](v, u)};
  }
  const auto pos = project(a, b, x, y);
  if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || pos.x < 0 || pos.y < 0 ||
      pos.x >= b.luminance.cols() - 1 || pos.y >= b.luminance.rows() - 1)
    return std::nullopt;
  const int u = pos.x, v = pos.y;
  if (!supported(b, u, v) || !supported(b, u + 1, v) ||
      !supported(b, u, v + 1) || !supported(b, u + 1, v + 1)) return std::nullopt;
  const double fx = pos.x - u, fy = pos.y - v;
  std::array<float, 3> values;
  for (int k = 0; k < 3; ++k) {
    const auto &m = b.rgb[k];
    const double top = (1 - fx) * m(v, u) + fx * m(v, u + 1);
    const double bottom = (1 - fx) * m(v + 1, u) + fx * m(v + 1, u + 1);
    values[k] = (1 - fy) * top + fy * bottom;
  }
  return values;
}

Json sky_quality(const RunImage &a, const RunImage &b, const std::optional<cv::Point> &offset,
                 double scale, const std::optional<cv::Rect> &region) {
  constexpr int bin = 8;
  const int w = a.luminance.cols() / bin, h = a.luminance.rows() / bin;
  if (w < 25 || h < 25) return {{"status", "insufficient_overlap"}};
  cv::Mat1f valid(h, w, 0.0f);
  std::array<std::array<cv::Mat1f, 3>, 2> data;
  for (auto &run : data) for (auto &band : run) band = cv::Mat1f(h, w, 0.0f);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      std::array<std::array<std::vector<float>, 3>, 2> samples;
      for (auto &run : samples) for (auto &band : run) band.reserve(bin * bin);
      for (int dy = 0; dy < bin; ++dy) {
        for (int dx = 0; dx < bin; ++dx) {
          const int px = x * bin + dx, py = y * bin + dy;
          if (!supported(a, px, py)) continue;
          const auto sample = sample_candidate(a, b, offset, px, py);
          if (!sample) continue;
          for (int k = 0; k < 3; ++k) {
            samples[0][k].push_back(a.rgb[k](py, px));
            samples[1][k].push_back((*sample)[k]);
          }
        }
      }
      if (samples[0][0].size() != bin * bin) continue;
      valid(y, x) = 1;
      for (int k = 0; k < 3; ++k) {
        data[0][k](y, x) = core::median_of(std::move(samples[0][k]));
        data[1][k](y, x) = core::median_of(std::move(samples[1][k])) / scale;
      }
    }
  }
  const auto collect = [](const cv::Mat1f &image, const cv::Mat1f &mask) {
    std::vector<float> values;
    for (int y = 0; y < image.rows; ++y)
      for (int x = 0; x < image.cols; ++x)
        if (mask(y, x) > 0) values.push_back(image(y, x));
    return values;
  };
  cv::Mat1f sky = valid.clone();
  for (const auto &rgb : data) {
    const cv::Mat1f L = (rgb[0] + 2 * rgb[1] + rgb[2]) / 4;
    auto values = collect(L, valid);
    if (values.size() < 100) return {{"status", "insufficient_overlap"}};
    const auto center = core::median_of(values);
    const auto sigma = core::robust_sigma_mad(values);
    cv::Mat1b objects, expanded;
    cv::compare(L, center + 4 * sigma, objects, cv::CMP_GT);
    cv::dilate(objects, expanded, cv::Mat1b(9, 9, uint8_t(1)));
    sky.setTo(0, expanded);
  }
  cv::Mat1f density;
  cv::blur(sky, density, {15, 15}, {-1, -1}, cv::BORDER_CONSTANT);
  cv::Mat1b sparse;
  cv::compare(density, 0.7, sparse, cv::CMP_LT);
  cv::Mat1f measured = sky.clone();
  measured.setTo(0, sparse);
  if (cv::countNonZero(measured) < 100) return {{"status", "insufficient_common_sky"}};

  const auto masked_mean = [](const cv::Mat1f &values, const cv::Mat1f &mask, cv::Size size) {
    cv::Mat1f weighted, weight, mean;
    cv::blur(values.mul(mask), weighted, size, {-1, -1}, cv::BORDER_CONSTANT);
    cv::blur(mask, weight, size, {-1, -1}, cv::BORDER_CONSTANT);
    cv::max(weight, 0.001, weight);
    cv::divide(weighted, weight, mean);
    return mean;
  };
  Json metrics = Json::array(), region_data = Json::array();
  std::array<std::array<std::vector<float>, 3>, 2> region_values;
  std::size_t run_index = 0;
  for (const auto &rgb : data) {
    const std::array<cv::Mat1f, 3> channels = {
        (rgb[0] + 2 * rgb[1] + rgb[2]) / 4, rgb[0] - rgb[1], rgb[2] - rgb[1]};
    Json row;
    for (std::size_t k = 0; k < channels.size(); ++k) {
      const auto m3 = masked_mean(channels[k], sky, {3, 3});
      const auto m25 = masked_mean(channels[k], sky, {25, 25});
      const auto m101 = masked_mean(channels[k], sky, {101, 101});
      const cv::Mat1f mid = m3 - m25, big = m25 - m101;
      const auto sigma = [&](const cv::Mat1f &values) {
        cv::Scalar mean, sd;
        cv::meanStdDev(values, mean, sd, measured > 0);
        return sd[0];
      };
      row[std::array<const char *, 3>{"L", "R-G", "B-G"}[k]] =
          {{"mid_sigma", sigma(mid)}, {"large_sigma", sigma(big)},
           {"x_streak_sigma", sigma(masked_mean(mid, sky, {15, 1}))},
           {"y_streak_sigma", sigma(masked_mean(mid, sky, {1, 15}))}};
    }
    metrics.push_back(std::move(row));
    if (region) {
      Json rgb_regions = Json::array();
      for (std::size_t k = 0; k < rgb.size(); ++k) {
        const auto &band = rgb[k];
        const auto smooth = masked_mean(band, valid, {3, 3});
        const float bg = core::median_of(collect(band, measured));
        auto &v = region_values[run_index][k];
        for (int y = 1; y < h - 1; ++y)
          for (int x = 1; x < w - 1; ++x) {
            const cv::Rect block(x * bin, y * bin, bin, bin);
            if ((block & *region) != block) continue;
            bool full_support = true;
            for (int j = -1; j <= 1; ++j)
              for (int i = -1; i <= 1; ++i) full_support &= valid(y + j, x + i) > 0;
            if (full_support) v.push_back(smooth(y, x) - bg);
          }
        rgb_regions.push_back({{"bins", v.size()}, {"signal_above_sky", distribution(v)}});
      }
      region_data.push_back(std::move(rgb_regions));
    }
    ++run_index;
  }
  Json report = {{"status", "measured"}, {"method", "common_sky_8px_median_v1"},
     {"candidate_grid", offset ? "integer_pixel_offset" : "bilinear_wcs_to_reference"},
     {"bins", cv::countNonZero(measured)}, {"reference", metrics[0]}, {"candidate", metrics[1]}};
  if (region) {
    auto changes = Json::array();
    for (std::size_t k = 0; k < 3; ++k) {
      auto &b_values = region_values[1][k];
      const auto &a_values = region_values[0][k];
      for (std::size_t i = 0; i < b_values.size(); ++i) b_values[i] -= a_values[i];
      changes.push_back(distribution(std::move(b_values)));
    }
    report["region_rgb"] = {{"reference", region_data[0]}, {"candidate", region_data[1]},
        {"paired_candidate_minus_reference", std::move(changes)},
        {"interpretation", "Sky-subtracted signal in the supplied region, including any sources in it"}};
  }
  return report;
}

} // namespace

int compare_runs(const fs::path &reference, const fs::path &candidate,
                 const std::string &region) {
  try {
    const std::string stage = has_stage(reference, "pcc_predenoise") &&
                              has_stage(candidate, "pcc_predenoise") ? "pcc_predenoise" : "pcc";
    const auto a = read_image(reference, stage), b = read_image(candidate, stage);
    const auto roi = parse_region(region, a);
    const bool wcs = a.wcs.valid() && b.wcs.valid();
    if (wcs) {
      const auto determinant = [](const astro::WCS &w) {
        return std::abs(w.cd1_1 * w.cd2_2 - w.cd1_2 * w.cd2_1);
      };
      const double scale = std::sqrt(determinant(a.wcs) / determinant(b.wcs));
      if (!std::isfinite(scale) || std::abs(scale - 1) > 0.01)
        throw std::runtime_error("pixel scales differ by more than 1%; compare widths at a common scale");
    }
    const auto da = astro::detail::detect_stars(a.luminance, &a.support, 10);
    const auto db = astro::detail::detect_stars(b.luminance, &b.support, 10);
    const auto ab = nearest(a, b, da.stars, db.stars), ba = nearest(b, a, db.stars, da.stars);
    std::size_t reference_stars = 0, reference_in_overlap = 0, wider = 0;
    std::vector<float> aw, bw, am, bm, width, moment, ratios, peaks, offsets;
    std::vector<std::array<int, 4>> positions;
    for (std::size_t i = 0; i < da.stars.size(); ++i) {
      const auto &s = da.stars[i];
      if (s.snr <= 30 || !supported(a, s.x, s.y, 6)) continue;
      const auto p = tile_compile::image::measure_star_profile(a.luminance, s.x, s.y);
      if (!p) continue;
      ++reference_stars;
      const auto pos = project(a, b, s.x, s.y);
      if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || pos.x < 6 || pos.y < 6 ||
          pos.x >= b.luminance.cols() - 6 || pos.y >= b.luminance.rows() - 6 ||
          !supported(b, std::lround(pos.x), std::lround(pos.y), 6)) continue;
      ++reference_in_overlap;
      if (!ab[i]) continue;
      const auto &match = *ab[i];
      if (!ba[match.right] || ba[match.right]->right != i) continue;
      const auto &t = db.stars[match.right];
      if (!supported(b, t.x, t.y, 6)) continue;
      const auto q = tile_compile::image::measure_star_profile(b.luminance, t.x, t.y);
      if (!q || !(p->halfmax_px > 0) || !(p->moment_fwhm_px > 0)) continue;
      const float ratio = q->aperture_flux / p->aperture_flux;
      const float peak_ratio = q->peak / p->peak;
      if (!std::isfinite(ratio) || ratio <= 0 ||
          !std::isfinite(peak_ratio) || peak_ratio <= 0) continue;
      positions.push_back({s.x, s.y, t.x, t.y});
      aw.push_back(p->halfmax_px);
      bw.push_back(q->halfmax_px);
      am.push_back(p->moment_fwhm_px);
      bm.push_back(q->moment_fwhm_px);
      width.push_back(100 * (q->halfmax_px / p->halfmax_px - 1));
      moment.push_back(100 * (q->moment_fwhm_px / p->moment_fwhm_px - 1));
      ratios.push_back(ratio);
      peaks.push_back(peak_ratio);
      offsets.push_back(match.error_px);
      wider += width.back() > 10;
    }
    const auto grid = common_grid(a, b);
    const auto q_offset = distribution(offsets);
    const bool sufficient = ratios.size() >= 10 &&
        (wcs || (grid && ratios.size() * 4 >= reference_in_overlap * 3 && q_offset["median"] < 0.5));
    const auto ref_cfg = read_config(reference), cand_cfg = read_config(candidate);
    const auto artifacts = [](const fs::path &path) {
      Json result;
      if (auto p = read_artifact(path, "run_provenance.json")) {
        Json provenance;
        for (const auto *key : {"build", "pipeline_contract_version"})
          if (p->contains(key)) provenance[key] = p->at(key);
        if (p->contains("config")) {
          const auto &config = p->at("config");
          if (config.is_object() && config.contains("sha256"))
            provenance["config_sha256"] = config.at("sha256");
        }
        if (p->contains("input_manifest")) {
          const auto &manifest = p->at("input_manifest");
          for (const auto *key : {"sha256", "entry_count"})
            if (manifest.is_object() && manifest.contains(key))
              provenance["input_manifest"][key] = manifest.at(key);
        }
        result["run_provenance"] = std::move(provenance);
      }
      result["sensor_pattern"] = optional_json(read_artifact(path, "sensor_pattern.json"));
      result["dark_scale"] = optional_json(read_artifact(path, "dark_scale.json"));
      result["image_quality"] = optional_json(read_artifact(path, "image_quality.json"));
      if (auto c = read_artifact(path, "cosmetic_correction.json"))
        result["cosmetic_correction_totals"] = c->at("totals");
      return result;
    };
    Json result = {{"schema_version", 1}, {"stage", stage}, {"reference", reference.string()},
        {"candidate", candidate.string()}, {"matching", wcs ? "wcs_mutual_nearest" : "same_grid_mutual_nearest"},
        {"config_comparison", {{"reference_source", ref_cfg.first},
            {"candidate_source", cand_cfg.first},
            {"changes", !ref_cfg.second.is_null() && !cand_cfg.second.is_null()
                ? Json::diff(ref_cfg.second, cand_cfg.second) : Json(nullptr)}}},
        {"reference_artifacts", artifacts(reference)}, {"candidate_artifacts", artifacts(candidate)},
        {"reference_stars", reference_stars}, {"reference_stars_in_overlap", reference_in_overlap},
        {"matched_stars", ratios.size()}, {"unmatched_in_overlap", reference_in_overlap - ratios.size()},
        {"position_error_px", q_offset}};
    if (!sufficient) {
      result["status"] = "insufficient_alignment_or_matches";
    } else {
      const double scale = core::median_of(ratios);
      std::vector<float> flux_loss;
      for (auto r : ratios) flux_loss.push_back(100 * (1 - r / scale));
      for (auto &r : peaks) r = 100 * (1 - r / scale);
      result["status"] = "measured";
      result["candidate_to_reference_flux_scale"] = scale;
      result["profiles"] = {{"reference_halfmax_px", distribution(aw)},
          {"candidate_halfmax_px", distribution(bw)}, {"halfmax_change_pct", distribution(width)},
          {"reference_moment_fwhm_px", distribution(am)}, {"candidate_moment_fwhm_px", distribution(bm)},
          {"moment_fwhm_change_pct", distribution(moment)}, {"halfmax_wider_over_10pct", wider},
          {"normalized_aperture_loss_pct", distribution(flux_loss)},
          {"normalized_peak_loss_pct", distribution(peaks)}};
      std::vector<std::size_t> order(positions.size());
      for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
      const std::size_t top = std::min<std::size_t>(10, order.size());
      std::partial_sort(order.begin(), order.begin() + top, order.end(),
                        [&](auto lhs, auto rhs) { return flux_loss[lhs] > flux_loss[rhs]; });
      auto worst = Json::array();
      for (std::size_t k = 0; k < top; ++k) {
        const auto i = order[k];
        worst.push_back({{"reference_xy", {positions[i][0], positions[i][1]}},
            {"candidate_xy", {positions[i][2], positions[i][3]}},
            {"aperture_loss_pct", flux_loss[i]}, {"peak_loss_pct", peaks[i]},
            {"halfmax_change_pct", width[i]}});
      }
      result["profiles"]["largest_aperture_losses"] = std::move(worst);
      result["sky"] = (grid || wcs) && q_offset["median"] < 0.5 && q_offset["p95"] < 1.0
          ? sky_quality(a, b, grid, scale, roi)
          : Json{{"status", "requires_common_pixel_grid"}};
      if (roi) result["reference_region_xywh"] = {roi->x, roi->y, roi->width, roi->height};
    }
    // Print machine-readable results even when there is insufficient overlap.
    std::cout << result.dump(2) << '\n';
    return sufficient ? 0 : 2;
  } catch (const std::exception &e) {
    std::cerr << "compare: " << e.what() << '\n';
    return 1;
  }
}
