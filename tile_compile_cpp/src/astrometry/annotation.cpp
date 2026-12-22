#include "tile_compile/image/star_profile.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/astrometry/annotation.hpp"

#include "tile_compile/astrometry/gaia_catalog.hpp"
#include "tile_compile/core/utils.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace fs = std::filesystem;

namespace tile_compile::astrometry {

namespace {

std::vector<std::string> split_csv(const std::string &line) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else if (c != '\r' && c != '\n') {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

double to_double(const std::string &s, double fallback) {
    if (s.empty()) return fallback;
    char *end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    return (end && end != s.c_str() && std::isfinite(v)) ? v : fallback;
}

std::string first_alias(const std::string &alias) {
    const auto p = alias.find('/');
    return p == std::string::npos ? alias : alias.substr(0, p);
}

std::string strip_spaces(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    return s;
}

std::string fmt(const char *f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), f, v);
    return buf;
}

std::string fmt_ra(double ra) {
    const double h = ra / 15.0;
    const int hh = static_cast<int>(h);
    const int mm = static_cast<int>((h - hh) * 60.0);
    const double ss = (h - hh) * 3600.0 - mm * 60.0;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%02dh %02dm %04.1fs", hh, mm, ss);
    return buf;
}

std::string fmt_dec(double dec) {
    const char sign = dec < 0 ? '-' : '+';
    const double d = std::abs(dec);
    const int dd = static_cast<int>(d);
    const int mm = static_cast<int>((d - dd) * 60.0);
    const int ss = static_cast<int>((d - dd) * 3600.0 - mm * 60.0);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%c%02dd %02d' %02d\"", sign, dd, mm, ss);
    return buf;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(m), v.end());
    return v[m];
}

}  // namespace

// ─── WCS from a FITS header ─────────────────────────────────────────────

WCS wcs_from_fits_header(const io::FitsHeader &hdr, int naxis1, int naxis2) {
    WCS w;
    auto get = [&](const char *k) { return hdr.get_double(k); };
    const auto crval1 = get("CRVAL1"), crval2 = get("CRVAL2");
    const auto crpix1 = get("CRPIX1"), crpix2 = get("CRPIX2");
    if (!crval1 || !crval2 || !crpix1 || !crpix2) return w;
    const auto cd11 = get("CD1_1"), cd12 = get("CD1_2"), cd21 = get("CD2_1"),
               cd22 = get("CD2_2");
    if (cd11 && cd22) {
        w.crval1 = *crval1;
        w.crval2 = *crval2;
        w.crpix1 = *crpix1;
        w.crpix2 = *crpix2;
        w.cd1_1 = *cd11;
        w.cd1_2 = cd12.value_or(0.0);
        w.cd2_1 = cd21.value_or(0.0);
        w.cd2_2 = *cd22;
        w.naxis1 = naxis1;
        w.naxis2 = naxis2;
        return w;
    }
    const auto cdelt1 = get("CDELT1"), cdelt2 = get("CDELT2");
    if (cdelt1 && cdelt2) {
        return wcs_from_cdelt_crota(*crval1, *crval2, *crpix1, *crpix2, *cdelt1,
                                    *cdelt2, get("CROTA2").value_or(0.0), naxis1,
                                    naxis2);
    }
    return w;
}

namespace detail {

// ─── Siril catalogues ───────────────────────────────────────────────────

std::vector<CatalogRow> read_siril_catalog_csv(const fs::path &path) {
    std::vector<CatalogRow> out;
    std::ifstream f(path);
    if (!f.is_open()) return out;
    std::string line;
    if (!std::getline(f, line)) return out;
    const auto head = split_csv(line);
    std::map<std::string, int> col;
    for (size_t i = 0; i < head.size(); ++i) col[head[i]] = static_cast<int>(i);
    if (!col.count("name") || !col.count("ra") || !col.count("dec")) return out;
    auto at = [&](const std::vector<std::string> &v, const char *k) -> std::string {
        auto it = col.find(k);
        if (it == col.end() || it->second >= static_cast<int>(v.size())) return {};
        return v[static_cast<size_t>(it->second)];
    };
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto v = split_csv(line);
        CatalogRow r;
        r.name = at(v, "name");
        r.ra = to_double(at(v, "ra"), NAN);
        r.dec = to_double(at(v, "dec"), NAN);
        if (r.name.empty() || !std::isfinite(r.ra) || !std::isfinite(r.dec)) continue;
        r.diameter = to_double(at(v, "diameter"), 0.0);
        r.mag = to_double(at(v, "mag"), 99.0);
        r.alias = at(v, "alias");
        out.push_back(std::move(r));
    }
    return out;
}

std::string find_siril_object_catalog_dir() {
    std::vector<fs::path> c;
#if defined(_WIN32)
    for (const char *env : {"ProgramFiles", "ProgramW6432", "LOCALAPPDATA"}) {
        if (const char *p = std::getenv(env)) {
            c.push_back(fs::path(p) / "Siril" / "share" / "siril" / "catalogue");
            c.push_back(fs::path(p) / "Programs" / "Siril" / "share" / "siril" / "catalogue");
        }
    }
#elif defined(__APPLE__)
    c.push_back("/Applications/Siril.app/Contents/Resources/share/siril/catalogue");
    if (const char *home = std::getenv("HOME")) {
        c.push_back(fs::path(home) / "Applications/Siril.app/Contents/Resources/share/siril/catalogue");
    }
    c.push_back("/opt/homebrew/share/siril/catalogue");
    c.push_back("/usr/local/share/siril/catalogue");
#else
    c.push_back("/usr/share/siril/catalogue");
    c.push_back("/usr/local/share/siril/catalogue");
    if (const char *home = std::getenv("HOME")) {
        c.push_back(fs::path(home) /
                    ".local/share/flatpak/app/org.siril.Siril/current/active/files/share/siril/catalogue");
    }
    c.push_back("/var/lib/flatpak/app/org.siril.Siril/current/active/files/share/siril/catalogue");
#endif
    std::error_code ec;
    for (const auto &p : c) {
        if (fs::exists(p / "messier.csv", ec)) return p.string();
    }
    return {};
}

// ─── Star detection ─────────────────────────────────────────────────────

DetectionResult detect_stars(const Matrix2Df &L, const std::vector<uint8_t> *valid,
                             double detect_sigma) {
    DetectionResult res;
    const int rows = static_cast<int>(L.rows());
    const int cols = static_cast<int>(L.cols());
    if (rows < 32 || cols < 32) return res;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const bool use_mask = valid && valid->size() == n;
    std::vector<uint8_t> ok(n, 0);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const size_t p = static_cast<size_t>(y) * cols + x;
            const float v = L(y, x);
            ok[p] = (!use_mask || (*valid)[p]) && std::isfinite(v) && v > 0.0f;
        }
    }

    // Background: median of 64x64 blocks, bilinear between block centres.
    constexpr int kBlock = 64;
    const int by = (rows + kBlock - 1) / kBlock;
    const int bx = (cols + kBlock - 1) / kBlock;
    std::vector<double> grid(static_cast<size_t>(by) * bx, NAN);
    std::vector<double> block_vals;
    std::vector<double> finite_blocks;
    for (int i = 0; i < by; ++i) {
        for (int j = 0; j < bx; ++j) {
            std::vector<double> v;
            for (int y = i * kBlock; y < std::min(rows, (i + 1) * kBlock); ++y)
                for (int x = j * kBlock; x < std::min(cols, (j + 1) * kBlock); ++x)
                    if (ok[static_cast<size_t>(y) * cols + x]) v.push_back(L(y, x));
            if (v.size() > static_cast<size_t>(kBlock * kBlock / 4)) {
                grid[static_cast<size_t>(i) * bx + j] = median_of(std::move(v));
                finite_blocks.push_back(grid[static_cast<size_t>(i) * bx + j]);
            }
        }
    }
    if (finite_blocks.empty()) return res;
    const double fill = median_of(finite_blocks);
    for (auto &g : grid) {
        if (!std::isfinite(g)) g = fill;
    }
    auto bg_at = [&](int y, int x) {
        const double fy = std::clamp((y + 0.5) / kBlock - 0.5, 0.0, by - 1.0);
        const double fx = std::clamp((x + 0.5) / kBlock - 0.5, 0.0, bx - 1.0);
        const int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
        const int y1 = std::min(y0 + 1, by - 1), x1 = std::min(x0 + 1, bx - 1);
        const double ty = fy - y0, tx = fx - x0;
        auto g = [&](int a, int b) { return grid[static_cast<size_t>(a) * bx + b]; };
        return (1 - ty) * ((1 - tx) * g(y0, x0) + tx * g(y0, x1)) +
               ty * ((1 - tx) * g(y1, x0) + tx * g(y1, x1));
    };

    cv::Mat r(rows, cols, CV_32F, cv::Scalar(0));
    std::vector<double> bgs, resid;
    bgs.reserve(n / 16);
    resid.reserve(n / 4);
    for (int y = 0; y < rows; ++y) {
        float *rp = r.ptr<float>(y);
        for (int x = 0; x < cols; ++x) {
            const size_t p = static_cast<size_t>(y) * cols + x;
            if (!ok[p]) continue;
            const double b = bg_at(y, x);
            rp[x] = static_cast<float>(L(y, x) - b);
            if ((p & 15) == 0) bgs.push_back(b);
            if ((p & 3) == 0) resid.push_back(rp[x]);
        }
    }
    res.background = median_of(bgs);
    const double med_r = median_of(resid);
    for (auto &v : resid) v = std::abs(v - med_r);
    res.sigma = 1.4826 * median_of(std::move(resid));
    if (!(res.sigma > 0.0)) return res;

    cv::Mat sm, mx, ap, big;
    cv::blur(r, sm, cv::Size(3, 3), cv::Point(-1, -1), cv::BORDER_CONSTANT);
    cv::dilate(sm, mx, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));
    cv::boxFilter(r, ap, CV_32F, cv::Size(9, 9), cv::Point(-1, -1), false,
                  cv::BORDER_CONSTANT);
    cv::boxFilter(r, big, CV_32F, cv::Size(13, 13), cv::Point(-1, -1), false,
                  cv::BORDER_CONSTANT);
    // Flux: the 9x9 sum minus 81 times the mean of the ring out to 13x13, so a
    // nebula's local level does not count as star light.
    auto flux_at = [&](int y, int x) {
        const double a = ap.at<float>(y, x);
        const double ring = (big.at<float>(y, x) - a) / (169.0 - 81.0);
        return a - 81.0 * ring;
    };
    // Its noise, measured on sky positions (a regular grid of valid pixels
    // that are no source).
    {
        std::vector<double> f;
        for (int y = 8; y < rows - 8; y += 7)
            for (int x = 8; x < cols - 8; x += 7) {
                if (!ok[static_cast<size_t>(y) * cols + x]) continue;
                if (std::abs(r.at<float>(y, x)) > 5.0 * res.sigma) continue;
                f.push_back(flux_at(y, x));
            }
        if (f.size() < 100) return res;
        const double med = median_of(f);
        for (auto &v : f) v = std::abs(v - med);
        res.flux_noise = 1.4826 * median_of(std::move(f));
    }
    if (!(res.flux_noise > 0.0)) return res;
    const double peak_thr = detect_sigma * res.sigma / 3.0;
    for (int y = 6; y < rows - 6; ++y) {
        const float *s = sm.ptr<float>(y);
        const float *m = mx.ptr<float>(y);
        for (int x = 6; x < cols - 6; ++x) {
            if (!ok[static_cast<size_t>(y) * cols + x]) continue;
            if (s[x] <= peak_thr || s[x] != m[x]) continue;
            const double fl = flux_at(y, x);
            const double snr = fl / res.flux_noise;
            if (snr < detect_sigma) continue;
            const double ring = (big.at<float>(y, x) - ap.at<float>(y, x)) / 88.0;
            double sw = 0, sx = 0, sy = 0;
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    const double v = std::max(0.0, r.at<float>(y + dy, x + dx) - ring);
                    sw += v; sx += v * dx; sy += v * dy;
                }
            DetectedStar d;
            d.x = x; d.y = y;
            d.cx = sw > 0 ? x + sx / sw : x;
            d.cy = sw > 0 ? y + sy / sw : y;
            d.flux = fl;
            d.snr = snr;
            res.stars.push_back(d);
        }
    }

    res.smoothed_residual.resize(rows, cols);
    for (int y = 0; y < rows; ++y) {
        const float *sp = sm.ptr<float>(y);
        for (int x = 0; x < cols; ++x) res.smoothed_residual(y, x) = sp[x];
    }

    // FWHM from second moments of bright, unsaturated-enough stars.
    constexpr int kRad = 6;
    std::vector<double> fw;
    std::vector<float> halfmax, moments;
    for (const auto &s : res.stars) {
        if (s.snr <= 30.0) continue;
        if (s.x < kRad || s.y < kRad || s.x >= cols - kRad || s.y >= rows - kRad) continue;
        bool full_window = true;
        for (int dy = -kRad; dy <= kRad && full_window; ++dy)
            for (int dx = -kRad; dx <= kRad; ++dx)
                if (!ok[static_cast<std::size_t>(s.y + dy) * cols + s.x + dx]) {
                    full_window = false;
                    break;
                }
        if (full_window) {
            if (const auto p = image::measure_star_profile(L, s.x, s.y)) {
                halfmax.push_back(p->halfmax_px);
                moments.push_back(p->moment_fwhm_px);
            }
        }
        double sum = 0, sx = 0, sy = 0;
        for (int dy = -kRad; dy <= kRad; ++dy)
            for (int dx = -kRad; dx <= kRad; ++dx) {
                const double v = std::max(0.0f, r.at<float>(s.y + dy, s.x + dx));
                sum += v; sx += v * dx; sy += v * dy;
            }
        if (sum <= 0) continue;
        const double mx0 = sx / sum, my0 = sy / sum;
        double var = 0;
        for (int dy = -kRad; dy <= kRad; ++dy)
            for (int dx = -kRad; dx <= kRad; ++dx) {
                const double v = std::max(0.0f, r.at<float>(s.y + dy, s.x + dx));
                var += v * ((dx - mx0) * (dx - mx0) + (dy - my0) * (dy - my0));
            }
        var /= sum * 2.0;
        if (var > 0) fw.push_back(2.3548 * std::sqrt(var));
    }
    res.fwhm_px = median_of(std::move(fw));
    if (!halfmax.empty()) {
        std::sort(halfmax.begin(), halfmax.end());
        res.star_profiles = {halfmax.size(), core::median_of(halfmax),
            core::percentile_from_sorted(halfmax, 25),
            core::percentile_from_sorted(halfmax, 75),
            core::median_of(std::move(moments))};
    }
    return res;
}

double confirm_bright_star(const DetectionResult &det, double x, double y) {
    const auto &S = det.smoothed_residual;
    const int rows = static_cast<int>(S.rows()), cols = static_cast<int>(S.cols());
    const int xi = static_cast<int>(std::lround(x)), yi = static_cast<int>(std::lround(y));
    if (rows == 0 || xi < 0 || yi < 0 || xi >= cols || yi >= rows || !(det.sigma > 0)) return -1.0;
    const double v = S(yi, xi);
    if (v < 10.0 * det.sigma) return -1.0;
    constexpr int kR = 12;
    double vmax = v;
    for (int dy = -kR; dy <= kR; ++dy)
        for (int dx = -kR; dx <= kR; ++dx) {
            const int yy = yi + dy, xx = xi + dx;
            if (yy < 0 || xx < 0 || yy >= rows || xx >= cols || dx * dx + dy * dy > kR * kR) continue;
            vmax = std::max(vmax, static_cast<double>(S(yy, xx)));
        }
    if (v < 0.5 * vmax) return -1.0;
    double sw = 0, sx = 0, sy = 0;
    for (int dy = -kR; dy <= kR; ++dy)
        for (int dx = -kR; dx <= kR; ++dx) {
            const int yy = yi + dy, xx = xi + dx;
            if (yy < 0 || xx < 0 || yy >= rows || xx >= cols || dx * dx + dy * dy > kR * kR) continue;
            const double s = S(yy, xx);
            if (s < 0.5 * vmax) continue;
            sw += s; sx += s * xx; sy += s * yy;
        }
    if (sw <= 0) return -1.0;
    return std::hypot(sx / sw - x, sy / sw - y);
}

// ─── Label placement ────────────────────────────────────────────────────

std::pair<int, int> place_label(int x, int y, int w, int h, int gap, int bound_w,
                                int bound_h, std::vector<std::array<int, 4>> &taken,
                                bool *collided) {
    const std::array<std::pair<int, int>, 8> cand = {{
        {x + gap, y - gap - h},         // upper right
        {x + gap, y + gap},             // lower right
        {x - gap - w, y - gap - h},     // upper left
        {x - gap - w, y + gap},         // lower left
        {x - w / 2, y - gap - h},       // above
        {x - w / 2, y + gap},           // below
        {x + gap, y - h / 2},           // right
        {x - gap - w, y - h / 2},       // left
    }};
    auto inside = [&](int cx, int cy) {
        return cx >= 0 && cy >= 0 && cx + w <= bound_w && cy + h <= bound_h;
    };
    auto free = [&](int cx, int cy) {
        for (const auto &t : taken) {
            if (cx < t[0] + t[2] && t[0] < cx + w && cy < t[1] + t[3] && t[1] < cy + h)
                return false;
        }
        return true;
    };
    if (collided) *collided = false;
    for (const auto &c : cand) {
        if (inside(c.first, c.second) && free(c.first, c.second)) {
            taken.push_back({c.first, c.second, w, h});
            return c;
        }
    }
    // Crowded: step the label up or down, one label height at a time.
    for (int k = 1; k <= 8; ++k) {
        for (const int dir : {-1, 1}) {
            for (const auto &c : {cand[0], cand[2]}) {
                const int cy = c.second + dir * k * (h + 2);
                if (inside(c.first, cy) && free(c.first, cy)) {
                    taken.push_back({c.first, cy, w, h});
                    return {c.first, cy};
                }
            }
        }
    }
    if (collided) *collided = true;
    std::pair<int, int> fb = {std::clamp(cand[0].first, 0, std::max(0, bound_w - w)),
                              std::clamp(cand[0].second, 0, std::max(0, bound_h - h))};
    for (const auto &c : cand) {
        if (inside(c.first, c.second)) { fb = c; break; }
    }
    taken.push_back({fb.first, fb.second, w, h});
    return fb;
}

}  // namespace detail

// ─── Rendering ──────────────────────────────────────────────────────────

AnnotationResult render_annotated_preview(const AnnotationInputs &in,
                                          const AnnotationOptions &opt,
                                          const fs::path &out_jpg) {
    AnnotationResult res;
    if (!in.R || !in.G || !in.B || !in.linear_luminance) {
        res.status = "no_image";
        return res;
    }
    const int H = static_cast<int>(in.R->rows());
    const int W = static_cast<int>(in.R->cols());
    if (H < 32 || W < 32 || in.G->rows() != H || in.B->rows() != H ||
        in.G->cols() != W || in.B->cols() != W ||
        in.linear_luminance->rows() != H || in.linear_luminance->cols() != W) {
        res.status = "no_image";
        return res;
    }
    res.width = W;
    res.height = H;
    if (!in.wcs.valid()) {
        res.status = "no_wcs";
        return res;
    }
    try {
        const WCS &wcs = in.wcs;
        const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
        const std::vector<uint8_t> *valid =
            in.valid_mask && in.valid_mask->size() == n ? in.valid_mask : nullptr;
        const std::vector<uint8_t> *overlap =
            in.overlap_mask && in.overlap_mask->size() == n ? in.overlap_mask : nullptr;
        auto is_valid = [&](double x, double y) {
            const int xi = static_cast<int>(x), yi = static_cast<int>(y);
            if (xi < 0 || yi < 0 || xi >= W || yi >= H) return false;
            return !valid || (*valid)[static_cast<size_t>(yi) * W + xi] != 0;
        };
        res.pixel_scale_arcsec = std::sqrt(std::abs(wcs.cd1_1 * wcs.cd2_2 - wcs.cd1_2 * wcs.cd2_1)) * 3600.0;
        wcs.pixel_to_sky((W - 1) / 2.0, (H - 1) / 2.0, res.center_ra, res.center_dec);

        // Detection on the linear luminance.
        const auto det = detail::detect_stars(*in.linear_luminance, valid, opt.detect_sigma);
        res.background = det.background;
        res.noise_sigma = det.sigma;
        res.fwhm_px = det.fwhm_px;
        res.star_profiles = det.star_profiles;

        // Gaia stars in the field.
        const std::string gaia_dir = opt.gaia_catalog_dir.empty()
                                         ? default_siril_gaia_catalog_dir()
                                         : opt.gaia_catalog_dir;
        std::vector<GaiaStar> gaia;
        if (is_siril_gaia_catalog_available(gaia_dir)) {
            gaia = siril_gaia_cone_search(gaia_dir, res.center_ra, res.center_dec,
                                          wcs.search_radius_deg(), 17.6);
        }
        struct GP { double x, y, mag, ra, dec; };
        std::vector<GP> gp;
        for (const auto &s : gaia) {
            double px, py;
            if (!wcs.sky_to_pixel(s.ra, s.dec, px, py)) continue;
            if (!is_valid(px, py)) continue;
            gp.push_back({px, py, static_cast<double>(s.mag), s.ra, s.dec});
            res.gaia_faintest_mag = std::max(res.gaia_faintest_mag, static_cast<double>(s.mag));
        }
        res.gaia_stars = static_cast<int>(gp.size());

        // Match detections to Gaia: the nearest catalog star within 2 px of
        // the centroid.
        constexpr int kCell = 8;
        constexpr double kMatchPx = 2.0;
        auto key = [](int cx, int cy) { return (static_cast<long long>(cx) << 32) ^ static_cast<unsigned>(cy); };
        std::unordered_map<long long, std::vector<int>> cell;
        for (size_t i = 0; i < gp.size(); ++i)
            cell[key(static_cast<int>(gp[i].x) / kCell, static_cast<int>(gp[i].y) / kCell)].push_back(static_cast<int>(i));
        struct Match { int det; int cat; double dist; };
        std::vector<Match> matches;
        for (size_t k = 0; k < det.stars.size(); ++k) {
            const auto &s = det.stars[k];
            int best = -1;
            double bd = kMatchPx * kMatchPx;
            const int bx0 = static_cast<int>(s.cx) / kCell, by0 = static_cast<int>(s.cy) / kCell;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    auto it = cell.find(key(bx0 + dx, by0 + dy));
                    if (it == cell.end()) continue;
                    for (int i : it->second) {
                        const double d = (gp[i].x - s.cx) * (gp[i].x - s.cx) + (gp[i].y - s.cy) * (gp[i].y - s.cy);
                        if (d < bd) { bd = d; best = i; }
                    }
                }
            if (best >= 0) matches.push_back({static_cast<int>(k), best, std::sqrt(bd)});
        }
        // Position check and photometric zero point from well-measured stars
        // (S/N >= 20; G >= 9 keeps saturated cores out of the zero point).
        {
            std::vector<double> d2, zp;
            for (const auto &m : matches) {
                const auto &s = det.stars[static_cast<size_t>(m.det)];
                if (s.snr < 20.0) continue;
                d2.push_back(m.dist * m.dist);
                if (gp[static_cast<size_t>(m.cat)].mag >= 9.0 && s.flux > 0)
                    zp.push_back(gp[static_cast<size_t>(m.cat)].mag + 2.5 * std::log10(s.flux));
            }
            res.position_stars = static_cast<int>(d2.size());
            if (!d2.empty()) {
                double sum = 0;
                for (double v : d2) sum += v;
                res.position_rms_px = std::sqrt(sum / d2.size());
            }
            if (zp.size() >= 10) {
                res.zero_point_stars = static_cast<int>(zp.size());
                res.zero_point = median_of(zp);
                for (auto &v : zp) v = std::abs(v - res.zero_point);
                res.zero_point_scatter = 1.4826 * median_of(std::move(zp));
            }
        }
        // A match is verified when its measured brightness agrees with the
        // catalog: a noise peak on a catalog star too faint to be seen fails.
        const double mag_tol = std::max(0.75, 3.0 * res.zero_point_scatter);
        std::vector<AnnotatedStar> verified;
        if (res.zero_point_stars > 0) {
            for (const auto &m : matches) {
                const auto &s = det.stars[static_cast<size_t>(m.det)];
                const auto &g = gp[static_cast<size_t>(m.cat)];
                if (s.flux <= 0) continue;
                const double mm = res.zero_point - 2.5 * std::log10(s.flux);
                if (std::abs(mm - g.mag) > mag_tol) continue;
                ++res.stars_verified;
                const int ix = s.x, iy = s.y;
                if (overlap && (*overlap)[static_cast<size_t>(iy) * W + ix] == 0) continue;
                AnnotatedStar a;
                a.x = s.cx; a.y = s.cy; a.mag = g.mag; a.band = "G";
                a.ra = g.ra; a.dec = g.dec; a.snr = s.snr;
                a.offset_px = m.dist; a.mag_measured = mm;
                verified.push_back(a);
            }
        }
        if (!verified.empty()) {
            std::sort(verified.begin(), verified.end(),
                      [](const AnnotatedStar &a, const AnnotatedStar &b) { return a.mag > b.mag; });
            res.faintest_mag = verified.front().mag;
            res.limit_capped_by_catalog = res.faintest_mag >= res.gaia_faintest_mag - 0.1;
            for (int i = 0; i < std::min<int>(opt.faint_stars, static_cast<int>(verified.size())); ++i)
                res.faint.push_back(verified[static_cast<size_t>(i)]);
        }

        // Named stars and deep-sky objects from Siril's catalogue.
        res.object_catalog_dir = opt.object_catalog_dir.empty()
                                     ? detail::find_siril_object_catalog_dir()
                                     : opt.object_catalog_dir;
        std::vector<AnnotatedStar> named;
        if (!res.object_catalog_dir.empty()) {
            const fs::path dir(res.object_catalog_dir);
            for (const auto &r : detail::read_siril_catalog_csv(dir / "stars.csv")) {
                double px, py;
                if (r.mag >= 90 || !wcs.sky_to_pixel(r.ra, r.dec, px, py) || !is_valid(px, py)) continue;
                AnnotatedStar a;
                a.x = px; a.y = py; a.ra = r.ra; a.dec = r.dec; a.mag = r.mag; a.band = "V";
                const std::string al = first_alias(r.alias);
                a.name = al.empty() ? r.name : al;
                named.push_back(a);
            }
            std::set<std::string> seen;
            for (const char *cat : {"messier.csv", "ngc.csv", "ic.csv", "sh2.csv"}) {
                for (const auto &r : detail::read_siril_catalog_csv(dir / cat)) {
                    double px, py;
                    if (!wcs.sky_to_pixel(r.ra, r.dec, px, py)) continue;
                    // Only objects whose centre lies on image data.
                    if (!is_valid(px, py)) continue;
                    const std::string k = strip_spaces(r.name);
                    if (seen.count(k)) continue;
                    bool dup = false;
                    std::stringstream ss(r.alias);
                    std::string part;
                    std::vector<std::string> parts;
                    while (std::getline(ss, part, '/')) {
                        parts.push_back(strip_spaces(part));
                        if (seen.count(parts.back())) dup = true;
                    }
                    if (dup) continue;
                    seen.insert(k);
                    for (const auto &p : parts) seen.insert(p);
                    AnnotatedObject o;
                    o.x = px; o.y = py; o.ra = r.ra; o.dec = r.dec;
                    o.diameter_arcmin = r.diameter;
                    o.mag = r.mag < 90 ? r.mag : 0.0;
                    o.name = r.name;
                    o.alias = r.alias;
                    o.catalog = std::string(cat).substr(0, std::string(cat).find('.'));
                    res.objects.push_back(o);
                }
            }
        }

        // Brightest stars: named (V) first where both catalogues have one.
        std::vector<AnnotatedStar> cand = named;
        for (const auto &g : gp) {
            bool near_named = false;
            for (const auto &a : named)
                if ((a.x - g.x) * (a.x - g.x) + (a.y - g.y) * (a.y - g.y) < 64) { near_named = true; break; }
            if (near_named) continue;
            AnnotatedStar a;
            a.x = g.x; a.y = g.y; a.ra = g.ra; a.dec = g.dec; a.mag = g.mag; a.band = "G";
            cand.push_back(a);
        }
        std::sort(cand.begin(), cand.end(),
                  [](const AnnotatedStar &a, const AnnotatedStar &b) { return a.mag < b.mag; });
        // A bright star is listed only when the image has a star at its
        // place (detail::confirm_bright_star).
        for (auto &c : cand) {
            if (static_cast<int>(res.bright.size()) >= opt.bright_stars) break;
            const double off = detail::confirm_bright_star(det, c.x, c.y);
            if (off < 0) {
                ++res.bright_unconfirmed;
                continue;
            }
            c.offset_px = off;
            res.bright.push_back(c);
        }

        // ── Canvas ──
        const double scale = std::min(1.0, static_cast<double>(std::max(400, opt.max_width)) / W);
        const int w = std::max(1, static_cast<int>(std::lround(W * scale)));
        const int h = std::max(1, static_cast<int>(std::lround(H * scale)));
        cv::Mat full(H, W, CV_8UC3);
        for (int y = 0; y < H; ++y) {
            // FITS row 0 is the bottom of the picture.
            cv::Vec3b *row = full.ptr<cv::Vec3b>(H - 1 - y);
            for (int x = 0; x < W; ++x) {
                auto q = [](float v) {
                    if (!std::isfinite(v)) return static_cast<uchar>(0);
                    return static_cast<uchar>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
                };
                row[x] = cv::Vec3b(q((*in.B)(y, x)), q((*in.G)(y, x)), q((*in.R)(y, x)));
            }
        }
        cv::Mat img;
        if (scale < 1.0) cv::resize(full, img, cv::Size(w, h), 0, 0, cv::INTER_AREA);
        else img = full;
        full.release();
        const int panel = w > h ? static_cast<int>(0.36 * w) : static_cast<int>(0.5 * w);
        cv::Mat canvas(h, w + panel, CV_8UC3, cv::Scalar(20, 16, 14));
        img.copyTo(canvas(cv::Rect(0, 0, w, h)));

        const int fs_px = std::max(12, h / 70);
        const int font = cv::FONT_HERSHEY_SIMPLEX;
        const double fscale = fs_px / 22.0;
        const double fscale_s = fscale * 0.8;
        const int thick = std::max(1, static_cast<int>(std::lround(fscale * 1.4)));
        const int thick_s = std::max(1, static_cast<int>(std::lround(fscale_s * 1.4)));
        const int line_w = std::max(1, fs_px / 12);
        auto P = [&](double x, double y) {
            return cv::Point(static_cast<int>(std::lround(x * scale)),
                             static_cast<int>(std::lround((H - 1 - y) * scale)));
        };
        auto text = [&](const std::string &t, cv::Point org, double fsz, int th,
                        const cv::Scalar &col) {
            cv::putText(canvas, t, org + cv::Point(1, 1), font, fsz, cv::Scalar(0, 0, 0), th + 1, cv::LINE_AA);
            cv::putText(canvas, t, org, font, fsz, col, th, cv::LINE_AA);
        };
        std::vector<std::array<int, 4>> taken;
        auto label = [&](cv::Point at, int gap, const std::string &t, double fsz, int th,
                         const cv::Scalar &col) {
            int base = 0;
            const cv::Size ts = cv::getTextSize(t, font, fsz, th, &base);
            const auto tl = detail::place_label(at.x, at.y, ts.width + 4, ts.height + base + 4,
                                                gap, w, h, taken);
            text(t, cv::Point(tl.first + 2, tl.second + 2 + ts.height), fsz, th, col);
        };

        const cv::Scalar dso_col(255, 200, 120), star_col(120, 215, 255), faint_col(140, 255, 140);
        // Markers first, so labels avoid them.
        struct Mark { cv::Point p; int r; };
        std::vector<Mark> obj_marks, star_marks, faint_marks;
        for (const auto &o : res.objects) {
            int r = static_cast<int>(std::lround(o.diameter_arcmin * 60.0 / res.pixel_scale_arcsec / 2.0 * scale));
            if (r > std::max(w, h)) r = 0;  // larger than the frame
            else r = std::max(r, 12);
            obj_marks.push_back({P(o.x, o.y), r});
        }
        for (const auto &s : res.bright) {
            const int r = static_cast<int>(std::lround(fs_px * 0.6 + std::max(0.0, 7.0 - s.mag) * fs_px * 0.12));
            star_marks.push_back({P(s.x, s.y), r});
            taken.push_back({star_marks.back().p.x - r, star_marks.back().p.y - r, 2 * r, 2 * r});
        }
        for (const auto &s : res.faint) {
            const int r = std::max(6, fs_px / 3);
            faint_marks.push_back({P(s.x, s.y), r});
            taken.push_back({faint_marks.back().p.x - r, faint_marks.back().p.y - r, 2 * r, 2 * r});
        }
        for (size_t i = 0; i < res.objects.size(); ++i) {
            const auto &m = obj_marks[i];
            if (m.r > 0) cv::circle(canvas, m.p, m.r, dso_col, line_w, cv::LINE_AA);
            const auto &o = res.objects[i];
            const std::string al = first_alias(o.alias);
            const bool al_is_catalog = al.rfind("NGC", 0) == 0 || al.rfind("IC", 0) == 0 || al.rfind("Sh2", 0) == 0;
            const std::string t = (!al.empty() && !al_is_catalog) ? o.name + "  " + al : o.name;
            // Label at the top of the circle (or at the centre for huge ones).
            const cv::Point at = m.r > 0 ? m.p - cv::Point(0, m.r) : m.p;
            label(at, 4, t, fscale, thick, dso_col);
        }
        for (size_t i = 0; i < res.bright.size(); ++i) {
            const auto &m = star_marks[i];
            cv::circle(canvas, m.p, m.r, star_col, line_w, cv::LINE_AA);
            const auto &s = res.bright[i];
            label(m.p, m.r + 2, (s.name.empty() ? "" : s.name + "  ") + s.band + " " + fmt("%.1f", s.mag),
                  fscale_s, thick_s, star_col);
        }
        for (size_t i = 0; i < res.faint.size(); ++i) {
            const auto &m = faint_marks[i];
            cv::rectangle(canvas, m.p - cv::Point(m.r, m.r), m.p + cv::Point(m.r, m.r), faint_col, line_w, cv::LINE_AA);
            label(m.p, m.r + 2, "G " + fmt("%.1f", res.faint[i].mag), fscale_s, thick_s, faint_col);
        }

        // ── Panel ──
        const int X0 = w + static_cast<int>(0.05 * panel);
        const int X1 = X0 + static_cast<int>(0.40 * panel);
        const int lh = static_cast<int>(fs_px * 1.7);
        int yv = static_cast<int>(0.03 * h) + fs_px;
        const cv::Scalar key_col(160, 150, 150), val_col(210, 210, 210), head_col(255, 255, 255);
        auto head = [&](const std::string &t) {
            yv += lh / 2;
            text(t, cv::Point(X0, yv + fs_px / 4), fscale * 1.25, thick + 1, head_col);
            yv += static_cast<int>(lh * 1.35);
        };
        auto row = [&](const std::string &k, const std::string &v, const cv::Scalar &col) {
            if (yv > h - 2 * lh) return;
            text(k, cv::Point(X0, yv), fscale, thick, key_col);
            // A value too wide for its column is set smaller.
            int base = 0;
            const int avail = w + panel - X1 - static_cast<int>(0.03 * panel);
            const int tw = cv::getTextSize(v, font, fscale, thick, &base).width;
            const double vs = tw > avail && tw > 0 ? fscale * avail / tw : fscale;
            text(v, cv::Point(X1, yv), vs, std::max(1, static_cast<int>(std::lround(thick * vs / fscale))), col);
            yv += lh;
        };
        head(in.title.empty() ? std::string("tile_compile") : in.title);
        for (const auto &kv : in.info_rows) row(kv.first, kv.second, val_col);
        row("Pixel scale", fmt("%.2f\"/px", res.pixel_scale_arcsec), val_col);
        row("Image", std::to_string(W) + " x " + std::to_string(H) + " px", val_col);
        row("Field", fmt("%.2f", W * res.pixel_scale_arcsec / 3600.0) + " x " +
                         fmt("%.2f deg", H * res.pixel_scale_arcsec / 3600.0), val_col);
        row("Center RA", fmt_ra(res.center_ra), val_col);
        row("Center Dec", fmt_dec(res.center_dec), val_col);
        row("Rotation", fmt("%.1f deg", wcs.rotation_deg()), val_col);
        head("Measured");
        row("Background", fmt("%.1f", res.background), val_col);
        row("Noise sigma", fmt("%.2f", res.noise_sigma) +
                               (res.background > 0 ? fmt(" (%.2f %% of bg)", 100.0 * res.noise_sigma / res.background) : std::string()),
            val_col);
        if (res.fwhm_px > 0)
            row("FWHM", fmt("%.2f px", res.fwhm_px) + fmt(" = %.1f\"", res.fwhm_px * res.pixel_scale_arcsec), val_col);
        if (res.position_stars > 0)
            row("Position check", fmt("%.2f px rms, ", res.position_rms_px) +
                                      std::to_string(res.position_stars) + " stars", val_col);
        if (res.faintest_mag > 0) {
            row("Faintest verified", fmt("G %.2f", res.faintest_mag) +
                                         (res.limit_capped_by_catalog ? " (catalog limit)" : ""),
                faint_col);
        } else if (res.gaia_stars > 0) {
            row("Faintest verified", "-", faint_col);
        }
        for (const auto &kv : in.process_rows) row(kv.first, kv.second, val_col);
        // The two lists share what is left of the panel: the objects get at
        // least a few lines, a cut list ends with "+N more".
        auto objs = res.objects;
        std::stable_sort(objs.begin(), objs.end(), [](const AnnotatedObject &a, const AnnotatedObject &b) {
            if ((a.catalog == "messier") != (b.catalog == "messier")) return a.catalog == "messier";
            return a.diameter_arcmin > b.diameter_arcmin;
        });
        const int head_lines = 2;
        int room = (h - 2 * lh - yv) / lh;
        int nb = std::min<int>(10, static_cast<int>(res.bright.size()));
        int no = static_cast<int>(objs.size());
        const int need = (nb ? nb + head_lines : 0) + (no ? no + head_lines : 0);
        if (need > room) {
            const int lists = (nb ? 1 : 0) + (no ? 1 : 0);
            int avail = std::max(0, room - lists * head_lines);
            int show_o = no ? std::min(no, std::max(3, avail / 2)) : 0;
            int show_b = std::max(0, std::min(nb, avail - show_o));
            if (show_b < nb && nb) show_o = std::min(no, avail - show_b);
            if (show_o < no) show_o = std::max(0, show_o - 1);  // room for "+N more"
            nb = show_b;
            no = show_o;
        }
        if (nb > 0) {
            head("Brightest stars");
            for (int i = 0; i < nb; ++i) {
                const auto &st = res.bright[static_cast<size_t>(i)];
                row(st.band + fmt(" %.2f", st.mag), st.name.empty() ? "-" : st.name, star_col);
            }
        }
        if (!objs.empty()) {
            head("Objects");
            for (int i = 0; i < no; ++i) {
                const auto &o = objs[static_cast<size_t>(i)];
                std::string v = o.diameter_arcmin >= 1.0   ? fmt("%.0f'", o.diameter_arcmin)
                                : o.diameter_arcmin > 0.0 ? fmt("%.1f'", o.diameter_arcmin)
                                                          : std::string();
                if (o.mag > 0) v += (v.empty() ? "" : "  ") + fmt("mag %.1f", o.mag);
                row(o.name, v.empty() ? "-" : v, dso_col);
            }
            if (no < static_cast<int>(objs.size()))
                row("+" + std::to_string(objs.size() - static_cast<size_t>(no)) + " more", "", dso_col);
        }
        std::string src = "Gaia DR3 (Siril)";
        if (!res.object_catalog_dir.empty()) src += " - OpenNGC (Siril)";
        src += " - tile_compile";
        text(src, cv::Point(X0, h - fs_px), fscale_s, thick_s, cv::Scalar(120, 110, 110));

        // Encoded in memory and written through fs::path, so a run directory
        // with non-ASCII characters works on Windows too; atomic replace.
        std::vector<uchar> jpg;
        const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, std::clamp(opt.jpeg_quality, 10, 100)};
        if (!cv::imencode(".jpg", canvas, jpg, params) || jpg.empty()) {
            res.status = "write_failed";
            res.error = "JPEG encoding failed";
            return res;
        }
        try {
            std::error_code ec;
            if (!out_jpg.parent_path().empty()) fs::create_directories(out_jpg.parent_path(), ec);
            core::write_text_atomic(out_jpg, std::string(jpg.begin(), jpg.end()));
        } catch (const std::exception &e) {
            res.status = "write_failed";
            res.error = e.what();
            return res;
        }
        res.output = out_jpg.string();
        res.status = "ok";
    } catch (const std::exception &e) {
        res.status = "error";
        res.error = e.what();
    }
    return res;
}

}  // namespace tile_compile::astrometry
