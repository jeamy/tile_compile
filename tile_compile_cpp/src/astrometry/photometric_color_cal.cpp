#include "tile_compile/astrometry/photometric_color_cal.hpp"
#include "tile_compile/astrometry/detail/photometric_color_cal_detail.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/image/background_extraction.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <vector>

namespace tile_compile::astrometry {

namespace {

namespace image = tile_compile::image;

struct PlaneFit {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double mx = 0.0;
    double my = 0.0;
    bool ok = false;
};

/// @brief Implements fit sky plane huber.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static PlaneFit fit_sky_plane_huber(const std::vector<double> &xs,
                                    const std::vector<double> &ys,
                                    const std::vector<double> &vs,
                                    double huber_delta,
                                    int max_iters) {
    PlaneFit pf;
    const size_t n = vs.size();
    if (n < 20) return pf;

    for (size_t i = 0; i < n; ++i) {
        pf.mx += xs[i];
        pf.my += ys[i];
    }
    pf.mx /= static_cast<double>(n);
    pf.my /= static_cast<double>(n);

    std::vector<double> w(n, 1.0);

    auto solve_wls = [&](double &a, double &b, double &c) -> bool {
        double S00 = 0.0, S01 = 0.0, S02 = 0.0, S11 = 0.0, S12 = 0.0, S22 = 0.0;
        double T0 = 0.0, T1 = 0.0, T2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double wi = w[i];
            const double X = xs[i] - pf.mx;
            const double Y = ys[i] - pf.my;
            S00 += wi;
            S01 += wi * X;
            S02 += wi * Y;
            S11 += wi * X * X;
            S12 += wi * X * Y;
            S22 += wi * Y * Y;
            const double vi = vs[i];
            T0 += wi * vi;
            T1 += wi * vi * X;
            T2 += wi * vi * Y;
        }

        double A[3][4] = {
            {S00, S01, S02, T0},
            {S01, S11, S12, T1},
            {S02, S12, S22, T2},
        };

        for (int r = 0; r < 3; ++r) {
            int piv = r;
            for (int rr = r + 1; rr < 3; ++rr) {
                if (std::fabs(A[rr][r]) > std::fabs(A[piv][r])) piv = rr;
            }
            if (std::fabs(A[piv][r]) < 1e-12) return false;
            if (piv != r) {
                for (int c0 = r; c0 < 4; ++c0) std::swap(A[r][c0], A[piv][c0]);
            }

            const double div = A[r][r];
            for (int c0 = r; c0 < 4; ++c0) A[r][c0] /= div;
            for (int rr = 0; rr < 3; ++rr) {
                if (rr == r) continue;
                const double f = A[rr][r];
                for (int c0 = r; c0 < 4; ++c0) A[rr][c0] -= f * A[r][c0];
            }
        }

        a = A[0][3];
        b = A[1][3];
        c = A[2][3];
        return true;
    };

    double a = 0.0, b = 0.0, c = 0.0;
    if (!solve_wls(a, b, c)) return pf;

    for (int it = 0; it < std::max(1, max_iters); ++it) {
        std::vector<double> r(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            const double X = xs[i] - pf.mx;
            const double Y = ys[i] - pf.my;
            r[i] = vs[i] - (a + b * X + c * Y);
        }

        std::vector<double> absr = r;
        for (double &v : absr) v = std::fabs(v);
        std::sort(absr.begin(), absr.end());
        double mad = absr[absr.size() / 2] * 1.4826;
        mad = std::max(1e-9, mad);
        const double delta = std::max(1e-6, huber_delta * mad);

        for (size_t i = 0; i < n; ++i) {
            const double ar = std::fabs(r[i]);
            w[i] = (ar <= delta) ? 1.0 : (delta / ar);
        }

        const double a_prev = a;
        const double b_prev = b;
        const double c_prev = c;
        if (!solve_wls(a, b, c)) return pf;

        const double step = std::fabs(a - a_prev) + std::fabs(b - b_prev) + std::fabs(c - c_prev);
        if (step < 1e-8) break;
    }

    pf.a = a;
    pf.b = b;
    pf.c = c;
    pf.ok = true;
    return pf;
}

// Shared per-pixel driver of the PCC apply loops: pixels outside the output
// mask become 0, non-finite pixels become NaN; every other pixel is passed to
// `body(y, x, idx, r0, g0, b0)`, which returns true when it counts the pixel
// as valid. Row-major order and per-pixel arithmetic are unchanged.
template <class Body>
size_t for_each_masked_rgb_pixel(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                 int rows, int cols, bool use_output_mask,
                                 const std::vector<uint8_t> *output_mask,
                                 Body &&body) {
    size_t valid_px = 0;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const size_t idx = static_cast<size_t>(y * cols + x);
            if (use_output_mask && (*output_mask)[idx] == 0) {
                R(y, x) = 0.0f;
                G(y, x) = 0.0f;
                B(y, x) = 0.0f;
                continue;
            }
            const float r0 = R(y, x);
            const float g0 = G(y, x);
            const float b0 = B(y, x);
            if (!(std::isfinite(r0) && std::isfinite(g0) && std::isfinite(b0))) {
                const float invalid = std::numeric_limits<float>::quiet_NaN();
                R(y, x) = invalid;
                G(y, x) = invalid;
                B(y, x) = invalid;
                continue;
            }
            if (body(y, x, idx, r0, g0, b0)) ++valid_px;
        }
    }
    return valid_px;
}

} // namespace

// ─── Teff estimation from XP spectrum ───────────────────────────────────
//
// Estimate effective temperature from the Gaia XP sampled spectrum by
// fitting the ratio of blue-band to red-band integrated flux to a
// Planck function.  This avoids the need for filter curves entirely.

/// @brief Estimates teff from xp.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double estimate_teff_from_xp(const std::vector<float> &xp_flux) {
    if (xp_flux.size() != XPSAMPLED_LEN) return 0.0;

    // Integrate flux in blue (400-500nm) and red (600-700nm) bands
    double blue_sum = 0, red_sum = 0;
    int blue_n = 0, red_n = 0;
    for (int i = 0; i < XPSAMPLED_LEN; ++i) {
        double wl = XPSAMPLED_WL_START + i * XPSAMPLED_WL_STEP;
        double f = static_cast<double>(xp_flux[i]);
        if (f <= 0) continue;
        if (wl >= 400 && wl <= 500) { blue_sum += f; ++blue_n; }
        if (wl >= 600 && wl <= 700) { red_sum  += f; ++red_n;  }
    }
    if (blue_n == 0 || red_n == 0 || red_sum <= 0) return 0.0;

    double ratio = (blue_sum / blue_n) / (red_sum / red_n);

    // Map blue/red ratio to Teff using Planck function lookup.
    // Precomputed: for Planck B(λ,T), ratio of mean flux in 400-500nm
    // to mean flux in 600-700nm:
    //   T=3000K → ~0.10,  T=5000K → ~0.55,  T=7000K → ~1.05
    //   T=10000K → ~1.55, T=20000K → ~2.20, T=40000K → ~2.60
    // Use bisection on Planck function for accuracy.
    auto planck_ratio = [](double T) -> double {
        constexpr double h = 6.62607015e-34;
        constexpr double c = 2.99792458e8;
        constexpr double k = 1.380649e-23;
        double b_sum = 0, r_sum = 0;
        for (double wl = 400; wl <= 500; wl += 2.0) {
            double wl_m = wl * 1e-9;
            b_sum += (1.0 / (wl_m * wl_m * wl_m * wl_m * wl_m)) /
                     (std::exp(h * c / (wl_m * k * T)) - 1.0);
        }
        for (double wl = 600; wl <= 700; wl += 2.0) {
            double wl_m = wl * 1e-9;
            r_sum += (1.0 / (wl_m * wl_m * wl_m * wl_m * wl_m)) /
                     (std::exp(h * c / (wl_m * k * T)) - 1.0);
        }
        return (r_sum > 0) ? b_sum / r_sum : 0.0;
    };

    // Bisection: find T such that planck_ratio(T) ≈ ratio
    double T_lo = 2000, T_hi = 50000;
    for (int i = 0; i < 40; ++i) {
        double T_mid = 0.5 * (T_lo + T_hi);
        if (planck_ratio(T_mid) < ratio)
            T_lo = T_mid;
        else
            T_hi = T_mid;
    }
    double teff = 0.5 * (T_lo + T_hi);
    return (teff >= 2000 && teff <= 50000) ? teff : 0.0;
}

// ─── Blackbody temperature to linear sRGB ───────────────────────────────
//
// Converts a color temperature to linear sRGB (r,g,b) normalized so
// max(r,g,b) = 1.  Uses the CIE 1931 2° standard observer + Planck
// function → XYZ → linear sRGB (D65).
//
// This is the same approach as Siril's TempK2rgb() but without lcms2.

/// @brief Implements teff to rgb.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static void teff_to_rgb(double T, double &r, double &g, double &b) {
    r = g = b = 0;
    if (T < 1000 || T > 50000) return;

    // CIE 1931 2° color matching functions (5nm steps, 380-780nm)
    // Tabulated x̄, ȳ, z̄ — we use a simplified analytical approximation
    // (multi-lobe Gaussian fit by Wyman et al. 2013)
    auto xFit = [](double wl) -> double {
        double t1 = (wl - 442.0) * ((wl < 442.0) ? 0.0624 : 0.0374);
        double t2 = (wl - 599.8) * ((wl < 599.8) ? 0.0264 : 0.0323);
        double t3 = (wl - 501.1) * ((wl < 501.1) ? 0.0490 : 0.0382);
        return 0.362 * std::exp(-0.5*t1*t1) + 1.056 * std::exp(-0.5*t2*t2)
               - 0.065 * std::exp(-0.5*t3*t3);
    };
    auto yFit = [](double wl) -> double {
        double t1 = (wl - 568.8) * ((wl < 568.8) ? 0.0213 : 0.0247);
        double t2 = (wl - 530.9) * ((wl < 530.9) ? 0.0613 : 0.0322);
        return 0.821 * std::exp(-0.5*t1*t1) + 0.286 * std::exp(-0.5*t2*t2);
    };
    auto zFit = [](double wl) -> double {
        double t1 = (wl - 437.0) * ((wl < 437.0) ? 0.0845 : 0.0278);
        double t2 = (wl - 459.0) * ((wl < 459.0) ? 0.0385 : 0.0725);
        return 1.217 * std::exp(-0.5*t1*t1) + 0.681 * std::exp(-0.5*t2*t2);
    };

    constexpr double h = 6.62607015e-34;
    constexpr double c = 2.99792458e8;
    constexpr double k = 1.380649e-23;

    double X = 0, Y = 0, Z = 0;
    for (double wl = 380; wl <= 780; wl += 5.0) {
        double wl_m = wl * 1e-9;
        double planck = (2.0 * h * c * c / (wl_m * wl_m * wl_m * wl_m * wl_m)) /
                        (std::exp(h * c / (wl_m * k * T)) - 1.0);
        X += planck * xFit(wl);
        Y += planck * yFit(wl);
        Z += planck * zFit(wl);
    }

    // CIE XYZ → linear sRGB (D65 illuminant)
    // sRGB matrix (IEC 61966-2-1)
    r =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
    g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z;
    b =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;

    // Clamp negatives, then normalize so sum = 1.
    // Sum-normalization makes cat values comparable across different Teff
    // (unlike max=1 which changes the reference channel per star).
    r = std::max(0.0, r);
    g = std::max(0.0, g);
    b = std::max(0.0, b);
    double s = r + g + b;
    if (s > 0) { r /= s; g /= s; b /= s; }
}

// ─── Aperture photometry ────────────────────────────────────────────────

/// @brief Implements aperture flux.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
double detail::measure_aperture_flux(
    const Matrix2Df &img, double cx, double cy,
    double r_ap, double r_ann_in, double r_ann_out,
    const std::string &background_model,
    const std::vector<uint8_t> *support_mask) {
    int rows = img.rows();
    int cols = img.cols();
    const bool use_support_mask =
        (support_mask != nullptr &&
         support_mask->size() == static_cast<size_t>(rows * cols));

    int x0 = std::max(0, static_cast<int>(cx - r_ann_out - 1));
    int x1 = std::min(cols - 1, static_cast<int>(cx + r_ann_out + 1));
    int y0 = std::max(0, static_cast<int>(cy - r_ann_out - 1));
    int y1 = std::min(rows - 1, static_cast<int>(cy + r_ann_out + 1));

    double r_ap2 = r_ap * r_ap;
    double r_in2 = r_ann_in * r_ann_in;
    double r_out2 = r_ann_out * r_ann_out;

    // Collect sky annulus pixels for background estimation
    std::vector<float> sky_pixels;
    std::vector<double> sky_x;
    std::vector<double> sky_y;
    sky_x.reserve(static_cast<size_t>(std::max(1, (x1 - x0 + 1) * (y1 - y0 + 1) / 2)));
    sky_y.reserve(sky_x.capacity());
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            double dx = x - cx;
            double dy = y - cy;
            double d2 = dx * dx + dy * dy;
            if (d2 >= r_in2 && d2 <= r_out2) {
                const size_t idx = static_cast<size_t>(y * cols + x);
                if (use_support_mask && (*support_mask)[idx] == 0) {
                    continue;
                }
                float v = img(y, x);
                if (std::isfinite(v) && v > 0.0f) {
                    sky_pixels.push_back(v);
                    sky_x.push_back(static_cast<double>(x));
                    sky_y.push_back(static_cast<double>(y));
                }
            }
        }
    }

    if (sky_pixels.size() < 10) return -1.0;  // not enough sky pixels

    // Median sky background (fallback and noise guard reference)
    std::sort(sky_pixels.begin(), sky_pixels.end());
    double sky_bg_median = sky_pixels[sky_pixels.size() / 2];
    PlaneFit plane_fit{};
    bool use_plane_bg = false;

    if (background_model == "plane") {
        std::vector<double> sky_vals;
        sky_vals.reserve(sky_pixels.size());
        for (float v : sky_pixels) sky_vals.push_back(static_cast<double>(v));
        plane_fit = fit_sky_plane_huber(sky_x, sky_y, sky_vals, 1.5, 8);
        use_plane_bg = plane_fit.ok;
        if (use_plane_bg) {
            sky_bg_median = plane_fit.a + plane_fit.b * (cx - plane_fit.mx) +
                            plane_fit.c * (cy - plane_fit.my);
        }
    }

    if (!(std::isfinite(sky_bg_median) && sky_bg_median > 0.0)) return -1.0;

    // Sum aperture flux minus background.
    // For model=plane subtract the local plane value at each aperture pixel.
    double total = 0.0;
    int n_ap = 0;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            double dx = x - cx;
            double dy = y - cy;
            if (dx * dx + dy * dy <= r_ap2) {
                const size_t idx = static_cast<size_t>(y * cols + x);
                if (use_support_mask && (*support_mask)[idx] == 0) {
                    continue;
                }
                float v = img(y, x);
                if (std::isfinite(v) && v > 0.0f) {
                    double bg_here = sky_bg_median;
                    if (use_plane_bg) {
                        bg_here = plane_fit.a + plane_fit.b * (x - plane_fit.mx) +
                                  plane_fit.c * (y - plane_fit.my);
                    }
                    if (!(std::isfinite(bg_here) && bg_here > 0.0)) continue;
                    total += static_cast<double>(v) - bg_here;
                    ++n_ap;
                }
            }
        }
    }

    return (n_ap > 0) ? total : -1.0;
}

/// @brief Implements sampled high percentile.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static float sampled_high_percentile(const Matrix2Df &img, int step, float q) {
    const int rows = img.rows();
    const int cols = img.cols();
    if (rows <= 0 || cols <= 0 || step <= 0) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<float> samples;
    samples.reserve((rows / step + 1) * (cols / step + 1));
    for (int y = 0; y < rows; y += step) {
        for (int x = 0; x < cols; x += step) {
            const float v = img(y, x);
            if (std::isfinite(v) && v > 0.0f) {
                samples.push_back(v);
            }
        }
    }

    if (samples.size() < 64) {
        return std::numeric_limits<float>::infinity();
    }

    std::sort(samples.begin(), samples.end());
    q = std::clamp(q, 0.0f, 1.0f);
    const size_t idx = static_cast<size_t>(q * static_cast<float>(samples.size() - 1));
    return samples[idx];
}

/// @brief Implements annulus safe fraction.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double annulus_safe_fraction(const std::vector<uint8_t> &safe_mask,
                                    const std::vector<uint8_t> *support_mask,
                                    int rows, int cols,
                                    double cx, double cy,
                                    double r_in, double r_out) {
    if (rows <= 0 || cols <= 0 || safe_mask.empty()) return 0.0;
    const int x0 = std::max(0, static_cast<int>(cx - r_out - 1));
    const int x1 = std::min(cols - 1, static_cast<int>(cx + r_out + 1));
    const int y0 = std::max(0, static_cast<int>(cy - r_out - 1));
    const int y1 = std::min(rows - 1, static_cast<int>(cy + r_out + 1));
    const double r_in2 = r_in * r_in;
    const double r_out2 = r_out * r_out;

    int n_total = 0;
    int n_safe = 0;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const double dx = x - cx;
            const double dy = y - cy;
            const double d2 = dx * dx + dy * dy;
            if (d2 < r_in2 || d2 > r_out2) continue;
            const size_t idx = static_cast<size_t>(y * cols + x);
            if (support_mask != nullptr) {
                if (idx >= support_mask->size() || (*support_mask)[idx] == 0) continue;
            }
            ++n_total;
            if (idx < safe_mask.size() && safe_mask[idx] != 0) ++n_safe;
        }
    }
    return (n_total > 0) ? (static_cast<double>(n_safe) / static_cast<double>(n_total)) : 0.0;
}

/// @brief Implements keep largest connected component.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static int keep_largest_connected_component(std::vector<uint8_t> &mask,
                                            int rows, int cols) {
    if (rows <= 0 || cols <= 0 || mask.size() != static_cast<size_t>(rows * cols)) {
        return 0;
    }

    std::vector<uint8_t> visited(mask.size(), 0);
    std::vector<int> best_component;
    best_component.reserve(mask.size() / 2);

    const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    std::queue<int> q;
    std::vector<int> current;
    current.reserve(4096);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const int root = y * cols + x;
            if (mask[static_cast<size_t>(root)] == 0 || visited[static_cast<size_t>(root)] != 0) {
                continue;
            }

            current.clear();
            visited[static_cast<size_t>(root)] = 1;
            q.push(root);

            while (!q.empty()) {
                const int idx = q.front();
                q.pop();
                current.push_back(idx);

                const int cy = idx / cols;
                const int cx = idx - cy * cols;
                for (int k = 0; k < 8; ++k) {
                    const int nx = cx + dx8[k];
                    const int ny = cy + dy8[k];
                    if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
                    const int nidx = ny * cols + nx;
                    const size_t npos = static_cast<size_t>(nidx);
                    if (mask[npos] == 0 || visited[npos] != 0) continue;
                    visited[npos] = 1;
                    q.push(nidx);
                }
            }

            if (current.size() > best_component.size()) {
                best_component = current;
            }
        }
    }

    if (best_component.empty()) {
        std::fill(mask.begin(), mask.end(), static_cast<uint8_t>(0));
        return 0;
    }

    std::vector<uint8_t> out(mask.size(), 0);
    for (int idx : best_component) {
        out[static_cast<size_t>(idx)] = 1;
    }
    mask.swap(out);
    return static_cast<int>(best_component.size());
}

/// @brief Implements radial support fraction.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double radial_support_fraction(const std::vector<uint8_t> &mask,
                                      int rows, int cols,
                                      double cx, double cy,
                                      double r_inner, double r_outer) {
    if (rows <= 0 || cols <= 0 || mask.empty()) return 0.0;
    const int x0 = std::max(0, static_cast<int>(cx - r_outer - 1));
    const int x1 = std::min(cols - 1, static_cast<int>(cx + r_outer + 1));
    const int y0 = std::max(0, static_cast<int>(cy - r_outer - 1));
    const int y1 = std::min(rows - 1, static_cast<int>(cy + r_outer + 1));
    const double r_in2 = std::max(0.0, r_inner * r_inner);
    const double r_out2 = std::max(r_in2, r_outer * r_outer);

    int n_total = 0;
    int n_ok = 0;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const double dx = x - cx;
            const double dy = y - cy;
            const double d2 = dx * dx + dy * dy;
            if (d2 < r_in2 || d2 > r_out2) continue;
            ++n_total;
            const size_t idx = static_cast<size_t>(y * cols + x);
            if (idx < mask.size() && mask[idx] != 0) ++n_ok;
        }
    }
    return (n_total > 0) ? (static_cast<double>(n_ok) / static_cast<double>(n_total)) : 0.0;
}

/// @brief Implements blend matrix with identity per channel.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static ColorMatrix blend_matrix_with_identity_per_channel(
    const ColorMatrix &m, double alpha_r, double alpha_b) {
    alpha_r = std::clamp(alpha_r, 0.0, 1.0);
    alpha_b = std::clamp(alpha_b, 0.0, 1.0);
    // Use a neutral diagonal anchor at the current green scale (m[1][1]).
    // This preserves color-neutral fallback behavior in linear mode:
    // alpha=0 => diag(kg, kg, kg) instead of [1, kg, 1], avoiding red/magenta bias.
    const double kg = (std::isfinite(m[1][1]) && m[1][1] > 0.0) ? m[1][1] : 1.0;
    ColorMatrix out = {{{kg, 0, 0}, {0, kg, 0}, {0, 0, kg}}};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double ident = 0.0;
            if (r == 0 && c == 0) {
                ident = kg;
            } else if (r == 1 && c == 1) {
                ident = kg;
            } else if (r == 2 && c == 2) {
                ident = kg;
            }
            double a = 1.0;
            if (r == 0) {
                a = alpha_r;
            } else if (r == 2) {
                a = alpha_b;
            }
            out[r][c] = ident + a * (m[r][c] - ident);
        }
    }
    return out;
}

/// @brief Updates result matrix metrics.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static void update_result_matrix_metrics(PCCResult *res) {
    const double m00 = res->matrix[0][0];
    const double m11 = res->matrix[1][1];
    const double m22 = res->matrix[2][2];
    res->determinant = m00 * m11 * m22;
    const double s0 = std::abs(m00);
    const double s1 = std::abs(m11);
    const double s2 = std::abs(m22);
    const double s_max = std::max({s0, s1, s2});
    const double s_min = std::min({s0, s1, s2});
    res->condition_number =
        (s_min > 1.0e-12) ? (s_max / s_min)
                          : std::numeric_limits<double>::infinity();
}

/// @brief Implements measure stars.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
std::vector<StarPhotometry> measure_stars(
    const Matrix2Df &R, const Matrix2Df &G, const Matrix2Df &B,
    const WCS &wcs,
    const std::vector<GaiaStar> &catalog_stars,
    const PCCConfig &config,
    SaturationGuard *saturation) {

    std::vector<StarPhotometry> result;
    result.reserve(catalog_stars.size());

    int rows = R.rows();
    int cols = R.cols();
    double margin = config.annulus_outer_px + 2.0;

    // Reject saturation-near stars before fitting PCC: stars close to sensor
    // non-linearity bias color ratios and can drive casts in bright structures.
    const float sat_r = sampled_high_percentile(R, 8, 0.999f);
    const float sat_g = sampled_high_percentile(G, 8, 0.999f);
    const float sat_b = sampled_high_percentile(B, 8, 0.999f);
    constexpr float sat_guard_frac = 0.995f;
    SaturationGuard guard;
    // One threshold per channel, 0 = the channel rejects nothing.
    std::array<float, 3> sat_threshold = {{0.0f, 0.0f, 0.0f}};
    if (config.saturation_rule == "white_level" &&
        std::all_of(config.saturation_white_level.begin(),
                    config.saturation_white_level.end(),
                    [](double w) { return std::isfinite(w) && w > 0.0; })) {
        guard.rule = "white_level";
        for (size_t c = 0; c < 3; ++c) {
            sat_threshold[c] = static_cast<float>(config.saturation_white_fraction *
                                                  config.saturation_white_level[c]);
        }
    } else {
        if (config.saturation_rule == "white_level") {
            guard.fallback_reason = config.saturation_unproven;
        }
        const std::array<float, 3> sat = {{sat_r, sat_g, sat_b}};
        for (size_t c = 0; c < 3; ++c) {
            if (std::isfinite(sat[c]) && sat[c] > 0.0f) {
                sat_threshold[c] = sat_guard_frac * sat[c];
            }
        }
    }
    for (size_t c = 0; c < 3; ++c) guard.threshold[c] = sat_threshold[c];
    std::vector<uint8_t> common_support_mask;
    if (config.common_mask_rows == rows &&
        config.common_mask_cols == cols &&
        config.common_valid_mask.size() == static_cast<size_t>(rows * cols)) {
        common_support_mask = config.common_valid_mask;
    } else {
        std::cout << "[PCC] Warning: missing/invalid canvas mask; using full image support mask"
                  << std::endl;
        common_support_mask.assign(static_cast<size_t>(rows * cols), static_cast<uint8_t>(1));
    }
    const std::vector<uint8_t> bg_safe_mask =
        image::build_chroma_background_mask_from_rgb(R, G, B, &common_support_mask);
    const int support_before_cc =
        static_cast<int>(std::count_if(common_support_mask.begin(),
                                       common_support_mask.end(),
                                       [](uint8_t v) { return v != 0; }));
    const int support_after_cc =
        keep_largest_connected_component(common_support_mask, rows, cols);
    int common_support_count = 0;
    for (uint8_t v : common_support_mask) {
        if (v != 0) ++common_support_count;
    }
    const double common_support_fraction =
        common_support_mask.empty()
            ? 0.0
            : static_cast<double>(common_support_count) /
                  static_cast<double>(common_support_mask.size());
    int bg_safe_count_on_common_support = 0;
    const size_t n_px = std::min(bg_safe_mask.size(), common_support_mask.size());
    for (size_t i = 0; i < n_px; ++i) {
        if (bg_safe_mask[i] != 0) {
            if (common_support_mask[i] != 0) {
                ++bg_safe_count_on_common_support;
            }
        }
    }
    const double bg_safe_fraction =
        (common_support_count > 0)
            ? (static_cast<double>(bg_safe_count_on_common_support) /
               static_cast<double>(common_support_count))
            : 0.0;
    const double min_safe_annulus_fraction =
        std::clamp(0.25 + 0.50 * bg_safe_fraction, 0.25, 0.55);
    const double min_aperture_common_fraction =
        std::clamp(config.min_aperture_common_fraction, 0.50, 1.0);
    const double min_annulus_common_fraction =
        std::clamp(config.min_annulus_common_fraction, 0.30, 1.0);
    auto run_pass = [&](bool enable_bg_guard,
                        std::vector<StarPhotometry>* out_result,
                        int* n_sat_rejected,
                        int* n_common_rejected,
                        int* n_bg_mask_rejected) {
        out_result->clear();
        out_result->reserve(catalog_stars.size());
        *n_sat_rejected = 0;
        *n_common_rejected = 0;
        *n_bg_mask_rejected = 0;

        for (const auto &star : catalog_stars) {
            if (star.mag > config.mag_limit || star.mag < config.mag_bright_limit) continue;

            double px, py;
            if (!wcs.sky_to_pixel(star.ra, star.dec, px, py)) continue;
            if (px < margin || px >= cols - margin ||
                py < margin || py >= rows - margin) continue;

            const int cx = static_cast<int>(std::lround(px));
            const int cy = static_cast<int>(std::lround(py));
            float peak_r = 0.0f;
            float peak_g = 0.0f;
            float peak_b = 0.0f;
            for (int yy = std::max(0, cy - 1); yy <= std::min(rows - 1, cy + 1); ++yy) {
                for (int xx = std::max(0, cx - 1); xx <= std::min(cols - 1, cx + 1); ++xx) {
                    peak_r = std::max(peak_r, R(yy, xx));
                    peak_g = std::max(peak_g, G(yy, xx));
                    peak_b = std::max(peak_b, B(yy, xx));
                }
            }

            const bool near_sat_r = sat_threshold[0] > 0.0f && peak_r >= sat_threshold[0];
            const bool near_sat_g = sat_threshold[1] > 0.0f && peak_g >= sat_threshold[1];
            const bool near_sat_b = sat_threshold[2] > 0.0f && peak_b >= sat_threshold[2];
            if (near_sat_r || near_sat_g || near_sat_b) {
                ++(*n_sat_rejected);
                continue;
            }

            StarPhotometry sp;
            sp.ra = star.ra;
            sp.dec = star.dec;
            sp.px = px;
            sp.py = py;
            sp.mag = star.mag;
            sp.teff = star.teff;
            sp.quality_weight = 1.0;

            const double aperture_common_fraction = radial_support_fraction(
                common_support_mask, rows, cols, px, py, 0.0,
                config.aperture_radius_px);
            const double annulus_common_fraction = radial_support_fraction(
                common_support_mask, rows, cols, px, py,
                config.annulus_inner_px, config.annulus_outer_px);
            if (aperture_common_fraction < min_aperture_common_fraction ||
                annulus_common_fraction < min_annulus_common_fraction) {
                ++(*n_common_rejected);
                continue;
            }

            if (enable_bg_guard) {
                const double safe_fraction = annulus_safe_fraction(
                    bg_safe_mask, &common_support_mask, rows, cols, px, py,
                    config.annulus_inner_px, config.annulus_outer_px);
                if (safe_fraction < min_safe_annulus_fraction) {
                    ++(*n_bg_mask_rejected);
                    continue;
                }
            }

            sp.flux_r = detail::measure_aperture_flux(R, px, py, config.aperture_radius_px,
                                      config.annulus_inner_px, config.annulus_outer_px,
                                      config.background_model,
                                      &common_support_mask);
            sp.flux_g = detail::measure_aperture_flux(G, px, py, config.aperture_radius_px,
                                      config.annulus_inner_px, config.annulus_outer_px,
                                      config.background_model,
                                      &common_support_mask);
            sp.flux_b = detail::measure_aperture_flux(B, px, py, config.aperture_radius_px,
                                      config.annulus_inner_px, config.annulus_outer_px,
                                      config.background_model,
                                      &common_support_mask);

            double teff = star.teff;
            if (teff <= 0 && !star.xp_flux.empty())
                teff = estimate_teff_from_xp(star.xp_flux);
            if (teff > 0) {
                teff_to_rgb(teff, sp.cat_r, sp.cat_g, sp.cat_b);
            } else {
                sp.cat_r = sp.cat_g = sp.cat_b = 0.0;
            }

            sp.valid = (sp.flux_r > 0 && sp.flux_g > 0 && sp.flux_b > 0 &&
                        sp.cat_r > 0 && sp.cat_g > 0 && sp.cat_b > 0);
            out_result->push_back(sp);
        }
    };

    std::vector<StarPhotometry> first_pass_result;
    int first_sat_rej = 0;
    int first_common_rej = 0;
    int first_bg_rej = 0;
    run_pass(true, &first_pass_result,
             &first_sat_rej, &first_common_rej, &first_bg_rej);

    auto count_valid = [](const std::vector<StarPhotometry>& stars) {
        int n = 0;
        for (const auto& s : stars) {
            if (s.valid) ++n;
        }
        return n;
    };

    int n_sat_rejected = first_sat_rej;
    int n_common_rejected = first_common_rej;
    int n_bg_mask_rejected = first_bg_rej;
    result = std::move(first_pass_result);
    bool used_bg_guard = true;

    if (count_valid(result) < config.min_stars && first_bg_rej > 0) {
        std::vector<StarPhotometry> relaxed_result;
        int relaxed_sat_rej = 0;
        int relaxed_common_rej = 0;
        int relaxed_bg_rej = 0;
        run_pass(false, &relaxed_result,
                 &relaxed_sat_rej, &relaxed_common_rej,
                 &relaxed_bg_rej);
        if (count_valid(relaxed_result) > count_valid(result)) {
            result = std::move(relaxed_result);
            n_sat_rejected = relaxed_sat_rej;
            n_common_rejected = relaxed_common_rej;
            n_bg_mask_rejected = relaxed_bg_rej;
            used_bg_guard = false;
        }
    }

    guard.stars_rejected = n_sat_rejected;
    if (guard.rule == "white_level") {
        std::cout << "[PCC] Saturation guard: rejected=" << n_sat_rejected
                  << " rule=white_level white_r=" << config.saturation_white_level[0]
                  << " white_g=" << config.saturation_white_level[1]
                  << " white_b=" << config.saturation_white_level[2]
                  << " frac=" << config.saturation_white_fraction << std::endl;
    } else {
        std::cout << "[PCC] Saturation guard: rejected=" << n_sat_rejected
                  << " sat_r=" << sat_r << " sat_g=" << sat_g << " sat_b=" << sat_b
                  << " frac=" << sat_guard_frac << std::endl;
        if (!guard.fallback_reason.empty()) {
            std::cout << "[PCC] Saturation rule white_level not applied ("
                      << guard.fallback_reason << "); using percentile" << std::endl;
        }
    }
    if (saturation) *saturation = guard;
    std::cout << "[PCC] Common-support guard: rejected="
              << n_common_rejected
              << " min_ap=" << min_aperture_common_fraction
              << " min_ann=" << min_annulus_common_fraction
              << " support_fraction=" << common_support_fraction
              << " support_cc=" << support_after_cc << "/" << support_before_cc
              << std::endl;
    std::cout << "[PCC] Background-safe annulus guard: rejected="
              << n_bg_mask_rejected
              << " min_safe_fraction=" << min_safe_annulus_fraction
              << " bg_safe_mask_fraction=" << bg_safe_fraction
              << " enabled=" << (used_bg_guard ? "true" : "false") << std::endl;

    return result;
}

// ─── Color matrix fitting (Siril SPCC-inspired) ─────────────────────────
//
// Inspired by Siril's get_spcc_white_balance_coeffs:
//   1. Per star: measure image flux ratios (r/g, b/g) and catalog flux ratios
//   2. Robust linear fit: image_rg = a + b * catalog_rg  (repeated median)
//   3. Evaluate fit at a white reference
//   4. Normalize with green anchor (kg=1)
//
// White reference selection (critical for field-independent color correction):
//   1. Prefer white/neutral stars (Teff 5500-7000K, Sun-like) from catalog
//   2. Fallback to broader Teff range (4500-8000K) if insufficient
//   3. Last resort: use all stars but clamp to [0.8, 1.2] to prevent bias
//   4. Final fallback: neutral 1.0
//
// Why this matters:
//   - Using all-star median biases correction on red fields (IC434) → green cast
//   - Using fixed 1.0 ignores field-specific systematic shifts → color errors
//   - Using catalog-white stars gives field-independent neutral reference
//
// The repeated median fit (Siegel 1982) is breakdown-point 0.5 and
// handles both slope and intercept robustly unlike simple ratio medians.

/// @brief Implements weighted median.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double weighted_median(const std::vector<double> &vals,
                              const std::vector<double> &weights) {
    if (vals.empty() || vals.size() != weights.size()) return 0.0;
    std::vector<std::pair<double, double>> vw;
    vw.reserve(vals.size());
    double w_sum = 0.0;
    for (size_t i = 0; i < vals.size(); ++i) {
        const double w = std::max(1.0e-9, weights[i]);
        vw.emplace_back(vals[i], w);
        w_sum += w;
    }
    if (w_sum <= 0.0) return 0.0;

    std::sort(vw.begin(), vw.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    const double half = 0.5 * w_sum;
    double acc = 0.0;
    for (const auto &p : vw) {
        acc += p.second;
        if (acc >= half) return p.first;
    }
    return vw.back().first;
}

/// @brief Implements simple median.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double simple_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    std::nth_element(v.begin(), v.begin() + n / 2, v.end());
    if (n % 2 == 1) return v[n / 2];
    const double hi = v[n / 2];
    std::nth_element(v.begin(), v.begin() + n / 2 - 1, v.end());
    return 0.5 * (v[n / 2 - 1] + hi);
}

// Siegel's repeated median estimator: robust linear fit y = a + b*x.
// Breakdown point 0.5. Returns false if insufficient data.
// deviation_out = MAD of residuals after fit.
/// @brief Implements repeated median fit.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static bool repeated_median_fit(const std::vector<double> &x,
                                 const std::vector<double> &y,
                                 double &a_out, double &b_out,
                                 double &deviation_out) {
    const size_t n = x.size();
    deviation_out = 0.0;
    if (n < 3 || x.size() != y.size()) return false;

    // For each i: median over j≠i of (y[j]-y[i])/(x[j]-x[i])
    std::vector<double> slopes_i;
    slopes_i.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> slopes_j;
        slopes_j.reserve(n - 1);
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const double dx = x[j] - x[i];
            if (std::abs(dx) < 1.0e-15) continue;
            slopes_j.push_back((y[j] - y[i]) / dx);
        }
        if (slopes_j.empty()) continue;
        slopes_i.push_back(simple_median(slopes_j));
    }
    if (slopes_i.size() < 3) return false;

    b_out = simple_median(slopes_i);

    // Intercept: median of (y[i] - b*x[i])
    std::vector<double> intercepts;
    intercepts.reserve(n);
    for (size_t i = 0; i < n; ++i)
        intercepts.push_back(y[i] - b_out * x[i]);
    a_out = simple_median(intercepts);

    // MAD of residuals
    std::vector<double> resid;
    resid.reserve(n);
    for (size_t i = 0; i < n; ++i)
        resid.push_back(std::abs(y[i] - (a_out + b_out * x[i])));
    deviation_out = 1.4826 * simple_median(resid);
    return true;
}

// Weighted robust location estimator with iterative sigma clipping around
// weighted median / weighted MAD.
/// @brief Implements robust mean weighted.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double robust_mean_weighted(std::vector<double> &data,
                                   std::vector<double> &weights,
                                   double sigma,
                                   double &deviation_out) {
    deviation_out = 0.0;
    if (data.empty() || data.size() != weights.size()) return 0.0;

    for (int iter = 0; iter < 5; ++iter) {
        const int n = static_cast<int>(data.size());
        if (n < 3) break;
        const double center = weighted_median(data, weights);

        std::vector<double> devs;
        devs.reserve(data.size());
        for (double v : data) devs.push_back(std::abs(v - center));
        const double mad = 1.4826 * weighted_median(devs, weights);
        if (mad < 1.0e-15) break;

        const double threshold = sigma * mad;
        std::vector<double> kept_data;
        std::vector<double> kept_weights;
        kept_data.reserve(data.size());
        kept_weights.reserve(weights.size());
        for (size_t i = 0; i < data.size(); ++i) {
            if (std::abs(data[i] - center) <= threshold) {
                kept_data.push_back(data[i]);
                kept_weights.push_back(weights[i]);
            }
        }
        if (static_cast<int>(kept_data.size()) < 3) break;
        if (kept_data.size() == data.size()) break;
        data.swap(kept_data);
        weights.swap(kept_weights);
    }

    const double center = weighted_median(data, weights);
    double dev_sum = 0.0;
    double w_sum = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        const double w = std::max(1.0e-9, weights[i]);
        dev_sum += w * std::abs(data[i] - center);
        w_sum += w;
    }
    deviation_out = (w_sum > 0.0) ? (dev_sum / w_sum) : 0.0;
    return center;
}

// Recompute robust log-chroma residuals for the actually applied PCC matrix.
/// @brief Implements recompute residual rms for matrix.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static double recompute_residual_rms_for_matrix(const std::vector<StarPhotometry> &stars,
                                                const ColorMatrix &matrix,
                                                double sigma_clip,
                                                int *n_used_out) {
    if (n_used_out != nullptr) *n_used_out = 0;

    std::vector<double> d_rg_vec;
    std::vector<double> d_bg_vec;
    std::vector<double> w_rg_vec;
    std::vector<double> w_bg_vec;
    d_rg_vec.reserve(stars.size());
    d_bg_vec.reserve(stars.size());
    w_rg_vec.reserve(stars.size());
    w_bg_vec.reserve(stars.size());

    for (const auto &s : stars) {
        if (!(s.valid &&
              s.flux_r > 0.0 && s.flux_g > 0.0 && s.flux_b > 0.0 &&
              s.cat_r > 0.0 && s.cat_g > 0.0 && s.cat_b > 0.0)) {
            continue;
        }

        const double fr = s.flux_r;
        const double fg = s.flux_g;
        const double fb = s.flux_b;
        const double mr = matrix[0][0] * fr + matrix[0][1] * fg + matrix[0][2] * fb;
        const double mg = matrix[1][0] * fr + matrix[1][1] * fg + matrix[1][2] * fb;
        const double mb = matrix[2][0] * fr + matrix[2][1] * fg + matrix[2][2] * fb;
        if (!(std::isfinite(mr) && std::isfinite(mg) && std::isfinite(mb) &&
              mr > 0.0 && mg > 0.0 && mb > 0.0)) {
            continue;
        }

        const double meas_rg = mr / mg;
        const double meas_bg = mb / mg;
        const double cat_rg = s.cat_r / s.cat_g;
        const double cat_bg = s.cat_b / s.cat_g;
        if (!(meas_rg > 0.0 && meas_bg > 0.0 && cat_rg > 0.0 && cat_bg > 0.0)) {
            continue;
        }

        const double w = std::clamp(s.quality_weight, 1.0e-3, 10.0);
        d_rg_vec.push_back(std::log(cat_rg) - std::log(meas_rg));
        d_bg_vec.push_back(std::log(cat_bg) - std::log(meas_bg));
        w_rg_vec.push_back(w);
        w_bg_vec.push_back(w);
    }

    if (d_rg_vec.size() < 3 || d_bg_vec.size() < 3) {
        return std::numeric_limits<double>::infinity();
    }

    double dev_rg = 0.0;
    double dev_bg = 0.0;
    (void)robust_mean_weighted(d_rg_vec, w_rg_vec, sigma_clip, dev_rg);
    (void)robust_mean_weighted(d_bg_vec, w_bg_vec, sigma_clip, dev_bg);
    if (n_used_out != nullptr) {
        *n_used_out = static_cast<int>(std::min(d_rg_vec.size(), d_bg_vec.size()));
    }
    return std::max(dev_rg, dev_bg);
}

/// @brief Implements fit color matrix.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
PCCResult fit_color_matrix(const std::vector<StarPhotometry> &stars,
                           const PCCConfig &config) {
    PCCResult res;
    res.success = false;
    res.matrix = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};  // identity default
    res.n_stars_matched = 0;
    res.n_stars_used = 0;
    res.residual_rms = 0.0;
    res.determinant = 1.0;
    res.condition_number = 1.0;

    // Collect valid stars
    std::vector<const StarPhotometry*> valid;
    for (const auto &s : stars) {
        if (s.valid && s.flux_r > 0 && s.flux_g > 0 && s.flux_b > 0 &&
            s.cat_r > 0 && s.cat_g > 0 && s.cat_b > 0)
            valid.push_back(&s);
    }

    res.n_stars_matched = static_cast<int>(valid.size());

    if (static_cast<int>(valid.size()) < config.min_stars) {
        res.error_message = "Not enough valid stars (" +
                            std::to_string(valid.size()) + " < " +
                            std::to_string(config.min_stars) + ")";
        return res;
    }

    // Siril-like robust ratio fit:
    // fit image ratios vs catalog ratios, then evaluate at an adaptive
    // white reference derived from the catalog colors present in this frame.
    std::vector<double> cat_rg_vec, img_rg_vec;
    std::vector<double> cat_bg_vec, img_bg_vec;
    std::vector<double> w_vec;
    cat_rg_vec.reserve(valid.size());
    img_rg_vec.reserve(valid.size());
    cat_bg_vec.reserve(valid.size());
    img_bg_vec.reserve(valid.size());
    w_vec.reserve(valid.size());

    for (const auto *s : valid) {
        if (!(s->flux_r > 0.0 && s->flux_g > 0.0 && s->flux_b > 0.0 &&
              s->cat_r > 0.0 && s->cat_g > 0.0 && s->cat_b > 0.0)) {
            continue;
        }
        const double meas_rg = s->flux_r / s->flux_g;
        const double meas_bg = s->flux_b / s->flux_g;
        const double c_rg = s->cat_r / s->cat_g;
        const double c_bg = s->cat_b / s->cat_g;
        if (!(std::isfinite(meas_rg) && meas_rg > 0.0 &&
              std::isfinite(meas_bg) && meas_bg > 0.0 &&
              std::isfinite(c_rg) && c_rg > 0.0 &&
              std::isfinite(c_bg) && c_bg > 0.0)) {
            continue;
        }
        const double w = std::clamp(s->quality_weight, 1.0e-3, 10.0);
        cat_rg_vec.push_back(c_rg);
        img_rg_vec.push_back(meas_rg);
        cat_bg_vec.push_back(c_bg);
        img_bg_vec.push_back(meas_bg);
        w_vec.push_back(w);
    }

    if (cat_rg_vec.size() < static_cast<size_t>(config.min_stars)) {
        res.error_message = "Not enough valid stars for adaptive-ratio PCC fit";
        return res;
    }

    double a_rg = 0.0, b_rg = 1.0, dev_rg = 0.0;
    double a_bg = 0.0, b_bg = 1.0, dev_bg = 0.0;
    if (!repeated_median_fit(cat_rg_vec, img_rg_vec, a_rg, b_rg, dev_rg)) {
        res.error_message = "repeated_median_fit failed for R/G";
        return res;
    }
    if (!repeated_median_fit(cat_bg_vec, img_bg_vec, a_bg, b_bg, dev_bg)) {
        res.error_message = "repeated_median_fit failed for B/G";
        return res;
    }

    // Select white reference from catalog-neutral stars (Teff ≈ Sun-like).
    // This avoids bias from fields dominated by red (IC434) or blue stars.
    // Fallback: use all stars with clamping, then neutral 1.0 as last resort.
    std::vector<double> white_cat_rg, white_cat_bg, white_weights;
    white_cat_rg.reserve(valid.size());
    white_cat_bg.reserve(valid.size());
    white_weights.reserve(valid.size());

    // Pass 1: Select white stars (Teff 5500-7000K, Sun-like)
    // Note: teff=0 means unknown temperature, skip those stars in this pass
    for (const auto *s : valid) {
        const double teff = static_cast<double>(s->teff);
        
        if (teff >= 5500.0 && teff <= 7000.0) {
            const double c_rg = s->cat_r / s->cat_g;
            const double c_bg = s->cat_b / s->cat_g;
            if (std::isfinite(c_rg) && c_rg > 0.0 &&
                std::isfinite(c_bg) && c_bg > 0.0) {
                white_cat_rg.push_back(c_rg);
                white_cat_bg.push_back(c_bg);
                white_weights.push_back(std::clamp(s->quality_weight, 1.0e-3, 10.0));
            }
        }
    }

    double wrg = 1.0, wbg = 1.0;
    std::string ref_method = "neutral_default";

    if (white_cat_rg.size() >= 5) {
        // Sufficient white stars found
        wrg = weighted_median(white_cat_rg, white_weights);
        wbg = weighted_median(white_cat_bg, white_weights);
        ref_method = "white_stars_5500_7000K";
    } else if (!valid.empty()) {
        // Pass 2: Fallback to broader Teff range (4500-8000K)
        white_cat_rg.clear();
        white_cat_bg.clear();
        white_weights.clear();
        for (const auto *s : valid) {
            const double teff = static_cast<double>(s->teff);
            
            if (teff >= 4500.0 && teff <= 8000.0) {
                const double c_rg = s->cat_r / s->cat_g;
                const double c_bg = s->cat_b / s->cat_g;
                if (std::isfinite(c_rg) && c_rg > 0.0 &&
                    std::isfinite(c_bg) && c_bg > 0.0) {
                    white_cat_rg.push_back(c_rg);
                    white_cat_bg.push_back(c_bg);
                    white_weights.push_back(std::clamp(s->quality_weight, 1.0e-3, 10.0));
                }
            }
        }
        
        if (white_cat_rg.size() >= 3) {
            wrg = weighted_median(white_cat_rg, white_weights);
            wbg = weighted_median(white_cat_bg, white_weights);
            ref_method = "white_stars_broad_4500_8000K";
        } else {
            // Pass 3: Use all stars but clamp to prevent extreme bias
            wrg = weighted_median(cat_rg_vec, w_vec);
            wbg = weighted_median(cat_bg_vec, w_vec);
            wrg = std::clamp(wrg, 0.80, 1.20);
            wbg = std::clamp(wbg, 0.80, 1.20);
            ref_method = "all_stars_clamped";
        }
    }

    // Ensure valid reference point
    if (!(std::isfinite(wrg) && wrg > 0.0)) wrg = 1.0;
    if (!(std::isfinite(wbg) && wbg > 0.0)) wbg = 1.0;

    double kw_r = 1.0 / (a_rg + b_rg * wrg);
    double kw_g = 1.0;
    double kw_b = 1.0 / (a_bg + b_bg * wbg);
    if (!std::isfinite(kw_r) || kw_r <= 0.0 ||
        !std::isfinite(kw_b) || kw_b <= 0.0) {
        res.error_message = "Degenerate PCC fit: non-positive adaptive-ratio scale factor";
        return res;
    }

    const double raw_k_max = std::max(1.0, static_cast<double>(config.k_max));
    kw_r = std::min(kw_r, raw_k_max);
    kw_g = std::min(kw_g, raw_k_max);
    kw_b = std::min(kw_b, raw_k_max);

    // Anchor gains to green (kg = 1) instead of max-normalizing all channels.
    // Max-normalization can push m11 away from 1 and, in combination with
    // strong damping, collapse PCC to a near-gray global scale.
    // Green anchoring keeps the PCC matrix photometrically interpretable:
    //   measured_rg * kw_r  -> target_rg
    //   measured_bg * kw_b  -> target_bg
    // while preserving kg as the chromatic reference channel.
    const double kg_anchor = std::max(1.0e-6, kw_g);
    kw_r = std::max(1.0e-3, kw_r / kg_anchor);
    kw_g = 1.0;
    kw_b = std::max(1.0e-3, kw_b / kg_anchor);
    kw_r = std::min(kw_r, raw_k_max);
    kw_b = std::min(kw_b, raw_k_max);

    std::cout << "[PCC] White reference: wrg=" << wrg
              << " wbg=" << wbg
              << " method=" << ref_method
              << " white_stars=" << white_cat_rg.size() << std::endl;
    std::cout << "[PCC] Repeated-median fit R/G: a=" << a_rg
              << " b=" << b_rg << " dev=" << dev_rg << std::endl;
    std::cout << "[PCC] Repeated-median fit B/G: a=" << a_bg
              << " b=" << b_bg << " dev=" << dev_bg << std::endl;
    std::cout << "[PCC] Scale factors after green-anchor norm: R=" << kw_r
              << " G=" << kw_g << " B=" << kw_b
              << " (raw_k_max=" << raw_k_max << ")" << std::endl;

    res.matrix = {{{kw_r, 0, 0}, {0, kw_g, 0}, {0, 0, kw_b}}};
    res.n_stars_used = static_cast<int>(cat_rg_vec.size());
    int residual_used = 0;
    res.residual_rms =
        recompute_residual_rms_for_matrix(stars, res.matrix, config.sigma_clip, &residual_used);
    if (residual_used > 0) {
        res.n_stars_used = residual_used;
    }
    res.determinant = kw_r * kw_g * kw_b;
    const double s0 = std::abs(kw_r);
    const double s1 = std::abs(kw_g);
    const double s2 = std::abs(kw_b);
    const double s_max = std::max({s0, s1, s2});
    const double s_min = std::min({s0, s1, s2});
    res.condition_number =
        (s_min > 1.0e-12) ? (s_max / s_min) : std::numeric_limits<double>::infinity();

    std::cout << "[PCC] Matrix stability: det=" << res.determinant
              << " cond=" << res.condition_number
              << " residual=" << res.residual_rms << std::endl;

    if (!std::isfinite(res.determinant) || res.determinant <= 0.0) {
        res.error_message = "Unstable PCC matrix: non-positive determinant";
        return res;
    }
    if (!std::isfinite(res.condition_number) ||
        res.condition_number > config.max_condition_number) {
        res.error_message = "Unstable PCC matrix: condition number " +
                            std::to_string(res.condition_number) + " exceeds " +
                            std::to_string(config.max_condition_number);
        return res;
    }
    if (!std::isfinite(res.residual_rms) ||
        res.residual_rms > config.max_residual_rms) {
        res.error_message = "PCC residual RMS " + std::to_string(res.residual_rms) +
                            " exceeds " + std::to_string(config.max_residual_rms);
        return res;
    }

    res.success = true;
    std::cout << "[PCC] Scale factors: R=" << kw_r
              << " G=" << kw_g << " B=" << kw_b << std::endl;
    return res;
}

// ─── Apply color matrix ─────────────────────────────────────────────────

// Estimate per-channel background as the median of a subsample
/// @brief Estimates background.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static float estimate_background(const Matrix2Df &img,
                                 const std::vector<uint8_t> *valid_mask = nullptr) {
    int rows = img.rows();
    int cols = img.cols();
    const bool use_mask =
        (valid_mask != nullptr &&
         valid_mask->size() == static_cast<size_t>(rows * cols));
    // Sample every 8th pixel for speed
    std::vector<float> samples;
    samples.reserve((rows / 8 + 1) * (cols / 8 + 1));
    for (int y = 0; y < rows; y += 8)
        for (int x = 0; x < cols; x += 8)
        {
            const size_t idx = static_cast<size_t>(y * cols + x);
            if (use_mask && (*valid_mask)[idx] == 0) {
                continue;
            }
            float v = img(y, x);
            if (std::isfinite(v) && v > 0.0f) {
                samples.push_back(v);
            }
        }
    if (samples.empty())
        return 0.0f;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

/// @brief Implements percentile sorted.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static float percentile_sorted(const std::vector<float> &sorted, float q) {
    if (sorted.empty()) return 0.0f;
    if (q <= 0.0f) return sorted.front();
    if (q >= 1.0f) return sorted.back();
    const size_t idx = static_cast<size_t>(q * static_cast<float>(sorted.size() - 1));
    return sorted[idx];
}

constexpr float kShadowAttenFloor = 0.10f;
constexpr float kHighlightAttenFloor = 0.25f;

/// @brief Implements box blur with valid mask.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static std::vector<float> box_blur_with_valid_mask(const std::vector<float> &src,
                                                   const std::vector<uint8_t> &valid,
                                                   int rows, int cols,
                                                   int radius) {
    std::vector<float> out(src.size(), 0.0f);
    if (rows <= 0 || cols <= 0 || src.size() != valid.size() ||
        src.size() != static_cast<size_t>(rows * cols)) {
        return out;
    }
    radius = std::max(0, radius);
    if (radius == 0) return src;

    const int stride = cols + 1;
    std::vector<double> isum(static_cast<size_t>((rows + 1) * (cols + 1)), 0.0);
    std::vector<int> icnt(static_cast<size_t>((rows + 1) * (cols + 1)), 0);
    auto idx = [stride](int y, int x) { return static_cast<size_t>(y * stride + x); };

    for (int y = 0; y < rows; ++y) {
        double row_sum = 0.0;
        int row_cnt = 0;
        for (int x = 0; x < cols; ++x) {
            const size_t p = static_cast<size_t>(y * cols + x);
            if (valid[p] != 0) {
                row_sum += static_cast<double>(src[p]);
                ++row_cnt;
            }
            const size_t q = idx(y + 1, x + 1);
            isum[q] = isum[idx(y, x + 1)] + row_sum;
            icnt[q] = icnt[idx(y, x + 1)] + row_cnt;
        }
    }

    for (int y = 0; y < rows; ++y) {
        const int y0 = std::max(0, y - radius);
        const int y1 = std::min(rows - 1, y + radius);
        for (int x = 0; x < cols; ++x) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(cols - 1, x + radius);
            const size_t p11 = idx(y1 + 1, x1 + 1);
            const size_t p01 = idx(y0, x1 + 1);
            const size_t p10 = idx(y1 + 1, x0);
            const size_t p00 = idx(y0, x0);
            const double sum = isum[p11] - isum[p01] - isum[p10] + isum[p00];
            const int cnt = icnt[p11] - icnt[p01] - icnt[p10] + icnt[p00];
            const size_t p = static_cast<size_t>(y * cols + x);
            if (cnt > 0) {
                out[p] = static_cast<float>(sum / static_cast<double>(cnt));
            } else {
                out[p] = src[p];
            }
        }
    }
    return out;
}

struct PCCAttenuationContext {
    int rows = 0;
    int cols = 0;
    float bg_r = 0.0f;
    float bg_g = 0.0f;
    float bg_b = 0.0f;
    float bg_out = 0.0f;
    float shadow_lo = 0.0f;
    float shadow_hi = 0.0f;
    float blend_lo = 0.0f;
    float blend_hi = 0.0f;
    float shadow_floor = kShadowAttenFloor;
    float highlight_floor = kHighlightAttenFloor;
    std::vector<float> luma_smooth;
};

/// @brief Builds pcc attenuation context.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static PCCAttenuationContext build_pcc_attenuation_context(const Matrix2Df &R,
                                                           const Matrix2Df &G,
                                                           const Matrix2Df &B,
                                                           const std::vector<uint8_t> *valid_mask = nullptr,
                                                           float shadow_floor = kShadowAttenFloor,
                                                           float highlight_floor = kHighlightAttenFloor) {
    PCCAttenuationContext ctx;
    ctx.rows = R.rows();
    ctx.cols = R.cols();
    ctx.shadow_floor = shadow_floor;
    ctx.highlight_floor = highlight_floor;
    if (ctx.rows <= 0 || ctx.cols <= 0) return ctx;
    const bool use_mask =
        (valid_mask != nullptr &&
         valid_mask->size() == static_cast<size_t>(ctx.rows * ctx.cols));

    ctx.bg_r = estimate_background(R, valid_mask);
    ctx.bg_g = estimate_background(G, valid_mask);
    ctx.bg_b = estimate_background(B, valid_mask);
    ctx.bg_out = (ctx.bg_r + ctx.bg_g + ctx.bg_b) / 3.0f;

    std::vector<float> signal_luma;
    signal_luma.reserve((ctx.rows / 4 + 1) * (ctx.cols / 4 + 1));
    for (int y = 0; y < ctx.rows; y += 4) {
        for (int x = 0; x < ctx.cols; x += 4) {
            const size_t idx = static_cast<size_t>(y * ctx.cols + x);
            if (use_mask && (*valid_mask)[idx] == 0) {
                continue;
            }
            const float r0 = R(y, x);
            const float g0 = G(y, x);
            const float b0 = B(y, x);
            if (!(std::isfinite(r0) && r0 > 0.0f &&
                  std::isfinite(g0) && g0 > 0.0f &&
                  std::isfinite(b0) && b0 > 0.0f)) {
                continue;
            }
            const float dr = r0 - ctx.bg_out;
            const float dg = g0 - ctx.bg_out;
            const float db = b0 - ctx.bg_out;
            const float luma =
                std::max(0.0f, 0.2126f * dr + 0.7152f * dg + 0.0722f * db);
            if (luma > 0.0f) signal_luma.push_back(luma);
        }
    }

    if (signal_luma.size() >= 32) {
        std::sort(signal_luma.begin(), signal_luma.end());
        ctx.shadow_lo = percentile_sorted(signal_luma, 0.01f);
        ctx.shadow_hi = percentile_sorted(signal_luma, 0.20f);
        ctx.blend_lo = percentile_sorted(signal_luma, 0.90f);
        ctx.blend_hi = percentile_sorted(signal_luma, 0.995f);
        if (!(std::isfinite(ctx.shadow_lo) && std::isfinite(ctx.shadow_hi) &&
              ctx.shadow_hi > ctx.shadow_lo)) {
            ctx.shadow_lo = 0.0f;
            ctx.shadow_hi = 0.0f;
        }
        if (!(std::isfinite(ctx.blend_lo) && std::isfinite(ctx.blend_hi) &&
              ctx.blend_hi > ctx.blend_lo)) {
            ctx.blend_lo = 0.0f;
            ctx.blend_hi = 0.0f;
        }
    }

    std::vector<float> luma_raw(static_cast<size_t>(ctx.rows * ctx.cols), 0.0f);
    std::vector<uint8_t> luma_valid(static_cast<size_t>(ctx.rows * ctx.cols), 0);
    for (int y = 0; y < ctx.rows; ++y) {
        for (int x = 0; x < ctx.cols; ++x) {
            const size_t p = static_cast<size_t>(y * ctx.cols + x);
            if (use_mask && (*valid_mask)[p] == 0) {
                continue;
            }
            const float r0 = R(y, x);
            const float g0 = G(y, x);
            const float b0 = B(y, x);
            if (!(std::isfinite(r0) && r0 > 0.0f &&
                  std::isfinite(g0) && g0 > 0.0f &&
                  std::isfinite(b0) && b0 > 0.0f)) {
                continue;
            }
            const float dr = r0 - ctx.bg_out;
            const float dg = g0 - ctx.bg_out;
            const float db = b0 - ctx.bg_out;
            luma_raw[p] = std::max(0.0f, 0.2126f * dr + 0.7152f * dg + 0.0722f * db);
            luma_valid[p] = 1;
        }
    }
    ctx.luma_smooth = box_blur_with_valid_mask(luma_raw, luma_valid, ctx.rows, ctx.cols, 12);
    return ctx;
}

/// @brief Implements attenuation from luma.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static float attenuation_from_luma(float luma, const PCCAttenuationContext &ctx) {
    float atten_shadows = 1.0f;
    if (ctx.shadow_hi > ctx.shadow_lo && luma < ctx.shadow_hi) {
        float t = (luma - ctx.shadow_lo) / (ctx.shadow_hi - ctx.shadow_lo);
        t = std::clamp(t, 0.0f, 1.0f);
        const float s = t * t * (3.0f - 2.0f * t);
        atten_shadows = ctx.shadow_floor + (1.0f - ctx.shadow_floor) * s;
    }

    float atten_highlights = 1.0f;
    if (ctx.blend_hi > ctx.blend_lo && luma > ctx.blend_lo) {
        float t = (luma - ctx.blend_lo) / (ctx.blend_hi - ctx.blend_lo);
        t = std::clamp(t, 0.0f, 1.0f);
        const float s = t * t * (3.0f - 2.0f * t);
        atten_highlights = 1.0f - (1.0f - ctx.highlight_floor) * s;
    }
    return std::min(atten_shadows, atten_highlights);
}

/// @brief Applies color matrix to deltas.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static inline void apply_color_matrix_to_deltas(const ColorMatrix &m, float atten,
                                                float dr, float dg, float db,
                                                float *nr, float *ng, float *nb) {
    const float m00 = static_cast<float>(1.0 + atten * (m[0][0] - 1.0));
    const float m01 = static_cast<float>(atten * m[0][1]);
    const float m02 = static_cast<float>(atten * m[0][2]);
    const float m10 = static_cast<float>(atten * m[1][0]);
    const float m11 = static_cast<float>(1.0 + atten * (m[1][1] - 1.0));
    const float m12 = static_cast<float>(atten * m[1][2]);
    const float m20 = static_cast<float>(atten * m[2][0]);
    const float m21 = static_cast<float>(atten * m[2][1]);
    const float m22 = static_cast<float>(1.0 + atten * (m[2][2] - 1.0));
    *nr = m00 * dr + m01 * dg + m02 * db;
    *ng = m10 * dr + m11 * dg + m12 * db;
    *nb = m20 * dr + m21 * dg + m22 * db;
}

struct PCCBackgroundSample {
    float dr, dg, db;
    float bg_out;
    float atten;
};

struct PCCBackgroundNeutralizationDecision {
    bool apply = false;
    float strength = 0.0f;
    float bg_mask_fraction = 0.0f;
    float bg_luma_sigma = 0.0f;
    float rg_std = std::numeric_limits<float>::infinity();
    float bg_std = std::numeric_limits<float>::infinity();
    float global_chroma_offset = 0.0f;
    float relative_chroma_scatter = std::numeric_limits<float>::infinity();
    float max_abs_shift = 0.0f;
    float shift_sigma_ratio = 0.0f;
    double bg_r = 0.0;
    double bg_g = 0.0;
    double bg_b = 0.0;
    double bg_ref = 0.0;
    std::string reason = "disabled";
};

/// @brief Builds pcc background samples.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static std::vector<PCCBackgroundSample> build_pcc_background_samples(
    const Matrix2Df &R, const Matrix2Df &G, const Matrix2Df &B,
    const std::vector<uint8_t> &bg_mask,
    const PCCAttenuationContext &ctx,
    bool use_attenuation) {
    std::vector<PCCBackgroundSample> samples;
    if (ctx.rows <= 0 || ctx.cols <= 0 ||
        bg_mask.size() != static_cast<size_t>(ctx.rows * ctx.cols) ||
        ctx.luma_smooth.size() != static_cast<size_t>(ctx.rows * ctx.cols)) {
        return samples;
    }

    size_t bg_count = 0;
    for (uint8_t v : bg_mask) {
        if (v != 0) ++bg_count;
    }
    if (bg_count == 0) return samples;

    constexpr size_t kTargetSamples = 120000;
    size_t stride = 1;
    if (bg_count > kTargetSamples) {
        stride = static_cast<size_t>(
            std::ceil(std::sqrt(static_cast<double>(bg_count) /
                                static_cast<double>(kTargetSamples))));
        stride = std::max<size_t>(1, stride);
    }

    samples.reserve(std::min(bg_count, kTargetSamples));
    for (int y = 0; y < ctx.rows; y += static_cast<int>(stride)) {
        for (int x = 0; x < ctx.cols; x += static_cast<int>(stride)) {
            const size_t idx = static_cast<size_t>(y * ctx.cols + x);
            if (bg_mask[idx] == 0) continue;
            const float r0 = R(y, x);
            const float g0 = G(y, x);
            const float b0 = B(y, x);
            if (!(std::isfinite(r0) && r0 > 0.0f &&
                  std::isfinite(g0) && g0 > 0.0f &&
                  std::isfinite(b0) && b0 > 0.0f)) {
                continue;
            }
            const float luma = ctx.luma_smooth[idx];
            samples.push_back(PCCBackgroundSample{
                r0 - ctx.bg_out, g0 - ctx.bg_out, b0 - ctx.bg_out,
                ctx.bg_out,
                use_attenuation ? attenuation_from_luma(luma, ctx) : 1.0f});
        }
    }

    if (samples.size() < 1024 && stride > 1) {
        samples.clear();
        for (int y = 0; y < ctx.rows; ++y) {
            for (int x = 0; x < ctx.cols; ++x) {
                const size_t idx = static_cast<size_t>(y * ctx.cols + x);
                if (bg_mask[idx] == 0) continue;
                const float r0 = R(y, x);
                const float g0 = G(y, x);
                const float b0 = B(y, x);
                if (!(std::isfinite(r0) && r0 > 0.0f &&
                      std::isfinite(g0) && g0 > 0.0f &&
                      std::isfinite(b0) && b0 > 0.0f)) {
                    continue;
                }
                const float luma = ctx.luma_smooth[idx];
                samples.push_back(PCCBackgroundSample{
                    r0 - ctx.bg_out, g0 - ctx.bg_out, b0 - ctx.bg_out,
                    ctx.bg_out,
                    use_attenuation ? attenuation_from_luma(luma, ctx) : 1.0f});
            }
        }
    }

    return samples;
}

struct PCCBackgroundStdPair {
    double rg_std = std::numeric_limits<double>::infinity();
    double bg_std = std::numeric_limits<double>::infinity();
};

/// @brief Implements sampled background std after matrix.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static PCCBackgroundStdPair sampled_background_std_after_matrix(
    const std::vector<PCCBackgroundSample> &samples,
    const ColorMatrix &matrix) {
    PCCBackgroundStdPair out;
    if (samples.empty()) return out;

    size_t n_rg = 0;
    size_t n_bg = 0;
    double mean_rg = 0.0;
    double mean_bg = 0.0;
    double m2_rg = 0.0;
    double m2_bg = 0.0;

    for (const auto &s : samples) {
        float nr = 0.0f;
        float ng = 0.0f;
        float nb = 0.0f;
        apply_color_matrix_to_deltas(matrix, s.atten, s.dr, s.dg, s.db, &nr, &ng, &nb);

        const double rv = static_cast<double>(s.bg_out + nr);
        const double gv = static_cast<double>(s.bg_out + ng);
        const double bv = static_cast<double>(s.bg_out + nb);
        if (!(std::isfinite(gv) && gv > 0.0)) continue;

        if (std::isfinite(rv) && rv > 0.0) {
            const double v = std::log(rv / gv);
            ++n_rg;
            const double d = v - mean_rg;
            mean_rg += d / static_cast<double>(n_rg);
            m2_rg += d * (v - mean_rg);
        }
        if (std::isfinite(bv) && bv > 0.0) {
            const double v = std::log(bv / gv);
            ++n_bg;
            const double d = v - mean_bg;
            mean_bg += d / static_cast<double>(n_bg);
            m2_bg += d * (v - mean_bg);
        }
    }

    if (n_rg >= 512) out.rg_std = std::sqrt(m2_rg / static_cast<double>(n_rg));
    if (n_bg >= 512) out.bg_std = std::sqrt(m2_bg / static_cast<double>(n_bg));
    return out;
}

/// @brief Implements robust sigma from samples.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static float robust_sigma_from_samples(std::vector<float> values) {
    if (values.size() < 32) return 0.0f;
    std::sort(values.begin(), values.end());
    const float median = core::percentile_from_sorted(values, 50.0f);
    for (float &v : values) v = std::abs(v - median);
    std::sort(values.begin(), values.end());
    const float mad = core::percentile_from_sorted(values, 50.0f);
    return core::kMadToSigma * mad;
}

/// @brief Estimates channel background median.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static bool estimate_channel_background_median(
    const Matrix2Df &ch, const std::vector<uint8_t> &bg_mask, double *median_out) {
    if (median_out == nullptr) return false;
    if (bg_mask.size() != static_cast<size_t>(ch.rows() * ch.cols())) return false;
    std::vector<float> samples;
    samples.reserve(bg_mask.size() / 4);
    for (int y = 0; y < ch.rows(); ++y) {
        for (int x = 0; x < ch.cols(); ++x) {
            const size_t idx = static_cast<size_t>(y * ch.cols() + x);
            if (bg_mask[idx] == 0) continue;
            const float v = ch(y, x);
            if (std::isfinite(v) && v > 0.0f) samples.push_back(v);
        }
    }
    if (samples.size() < 2048) return false;
    std::sort(samples.begin(), samples.end());
    *median_out = static_cast<double>(samples[samples.size() / 2]);
    return std::isfinite(*median_out);
}

/// @brief Implements decide pcc background neutralization.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static PCCBackgroundNeutralizationDecision decide_pcc_background_neutralization(
    const Matrix2Df &R, const Matrix2Df &G, const Matrix2Df &B,
    const std::vector<uint8_t> &analysis_mask,
    const std::string &mode) {
    PCCBackgroundNeutralizationDecision out;
    if (analysis_mask.size() != static_cast<size_t>(R.rows() * R.cols())) {
        out.reason = "invalid_analysis_mask";
        return out;
    }
    if (mode == "off") {
        out.reason = "disabled_by_config";
        return out;
    }

    const std::vector<uint8_t> bg_mask =
        image::build_chroma_background_mask_from_rgb(R, G, B, &analysis_mask);
    if (bg_mask.empty()) {
        out.reason = "empty_background_mask";
        return out;
    }

    if (!estimate_channel_background_median(R, bg_mask, &out.bg_r) ||
        !estimate_channel_background_median(G, bg_mask, &out.bg_g) ||
        !estimate_channel_background_median(B, bg_mask, &out.bg_b)) {
        out.reason = "insufficient_background_samples";
        return out;
    }

    size_t analysis_count = 0;
    size_t bg_count = 0;
    std::vector<float> luma_samples;
    luma_samples.reserve(bg_mask.size() / 2);
    for (int y = 0; y < R.rows(); ++y) {
        for (int x = 0; x < R.cols(); ++x) {
            const size_t idx = static_cast<size_t>(y * R.cols() + x);
            if (analysis_mask[idx] != 0) ++analysis_count;
            if (bg_mask[idx] == 0) continue;
            ++bg_count;
            const float rv = R(y, x);
            const float gv = G(y, x);
            const float bv = B(y, x);
            if (!(std::isfinite(rv) && std::isfinite(gv) && std::isfinite(bv))) continue;
            luma_samples.push_back(0.2126f * rv + 0.7152f * gv + 0.0722f * bv);
        }
    }

    out.bg_ref = (out.bg_r + out.bg_g + out.bg_b) / 3.0;
    const float dr = static_cast<float>(out.bg_ref - out.bg_r);
    const float dg = static_cast<float>(out.bg_ref - out.bg_g);
    const float db = static_cast<float>(out.bg_ref - out.bg_b);
    out.max_abs_shift = std::max({std::abs(dr), std::abs(dg), std::abs(db)});
    out.bg_luma_sigma = robust_sigma_from_samples(std::move(luma_samples));
    out.shift_sigma_ratio =
        out.max_abs_shift / std::max(out.bg_luma_sigma, 1.0e-3f);
    out.bg_mask_fraction =
        (analysis_count > 0)
            ? static_cast<float>(bg_count) / static_cast<float>(analysis_count)
            : 0.0f;
    out.rg_std = image::log_chroma_std_background(R, G, bg_mask);
    out.bg_std = image::log_chroma_std_background(B, G, bg_mask);
    if (out.bg_r > 0.0 && out.bg_g > 0.0 && out.bg_b > 0.0) {
        out.global_chroma_offset = std::max(
            std::abs(std::log(static_cast<float>(out.bg_r / out.bg_g))),
            std::abs(std::log(static_cast<float>(out.bg_b / out.bg_g))));
    }
    const float chroma_std = std::max(
        std::isfinite(out.rg_std) ? out.rg_std : 0.0f,
        std::isfinite(out.bg_std) ? out.bg_std : 0.0f);
    out.relative_chroma_scatter =
        chroma_std / std::max(out.global_chroma_offset, 1.0e-3f);

    if (mode == "always") {
        out.apply = true;
        out.strength = 1.0f;
        out.reason = "forced_by_config";
        return out;
    }

    const float coverage_factor =
        (out.bg_mask_fraction <= 0.10f)
            ? 0.0f
            : std::clamp((out.bg_mask_fraction - 0.10f) / 0.15f, 0.0f, 1.0f);
    const bool stable_low_chroma_background =
        std::isfinite(chroma_std) && chroma_std <= 0.20f;
    const bool coherent_global_cast =
        out.global_chroma_offset >= 0.02f &&
        std::isfinite(out.relative_chroma_scatter) &&
        out.relative_chroma_scatter <= 0.40f;
    const float shift_factor =
        (stable_low_chroma_background || coherent_global_cast)
            ? 1.0f
            : ((out.shift_sigma_ratio <= 3.0f)
                   ? 1.0f
                   : std::sqrt(std::clamp(3.0f / out.shift_sigma_ratio, 0.0f, 1.0f)));
    const float chroma_factor =
        (coherent_global_cast || chroma_std <= 0.20f)
            ? 1.0f
            : std::clamp(0.20f / std::max(chroma_std, 1.0e-3f), 0.0f, 1.0f);

    out.strength = coverage_factor * shift_factor * chroma_factor;
    if (out.strength >= 0.999f) {
        out.apply = true;
        out.strength = 1.0f;
        out.reason = "auto_full";
    } else if (out.strength >= 0.05f) {
        out.apply = true;
        out.reason = "auto_attenuated";
    } else {
        out.apply = false;
        out.strength = 0.0f;
        out.reason = "auto_suppressed_nebulous_background";
    }
    return out;
}

/// @brief Implements neutralize background offsets.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static void neutralize_background_offsets(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                          const std::vector<uint8_t> &analysis_mask,
                                          const std::string &mode,
                                          const std::vector<uint8_t> *output_mask = nullptr) {
    const PCCBackgroundNeutralizationDecision decision =
        decide_pcc_background_neutralization(R, G, B, analysis_mask, mode);
    std::cout << "[PCC] Background neutralization decision: mode=" << mode
              << " reason=" << decision.reason
              << " strength=" << decision.strength
              << " bg_fraction=" << decision.bg_mask_fraction
              << " bg_sigma=" << decision.bg_luma_sigma
              << " shift=" << decision.max_abs_shift
              << " shift_sigma_ratio=" << decision.shift_sigma_ratio
              << " rg_std=" << decision.rg_std
              << " bg_std=" << decision.bg_std
              << " global_chroma_offset=" << decision.global_chroma_offset
              << " relative_chroma_scatter=" << decision.relative_chroma_scatter
              << std::endl;
    if (!decision.apply) return;

    const float dr =
        static_cast<float>((decision.bg_ref - decision.bg_r) * decision.strength);
    const float dg =
        static_cast<float>((decision.bg_ref - decision.bg_g) * decision.strength);
    const float db =
        static_cast<float>((decision.bg_ref - decision.bg_b) * decision.strength);
    const bool use_output_mask =
        (output_mask != nullptr &&
         output_mask->size() == static_cast<size_t>(R.rows() * R.cols()));

    for (int y = 0; y < R.rows(); ++y) {
        for (int x = 0; x < R.cols(); ++x) {
            const size_t idx = static_cast<size_t>(y * R.cols() + x);
            if (use_output_mask && (*output_mask)[idx] == 0) {
                R(y, x) = 0.0f;
                G(y, x) = 0.0f;
                B(y, x) = 0.0f;
                continue;
            }
            const float r = R(y, x);
            const float g = G(y, x);
            const float b = B(y, x);
            if (!(std::isfinite(r) && std::isfinite(g) && std::isfinite(b))) {
                // Preserve non-finite canvas sentinel exactly.
                continue;
            }
            if (r == 0.0f && g == 0.0f && b == 0.0f) {
                // Preserve legacy zero canvas marker.
                continue;
            }
            if (std::isfinite(r)) R(y, x) = std::max(0.0f, r + dr);
            if (std::isfinite(g)) G(y, x) = std::max(0.0f, g + dg);
            if (std::isfinite(b)) B(y, x) = std::max(0.0f, b + db);
        }
    }

    std::cout << "[PCC] Background neutralization applied: "
              << "medians R/G/B=" << decision.bg_r << "/" << decision.bg_g
              << "/" << decision.bg_b
              << " -> target=" << decision.bg_ref
              << " strength=" << decision.strength << std::endl;
}


/// @brief Applies diagonal color matrix affine.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static void apply_diagonal_color_matrix_affine(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                               const ColorMatrix &m, double strength,
                                               bool verbose,
                                               const std::vector<uint8_t> *analysis_mask = nullptr,
                                               const std::vector<uint8_t> *output_mask = nullptr) {
    const int rows = R.rows();
    const int cols = R.cols();
    if (rows <= 0 || cols <= 0) return;
    const bool use_output_mask =
        (output_mask != nullptr &&
         output_mask->size() == static_cast<size_t>(rows * cols));
    const bool use_analysis_mask =
        (analysis_mask != nullptr &&
         analysis_mask->size() == static_cast<size_t>(rows * cols));

    std::vector<uint8_t> full_analysis_mask;
    if (!use_analysis_mask) {
        full_analysis_mask.assign(static_cast<size_t>(rows * cols), static_cast<uint8_t>(1));
        analysis_mask = &full_analysis_mask;
    }

    const std::vector<uint8_t> bg_mask =
        image::build_chroma_background_mask_from_rgb(R, G, B, analysis_mask);

    double bg_r = 0.0;
    double bg_g = 0.0;
    double bg_b = 0.0;
    const bool have_bg_mask =
        !bg_mask.empty() &&
        estimate_channel_background_median(R, bg_mask, &bg_r) &&
        estimate_channel_background_median(G, bg_mask, &bg_g) &&
        estimate_channel_background_median(B, bg_mask, &bg_b);
    if (!have_bg_mask) {
        bg_r = static_cast<double>(estimate_background(R, analysis_mask));
        bg_g = static_cast<double>(estimate_background(G, analysis_mask));
        bg_b = static_cast<double>(estimate_background(B, analysis_mask));
    }

    const float s = static_cast<float>(std::clamp(strength, 0.0, 1.0));
    const float fitted_gain_r = static_cast<float>(m[0][0]);
    const float fitted_gain_g = static_cast<float>(m[1][1]);
    const float fitted_gain_b = static_cast<float>(m[2][2]);
    const float gain_r = 1.0f + s * (fitted_gain_r - 1.0f);
    const float gain_g = 1.0f + s * (fitted_gain_g - 1.0f);
    const float gain_b = 1.0f + s * (fitted_gain_b - 1.0f);
    // Apply the diagonal gains to background-subtracted signal. Background
    // neutralization is a separate operation governed solely by
    // background_neutralization_mode, including when the mode is "off".
    const float offset_r = static_cast<float>(bg_r) * (1.0f - gain_r);
    const float offset_g = static_cast<float>(bg_g) * (1.0f - gain_g);
    const float offset_b = static_cast<float>(bg_b) * (1.0f - gain_b);

    size_t valid_px = 0;
    const size_t total_px = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    valid_px = for_each_masked_rgb_pixel(
        R, G, B, rows, cols, use_output_mask, output_mask,
        [&](int y, int x, size_t, float r0, float g0, float b0) {
            if (r0 == 0.0f && g0 == 0.0f && b0 == 0.0f) return false;
            R(y, x) = r0 * gain_r + offset_r;
            G(y, x) = g0 * gain_g + offset_g;
            B(y, x) = b0 * gain_b + offset_b;
            return true;
        });

    if (verbose) {
        const double frac = (total_px > 0)
                                ? (static_cast<double>(valid_px) / static_cast<double>(total_px))
                                : 0.0;
        std::cout << "[PCC] Affine diagonal apply valid pixels: " << valid_px << "/" << total_px
                  << " (" << (100.0 * frac) << "%)" << std::endl;
        std::cout << "[PCC] Affine diagonal strength=" << s
                  << " gains: R=" << gain_r
                  << " G=" << gain_g
                  << " B=" << gain_b << std::endl;
        std::cout << "[PCC] Affine diagonal background medians: R=" << bg_r
                  << " G=" << bg_g
                  << " B=" << bg_b
                  << " (preserved before configured neutralization)" << std::endl;
        std::cout << "[PCC] Affine diagonal offsets: R=" << offset_r
                  << " G=" << offset_g
                  << " B=" << offset_b << std::endl;
    }
}

void detail::apply_diagonal_color_correction(
    Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
    const ColorMatrix &matrix, double chroma_strength,
    const std::string &background_neutralization_mode,
    const std::vector<uint8_t> &analysis_mask,
    const std::vector<uint8_t> *output_mask,
    bool verbose) {
    apply_diagonal_color_matrix_affine(
        R, G, B, matrix, chroma_strength, verbose,
        &analysis_mask, output_mask);
    neutralize_background_offsets(
        R, G, B, analysis_mask, background_neutralization_mode, output_mask);
}


/// @brief Applies color matrix impl simple.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static void apply_color_matrix_impl_simple(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                           const ColorMatrix &m, bool verbose,
                                           const std::vector<uint8_t> *stats_mask = nullptr,
                                           const std::vector<uint8_t> *output_mask = nullptr) {
    const int rows = R.rows();
    const int cols = R.cols();
    if (rows <= 0 || cols <= 0) return;
    const bool use_output_mask =
        (output_mask != nullptr &&
         output_mask->size() == static_cast<size_t>(rows * cols));

    // Linear application with shared background anchoring.
    // Keeping a common background pivot avoids colored sky bias when
    // `apply_attenuation=false` and channel gains differ strongly.
    const PCCAttenuationContext ctx =
        build_pcc_attenuation_context(R, G, B, stats_mask);

    size_t valid_px = 0;
    const size_t total_px = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    valid_px = for_each_masked_rgb_pixel(
        R, G, B, rows, cols, use_output_mask, output_mask,
        [&](int y, int x, size_t, float r0, float g0, float b0) {
            // Keep canvas dead area at zero in linear apply mode.
            if (r0 == 0.0f && g0 == 0.0f && b0 == 0.0f) return false;
            const float dr = r0 - ctx.bg_out;
            const float dg = g0 - ctx.bg_out;
            const float db = b0 - ctx.bg_out;
            float nr = 0.0f;
            float ng = 0.0f;
            float nb = 0.0f;
            apply_color_matrix_to_deltas(m, 1.0f, dr, dg, db, &nr, &ng, &nb);
            R(y, x) = (std::isfinite(nr) ? (ctx.bg_out + nr)
                                         : std::numeric_limits<float>::quiet_NaN());
            G(y, x) = (std::isfinite(ng) ? (ctx.bg_out + ng)
                                         : std::numeric_limits<float>::quiet_NaN());
            B(y, x) = (std::isfinite(nb) ? (ctx.bg_out + nb)
                                         : std::numeric_limits<float>::quiet_NaN());
            return true;
        });
    if (verbose) {
        const double frac = (total_px > 0) ? (static_cast<double>(valid_px) / static_cast<double>(total_px)) : 0.0;
        std::cerr << "[PCC] Apply(simple, anchored) valid pixels: " << valid_px << "/" << total_px
                  << " (" << (100.0 * frac) << "%)" << std::endl;
    }
}

/// @brief Applies color matrix impl.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
static void apply_color_matrix_impl(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                    const ColorMatrix &m, bool verbose,
                                    const std::vector<uint8_t> *stats_mask = nullptr,
                                    const std::vector<uint8_t> *output_mask = nullptr,
                                    float shadow_floor = kShadowAttenFloor,
                                    float highlight_floor = kHighlightAttenFloor) {
    const PCCAttenuationContext ctx =
        build_pcc_attenuation_context(R, G, B, stats_mask,
                                      shadow_floor, highlight_floor);
    const int rows = ctx.rows;
    const int cols = ctx.cols;
    if (rows <= 0 || cols <= 0) return;
    const bool use_output_mask =
        (output_mask != nullptr &&
         output_mask->size() == static_cast<size_t>(rows * cols));

    if (verbose) {
        std::cout << "[PCC] Background levels: R=" << ctx.bg_r
                  << " G=" << ctx.bg_g << " B=" << ctx.bg_b
                  << " -> bg_out=" << ctx.bg_out << std::endl;
        std::cout << "[PCC] Shadow blend thresholds: lo=" << ctx.shadow_lo
                  << " hi=" << ctx.shadow_hi << std::endl;
        std::cout << "[PCC] Highlight blend thresholds: lo=" << ctx.blend_lo
                  << " hi=" << ctx.blend_hi << std::endl;
        std::cout << "[PCC] Shadow attenuation floor=" << ctx.shadow_floor << std::endl;
        std::cout << "[PCC] Highlight attenuation floor=" << ctx.highlight_floor << std::endl;
    }

    size_t valid_px = 0;
    const size_t total_px = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    valid_px = for_each_masked_rgb_pixel(
        R, G, B, rows, cols, use_output_mask, output_mask,
        [&](int y, int x, size_t idx, float r0, float g0, float b0) {
            if (!(r0 > 0.0f && g0 > 0.0f && b0 > 0.0f)) {
                R(y, x) = 0.0f;
                G(y, x) = 0.0f;
                B(y, x) = 0.0f;
                return false;
            }
            const float dr = r0 - ctx.bg_out;
            const float dg = g0 - ctx.bg_out;
            const float db = b0 - ctx.bg_out;
            const float atten = attenuation_from_luma(ctx.luma_smooth[idx], ctx);
            float nr = 0.0f;
            float ng = 0.0f;
            float nb = 0.0f;
            apply_color_matrix_to_deltas(m, atten, dr, dg, db, &nr, &ng, &nb);
            R(y, x) = std::isfinite(nr) ? (ctx.bg_out + nr)
                                        : std::numeric_limits<float>::quiet_NaN();
            G(y, x) = std::isfinite(ng) ? (ctx.bg_out + ng)
                                        : std::numeric_limits<float>::quiet_NaN();
            B(y, x) = std::isfinite(nb) ? (ctx.bg_out + nb)
                                        : std::numeric_limits<float>::quiet_NaN();
            return true;
        });

    const size_t skipped_px = (total_px >= valid_px) ? (total_px - valid_px) : 0;
    const double frac = (total_px > 0) ? (static_cast<double>(valid_px) / static_cast<double>(total_px)) : 0.0;
    if (verbose) {
        std::cout << "[PCC] Apply valid pixels: " << valid_px << "/" << total_px
                  << " (" << (100.0 * frac) << "%)  skipped=" << skipped_px
                  << std::endl;
    }
}

/// @brief Applies color matrix.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
void apply_color_matrix(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                        const ColorMatrix &m, bool apply_attenuation) {
    if (apply_attenuation) {
        apply_color_matrix_impl(R, G, B, m, true, nullptr);
    } else {
        apply_color_matrix_impl_simple(R, G, B, m, true, nullptr);
    }
}

// ─── Full PCC pipeline ──────────────────────────────────────────────────

/// @brief Runs pcc.
/// @details Part of photometric color calibration, aperture photometry, background neutralization, and color-matrix fitting; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
double detail::detect_channel_white_plateau(const Matrix2Df &X,
                                            const std::vector<uint8_t> *mask,
                                            int *plateau_pixels) {
    if (plateau_pixels) *plateau_pixels = 0;
    const int rows = X.rows();
    const int cols = X.cols();
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const bool use_mask = mask != nullptr && mask->size() == n;
    std::vector<float> v;
    v.reserve(n);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const size_t p = static_cast<size_t>(y) * cols + x;
            if (use_mask && (*mask)[p] == 0) continue;
            const float val = X(y, x);
            if (std::isfinite(val) && val > 0.0f) v.push_back(val);
        }
    }
    if (v.size() < 1000) return 0.0;
    const size_t k99 = static_cast<size_t>(0.99 * static_cast<double>(v.size()));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k99), v.end());
    std::vector<float> top(v.begin() + static_cast<std::ptrdiff_t>(k99), v.end());
    const double lo = static_cast<double>(top.front());
    const double hi = static_cast<double>(*std::max_element(top.begin(), top.end()));
    if (!(lo > 0.0) || !(hi > lo * 1.0001)) return 0.0;

    constexpr int kBins = 400;
    const double log_span = std::log(hi / lo);
    auto bin_of = [&](double val) {
        int b = static_cast<int>(std::floor(kBins * std::log(val / lo) / log_span));
        return std::clamp(b, 0, kBins - 1);
    };
    auto edge = [&](int i) { return lo * std::exp(log_span * i / kBins); };
    std::vector<int> h(kBins, 0);
    for (float val : top) ++h[bin_of(val)];

    int best = -1;
    int best_count = 0;
    std::vector<int> window;
    for (int k = 24; k < kBins; ++k) {
        if (h[k] < 30 || h[k] <= best_count) continue;
        window.assign(h.begin() + (k - 24), h.begin() + (k - 4));
        std::nth_element(window.begin(), window.begin() + 10, window.end());
        // Median of 20 values: the mean of the 10th and 11th.
        const int upper = window[10];
        const int lower = *std::max_element(window.begin(), window.begin() + 10);
        const double below = 0.5 * (lower + upper);
        if (h[k] >= 8.0 * std::max(below, 1.0)) {
            best = k;
            best_count = h[k];
        }
    }
    if (best < 0) return 0.0;
    // The plateau may be the maximum itself (nothing above the clip): its
    // bin is then the last one, and the selection reaches the maximum.
    const double a = edge(best - 1);
    const double b = best + 2 >= kBins ? std::numeric_limits<double>::infinity()
                                       : edge(best + 2);
    std::vector<float> sel;
    for (float val : top) {
        if (val >= a && val < b) sel.push_back(val);
    }
    if (sel.empty()) return 0.0;
    const size_t mid = sel.size() / 2;
    std::nth_element(sel.begin(), sel.begin() + static_cast<std::ptrdiff_t>(mid), sel.end());
    double level = sel[mid];
    if (sel.size() % 2 == 0) {
        const float below_mid = *std::max_element(sel.begin(), sel.begin() + static_cast<std::ptrdiff_t>(mid));
        level = 0.5 * (level + below_mid);
    }
    const long long on_plateau = std::count_if(
        top.begin(), top.end(), [&](float val) {
            return val >= 0.99 * level && val <= 1.01 * level;
        });
    const long long above = std::count_if(
        top.begin(), top.end(), [&](float val) { return val > 1.02 * level; });
    // A clip has (almost) nothing above it; a bump in the stellar tail with
    // more pixels above than on it is not a white level (M16 R: 691 with
    // 301 pixels above and 128 on it).
    if (above > on_plateau) return 0.0;
    if (plateau_pixels) *plateau_pixels = static_cast<int>(on_plateau);
    return level;
}

WhiteLevel detail::detect_white_level(const Matrix2Df &R, const Matrix2Df &G,
                                      const Matrix2Df &B,
                                      const std::vector<uint8_t> *mask) {
    WhiteLevel out;
    std::array<double, 3> found{};
    const Matrix2Df *ch[3] = {&R, &G, &B};
    std::vector<double> levels;
    for (int c = 0; c < 3; ++c) {
        found[c] = detect_channel_white_plateau(*ch[c], mask, &out.plateau_pixels[c]);
        if (found[c] > 0.0) levels.push_back(found[c]);
    }
    out.channels_detected = static_cast<int>(levels.size());
    if (levels.size() == 1) {
        // One channel shows the clip as a plateau; in a stack of shifted
        // frames the other channels often reach the same level without
        // piling up on it (M45: G 85 pixels on 4070, R and B at most 4086
        // and 4113 with a few dozen pixels near it). Such a channel reaches
        // the level when nothing of it lies more than 3 % above the level
        // and at least kReachPixels lie within 3 % below it; the level is
        // then common to all channels. A plateau in the stellar tail of one
        // channel is not confirmed: the others' maxima lie far above it.
        constexpr long long kReachPixels = 5;
        int c0 = 0;
        while (found[c0] <= 0.0) ++c0;
        const double L = found[c0];
        const size_t n = static_cast<size_t>(R.rows()) * static_cast<size_t>(R.cols());
        const bool use_mask = mask != nullptr && mask->size() == n;
        int reaching = 0;
        for (int c = 0; c < 3; ++c) {
            if (c == c0) continue;
            const Matrix2Df &X = *ch[c];
            if (X.rows() != R.rows() || X.cols() != R.cols()) continue;
            float mx = 0.0f;
            long long near = 0;
            for (int y = 0; y < X.rows(); ++y) {
                for (int x = 0; x < X.cols(); ++x) {
                    const size_t p = static_cast<size_t>(y) * X.cols() + x;
                    if (use_mask && (*mask)[p] == 0) continue;
                    const float val = X(y, x);
                    if (!std::isfinite(val)) continue;
                    mx = std::max(mx, val);
                    if (val >= 0.97 * L) ++near;
                }
            }
            if (mx <= 1.03 * L && near >= kReachPixels) ++reaching;
        }
        out.channels_reaching = reaching;
        if (reaching < 1) return out;
        out.channels_agreeing = 1;
        out.level = {{L, L, L}};
        out.found = true;
        return out;
    }
    if (levels.size() < 2) return out;
    std::sort(levels.begin(), levels.end());
    const double med = levels.size() == 2 ? 0.5 * (levels[0] + levels[1])
                                          : levels[levels.size() / 2];
    std::vector<double> agreeing;
    for (double l : levels) {
        if (std::abs(l / med - 1.0) <= 0.03) agreeing.push_back(l);
    }
    out.channels_agreeing = static_cast<int>(agreeing.size());
    if (agreeing.size() < 2) return out;
    std::sort(agreeing.begin(), agreeing.end());
    const double common = agreeing.size() == 2 ? 0.5 * (agreeing[0] + agreeing[1])
                                               : agreeing[agreeing.size() / 2];
    for (int c = 0; c < 3; ++c) {
        const bool agrees = found[c] > 0.0 && std::abs(found[c] / med - 1.0) <= 0.03;
        out.level[c] = agrees ? found[c] : common;
    }
    out.found = true;
    return out;
}

void detail::protect_saturated_highlights(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                                          const Matrix2Df &R_in, const Matrix2Df &G_in,
                                          const Matrix2Df &B_in,
                                          const WhiteLevel &white, double knee,
                                          const std::vector<uint8_t> *mask,
                                          long long *changed, long long *full,
                                          const std::string &color) {
    long long n_changed = 0;
    long long n_full = 0;
    if (changed) *changed = 0;
    if (full) *full = 0;
    const int rows = R.rows();
    const int cols = R.cols();
    const bool dims_ok = white.found && rows > 0 && cols > 0 &&
                         G.rows() == rows && B.rows() == rows &&
                         G.cols() == cols && B.cols() == cols &&
                         R_in.rows() == rows && G_in.rows() == rows && B_in.rows() == rows &&
                         R_in.cols() == cols && G_in.cols() == cols && B_in.cols() == cols &&
                         white.level[0] > 0.0 && white.level[1] > 0.0 && white.level[2] > 0.0 &&
                         knee > 0.0 && knee < 1.0;
    if (!dims_ok) return;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<uint8_t> inside(n, 1);
    if (mask != nullptr && mask->size() == n) inside = *mask;

    // t = max_c in_c / level_c, taken as the 5x5 maximum and then averaged
    // over 5x5: the weight does not flip between neighbours on the noisy
    // edge of a clipped area, and the transition lies outside it (every
    // pixel with t >= 1 keeps weight 1).
    const float inv[3] = {static_cast<float>(1.0 / white.level[0]),
                          static_cast<float>(1.0 / white.level[1]),
                          static_cast<float>(1.0 / white.level[2])};
    std::vector<float> t_raw(n, 0.0f);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const size_t p = static_cast<size_t>(y) * cols + x;
            const float ri = R_in(y, x), gi = G_in(y, x), bi = B_in(y, x);
            if (inside[p] == 0 || !(std::isfinite(ri) && std::isfinite(gi) && std::isfinite(bi))) {
                inside[p] = 0;
                continue;
            }
            t_raw[p] = std::max({ri * inv[0], gi * inv[1], bi * inv[2]});
        }
    }
    std::vector<float> t_max(n, 0.0f);
    {
        std::vector<float> tmp(n, 0.0f);
        for (int y = 0; y < rows; ++y)
            for (int x = 0; x < cols; ++x) {
                float m = 0.0f;
                for (int dx = std::max(0, x - 2); dx <= std::min(cols - 1, x + 2); ++dx)
                    m = std::max(m, t_raw[static_cast<size_t>(y) * cols + dx]);
                tmp[static_cast<size_t>(y) * cols + x] = m;
            }
        for (int y = 0; y < rows; ++y)
            for (int x = 0; x < cols; ++x) {
                float m = 0.0f;
                for (int dy = std::max(0, y - 2); dy <= std::min(rows - 1, y + 2); ++dy)
                    m = std::max(m, tmp[static_cast<size_t>(dy) * cols + x]);
                t_max[static_cast<size_t>(y) * cols + x] = m;
            }
    }
    const std::vector<float> t = box_blur_with_valid_mask(t_max, inside, rows, cols, 2);
    const float k = static_cast<float>(knee);
    std::vector<uint8_t> affected(n, 0);
    bool any = false;
    for (size_t p = 0; p < n; ++p) {
        if (inside[p] != 0 && t[p] > k) {
            affected[p] = 1;
            any = true;
        }
    }
    if (!any) return;

    // Target chroma (c_r, c_g, c_b with Rec.709 luminance 1). neutral: 1,1,1.
    // ring: the measured chroma of the unclipped pixels around the clipped
    // area (t <= knee, after the PCC apply), from the smallest box (radius
    // 4, 16, 64, 256) in which they cover at least 5 %: what a raw
    // converter's highlight reconstruction does, interpolated from measured
    // neighbours. Pixels with no such neighbours fall back to neutral.
    std::vector<float> cr, cg, cb;
    const bool ring = color == "ring";
    if (ring) {
        std::vector<float> pr(n, 0.0f), pg(n, 0.0f), pb(n, 0.0f), ind(n, 0.0f);
        std::vector<uint8_t> source(n, 0);
        const std::vector<uint8_t> all(n, 1);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const size_t p = static_cast<size_t>(y) * cols + x;
                if (inside[p] == 0 || affected[p] != 0 || t_raw[p] > k) continue;
                const float r = R(y, x), g = G(y, x), b = B(y, x);
                const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                if (!(std::isfinite(Y) && Y > 0.0f && r >= 0.0f && g >= 0.0f && b >= 0.0f)) continue;
                pr[p] = r / Y;
                pg[p] = g / Y;
                pb[p] = b / Y;
                ind[p] = 1.0f;
                source[p] = 1;
            }
        }
        cr.assign(n, 1.0f);
        cg.assign(n, 1.0f);
        cb.assign(n, 1.0f);
        std::vector<uint8_t> done(n, 0);
        for (int radius : {4, 16, 64, 256}) {
            const std::vector<float> frac = box_blur_with_valid_mask(ind, all, rows, cols, radius);
            const std::vector<float> br = box_blur_with_valid_mask(pr, source, rows, cols, radius);
            const std::vector<float> bg = box_blur_with_valid_mask(pg, source, rows, cols, radius);
            const std::vector<float> bb = box_blur_with_valid_mask(pb, source, rows, cols, radius);
            for (size_t p = 0; p < n; ++p) {
                if (affected[p] == 0 || done[p] != 0 || frac[p] < 0.05f) continue;
                const float Yc = 0.2126f * br[p] + 0.7152f * bg[p] + 0.0722f * bb[p];
                if (!(std::isfinite(Yc) && Yc > 0.0f)) continue;
                cr[p] = br[p] / Yc;
                cg[p] = bg[p] / Yc;
                cb[p] = bb[p] / Yc;
                done[p] = 1;
            }
        }
    }

    const float inv_span = 1.0f / (1.0f - k);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const size_t p = static_cast<size_t>(y) * cols + x;
            if (affected[p] == 0) continue;
            const float r = R(y, x), g = G(y, x), b = B(y, x);
            if (!(std::isfinite(r) && std::isfinite(g) && std::isfinite(b))) continue;
            const float u = std::min(1.0f, (t[p] - k) * inv_span);
            const float w = u * u * (3.0f - 2.0f * u);
            const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            const float tr = ring ? Y * cr[p] : Y;
            const float tg = ring ? Y * cg[p] : Y;
            const float tb = ring ? Y * cb[p] : Y;
            R(y, x) = r + w * (tr - r);
            G(y, x) = g + w * (tg - g);
            B(y, x) = b + w * (tb - b);
            ++n_changed;
            if (u >= 1.0f) ++n_full;
        }
    }
    if (changed) *changed = n_changed;
    if (full) *full = n_full;
}

PCCResult run_pcc(Matrix2Df &R, Matrix2Df &G, Matrix2Df &B,
                  const WCS &wcs,
                  const std::vector<GaiaStar> &catalog_stars,
                  const PCCConfig &config) {
    const int rows = R.rows();
    const int cols = R.cols();
    const bool valid_rgb_dims =
        (rows > 0 && cols > 0 &&
         G.rows() == rows && B.rows() == rows &&
         G.cols() == cols && B.cols() == cols);
    const bool have_analysis_mask =
        valid_rgb_dims &&
        !config.common_valid_mask.empty() &&
        config.common_mask_rows == rows &&
        config.common_mask_cols == cols &&
        image::canvas_mask_matches_image(config.common_valid_mask, rows, cols);
    const bool have_output_mask =
        valid_rgb_dims &&
        !config.output_valid_mask.empty() &&
        config.output_mask_rows == rows &&
        config.output_mask_cols == cols &&
        image::canvas_mask_matches_image(config.output_valid_mask, rows, cols);
    if (have_output_mask) {
        image::enforce_canvas_mask_on_rgb(R, G, B, config.output_valid_mask);
    }

    std::vector<uint8_t> analysis_mask;
    if (have_analysis_mask) {
        analysis_mask = config.common_valid_mask;
    } else {
        std::cout << "[PCC] Warning: missing/invalid analysis mask; using full image support for PCC analysis"
                  << std::endl;
        analysis_mask.assign(static_cast<size_t>(rows * cols), static_cast<uint8_t>(1));
    }
    const std::vector<uint8_t>* analysis_mask_ptr =
        analysis_mask.empty() ? nullptr : &analysis_mask;
    const std::vector<uint8_t>* output_mask_ptr =
        have_output_mask ? &config.output_valid_mask : nullptr;

    std::cout << "[PCC] Measuring " << catalog_stars.size()
              << " catalog stars in image..." << std::endl;

    SaturationGuard saturation;
    auto photometry = measure_stars(R, G, B, wcs, catalog_stars, config, &saturation);

    int n_valid = 0;
    for (const auto &s : photometry) if (s.valid) ++n_valid;
    std::cout << "[PCC] " << n_valid << "/" << photometry.size()
              << " stars with valid photometry" << std::endl;

    auto result = fit_color_matrix(photometry, config);
    result.saturation = saturation;

    if (result.success) {
        std::cout << "[PCC] Color matrix fit: " << result.n_stars_used
                  << " stars, RMS=" << result.residual_rms << std::endl;
        std::cout << "[PCC] Matrix:" << std::endl;
        for (int i = 0; i < 3; ++i) {
            std::cout << "  [" << result.matrix[i][0] << ", "
                      << result.matrix[i][1] << ", "
                      << result.matrix[i][2] << "]" << std::endl;
        }

        const Matrix2Df R_in = R;
        const Matrix2Df G_in = G;
        const Matrix2Df B_in = B;
        const std::vector<uint8_t> bg_mask =
            image::build_chroma_background_mask_from_rgb(
                R_in, G_in, B_in, &analysis_mask);
        std::cerr << "[PCC] Using analysis mask for background chroma analysis ("
                  << rows << "x" << cols << ")" << std::endl;
        const double pre_rg_std_full =
            static_cast<double>(image::log_chroma_std_background(R_in, G_in, bg_mask));
        const double pre_bg_std_full =
            static_cast<double>(image::log_chroma_std_background(B_in, G_in, bg_mask));

        const bool matrix_is_diagonal =
            std::abs(result.matrix[0][1]) < 1.0e-9 &&
            std::abs(result.matrix[0][2]) < 1.0e-9 &&
            std::abs(result.matrix[1][0]) < 1.0e-9 &&
            std::abs(result.matrix[1][2]) < 1.0e-9 &&
            std::abs(result.matrix[2][0]) < 1.0e-9 &&
            std::abs(result.matrix[2][1]) < 1.0e-9;
        const double diagonal_r_gain = std::abs(result.matrix[0][0]);
        const double diagonal_b_gain = std::abs(result.matrix[2][2]);
        const bool effective_apply_attenuation = config.apply_attenuation;
        const float effective_shadow_floor = kShadowAttenFloor;
        const float effective_highlight_floor = kHighlightAttenFloor;
        if (!config.apply_attenuation && matrix_is_diagonal &&
            std::max(diagonal_r_gain, diagonal_b_gain) > 1.15) {
            std::cout << "[PCC] Strong diagonal gains detected, but respecting "
                         "apply_attenuation=false; using linear apply"
                      << " (R=" << result.matrix[0][0]
                      << ", B=" << result.matrix[2][2] << ")" << std::endl;
        }
        PCCAttenuationContext sample_ctx;
        std::vector<PCCBackgroundSample> bg_samples;
        PCCBackgroundStdPair pre_sample_std;
        const ColorMatrix identity = {{{1.0, 0.0, 0.0},
                                        {0.0, 1.0, 0.0},
                                        {0.0, 0.0, 1.0}}};
        if (!matrix_is_diagonal) {
            sample_ctx =
                build_pcc_attenuation_context(R_in, G_in, B_in,
                                              analysis_mask_ptr,
                                              effective_shadow_floor,
                                              effective_highlight_floor);
            bg_samples =
                build_pcc_background_samples(R_in, G_in, B_in, bg_mask, sample_ctx,
                                             effective_apply_attenuation);
            pre_sample_std =
                sampled_background_std_after_matrix(bg_samples, identity);
        }

        const double pre_rg_std =
            (std::isfinite(pre_sample_std.rg_std) && !matrix_is_diagonal) ? pre_sample_std.rg_std : pre_rg_std_full;
        const double pre_bg_std =
            (std::isfinite(pre_sample_std.bg_std) && !matrix_is_diagonal) ? pre_sample_std.bg_std : pre_bg_std_full;

        const double chroma_strength = std::clamp(config.chroma_strength, 0.0, 1.0);
        if (chroma_strength < 0.999) {
            std::cout << "[PCC] Chroma strength limit active: " << chroma_strength
                      << std::endl;
        }
        if (!matrix_is_diagonal) {
            const bool use_sampled_eval = bg_samples.size() >= 512;
            if (use_sampled_eval) {
                std::cout << "[PCC] Damping evaluator: sampled background points="
                          << bg_samples.size() << std::endl;
            } else {
                std::cout << "[PCC] Damping evaluator fallback: full-frame candidate evaluation"
                          << std::endl;
            }

            constexpr double kStdHardCap = 1.08;
            constexpr double kWorsenBudget = 0.01;
            const std::array<double, 11> base_strengths = {
                1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.15, 0.10, 0.05, 0.02, 0.0};
            std::array<double, 11> strengths{};
            for (size_t i = 0; i < base_strengths.size(); ++i) {
                strengths[i] = base_strengths[i] * chroma_strength;
            }
            strengths.back() = 0.0;
            double chosen_alpha_r = 1.0;
            double chosen_alpha_b = 1.0;
            ColorMatrix chosen_matrix = result.matrix;
            double best_score = 0.0;
            double best_post_rg_std = pre_rg_std;
            double best_post_bg_std = pre_bg_std;
            bool found_budget_candidate = false;
            bool found_fallback_candidate = false;
            double best_budget_score = -std::numeric_limits<double>::infinity();
            double best_fallback_score = -std::numeric_limits<double>::infinity();
            ColorMatrix fallback_matrix = chosen_matrix;
            double fallback_alpha_r = chosen_alpha_r;
            double fallback_alpha_b = chosen_alpha_b;
            double fallback_post_rg_std = best_post_rg_std;
            double fallback_post_bg_std = best_post_bg_std;
            bool found_best_star_candidate = false;
            double best_star_candidate_residual = std::numeric_limits<double>::infinity();
            ColorMatrix best_star_candidate_matrix = chosen_matrix;
            double best_star_candidate_alpha_r = chosen_alpha_r;
            double best_star_candidate_alpha_b = chosen_alpha_b;
            double best_star_candidate_post_rg_std = best_post_rg_std;
            double best_star_candidate_post_bg_std = best_post_bg_std;
            const double identity_residual_rms =
                recompute_residual_rms_for_matrix(photometry, identity, config.sigma_clip, nullptr);
            const bool have_identity_residual =
                std::isfinite(identity_residual_rms) && identity_residual_rms > 0.0;

            Matrix2Df Rt_buf, Gt_buf, Bt_buf;
            auto eval_candidate_std = [&](const ColorMatrix &candidate) {
                if (use_sampled_eval) {
                    return sampled_background_std_after_matrix(bg_samples, candidate);
                }
                Rt_buf = R_in;
                Gt_buf = G_in;
                Bt_buf = B_in;
                if (effective_apply_attenuation) {
                    apply_color_matrix_impl(Rt_buf, Gt_buf, Bt_buf, candidate, false,
                                            analysis_mask_ptr,
                                            analysis_mask_ptr,
                                            effective_shadow_floor,
                                            effective_highlight_floor);
                } else {
                    apply_color_matrix_impl_simple(Rt_buf, Gt_buf, Bt_buf, candidate, false,
                                                   analysis_mask_ptr,
                                                   analysis_mask_ptr);
                }
                PCCBackgroundStdPair out;
                out.rg_std =
                    static_cast<double>(image::log_chroma_std_background(Rt_buf, Gt_buf, bg_mask));
                out.bg_std =
                    static_cast<double>(image::log_chroma_std_background(Bt_buf, Gt_buf, bg_mask));
                return out;
            };

            auto hard_ok = [&](double pre, double post) {
                if (!(std::isfinite(pre) && pre > 0.0)) return true;
                return std::isfinite(post) && post <= pre * kStdHardCap;
            };

            for (double alpha_r : strengths) {
                for (double alpha_b : strengths) {
                    const ColorMatrix candidate =
                        blend_matrix_with_identity_per_channel(result.matrix, alpha_r, alpha_b);
                    const bool is_identity_candidate =
                        (alpha_r < 1.0e-12 && alpha_b < 1.0e-12);
                    const PCCBackgroundStdPair post_std = is_identity_candidate
                        ? PCCBackgroundStdPair{pre_rg_std, pre_bg_std}
                        : eval_candidate_std(candidate);
                    const double post_rg_std = post_std.rg_std;
                    const double post_bg_std = post_std.bg_std;

                    const bool rg_hard_ok = hard_ok(pre_rg_std, post_rg_std);
                    const bool bg_hard_ok = hard_ok(pre_bg_std, post_bg_std);
                    if (!(rg_hard_ok && bg_hard_ok)) {
                        continue;
                    }

                    const double rel_rg =
                        (std::isfinite(pre_rg_std) && pre_rg_std > 0.0 && std::isfinite(post_rg_std))
                            ? (post_rg_std / pre_rg_std - 1.0)
                            : 0.0;
                    const double rel_bg =
                        (std::isfinite(pre_bg_std) && pre_bg_std > 0.0 && std::isfinite(post_bg_std))
                            ? (post_bg_std / pre_bg_std - 1.0)
                            : 0.0;

                    const double gain = 0.5 * (alpha_r + alpha_b);
                    const double worsen_penalty =
                        std::max(0.0, rel_rg) + std::max(0.0, rel_bg);
                    const double improve_bonus =
                        std::max(0.0, -rel_rg) + std::max(0.0, -rel_bg);
                    const double imbalance = std::abs(rel_rg - rel_bg);
                    const double total_abs = std::abs(rel_rg) + std::abs(rel_bg);
                    const int candidate_stars_used = static_cast<int>(result.n_stars_used);
                    const double candidate_residual = is_identity_candidate
                        ? identity_residual_rms
                        : recompute_residual_rms_for_matrix(photometry, candidate,
                                                          config.sigma_clip, nullptr);
                    const bool have_candidate_residual =
                        std::isfinite(candidate_residual) && candidate_stars_used >= config.min_stars;
                    const double star_residual_gain =
                        (have_identity_residual && have_candidate_residual)
                            ? std::clamp((identity_residual_rms - candidate_residual) /
                                             std::max(1.0e-6, identity_residual_rms),
                                         -1.0, 1.0)
                            : 0.0;

                    if ((alpha_r > 1.0e-6 || alpha_b > 1.0e-6) && have_candidate_residual &&
                        (!found_best_star_candidate ||
                         candidate_residual < best_star_candidate_residual)) {
                        found_best_star_candidate = true;
                        best_star_candidate_residual = candidate_residual;
                        best_star_candidate_matrix = candidate;
                        best_star_candidate_alpha_r = alpha_r;
                        best_star_candidate_alpha_b = alpha_b;
                        best_star_candidate_post_rg_std = post_rg_std;
                        best_star_candidate_post_bg_std = post_bg_std;
                    }

                    const double fallback_score =
                        1.25 * gain - 4.5 * worsen_penalty - 1.4 * imbalance -
                        0.35 * total_abs + 0.70 * improve_bonus +
                        1.80 * star_residual_gain;
                    if (!found_fallback_candidate || fallback_score > best_fallback_score) {
                        found_fallback_candidate = true;
                        best_fallback_score = fallback_score;
                        fallback_matrix = candidate;
                        fallback_alpha_r = alpha_r;
                        fallback_alpha_b = alpha_b;
                        fallback_post_rg_std = post_rg_std;
                        fallback_post_bg_std = post_bg_std;
                    }

                    const bool within_budget =
                        (rel_rg <= kWorsenBudget) && (rel_bg <= kWorsenBudget);
                    if (within_budget) {
                        const double budget_score =
                            gain + 0.60 * improve_bonus - 0.80 * imbalance -
                            0.20 * worsen_penalty + 1.40 * star_residual_gain;
                        if (!found_budget_candidate || budget_score > best_budget_score) {
                            found_budget_candidate = true;
                            best_budget_score = budget_score;
                            chosen_alpha_r = alpha_r;
                            chosen_alpha_b = alpha_b;
                            chosen_matrix = candidate;
                            best_post_rg_std = post_rg_std;
                            best_post_bg_std = post_bg_std;
                        }
                    }
                }
            }

            if (found_budget_candidate) {
                best_score = best_budget_score;
            } else if (found_fallback_candidate) {
                best_score = best_fallback_score;
                chosen_alpha_r = fallback_alpha_r;
                chosen_alpha_b = fallback_alpha_b;
                chosen_matrix = fallback_matrix;
                best_post_rg_std = fallback_post_rg_std;
                best_post_bg_std = fallback_post_bg_std;
            } else {
                chosen_alpha_r = 0.0;
                chosen_alpha_b = 0.0;
                chosen_matrix =
                    blend_matrix_with_identity_per_channel(result.matrix, 0.0, 0.0);
                best_post_rg_std = pre_rg_std;
                best_post_bg_std = pre_bg_std;
            }

            if (chosen_alpha_r <= 1.0e-6 && chosen_alpha_b <= 1.0e-6) {
                chosen_matrix = identity;
            }
            if (chosen_alpha_r <= 1.0e-6 && chosen_alpha_b <= 1.0e-6 &&
                found_best_star_candidate &&
                std::isfinite(best_star_candidate_residual) &&
                ((have_identity_residual &&
                  best_star_candidate_residual <
                      identity_residual_rms * 0.97) ||
                 (!have_identity_residual &&
                  best_star_candidate_residual < config.max_residual_rms))) {
                chosen_alpha_r = best_star_candidate_alpha_r;
                chosen_alpha_b = best_star_candidate_alpha_b;
                chosen_matrix = best_star_candidate_matrix;
                best_post_rg_std = best_star_candidate_post_rg_std;
                best_post_bg_std = best_star_candidate_post_bg_std;
                best_score = std::max(best_score, 0.0);
                std::cout << "[PCC] Guard-safe star-residual fallback: alpha_r="
                          << chosen_alpha_r << " alpha_b=" << chosen_alpha_b
                          << " identity_rms=" << identity_residual_rms
                          << " candidate_rms=" << best_star_candidate_residual
                          << std::endl;
            }

            if (chosen_alpha_r < 0.999 || chosen_alpha_b < 0.999) {
                std::cout << "[PCC] Adaptive damping applied: alpha_r=" << chosen_alpha_r
                          << " alpha_b=" << chosen_alpha_b
                          << " (background chroma guard)" << std::endl;
                std::cout << "[PCC] Background chroma std pre/post: rg="
                          << pre_rg_std << " -> " << best_post_rg_std
                          << ", bg=" << pre_bg_std << " -> " << best_post_bg_std
                          << ", score=" << best_score << std::endl;
                result.matrix = chosen_matrix;
                update_result_matrix_metrics(&result);
            }
        }

        const ColorMatrix fitted_diagonal_matrix = result.matrix;
        if (matrix_is_diagonal && chroma_strength < 0.999) {
            result.matrix = blend_matrix_with_identity_per_channel(
                result.matrix, chroma_strength, chroma_strength);
            update_result_matrix_metrics(&result);
        }

        const double residual_before_apply = result.residual_rms;
        int applied_n_stars_used = result.n_stars_used;
        const double applied_residual_rms = recompute_residual_rms_for_matrix(
            photometry, result.matrix, config.sigma_clip, &applied_n_stars_used);
        if (std::isfinite(applied_residual_rms) && applied_n_stars_used > 0) {
            result.residual_rms = applied_residual_rms;
            result.n_stars_used = applied_n_stars_used;
            if (std::abs(result.residual_rms - residual_before_apply) > 1.0e-6) {
                std::cout << "[PCC] Residual RMS updated for applied matrix: "
                          << residual_before_apply << " -> " << result.residual_rms
                          << " (stars=" << result.n_stars_used << ")" << std::endl;
            }
        } else {
            std::cout << "[PCC] Warning: failed to recompute residual RMS for applied matrix; "
                      << "keeping fit residual=" << residual_before_apply << std::endl;
        }

        if (matrix_is_diagonal) {
            detail::apply_diagonal_color_correction(
                R, G, B, fitted_diagonal_matrix, chroma_strength,
                config.background_neutralization_mode, analysis_mask,
                output_mask_ptr, true);
            result.apply_mode = "affine_diagonal";
            // Same gains as apply_diagonal_color_matrix_affine.
            const double s_applied = std::clamp(chroma_strength, 0.0, 1.0);
            result.applied_linear = {{{1.0 + s_applied * (fitted_diagonal_matrix[0][0] - 1.0), 0, 0},
                                      {0, 1.0 + s_applied * (fitted_diagonal_matrix[1][1] - 1.0), 0},
                                      {0, 0, 1.0 + s_applied * (fitted_diagonal_matrix[2][2] - 1.0)}}};
            result.applied_linear_valid = true;
        } else if (effective_apply_attenuation) {
            apply_color_matrix_impl(R, G, B, result.matrix, true,
                                    analysis_mask_ptr,
                                    output_mask_ptr,
                                    effective_shadow_floor,
                                    effective_highlight_floor);
            result.apply_mode = config.apply_attenuation ? "attenuated"
                                                         : "attenuated_auto";
        } else {
            apply_color_matrix_impl_simple(R, G, B, result.matrix, true,
                                           analysis_mask_ptr,
                                           output_mask_ptr);
            result.apply_mode = "linear";
            result.applied_linear = result.matrix;
            result.applied_linear_valid = true;
        }
        if (have_output_mask) {
            image::enforce_canvas_mask_on_rgb(R, G, B, config.output_valid_mask);
        }
        std::cout << "[PCC] Apply mode: "
                  << result.apply_mode
                  << std::endl;
        if (!matrix_is_diagonal) {
            neutralize_background_offsets(R, G, B, analysis_mask,
                                          config.background_neutralization_mode,
                                          output_mask_ptr);
        }
        if (have_output_mask) {
            image::enforce_canvas_mask_on_rgb(R, G, B, config.output_valid_mask);
        }
        if (config.highlight_protection == "auto") {
            result.white_level =
                detail::detect_white_level(R_in, G_in, B_in, output_mask_ptr);
            if (result.white_level.found) {
                detail::protect_saturated_highlights(
                    R, G, B, R_in, G_in, B_in, result.white_level,
                    config.highlight_knee, output_mask_ptr,
                    &result.highlight_pixels, &result.highlight_full_pixels,
                    config.highlight_color);
                result.highlight_protection = "applied";
                std::cout << "[PCC] Highlight protection: white level R="
                          << result.white_level.level[0]
                          << " G=" << result.white_level.level[1]
                          << " B=" << result.white_level.level[2]
                          << " knee=" << config.highlight_knee
                          << " color=" << config.highlight_color
                          << " pixels=" << result.highlight_pixels
                          << " (neutral " << result.highlight_full_pixels << ")"
                          << (result.white_level.channels_reaching > 0
                                  ? " single plateau, channels reaching " +
                                        std::to_string(result.white_level.channels_reaching)
                                  : std::string())
                          << std::endl;
            } else {
                result.highlight_protection = "no_white_level";
                std::cout << "[PCC] Highlight protection: no white level (channels with a plateau "
                          << result.white_level.channels_detected << ", agreeing "
                          << result.white_level.channels_agreeing << ", reaching "
                          << result.white_level.channels_reaching << ")" << std::endl;
            }
        }
        std::cout << "[PCC] Color correction applied." << std::endl;
    } else {
        std::cerr << "[PCC] Failed: " << result.error_message << std::endl;
    }

    return result;
}

} // namespace tile_compile::astrometry
