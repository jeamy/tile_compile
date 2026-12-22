// cosmetic_correction_cfa of v0.6.1 (git e5012814^ src/image/processing.cpp, lines 12-277), unchanged
namespace old_v061 {
using namespace tile_compile;
namespace {

// Median / MAD over a small fixed-capacity scratch array, in place. Same
// selection as core::median_of / core::mad_of (nth_element at n/2 and, for
// even n, at n/2-1), so the returned values are identical; only the
// per-pixel std::vector copies are gone.
float median_inplace_n(float* v, std::size_t n) {
    if (n == 0) return 0.0f;
    const std::size_t mid = n / 2;
    std::nth_element(v, v + mid, v + n);
    const float hi = v[mid];
    if ((n % 2) == 1) return hi;
    std::nth_element(v, v + (mid - 1), v + n);
    const float lo = v[mid - 1];
    return 0.5f * (lo + hi);
}

float mad_inplace_n(float* v, std::size_t n, float median) {
    if (n == 0) return 0.0f;
    for (std::size_t i = 0; i < n; ++i) v[i] = std::fabs(v[i] - median);
    return median_inplace_n(v, n);
}

}  // namespace

/// @brief Splits cfa channels.
/// @details Part of general image processing, cosmetic correction, and tile extraction helpers; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
std::map<std::string, Matrix2Df> split_cfa_channels(const Matrix2Df& mosaic, BayerPattern pattern) {
    int h = mosaic.rows();
    int w = mosaic.cols();
    int hh = h / 2;
    int hw = w / 2;
    
    Matrix2Df R(hh, hw), G(hh, hw), B(hh, hw);
    
    const auto [r_row, r_col, b_row, b_col] = get_bayer_offsets(pattern);
    
    for (int y = 0; y < hh; ++y) {
        for (int x = 0; x < hw; ++x) {
            R(y, x) = mosaic(2*y + r_row, 2*x + r_col);
            B(y, x) = mosaic(2*y + b_row, 2*x + b_col);
            
            float g1 = mosaic(2*y + r_row, 2*x + (1 - r_col));
            float g2 = mosaic(2*y + (1 - r_row), 2*x + r_col);
            G(y, x) = (g1 + g2) / 2.0f;
        }
    }
    
    return {{"R", R}, {"G", G}, {"B", B}};
}

/// @brief Implements reassemble cfa mosaic.
/// @details Part of general image processing, cosmetic correction, and tile extraction helpers; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
Matrix2Df reassemble_cfa_mosaic(const Matrix2Df& R, const Matrix2Df& G, const Matrix2Df& B, 
                                 BayerPattern pattern) {
    int hh = R.rows();
    int hw = R.cols();
    int h = hh * 2;
    int w = hw * 2;
    
    Matrix2Df mosaic(h, w);
    
    const auto [r_row, r_col, b_row, b_col] = get_bayer_offsets(pattern);
    
    for (int y = 0; y < hh; ++y) {
        for (int x = 0; x < hw; ++x) {
            mosaic(2*y + r_row, 2*x + r_col) = R(y, x);
            mosaic(2*y + b_row, 2*x + b_col) = B(y, x);
            mosaic(2*y + r_row, 2*x + (1 - r_col)) = G(y, x);
            mosaic(2*y + (1 - r_row), 2*x + r_col) = G(y, x);
        }
    }
    
    return mosaic;
}

/// @brief Normalizes frame.
/// @details Part of general image processing, cosmetic correction, and tile extraction helpers; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
Matrix2Df normalize_frame(const Matrix2Df& frame, float target_background, 
                          float target_scale, NormalizationMode mode) {
    std::vector<float> pixels(frame.data(), frame.data() + frame.size());
    float median = core::median_of(pixels);
    
    Matrix2Df result = frame;
    
    if (mode == NormalizationMode::BACKGROUND) {
        float scale = target_background / std::max(median, 1e-6f);
        result = frame * scale;
    } else {
        float offset = target_background - median;
        result = frame.array() + offset;
        result = result * target_scale;
    }
    
    return result;
}

/// @brief Implements cosmetic correction cfa.
/// @details Part of general image processing, cosmetic correction, and tile extraction helpers; this helper keeps the implementation
/// localized in this translation unit and preserves the surrounding phase,
/// artifact, and error-handling semantics expected by callers.
Matrix2Df cosmetic_correction_cfa(const Matrix2Df& mosaic, float sigma_threshold,
                                 bool correct_hot, int origin_x, int origin_y) {
    if (mosaic.size() == 0) return mosaic;
    Matrix2Df result = mosaic;
    const int h = mosaic.rows();
    const int w = mosaic.cols();

    struct Stats {
        float median = 0.0f;
        float mad = 0.0f;
        float sigma = 0.0f;
        float threshold = 0.0f;
        float cold_threshold = 0.0f;
        float neighbor_threshold = 0.0f;
        bool ok = false;
    } stats[2][2];

    auto compute_stats = [&](int py, int px) {
        std::vector<float> vals;
        vals.reserve(static_cast<size_t>((h * w) / 4));
        for (int y = 0; y < h; ++y) {
            const int ypar = (origin_y + y) & 1;
            if (ypar != py) continue;
            for (int x = 0; x < w; ++x) {
                const int xpar = (origin_x + x) & 1;
                if (xpar != px) continue;
                const float value = mosaic(y, x);
                if (std::isfinite(value)) {
                    vals.push_back(value);
                }
            }
        }
        Stats s;
        if (vals.empty()) {
            stats[py][px] = s;
            return;
        }
        s.median = core::median_of(vals);
        s.mad = core::mad_of(vals, s.median);
        s.sigma = core::kMadToSigma * s.mad;
        s.threshold = s.median + sigma_threshold * s.sigma;
        s.cold_threshold = s.median - sigma_threshold * s.sigma;
        s.neighbor_threshold = s.threshold;
        s.ok = true;
        stats[py][px] = s;
    };

    if (!correct_hot) {
        return result;
    }

    compute_stats(0, 0);
    compute_stats(0, 1);
    compute_stats(1, 0);
    compute_stats(1, 1);

    auto in_bounds = [&](int yy, int xx) -> bool {
        return yy >= 0 && yy < h && xx >= 0 && xx < w;
    };

    for (int y = 2; y < h - 2; ++y) {
        const int py = (origin_y + y) & 1;
        for (int x = 2; x < w - 2; ++x) {
            const int px = (origin_x + x) & 1;
            const Stats& s = stats[py][px];
            if (!s.ok) continue;

            const float v = mosaic(y, x);
            if (!std::isfinite(v)) continue;

            std::array<float, 8> same_color_neighbors{};
            std::size_t same_color_count = 0;
            int hot_neighbor_count = 0;
            for (int dy : {-2, 0, 2}) {
                for (int dx : {-2, 0, 2}) {
                    if (dy == 0 && dx == 0) continue;
                    const int yy = y + dy;
                    const int xx = x + dx;
                    if (!in_bounds(yy, xx)) continue;
                    const float neighbor = mosaic(yy, xx);
                    if (!std::isfinite(neighbor)) continue;
                    same_color_neighbors[same_color_count++] = neighbor;
                    if (neighbor > s.neighbor_threshold) {
                        ++hot_neighbor_count;
                    }
                }
            }

            const bool global_candidate_raw =
                (v > s.threshold) &&
                (hot_neighbor_count <= 1);
            const bool global_candidate_cold =
                (v < s.cold_threshold);

            bool local_candidate = false;
            bool extreme_outlier = false;
            bool cold_outlier = false;
            float replacement_value = 0.0f;
            if (same_color_count >= 4u) {
                std::array<float, 8> scratch = same_color_neighbors;
                const float local_median =
                    median_inplace_n(scratch.data(), same_color_count);
                scratch = same_color_neighbors;
                const float local_sigma =
                    core::kMadToSigma *
                    mad_inplace_n(scratch.data(), same_color_count, local_median);
                const float local_floor = std::max(
                    {2.0f * local_sigma,
                     0.35f * sigma_threshold * s.sigma,
                     0.01f * std::max(1.0f, std::abs(local_median)),
                     1.0e-6f});
                const float support_threshold =
                    local_median + 0.5f * local_floor;
                int same_color_support = 0;
                for (std::size_t k = 0; k < same_color_count; ++k) {
                    if (same_color_neighbors[k] > support_threshold) {
                        ++same_color_support;
                    }
                }
                local_candidate =
                    (v > local_median + local_floor) &&
                    (same_color_support <= 1);
                extreme_outlier =
                    (v > local_median + 5.0f * local_floor);
                cold_outlier =
                    (v < local_median - local_floor);
                replacement_value = local_median;
            }

            const bool should_correct =
                (global_candidate_raw || local_candidate || extreme_outlier ||
                 global_candidate_cold || cold_outlier);

            if (should_correct) {
                if (same_color_count >= 4u) {
                    result(y, x) = replacement_value;
                } else {
                    float sum = 0.0f;
                    int n = 0;
                    const int yy4[4] = {y - 2, y + 2, y, y};
                    const int xx4[4] = {x, x, x - 2, x + 2};
                    for (int i = 0; i < 4; ++i) {
                        if (!in_bounds(yy4[i], xx4[i])) continue;
                        const float neighbor = mosaic(yy4[i], xx4[i]);
                        if (!std::isfinite(neighbor)) continue;
                        sum += neighbor;
                        ++n;
                    }
                    if (n >= 2) {
                        result(y, x) = sum / static_cast<float>(n);
                    }
                }
            }
        }
    }

    return result;
}

}  // namespace old_v061
