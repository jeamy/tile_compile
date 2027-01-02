#include "services/fits_preview.hpp"

#include "services/preview_images.hpp"

#include <fitsio.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace tile_compile::web {
namespace {

constexpr int kPreviewEdge = 1400;  ///< the usual size, which `same_tone` takes brightness and contrast from

std::string fits_status_text(int status) {
    char text[FLEN_STATUS]{};
    fits_get_errstatus(status, text);
    return text;
}

std::vector<float> read_fits_plane_preview(const fs::path& path, long plane,
                                                  long& width, long& height, long& planes) {
    fitsfile* file = nullptr;
    int status = 0;
    if (fits_open_file(&file, path.string().c_str(), READONLY, &status))
        throw std::runtime_error("Cannot open FITS: " + fits_status_text(status));
    int naxis = 0;
    long axes[3]{1, 1, 1};
    if (fits_get_img_dim(file, &naxis, &status) ||
        fits_get_img_size(file, 3, axes, &status) || naxis < 2) {
        fits_close_file(file, &status);
        throw std::runtime_error("Invalid FITS image");
    }
    width = axes[0];
    height = axes[1];
    planes = naxis >= 3 ? axes[2] : 1;
    if (plane < 1 || plane > planes) {
        fits_close_file(file, &status);
        throw std::runtime_error("Missing FITS plane");
    }
    std::vector<float> pixels(static_cast<size_t>(width * height));
    long first[3]{1, 1, plane};
    int any_null = 0;
    if (fits_read_pix(file, TFLOAT, first, width * height, nullptr, pixels.data(), &any_null, &status)) {
        const auto message = fits_status_text(status);
        fits_close_file(file, &status);
        throw std::runtime_error("Cannot read FITS: " + message);
    }
    fits_close_file(file, &status);
    return pixels;
}

cv::Mat plane_to_mat(const std::vector<float>& values, long width, long height) {
    cv::Mat mat(static_cast<int>(height), static_cast<int>(width), CV_32F);
    for (long y = 0; y < height; ++y)
        for (long x = 0; x < width; ++x)
            mat.at<float>(static_cast<int>(y), static_cast<int>(x)) = values[static_cast<size_t>(y * width + x)];
    return mat;
}

std::pair<float, float> robust_range(const std::vector<cv::Mat>& planes) {
    std::vector<float> sample;
    for (const auto& mat : planes) {
        const int stride = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(mat.rows * mat.cols) / 250000.0)));
        for (int y = 0; y < mat.rows; y += stride) {
            for (int x = 0; x < mat.cols; x += stride) {
                const float v = mat.at<float>(y, x);
                if (std::isfinite(v)) sample.push_back(v);
            }
        }
    }
    if (sample.empty()) return {0.0f, 1.0f};
    std::sort(sample.begin(), sample.end());
    auto at = [&](double q) {
        const size_t idx = std::min(sample.size() - 1, static_cast<size_t>(std::llround(q * static_cast<double>(sample.size() - 1))));
        return sample[idx];
    };
    float lo = at(0.01);
    float hi = at(0.995);
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo) {
        lo = sample.front();
        hi = sample.back();
    }
    if (hi <= lo) hi = lo + 1.0f;
    return {lo, hi};
}

}  // namespace

/// The picture of a FITS file, 8 bit. `same_tone`: brightness and contrast as in the usual size, whatever `max_edge` is.
/// `full` gets the size of the file's picture.
cv::Mat render_fits_preview(const fs::path& path, int max_edge, bool same_tone, cv::Size* full) {
    long w = 0, h = 0, p = 0;
    auto rv = read_fits_plane_preview(path, 1, w, h, p);
    cv::Mat r = plane_to_mat(rv, w, h);
    cv::Mat g = r;
    cv::Mat b = r;
    if (p >= 3) {
        long wg = 0, hg = 0, pg = 0;
        auto gv = read_fits_plane_preview(path, 2, wg, hg, pg);
        g = plane_to_mat(gv, wg, hg);
        long wb = 0, hb = 0, pb = 0;
        auto bv = read_fits_plane_preview(path, 3, wb, hb, pb);
        b = plane_to_mat(bv, wb, hb);
        if (g.cols != r.cols || g.rows != r.rows || b.cols != r.cols || b.rows != r.rows)
            throw std::runtime_error("RGB FITS planes have different dimensions");
    }
    if (full) *full = r.size();
    std::optional<std::pair<float, float>> tone;
    if (same_tone) tone = robust_range({shrink_to(r, kPreviewEdge), shrink_to(g, kPreviewEdge), shrink_to(b, kPreviewEdge)});
    const int edge = std::max(r.rows, r.cols);
    if (edge > max_edge) {
        const double scale = static_cast<double>(max_edge) / static_cast<double>(edge);
        const cv::Size size(std::max(1, static_cast<int>(std::lround(r.cols * scale))),
                            std::max(1, static_cast<int>(std::lround(r.rows * scale))));
        cv::resize(r, r, size, 0, 0, cv::INTER_AREA);
        cv::resize(g, g, size, 0, 0, cv::INTER_AREA);
        cv::resize(b, b, size, 0, 0, cv::INTER_AREA);
    }

    // HMS and PCC FITS files are already display-stretched to [0,1].
    // Render them directly without robust_range or gamma.
    std::string fname = path.filename().string();
    std::transform(fname.begin(), fname.end(), fname.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    const bool already_stretched =
        fname.find("hms") != std::string::npos ||
        fname.find("pcc") != std::string::npos ||
        fname.find("live_edit") != std::string::npos;

    cv::Mat out(r.rows, r.cols, CV_8UC3);
    if (already_stretched) {
        for (int y = 0; y < r.rows; ++y) {
            for (int x = 0; x < r.cols; ++x) {
                auto convert = [&](float v) -> unsigned char {
                    if (!std::isfinite(v)) v = 0.0f;
                    return cv::saturate_cast<unsigned char>(std::clamp(v, 0.0f, 1.0f) * 255.0f);
                };
                auto& px = out.at<cv::Vec3b>(y, x);
                px[2] = convert(r.at<float>(y, x));
                px[1] = convert(g.at<float>(y, x));
                px[0] = convert(b.at<float>(y, x));
            }
        }
    } else {
        const auto [lo, hi] = tone ? *tone : robust_range({r, g, b});
        const float denom = std::max(hi - lo, 1e-9f);
        for (int y = 0; y < r.rows; ++y) {
            for (int x = 0; x < r.cols; ++x) {
                auto convert = [&](float v) -> unsigned char {
                    if (!std::isfinite(v)) v = lo;
                    float n = std::clamp((v - lo) / denom, 0.0f, 1.0f);
                    n = std::pow(n, 0.6f);
                    return cv::saturate_cast<unsigned char>(n * 255.0f);
                };
                auto& px = out.at<cv::Vec3b>(y, x);
                px[2] = convert(r.at<float>(y, x));
                px[1] = convert(g.at<float>(y, x));
                px[0] = convert(b.at<float>(y, x));
            }
        }
    }
    return out;
}

}  // namespace tile_compile::web
