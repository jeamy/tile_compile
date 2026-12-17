#include "services/hme_preview_service.hpp"

#include "tile_compile/image/hypermetric_stretch.hpp"
#include "tile_compile/image/support_maps.hpp"

#include "fits_plane_io.hpp"
#include <fitsio.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <unordered_map>

namespace fs = std::filesystem;
using tile_compile::Matrix2Df;

namespace tile_compile::web {
namespace {

struct Proxy {
    Matrix2Df r, g, b;
    // The state before the post_pcc chroma pass (outputs/pcc_predenoise_*.fit),
    // present only when the run used hypermetric_stretch.params_from_pre_denoise;
    // every PCC run removes older files.
    bool has_predenoise = false;
    Matrix2Df pre_r, pre_g, pre_b;
    std::vector<uint8_t> statistics_mask;
    std::vector<uint8_t> output_mask;
    // Plan part 2 (§2.2.2): coverage maps built once at full resolution, then
    // reduced like the image; proxy_scale = proxy rows / input rows.
    image::SupportMaps support;
    double proxy_scale = 1.0;
    std::string source;
    std::string signature;
};

std::mutex cache_mutex;
std::unordered_map<std::string, std::shared_ptr<const Proxy>> cache;
constexpr int kMaxProxyEdge = 1600;
constexpr size_t kMaxCacheEntries = 4;

Matrix2Df to_matrix(const std::vector<float>& values, long width, long height) {
    Matrix2Df result(static_cast<int>(height), static_cast<int>(width));
    for (long y = 0; y < height; ++y)
        for (long x = 0; x < width; ++x)
            result(static_cast<int>(y), static_cast<int>(x)) =
                values[static_cast<size_t>(y * width + x)];
    return result;
}

std::string file_signature(const std::vector<fs::path>& paths) {
    std::string out;
    for (const auto& path : paths) {
        out += path.string() + ":" + std::to_string(fs::file_size(path)) + ":" +
               std::to_string(static_cast<long long>(
                   fs::last_write_time(path).time_since_epoch().count())) + ";";
    }
    return out;
}

Matrix2Df resize_matrix(const Matrix2Df& input, int rows, int cols) {
    cv::Mat source(input.rows(), input.cols(), CV_32F);
    for (int y = 0; y < input.rows(); ++y)
        for (int x = 0; x < input.cols(); ++x) source.at<float>(y, x) = input(y, x);
    cv::Mat resized;
    cv::resize(source, resized, cv::Size(cols, rows), 0, 0, cv::INTER_AREA);
    Matrix2Df result(rows, cols);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) result(y, x) = resized.at<float>(y, x);
    return result;
}

std::vector<uint8_t> resize_mask(const std::vector<uint8_t>& input, int input_rows,
                                 int input_cols, int rows, int cols) {
    cv::Mat source(input_rows, input_cols, CV_8U);
    for (int y = 0; y < input_rows; ++y)
        for (int x = 0; x < input_cols; ++x)
            source.at<uint8_t>(y, x) = input[static_cast<size_t>(y) * input_cols + x];
    cv::Mat resized;
    cv::resize(source, resized, cv::Size(cols, rows), 0, 0, cv::INTER_NEAREST);
    std::vector<uint8_t> result(static_cast<size_t>(rows) * cols);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            result[static_cast<size_t>(y) * cols + x] = resized.at<uint8_t>(y, x);
    return result;
}

// INTER_AREA of an all-1 neighbourhood may land a rounding step off 1; the
// fully covered core must keep s == 1 exactly.
void reduce_support(image::SupportMaps& maps, int rows, int cols) {
    maps.u = resize_matrix(maps.u, rows, cols);
    maps.s = resize_matrix(maps.s, rows, cols);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            float& s = maps.s(y, x);
            if (!(s > 1.0f + 1.0e-5f)) s = 1.0f;
            float& u = maps.u(y, x);
            u = std::clamp(u, 0.0f, 1.0f);
        }
}

std::vector<fs::path> predenoise_paths(const fs::path& outputs) {
    return {outputs / "pcc_predenoise_R.fit", outputs / "pcc_predenoise_G.fit",
            outputs / "pcc_predenoise_B.fit"};
}

bool all_exist(const std::vector<fs::path>& paths) {
    return std::all_of(paths.begin(), paths.end(), [](const fs::path& pth) { return fs::exists(pth); });
}

std::vector<uint8_t> read_mask(const fs::path& path, long width, long height) {
    long mask_width = 0, mask_height = 0, planes = 0;
    const auto values = read_fits_plane(path, 1, mask_width, mask_height, planes);
    if (mask_width != width || mask_height != height)
        throw std::runtime_error("Mask dimensions do not match PCC RGB: " + path.string());
    std::vector<uint8_t> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = values[i] > 0.0f ? 1u : 0u;
    return result;
}

Proxy load_proxy(const fs::path& run_dir) {
    const fs::path outputs = run_dir / "outputs";
    const std::vector<fs::path> channels = {
        outputs / "pcc_R.fit", outputs / "pcc_G.fit", outputs / "pcc_B.fit"};
    const fs::path cube = outputs / "stacked_rgb_pcc.fits";
    const fs::path statistics_mask_path = outputs / "common_overlap_mask.fits";
    const fs::path output_mask_path = outputs / "canvas_mask.fits";
    std::vector<fs::path> source_paths;
    Proxy proxy;
    long w = 0, h = 0, p = 0;

    if (fs::exists(cube)) {
        auto planes_rgb = read_fits_rgb_cube(cube, w, h);
        proxy.r = to_matrix(planes_rgb[0], w, h);
        proxy.g = to_matrix(planes_rgb[1], w, h);
        proxy.b = to_matrix(planes_rgb[2], w, h);
        proxy.source = "stacked_rgb_pcc.fits";
        source_paths = {cube};
    } else if (std::all_of(channels.begin(), channels.end(), [](const fs::path& pth) { return fs::exists(pth); })) {
        long gw, gh, gp, bw, bh, bp;
        auto rv = read_fits_plane(channels[0], 1, w, h, p);
        proxy.r = to_matrix(rv, w, h);
        auto gv = read_fits_plane(channels[1], 1, gw, gh, gp);
        auto bv = read_fits_plane(channels[2], 1, bw, bh, bp);
        if (gw != w || gh != h || bw != w || bh != h)
            throw std::runtime_error("PCC channel dimensions do not match");
        proxy.g = to_matrix(gv, w, h); proxy.b = to_matrix(bv, w, h);
        proxy.source = "pcc_R.fit + pcc_G.fit + pcc_B.fit";
        source_paths = channels;
    } else {
        throw std::runtime_error("No PCC RGB artifact found");
    }

    if (fs::exists(statistics_mask_path)) {
        proxy.statistics_mask = read_mask(statistics_mask_path, w, h);
        source_paths.push_back(statistics_mask_path);
    }
    if (fs::exists(output_mask_path)) {
        proxy.output_mask = read_mask(output_mask_path, w, h);
        source_paths.push_back(output_mask_path);
    }
    const auto pre_paths = predenoise_paths(outputs);
    if (all_exist(pre_paths)) {
        std::array<Matrix2Df*, 3> dst = {&proxy.pre_r, &proxy.pre_g, &proxy.pre_b};
        bool ok = true;
        for (size_t c = 0; c < 3 && ok; ++c) {
            long pw = 0, ph = 0, pp = 0;
            auto values = read_fits_plane(pre_paths[c], 1, pw, ph, pp);
            ok = pw == w && ph == h;
            if (ok) *dst[c] = to_matrix(values, w, h);
        }
        proxy.has_predenoise = ok;
        for (const auto& pth : pre_paths) source_paths.push_back(pth);
    }
    const size_t pixels = static_cast<size_t>(w) * h;
    if (proxy.statistics_mask.empty()) proxy.statistics_mask.assign(pixels, 1u);
    if (proxy.output_mask.empty()) proxy.output_mask.assign(pixels, 1u);

    // The runner's maps: from outputs/effective_support.fits, else from the
    // local sky noise of the linear image before denoise (the pre-denoise PCC
    // state when the run kept it).
    const fs::path support_path = outputs / "effective_support.fits";
    if (fs::exists(support_path)) {
        long sw = 0, sh = 0, sp = 0;
        const auto values = read_fits_plane(support_path, 1, sw, sh, sp);
        if (sw == w && sh == h)
            proxy.support = image::build_support_maps_from_neff(
                to_matrix(values, w, h), &proxy.output_mask, &proxy.statistics_mask);
        source_paths.push_back(support_path);
    }
    if (!proxy.support.available()) {
        const Matrix2Df& lr = proxy.has_predenoise ? proxy.pre_r : proxy.r;
        const Matrix2Df& lg = proxy.has_predenoise ? proxy.pre_g : proxy.g;
        const Matrix2Df& lb = proxy.has_predenoise ? proxy.pre_b : proxy.b;
        const Matrix2Df luma = (0.25f * lr + 0.5f * lg + 0.25f * lb).eval();
        proxy.support = image::build_support_maps_from_image(
            luma, &proxy.output_mask, &proxy.statistics_mask);
    }

    const int max_edge = std::max(proxy.r.rows(), proxy.r.cols());
    if (max_edge > kMaxProxyEdge) {
        const int input_rows = proxy.r.rows();
        const int input_cols = proxy.r.cols();
        const double scale = static_cast<double>(kMaxProxyEdge) / max_edge;
        const int rows = std::max(1, static_cast<int>(std::lround(input_rows * scale)));
        const int cols = std::max(1, static_cast<int>(std::lround(input_cols * scale)));
        proxy.r = resize_matrix(proxy.r, rows, cols);
        proxy.g = resize_matrix(proxy.g, rows, cols);
        proxy.b = resize_matrix(proxy.b, rows, cols);
        if (proxy.has_predenoise) {
            proxy.pre_r = resize_matrix(proxy.pre_r, rows, cols);
            proxy.pre_g = resize_matrix(proxy.pre_g, rows, cols);
            proxy.pre_b = resize_matrix(proxy.pre_b, rows, cols);
        }
        proxy.statistics_mask = resize_mask(proxy.statistics_mask, input_rows, input_cols,
                                            rows, cols);
        proxy.output_mask = resize_mask(proxy.output_mask, input_rows, input_cols,
                                        rows, cols);
        if (proxy.support.available()) reduce_support(proxy.support, rows, cols);
        proxy.proxy_scale = static_cast<double>(rows) / input_rows;
    }
    proxy.signature = file_signature(source_paths);
    return proxy;
}

std::shared_ptr<const Proxy> get_proxy(const fs::path& run_dir) {
    const std::string key = fs::weakly_canonical(run_dir).string();
    const fs::path outputs = run_dir / "outputs";
    const std::vector<fs::path> channels = {outputs / "pcc_R.fit", outputs / "pcc_G.fit", outputs / "pcc_B.fit"};
    std::vector<fs::path> sources;
    if (fs::exists(outputs / "stacked_rgb_pcc.fits"))
        sources = {outputs / "stacked_rgb_pcc.fits"};
    else if (std::all_of(channels.begin(), channels.end(), [](const fs::path& pth) { return fs::exists(pth); }))
        sources = channels;
    else
        throw std::runtime_error("No PCC RGB artifact found");
    for (const auto& mask : {outputs / "common_overlap_mask.fits",
                             outputs / "canvas_mask.fits"}) {
        if (fs::exists(mask)) sources.push_back(mask);
    }
    const auto pre_paths = predenoise_paths(outputs);
    if (all_exist(pre_paths)) sources.insert(sources.end(), pre_paths.begin(), pre_paths.end());
    // A coverage map written later (resume) must invalidate the proxy.
    if (fs::exists(outputs / "effective_support.fits"))
        sources.push_back(outputs / "effective_support.fits");
    const std::string signature = file_signature(sources);
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(key);
        if (it != cache.end() && it->second && it->second->signature == signature) return it->second;
    }
    auto loaded = std::make_shared<Proxy>(load_proxy(run_dir));
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (cache.size() >= kMaxCacheEntries && cache.find(key) == cache.end()) cache.erase(cache.begin());
    cache[key] = loaded;
    return loaded;
}

template <typename T>
T value(const nlohmann::json& p, const char* key, T fallback) {
    return p.contains(key) ? p.at(key).get<T>() : fallback;
}

bool finite_range(float v, float lo, float hi) {
    return std::isfinite(v) && v >= lo && v <= hi;
}

} // namespace

HmePreviewResult create_hme_preview(const fs::path& run_dir, const nlohmann::json& params) {
    HmePreviewResult result;
    try {
        if (!params.is_object()) { result.status = 400; result.error = "params must be an object"; return result; }
        image::HyperMetricStretchConfig cfg;
        cfg.mode = value<std::string>(params, "mode", cfg.mode);
        cfg.sensor_profile = value<std::string>(params, "sensor_profile", cfg.sensor_profile);
        cfg.fallback_profile = value<std::string>(params, "fallback_profile", cfg.fallback_profile);
        cfg.adaptive_anchor = value<bool>(params, "adaptive_anchor", cfg.adaptive_anchor);
        cfg.target_bg = value<float>(params, "target_bg", cfg.target_bg);
        cfg.protect_b = value<float>(params, "protect_b", cfg.protect_b);
        cfg.convergence_power = value<float>(params, "convergence_power", cfg.convergence_power);
        cfg.log_d_mode = value<std::string>(params, "log_d_mode", cfg.log_d_mode);
        cfg.fixed_log_d = value<float>(params, "fixed_log_d", cfg.fixed_log_d);
        cfg.color_strategy = value<std::string>(params, "color_strategy", cfg.color_strategy);
        cfg.fixed_color_strategy = value<float>(params, "fixed_color_strategy", cfg.fixed_color_strategy);
        cfg.color_grip = value<float>(params, "color_grip", cfg.color_grip);
        cfg.shadow_convergence = value<float>(params, "shadow_convergence", cfg.shadow_convergence);
        cfg.linear_expansion = value<float>(params, "linear_expansion", cfg.linear_expansion);
        cfg.highlight_ceiling_percentile = value<float>(
            params, "highlight_ceiling_percentile", cfg.highlight_ceiling_percentile);
        if (params.contains("local_contrast")) {
            const auto& lc = params.at("local_contrast");
            if (!lc.is_object()) {
                result.status = 400;
                result.error = "local_contrast must be an object";
                return result;
            }
            auto& c = cfg.local_contrast;
            c.enabled = value<bool>(lc, "enabled", c.enabled);
            c.radius_px = value<float>(lc, "radius_px", c.radius_px);
            c.strength = value<float>(lc, "strength", c.strength);
            c.local_noise_shrink = value<bool>(lc, "local_noise_shrink", c.local_noise_shrink);
            c.detail_noise_k = value<float>(lc, "detail_noise_k", c.detail_noise_k);
            c.protect_highlights = value<bool>(lc, "protect_highlights", c.protect_highlights);
        }
        std::vector<std::string> invalid;
        auto invalid_enum = [&invalid](const char* name, const std::string& actual,
                                       const char* expected) {
            invalid.emplace_back(std::string(name) + "='" + actual + "' (expected " + expected + ")");
        };
        auto invalid_number = [&invalid](const char* name, float actual,
                                         float low, float high) {
            if (finite_range(actual, low, high)) return;
            std::ostringstream text;
            text << name << '=' << actual << " (expected " << low << ".." << high << ')';
            invalid.push_back(text.str());
        };
        if (cfg.mode != "ready_to_use" && cfg.mode != "scientific")
            invalid_enum("mode", cfg.mode, "ready_to_use or scientific");
        if (cfg.log_d_mode != "auto" && cfg.log_d_mode != "fixed")
            invalid_enum("log_d_mode", cfg.log_d_mode, "auto or fixed");
        if (cfg.color_strategy != "auto" && cfg.color_strategy != "fixed")
            invalid_enum("color_strategy", cfg.color_strategy, "auto or fixed");
        invalid_number("target_bg", cfg.target_bg, .05f, .5f);
        invalid_number("protect_b", cfg.protect_b, .1f, 15.f);
        invalid_number("convergence_power", cfg.convergence_power, 1.f, 10.f);
        invalid_number("fixed_log_d", cfg.fixed_log_d, 0.f, 7.f);
        invalid_number("fixed_color_strategy", cfg.fixed_color_strategy, -1.f, 1.f);
        invalid_number("color_grip", cfg.color_grip, 0.f, 1.f);
        invalid_number("shadow_convergence", cfg.shadow_convergence, 0.f, 3.f);
        invalid_number("linear_expansion", cfg.linear_expansion, 0.f, 1.f);
        invalid_number("highlight_ceiling_percentile", cfg.highlight_ceiling_percentile, 90.f, 100.f);
        invalid_number("local_contrast.strength", cfg.local_contrast.strength, 0.f, 3.f);
        if (!(cfg.local_contrast.radius_px > 0.0f) || cfg.local_contrast.radius_px > 256.0f)
            invalid_number("local_contrast.radius_px", cfg.local_contrast.radius_px, 1.0e-6f, 256.f);
        if (!(cfg.local_contrast.detail_noise_k > 0.0f) || cfg.local_contrast.detail_noise_k > 10.0f)
            invalid_number("local_contrast.detail_noise_k", cfg.local_contrast.detail_noise_k, 1.0e-6f, 10.f);
        if (!invalid.empty()) {
            std::ostringstream message;
            message << "Invalid HMS parameter value" << (invalid.size() > 1 ? "s: " : ": ");
            for (size_t i = 0; i < invalid.size(); ++i) {
                if (i) message << "; ";
                message << invalid[i];
            }
            result.status = 400;
            result.error = message.str();
            return result;
        }

        auto proxy_ptr = get_proxy(run_dir);
        const Proxy& proxy = *proxy_ptr;
        Matrix2Df r = proxy.r, g = proxy.g, b = proxy.b;
        if (r.rows() != g.rows() || r.rows() != b.rows() || r.cols() != g.cols() || r.cols() != b.cols()) {
            throw std::runtime_error("Proxy RGB dimensions mismatch: R=" + std::to_string(r.rows()) + "x" + std::to_string(r.cols()) +
                " G=" + std::to_string(g.rows()) + "x" + std::to_string(g.cols()) +
                " B=" + std::to_string(b.rows()) + "x" + std::to_string(b.cols()));
        }
        // Like the runner's hypermetric_stretch.params_from_pre_denoise: when the
        // run kept its pre-chroma-denoise state, stretch it first and apply its
        // derived parameters, so the preview matches the run's stretch.
        const bool use_pre = proxy.has_predenoise &&
                             value<bool>(params, "params_from_pre_denoise", true);
        image::HyperMetricStretchDiagnostics ref_diag;
        if (use_pre) {
            Matrix2Df pr = proxy.pre_r, pg = proxy.pre_g, pb = proxy.pre_b;
            ref_diag = image::run_hypermetric_stretch_rgb(
                pr, pg, pb, cfg, &proxy.statistics_mask, pr.rows(), pr.cols(),
                &proxy.output_mask);
        }
        const bool frozen = use_pre && ref_diag.success && ref_diag.derived.valid;
        // The detail scale is physical: on a reduced proxy the radius shrinks
        // with it. The maps go to the main pass only, like in the runner.
        image::HyperMetricStretchConfig main_cfg = cfg;
        main_cfg.local_contrast.radius_px = static_cast<float>(
            std::max(1.0, cfg.local_contrast.radius_px * proxy.proxy_scale));
        auto diag = image::run_hypermetric_stretch_rgb(
            r, g, b, main_cfg, &proxy.statistics_mask, r.rows(), r.cols(),
            &proxy.output_mask, frozen ? &ref_diag.derived : nullptr,
            proxy.support.available() ? &proxy.support : nullptr);
        if (!diag.success) { result.status = 400; result.error = diag.error_message; return result; }

        cv::Mat rgb(r.rows(), r.cols(), CV_8UC3);
        for (int y = 0; y < r.rows(); ++y) for (int x = 0; x < r.cols(); ++x) {
            auto& px = rgb.at<cv::Vec3b>(y, x);
            px[2] = cv::saturate_cast<unsigned char>(std::clamp(r(y,x), 0.f, 1.f) * 255.f);
            px[1] = cv::saturate_cast<unsigned char>(std::clamp(g(y,x), 0.f, 1.f) * 255.f);
            px[0] = cv::saturate_cast<unsigned char>(std::clamp(b(y,x), 0.f, 1.f) * 255.f);
        }
        if (!cv::imencode(".png", rgb, result.png)) throw std::runtime_error("PNG encoding failed");
        result.diagnostics = {{"success", true}, {"status", diag.status}, {"source", proxy.source},
            {"profile", diag.profile}, {"profile_source", diag.profile_source}, {"anchor", diag.anchor},
            {"log_d", diag.log_d}, {"star_pressure", diag.star_pressure},
            {"black_clip_percent", diag.black_clip_percent}, {"white_clip_percent", diag.white_clip_percent},
            {"params_source", frozen ? "pre_denoise_reference" : "image"},
            {"local_noise_shrink", diag.local_noise_shrink_status},
            {"support_source", proxy.support.source},
            {"proxy_scale", proxy.proxy_scale},
            {"output_scaling", {{"floor_r", diag.derived.floor_r}, {"floor_g", diag.derived.floor_g},
                                {"floor_b", diag.derived.floor_b}, {"scale", diag.derived.scale},
                                {"mtf_midtone", diag.derived.mtf_applied ? diag.derived.mtf_midtone : 0.0f}}}};
        result.ok = true; result.status = 200;
    } catch (const std::exception& e) {
        result.status = std::string(e.what()).find("No PCC") != std::string::npos ? 404 : 400;
        result.error = e.what();
    }
    return result;
}

} // namespace tile_compile::web
