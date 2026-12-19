#include "services/pi/pi_image_ops.hpp"

#include <iostream>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <vector>

static int failures = 0;

#define EXPECT(cond, msg) \
    do { if (!(cond)) { std::cerr << "FAIL: " << msg << "\n"; ++failures; } \
         else { std::cout << "ok: " << msg << "\n"; } } while(0)

#define EXPECT_NEAR(a, b, eps, msg) \
    do { if (std::abs((a) - (b)) > (eps)) { std::cerr << "FAIL: " << msg \
         << " (got " << (a) << ", expected " << (b) << ")\n"; ++failures; } \
         else { std::cout << "ok: " << msg << "\n"; } } while(0)

static cv::Mat make_test_image(int w = 64, int h = 64) {
    cv::Mat img(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(
                static_cast<uchar>(x * 4 % 256),
                static_cast<uchar>(y * 4 % 256),
                static_cast<uchar>((x + y) * 2 % 256));
        }
    }
    return img;
}

static double channel_mean(const cv::Mat& img, int channel) {
    cv::Scalar s = cv::mean(img);
    return s[channel];
}

static double channel_stddev(const cv::Mat& img) {
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Scalar mean, stddev;
    cv::meanStdDev(gray, mean, stddev);
    return stddev[0];
}

int main() {
    try {
        auto img = make_test_image();

        // --- brightness ---
        {
            auto bright = tile_compile::pi::apply_brightness(img, 0.5, 0.0, 0.0);
            EXPECT(!bright.empty(), "brightness produces non-empty image");
            EXPECT(bright.size() == img.size(), "brightness preserves size");
            EXPECT(channel_mean(bright, 1) > channel_mean(img, 1),
                   "brightness midtones=0.5 increases mean");

            auto dark = tile_compile::pi::apply_brightness(img, -0.5, 0.0, 0.0);
            EXPECT(channel_mean(dark, 1) < channel_mean(img, 1),
                   "brightness midtones=-0.5 decreases mean");
        }

        // --- contrast ---
        {
            auto high = tile_compile::pi::apply_contrast(img, 0.5);
            EXPECT(!high.empty(), "contrast produces non-empty image");
            // Sigmoid contrast pushes values away from 0.5 center,
            // increasing spread for images with mid-range content.
            // Use a gradient image centered around 128 for a reliable test.
            cv::Mat gradient(64, 64, CV_8UC3);
            for (int y = 0; y < 64; ++y)
                for (int x = 0; x < 64; ++x)
                    gradient.at<cv::Vec3b>(y, x) = cv::Vec3b(128, 128, 128);
            // Add a slight ramp so there's some variance
            for (int x = 0; x < 64; ++x)
                for (int y = 0; y < 64; ++y)
                    gradient.at<cv::Vec3b>(y, x)[0] = static_cast<uchar>(100 + x);
            auto grad_high = tile_compile::pi::apply_contrast(gradient, 0.5);
            EXPECT(channel_stddev(grad_high) > channel_stddev(gradient),
                   "contrast amount=0.5 increases stddev on gradient");

            auto low = tile_compile::pi::apply_contrast(img, -0.5);
            EXPECT(channel_stddev(low) < channel_stddev(img),
                   "contrast amount=-0.5 decreases stddev");
        }

        // --- saturation ---
        {
            auto sat = tile_compile::pi::apply_saturation(img, 1.0);
            EXPECT(!sat.empty(), "saturation produces non-empty image");
            // Higher saturation -> more color deviation from gray
            cv::Mat gray_orig, gray_sat;
            cv::cvtColor(img, gray_orig, cv::COLOR_BGR2GRAY);
            cv::cvtColor(sat, gray_sat, cv::COLOR_BGR2GRAY);
            // Saturation should not change luminance significantly
            // but should change color channels
            EXPECT(channel_stddev(sat) >= channel_stddev(img) - 1.0,
                   "saturation amount=1.0 does not reduce stddev");
        }

        // --- sharpen ---
        {
            auto sharp = tile_compile::pi::apply_sharpen(img, 0.5, 2.0);
            EXPECT(!sharp.empty(), "sharpen produces non-empty image");
            EXPECT(sharp.size() == img.size(), "sharpen preserves size");
            // Sharpening should change the image
            cv::Mat diff;
            cv::absdiff(img, sharp, diff);
            EXPECT(cv::sum(diff)[0] > 0, "sharpen changes image");
        }

        // --- denoise ---
        {
            // Add noise to test denoise
            cv::Mat noise(img.size(), img.type());
            cv::randn(noise, cv::Scalar::all(0), cv::Scalar::all(30));
            cv::Mat noisy;
            cv::add(img, noise, noisy);
            auto denoised = tile_compile::pi::apply_denoise(noisy, 0.5, false);
            EXPECT(!denoised.empty(), "denoise produces non-empty image");
            // Denoised should have lower variance than noisy
            EXPECT(channel_stddev(denoised) <= channel_stddev(noisy) + 1.0,
                   "denoise reduces or maintains variance");

            auto denoised_lum = tile_compile::pi::apply_denoise(noisy, 0.5, true);
            EXPECT(!denoised_lum.empty(), "denoise luminance=true produces non-empty image");
        }

        // --- rmgreen ---
        {
            // Create an image with green dominance
            cv::Mat green_img(8, 8, CV_8UC3, cv::Vec3b(50, 200, 50));
            auto result = tile_compile::pi::apply_rmgreen(green_img, 1.0);
            EXPECT(!result.empty(), "rmgreen produces non-empty image");
            // G channel should be reduced
            EXPECT(channel_mean(result, 1) < channel_mean(green_img, 1),
                   "rmgreen strength=1.0 reduces green channel");
            // SCNR average neutral: G is limited to (R+B)/2 = 50
            cv::Scalar s = cv::mean(result);
            EXPECT_NEAR(s[1], 50.0, 1.0,
                        "rmgreen: G limited to (R+B)/2");
        }

        // --- clahe ---
        {
            auto clahe_out = tile_compile::pi::apply_clahe(img, 3.0, 8);
            EXPECT(!clahe_out.empty(), "clahe produces non-empty image");
            EXPECT(clahe_out.size() == img.size(), "clahe preserves size");
            // CLAHE should change the image
            cv::Mat diff;
            cv::absdiff(img, clahe_out, diff);
            EXPECT(cv::sum(diff)[0] > 0, "clahe changes image");
        }

        // --- bilateral ---
        {
            auto bilat = tile_compile::pi::apply_bilateral(img, 9, 75.0, 75.0);
            EXPECT(!bilat.empty(), "bilateral produces non-empty image");
            EXPECT(bilat.size() == img.size(), "bilateral preserves size");
        }

        // --- threshold ---
        {
            auto thresh = tile_compile::pi::apply_threshold(img, 0.1, 0.9);
            EXPECT(!thresh.empty(), "threshold produces non-empty image");
            // Pixels below black_point should be 0
            // Check that some pixels are now 0
            cv::Mat gray;
            cv::cvtColor(thresh, gray, cv::COLOR_BGR2GRAY);
            int zeros = cv::countNonZero(gray == 0);
            EXPECT(zeros > 0, "threshold black_point=0.1 creates black pixels");
            // Pixels above white_point should be 255
            int whites = cv::countNonZero(gray == 255);
            EXPECT(whites > 0, "threshold white_point=0.9 creates white pixels");
        }

        // --- invert ---
        {
            auto inv = tile_compile::pi::apply_invert(img);
            EXPECT(!inv.empty(), "invert produces non-empty image");
            // Check that inversion is 255 - original
            EXPECT(inv.at<cv::Vec3b>(0, 0)[0] == static_cast<uchar>(255 - img.at<cv::Vec3b>(0, 0)[0]),
                   "invert: pixel = 255 - original");
        }

        // --- crop ---
        {
            auto cropped = tile_compile::pi::apply_crop(img, 10, 10, 20, 20);
            EXPECT(!cropped.empty(), "crop produces non-empty image");
            EXPECT(cropped.cols == 20 && cropped.rows == 20,
                   "crop produces correct size");
        }

        // --- invert_op ---
        {
            nlohmann::json brightness_op = {
                {"type", "brightness"},
                {"params", {{"midtones", 0.15}, {"shadows", 0.0}, {"highlights", 0.0}}}
            };
            auto inv = tile_compile::pi::invert_op(brightness_op);
            EXPECT(inv["type"].get<std::string>() == "brightness",
                   "invert_op(brightness) returns brightness");
            EXPECT_NEAR(inv["params"]["midtones"].get<double>(), -0.15, 1e-9,
                        "invert_op(brightness) negates midtones");

            nlohmann::json contrast_op = {
                {"type", "contrast"},
                {"params", {{"amount", 0.1}}}
            };
            auto inv_c = tile_compile::pi::invert_op(contrast_op);
            EXPECT_NEAR(inv_c["params"]["amount"].get<double>(), -0.1, 1e-9,
                        "invert_op(contrast) negates amount");

            nlohmann::json clahe_op = {
                {"type", "clahe"},
                {"params", {{"cliplimit", 3.0}, {"tilesize", 8}}}
            };
            auto inv_cl = tile_compile::pi::invert_op(clahe_op);
            EXPECT(inv_cl["type"].get<std::string>() == "noop",
                   "invert_op(clahe) returns noop");

            nlohmann::json denoise_op = {
                {"type", "denoise"},
                {"params", {{"strength", 0.5}, {"luminance", true}}}
            };
            auto inv_d = tile_compile::pi::invert_op(denoise_op);
            EXPECT(inv_d["type"].get<std::string>() == "noop",
                   "invert_op(denoise) returns noop");
        }

        // --- validate_op ---
        {
            nlohmann::json bad = {{"type", "brightness"}, {"params", {{"midtones", 5.0}, {"shadows", 0.0}, {"highlights", 0.0}}}};
            auto v = tile_compile::pi::validate_op(bad);
            EXPECT(!v.empty() && v.contains("error"),
                   "validate_op rejects out-of-range midtones");

            nlohmann::json unknown = {{"type", "foobar"}, {"params", {}}};
            auto vu = tile_compile::pi::validate_op(unknown);
            EXPECT(!vu.empty() && vu.contains("error"),
                   "validate_op rejects unknown type");

            nlohmann::json good = {{"type", "contrast"}, {"params", {{"amount", 0.1}}}};
            auto vg = tile_compile::pi::validate_op(good);
            EXPECT(vg.empty(), "validate_op accepts valid contrast");
        }

        // --- apply_image_op dispatch ---
        {
            nlohmann::json op = {{"type", "contrast"}, {"params", {{"amount", 0.2}}}};
            auto res = tile_compile::pi::apply_image_op(img, op);
            EXPECT(res.success, "apply_image_op(contrast) succeeds");
            EXPECT(!res.image.empty(), "apply_image_op(contrast) produces image");

            nlohmann::json bad_op = {{"type", "unknown"}, {"params", {}}};
            auto bad_res = tile_compile::pi::apply_image_op(img, bad_op);
            EXPECT(!bad_res.success, "apply_image_op(unknown) fails");
            EXPECT(!bad_res.error.empty(), "apply_image_op(unknown) has error message");

            nlohmann::json reset_op = {{"type", "reset"}, {"params", {}}};
            auto reset_res = tile_compile::pi::apply_image_op(img, reset_op);
            EXPECT(reset_res.success, "apply_image_op(reset) succeeds");
            // Reset should return a clone of the input
            cv::Mat diff;
            cv::absdiff(img, reset_res.image, diff);
            EXPECT(cv::sum(diff)[0] == 0, "apply_image_op(reset) returns original");
        }

        // --- Phase 2 operations ---
        {
            const std::vector<nlohmann::json> phase2 = {
                {{"type", "vibrance"}, {"params", {{"amount", 0.2}}}},
                {{"type", "color_temperature"}, {"params", {{"amount", 0.2}}}},
                {{"type", "unpurple"}, {"params", {{"amount", 0.5}}}},
                {{"type", "fixbanding"}, {"params", {{"amount", 0.5}, {"sigma", 2.0}}}},
                {{"type", "star_desaturation"}, {"params", {{"amount", 0.5}}}},
                {{"type", "dehaze"}, {"params", {{"amount", 0.4}}}}
            };
            for (const auto& op : phase2) {
                auto validation = tile_compile::pi::validate_op(op);
                EXPECT(validation.empty(), "phase 2 operation validates");
                auto result = tile_compile::pi::apply_image_op(img, op);
                EXPECT(result.success && result.image.size() == img.size(),
                       "phase 2 operation applies to display image");
            }
            cv::Mat linear;
            img.convertTo(linear, CV_32FC3, 1.0 / 255.0);
            auto linear_result = tile_compile::pi::apply_image_op_fits(linear, phase2.front());
            EXPECT(linear_result.success && linear_result.image.type() == CV_32FC3,
                   "phase 2 operation applies to linear FITS image");
        }

        // --- curves (master + per-channel) ---
        {
            cv::Mat linear;
            img.convertTo(linear, CV_32FC3, 1.0 / 255.0);
            // 5-point identity: Catmull-Rom spline is exact linear for equally-spaced points
            const auto id5 = [&]() { return nlohmann::json::array({{0.0, 0.0}, {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.75}, {1.0, 1.0}}); };

            // Master curve: identity should not change the image
            nlohmann::json identity_op = {
                {"type", "curves"},
                {"params", {{"points", id5()}}}
            };
            auto v_id = tile_compile::pi::validate_op(identity_op);
            EXPECT(v_id.empty(), "curves identity validates");
            auto r_id = tile_compile::pi::apply_image_op_fits(linear, identity_op);
            EXPECT(r_id.success, "curves identity succeeds");
            cv::Mat diff_id;
            cv::absdiff(linear, r_id.image, diff_id);
            // 256-entry LUT introduces quantization of ~1/255 per value;
            // total over 64x64x3 values can reach ~24.
            EXPECT(cv::sum(diff_id)[0] < 30.0, "curves identity preserves image (LUT quantization)");

            // Master curve: lift midtones
            nlohmann::json lift_op = {
                {"type", "curves"},
                {"params", {{"points", nlohmann::json::array({{0.0, 0.0}, {0.5, 0.7}, {1.0, 1.0}})}}}
            };
            auto r_lift = tile_compile::pi::apply_image_op_fits(linear, lift_op);
            EXPECT(r_lift.success, "curves lift succeeds");
            // All 3 channels should increase (midtone lift)
            EXPECT(channel_mean(r_lift.image, 0) > channel_mean(linear, 0),
                   "curves master lift increases B channel mean");
            EXPECT(channel_mean(r_lift.image, 2) > channel_mean(linear, 2),
                   "curves master lift increases R channel mean");

            // Per-channel: only lift R (ch2 in BGR), leave G/B unchanged
            nlohmann::json per_ch_op = {
                {"type", "curves"},
                {"params", {
                    {"points", id5()},  // master = identity
                    {"points_r", nlohmann::json::array({{0.0, 0.0}, {0.5, 0.8}, {1.0, 1.0}})},  // R lift
                    {"points_g", id5()},  // G identity
                    {"points_b", id5()}   // B identity
                }}
            };
            auto v_pc = tile_compile::pi::validate_op(per_ch_op);
            EXPECT(v_pc.empty(), "curves per-channel validates");
            auto r_pc = tile_compile::pi::apply_image_op_fits(linear, per_ch_op);
            EXPECT(r_pc.success, "curves per-channel succeeds");
            // R (ch2) should increase
            EXPECT(channel_mean(r_pc.image, 2) > channel_mean(linear, 2),
                   "curves per-channel: R channel lifted");
            // G (ch1) and B (ch0) should be unchanged
            cv::Mat diff_gb;
            cv::absdiff(linear, r_pc.image, diff_gb);
            cv::Mat planes[3];
            cv::split(diff_gb, planes);
            EXPECT(cv::sum(planes[0])[0] < 30.0, "curves per-channel: B unchanged (LUT quantization)");
            EXPECT(cv::sum(planes[1])[0] < 30.0, "curves per-channel: G unchanged (LUT quantization)");
            EXPECT(cv::sum(planes[2])[0] > 30.0, "curves per-channel: R changed");

            // Validation: reject bad per-channel points
            nlohmann::json bad_pc = {
                {"type", "curves"},
                {"params", {
                    {"points", id5()},
                    {"points_r", nlohmann::json::array({0.5})}  // only 1 point
                }}
            };
            auto v_bad = tile_compile::pi::validate_op(bad_pc);
            EXPECT(!v_bad.empty() && v_bad.contains("error"),
                   "curves validation rejects single-point points_r");

            // Validation: accept per-channel only (no master)
            nlohmann::json ch_only = {
                {"type", "curves"},
                {"params", {{"points_g", id5()}}}
            };
            auto v_ch = tile_compile::pi::validate_op(ch_only);
            EXPECT(v_ch.empty(), "curves validation accepts per-channel without master");
        }

        // --- Joint Guided Chroma Denoise & 32-bit A-trous Luma Denoise ---
        {
            cv::Mat astro(96, 96, CV_32FC3, cv::Scalar(0.10f, 0.10f, 0.10f));
            // Deterministic background chroma + luma noise
            for (int y = 0; y < astro.rows; ++y) {
                for (int x = 0; x < astro.cols; ++x) {
                    const float n1 = (((x * 37 + y * 17) % 19) - 9) * 0.0025f;
                    const float n2 = (((x * 13 + y * 43) % 19) - 9) * 0.0025f;
                    auto& px = astro.at<cv::Vec3f>(y, x);
                    px[0] = std::clamp(0.10f + n1, 0.0f, 1.0f);
                    px[1] = std::clamp(0.10f + 0.5f * (n1 - n2), 0.0f, 1.0f);
                    px[2] = std::clamp(0.10f + n2, 0.0f, 1.0f);
                }
            }
            // Add a sharp synthetic star at (48, 48)
            for (int y = 40; y <= 56; ++y) {
                for (int x = 40; x <= 56; ++x) {
                    const float r2 = static_cast<float>((x - 48) * (x - 48) + (y - 48) * (y - 48));
                    const float g = 0.75f * std::exp(-r2 / 3.2f);
                    auto& px = astro.at<cv::Vec3f>(y, x);
                    px[0] = std::min(1.0f, px[0] + g * 0.90f);
                    px[1] = std::min(1.0f, px[1] + g * 0.95f);
                    px[2] = std::min(1.0f, px[2] + g * 1.00f);
                }
            }
            auto luma_at = [](const cv::Mat& m, int y, int x) {
                const auto& p = m.at<cv::Vec3f>(y, x);
                return 0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2];
            };
            auto bg_chroma_std = [](const cv::Mat& m) {
                cv::Rect roi(4, 4, 28, 28);
                std::vector<cv::Mat> ch;
                cv::split(m(roi), ch);
                cv::Mat diff = ch[2] - ch[0];
                cv::Scalar mean, sd;
                cv::meanStdDev(diff, mean, sd);
                return sd[0];
            };

            const float star_y_in = luma_at(astro, 48, 48);
            const double chroma_in = bg_chroma_std(astro);

            auto cd_res = tile_compile::pi::apply_image_op_fits(astro, {
                {"type", "chroma_denoise"},
                {"params", {{"strength", 0.8}, {"protect", 0.4}, {"mode", "soft"}}}
            });
            EXPECT(cd_res.success, "joint guided chroma_denoise succeeds on CV_32FC3");
            EXPECT_NEAR(luma_at(cd_res.image, 48, 48), star_y_in, 1e-4f,
                        "joint guided chroma_denoise preserves exact star luminance");
            EXPECT(bg_chroma_std(cd_res.image) < chroma_in * 0.5,
                   "joint guided chroma_denoise reduces background chroma noise by >50%");

            auto ld_res = tile_compile::pi::apply_image_op_fits(astro, {
                {"type", "denoise"},
                {"params", {{"strength", 0.7}, {"luminance", true}}}
            });
            EXPECT(ld_res.success, "32-bit a-trous luma denoise succeeds on CV_32FC3");
            EXPECT(luma_at(ld_res.image, 48, 48) > star_y_in * 0.92f,
                   "32-bit a-trous luma denoise preserves >92% of sharp star peak");
        }

        // --- bilateral on linear float data keeps edges ---
        // The UI sigma_color values (10..150) are given on the 0..255 scale;
        // on 0..1 float data they must be scaled, otherwise the range kernel
        // is flat and the filter is a plain blur across the edge.
        {
            cv::Mat edge(32, 32, CV_32FC3, cv::Scalar(0.1f, 0.1f, 0.1f));
            edge(cv::Rect(16, 0, 16, 32)).setTo(cv::Scalar(0.8f, 0.8f, 0.8f));
            // Mild noise in the flat parts so the filter has something to smooth.
            cv::Mat noise(edge.size(), CV_32FC3);
            cv::randn(noise, cv::Scalar::all(0.0), cv::Scalar::all(0.01));
            cv::Mat noisy = edge + noise;
            auto res = tile_compile::pi::apply_image_op_fits(noisy, {
                {"type", "bilateral"},
                {"params", {{"d", 9}, {"sigma_color", 40.0}, {"sigma_space", 40.0}}}
            });
            EXPECT(res.success, "bilateral succeeds on CV_32FC3");
            const float left = res.image.at<cv::Vec3f>(16, 15)[1];
            const float right = res.image.at<cv::Vec3f>(16, 16)[1];
            EXPECT(left < 0.16f, "bilateral keeps the dark side of an edge dark");
            EXPECT(right > 0.74f, "bilateral keeps the bright side of an edge bright");
            cv::Scalar m_in, sd_in, m_out, sd_out;
            cv::meanStdDev(noisy(cv::Rect(2, 2, 10, 28)), m_in, sd_in);
            cv::meanStdDev(res.image(cv::Rect(2, 2, 10, 28)), m_out, sd_out);
            EXPECT(sd_out[1] < sd_in[1] * 0.7, "bilateral smooths noise in flat areas");
        }

        // --- rmgreen is SCNR average neutral: G' = min(G, (R+B)/2) ---
        {
            auto rm = [](const cv::Mat& m, double s) {
                return tile_compile::pi::apply_image_op_fits(m, {
                    {"type", "rmgreen"}, {"params", {{"strength", s}}}});
            };
            cv::Mat grey(8, 8, CV_32FC3, cv::Scalar(0.4f, 0.4f, 0.4f));
            auto g_res = rm(grey, 1.0);
            EXPECT(g_res.success, "rmgreen succeeds on CV_32FC3");
            cv::Mat diff;
            cv::absdiff(g_res.image, grey, diff);
            EXPECT(cv::sum(diff)[0] + cv::sum(diff)[1] + cv::sum(diff)[2] < 1e-6,
                   "rmgreen leaves a neutral grey unchanged (no magenta cast)");

            // A mono image is loaded as three equal channels.
            cv::Mat mono_plane(16, 16, CV_32F);
            cv::randu(mono_plane, cv::Scalar(0.0), cv::Scalar(1.0));
            cv::Mat mono;
            cv::merge(std::vector<cv::Mat>{mono_plane, mono_plane, mono_plane}, mono);
            auto m_res = rm(mono, 1.0);
            cv::absdiff(m_res.image, mono, diff);
            EXPECT(cv::sum(diff)[1] < 1e-6, "rmgreen leaves a mono image unchanged");

            // BGR: B=0.2, G=0.6, R=0.3 -> neutral (R+B)/2 = 0.25.
            cv::Mat cast(8, 8, CV_32FC3, cv::Scalar(0.2f, 0.6f, 0.3f));
            auto full = rm(cast, 1.0);
            EXPECT_NEAR(full.image.at<cv::Vec3f>(3, 3)[1], 0.25f, 1e-5f,
                        "rmgreen strength 1 limits G to (R+B)/2");
            EXPECT_NEAR(full.image.at<cv::Vec3f>(3, 3)[0], 0.2f, 1e-6f, "rmgreen keeps blue");
            EXPECT_NEAR(full.image.at<cv::Vec3f>(3, 3)[2], 0.3f, 1e-6f, "rmgreen keeps red");
            auto half = rm(cast, 0.5);
            EXPECT_NEAR(half.image.at<cv::Vec3f>(3, 3)[1], 0.425f, 1e-5f,
                        "rmgreen strength 0.5 blends halfway to (R+B)/2");

            // Pixels whose green is already below the neutral level stay.
            cv::Mat magenta(8, 8, CV_32FC3, cv::Scalar(0.5f, 0.2f, 0.5f));
            auto mg = rm(magenta, 1.0);
            EXPECT_NEAR(mg.image.at<cv::Vec3f>(1, 1)[1], 0.2f, 1e-6f,
                        "rmgreen never raises green");

            // 8-bit path follows the same rule.
            cv::Mat cast8(4, 4, CV_8UC3, cv::Vec3b(50, 200, 100));
            auto r8 = tile_compile::pi::apply_rmgreen(cast8, 1.0);
            EXPECT(r8.at<cv::Vec3b>(1, 1)[1] == 75, "8-bit rmgreen limits G to (R+B)/2");
            cv::Mat grey8(4, 4, CV_8UC3, cv::Vec3b(90, 90, 90));
            auto rg8 = tile_compile::pi::apply_rmgreen(grey8, 1.0);
            EXPECT(rg8.at<cv::Vec3b>(1, 1)[1] == 90, "8-bit rmgreen leaves grey unchanged");
        }

        // --- levels suggestions from image statistics ---
        {
            cv::Mat ramp(64, 64, CV_32FC3);
            for (int y = 0; y < ramp.rows; ++y)
                for (int x = 0; x < ramp.cols; ++x) {
                    const float v = 0.05f + 0.5f * static_cast<float>(y * ramp.cols + x) /
                        static_cast<float>(ramp.total());
                    ramp.at<cv::Vec3f>(y, x) = cv::Vec3f(v, v, v);
                }
            const auto stats = tile_compile::pi::compute_live_image_stats(ramp);
            EXPECT_NEAR(stats.p10_luma, 0.10, 0.03, "stats p10 of a ramp");
            EXPECT_NEAR(stats.median_luma, 0.30, 0.03, "stats median of a ramp");

            const auto lv = tile_compile::pi::suggest_levels_params(ramp, "levels");
            EXPECT(tile_compile::pi::validate_op({{"type", "levels"}, {"params", lv}}).empty(),
                   "suggested levels are valid");
            EXPECT_NEAR(lv["black"].get<double>(), 0.05, 0.01, "levels suggestion: black = p10/2");

            const auto bp = tile_compile::pi::suggest_levels_params(ramp, "black_point");
            EXPECT(tile_compile::pi::validate_op({{"type", "levels"}, {"params", bp}}).empty(),
                   "suggested black point levels are valid");
            EXPECT(bp["black"].get<double>() > 0.0 && bp["black"].get<double>() < stats.p10_luma,
                   "black point suggestion is raised but below the 10th percentile");
            EXPECT_NEAR(bp["white"].get<double>(), 1.0, 1e-9, "black point suggestion keeps white at 1");
            EXPECT_NEAR(bp["gamma"].get<double>(), 1.0, 1e-9, "black point suggestion keeps gamma 1");

            cv::Mat black(8, 8, CV_32FC3, cv::Scalar::all(0.0));
            const auto bp0 = tile_compile::pi::suggest_levels_params(black, "black_point");
            EXPECT(bp0["black"].get<double>() > 0.0, "black point suggestion is raised on a black image");
            cv::Mat dark(64, 64, CV_32FC3, cv::Scalar::all(0.008));
            dark(cv::Rect(0, 32, 64, 32)).setTo(cv::Scalar::all(0.3));
            const auto bp_dark = tile_compile::pi::suggest_levels_params(dark, "black_point");
            EXPECT(bp_dark["black"].get<double>() > 0.0 && bp_dark["black"].get<double>() < 0.008,
                   "black point suggestion on a dark sky stays below the 10th percentile");
        }

    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++failures;
    }

    if (failures > 0) {
        std::cerr << "\n" << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "\nAll tests passed\n";
    return 0;
}
