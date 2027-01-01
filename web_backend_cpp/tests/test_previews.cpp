// Pictures in the size a screen needs (docs/api/v4_previews_de.md).
#include "backend_test_harness.hpp"

#include <fitsio.h>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

/// A picture with a gradient, stars and noise. One plane or three.
void make_fits(const fs::path& path, int width, int height, int planes, float level = 0.2f) {
    fs::create_directories(path.parent_path());
    std::error_code ec;
    fs::remove(path, ec);
    fitsfile* file = nullptr;
    int status = 0;
    long axes[3] = {width, height, planes};
    fits_create_file(&file, path.string().c_str(), &status);
    fits_create_img(file, FLOAT_IMG, planes > 1 ? 3 : 2, axes, &status);
    std::mt19937 random(1);
    std::normal_distribution<float> noise(0.0f, 0.01f);
    std::vector<float> pixels(static_cast<std::size_t>(width) * height * planes);
    for (int p = 0; p < planes; ++p)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                pixels[(static_cast<std::size_t>(p) * height + y) * width + x] = level + 0.1f * x / width + noise(random) + (x % 97 == 0 && y % 89 == 0 ? 0.5f : 0.0f);
    long first[3] = {1, 1, 1};
    fits_write_pix(file, TFLOAT, first, static_cast<LONGLONG>(pixels.size()), pixels.data(), &status);
    fits_close_file(file, &status);
    if (status) throw TestFailure("cannot write " + path.string());
}

std::string header(const HttpResponse& answer, const std::string& name) {
    const auto at = answer.headers.find(name + ": ");
    if (at == std::string::npos) return {};
    return answer.headers.substr(at + name.size() + 2, answer.headers.find("\r\n", at) - at - name.size() - 2);
}

cv::Mat picture(const std::string& bytes) { return cv::imdecode(std::vector<unsigned char>(bytes.begin(), bytes.end()), cv::IMREAD_COLOR); }

std::string decoded(const std::string& text) {
    std::string out;
    int buffer = 0, bits = 0;
    static const std::string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (const char c : text) {
        const auto at = letters.find(c);
        if (at == std::string::npos) break;
        buffer = ((buffer << 6) | static_cast<int>(at)) & 0xffffff;
        if ((bits += 6) >= 8) out += static_cast<char>((buffer >> (bits -= 8)) & 0xff);
    }
    return out;
}

std::set<std::string> files_in(const fs::path& dir) {
    std::set<std::string> out;
    if (fs::exists(dir))
        for (const auto& entry : fs::recursive_directory_iterator(dir))
            if (entry.is_regular_file()) out.insert(entry.path().string() + ":" + std::to_string(entry.file_size()));
    return out;
}

/// A picture as JPEG with this longest edge, which comes once: asked again with its ETag it stays away.
HttpResponse expect_picture(const BackendHarness& backend, const std::string& method, const std::string& path, const std::optional<json>& body, int width, int height) {
    const auto text = body ? std::optional<std::string>(body->dump()) : std::nullopt;
    const std::string what = path + " " + text.value_or("");
    const auto answer = backend.request(method, path, text);
    expect_equal(answer.status_code, 200L, what + ": " + answer.body.substr(0, 300));
    expect_equal(header(answer, "Content-Type"), "image/jpeg", what);
    expect_equal(header(answer, "Cache-Control"), "private, no-cache", what);
    const auto image = picture(answer.body);
    expect_equal(static_cast<long>(image.cols), static_cast<long>(width), what + " width");
    expect_equal(static_cast<long>(image.rows), static_cast<long>(height), what + " height");
    const auto about = json::parse(header(answer, "X-Preview"));
    expect_true(about["width"] == width && about["height"] == height && about["full_width"] >= width, what + ": " + about.dump());
    const auto again = backend.request(method, path, text, {"If-None-Match: " + header(answer, "ETag")});
    expect_true(again.status_code == 304 && again.body.empty() && header(again, "ETag") == header(answer, "ETag"), what + " not twice: " + std::to_string(again.status_code));
    return answer;
}

void check_files(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    const auto run = backend.create_run("m31", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});
    make_fits(run / "outputs" / "stacked_rgb.fits", 3000, 2000, 3);
    make_fits(run / "outputs" / "small.fits", 300, 200, 1);
    fs::create_directories(run / "artifacts");
    cv::imwrite((run / "artifacts" / "plot.png").string(), cv::Mat(1200, 800, CV_8UC3, cv::Scalar(10, 20, 30)));
    const auto before = files_in(run);
    const std::string preview = "/api/runs/m31/image-preview?path=";

    expect_picture(backend, "GET", preview + "outputs/stacked_rgb.fits&edge=480", std::nullopt, 480, 320);
    const auto middle = expect_picture(backend, "GET", preview + "outputs/stacked_rgb.fits&edge=961", std::nullopt, 1600, 1067);
    const auto same = backend.get(preview + "outputs/stacked_rgb.fits&edge=1600");
    expect_true(same.body == middle.body && header(same, "ETag") == header(middle, "ETag"), "a wish is rounded up to a step");
    const auto large = expect_picture(backend, "GET", preview + "outputs/stacked_rgb.fits&edge=99999", std::nullopt, 2400, 1600);
    expect_picture(backend, "GET", preview + "outputs/small.fits&edge=480", std::nullopt, 300, 200);
    expect_picture(backend, "GET", preview + "artifacts/plot.png&edge=480", std::nullopt, 320, 480);
    const double dark = cv::mean(picture(backend.get(preview + "outputs/stacked_rgb.fits&edge=480").body))[0], light = cv::mean(picture(large.body))[0];
    expect_true(std::abs(dark - light) < 4.0, "the same tone in each size: " + std::to_string(dark) + " " + std::to_string(light));
    for (const char* edge : {"0", "-1", "x", "480px", ""}) expect_equal(backend.get(preview + "outputs/small.fits&edge=" + edge).status_code, 400L, std::string("no size: ") + edge);
    expect_equal(backend.get(preview + "../../config.yaml&edge=480").status_code, 400L, "nothing outside the run");

    const auto as_ever = backend.get(preview + "outputs/stacked_rgb.fits");
    expect_true(header(as_ever, "Content-Type") == "image/png" && header(as_ever, "Cache-Control") == "no-store" && picture(as_ever.body).cols == 1400, "without edge as before");
    const auto raw = backend.get("/api/runs/m31/artifacts/raw/artifacts/plot.png");
    expect_true(raw.status_code == 200 && !header(raw, "ETag").empty(), "a file as it is");
    expect_equal(backend.get_with_headers("/api/runs/m31/artifacts/raw/artifacts/plot.png", {"If-None-Match: " + header(raw, "ETag")}).status_code, 304L, "comes once as well");
    expect_true(files_in(run) == before, "nothing is written into the run");

    // Kept over a restart, and made anew when it is broken or the file is another.
    const fs::path cache = backend.runtime_dir() / "preview_cache";
    const auto kept = files_in(cache);
    expect_equal(static_cast<long>(kept.size()), 5L, "each picture once in the folder");
    backend.restart();
    expect_true(backend.get(preview + "outputs/stacked_rgb.fits&edge=1600").body == middle.body && files_in(cache) == kept, "the same from the folder");
    backend.halt();
    for (const auto& entry : fs::recursive_directory_iterator(cache))
        if (entry.is_regular_file()) std::ofstream(entry.path(), std::ios::trunc) << "{}";
    backend.restart();
    expect_true(backend.get(preview + "outputs/stacked_rgb.fits&edge=1600").body == middle.body, "a broken file is made again");
    make_fits(run / "outputs" / "stacked_rgb.fits", 3000, 1500, 3);
    std::vector<HttpResponse> answers(6);
    std::vector<std::thread> threads;
    for (auto& answer : answers) threads.emplace_back([&] { answer = backend.get(preview + "outputs/stacked_rgb.fits&edge=960"); });
    for (auto& thread : threads) thread.join();
    for (const auto& answer : answers) expect_true(answer.status_code == 200 && answer.body == answers[0].body && picture(answer.body).rows == 480, "many at a time");
    expect_true(header(backend.get(preview + "outputs/stacked_rgb.fits&edge=1600"), "ETag") != header(middle, "ETag"), "another file, another ETag");

    expect_equal(backend.post_json("/api/runs/m31/delete", {{"allow_incomplete_snapshot", true}})["_http_status"].get<long>(), 200L, "deleted");
    expect_true(files_in(cache).empty(), "its pictures go with the run");
}

void check_limit(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.set_env("TILE_COMPILE_PREVIEW_CACHE_MB", "1");
    backend.start();
    const auto run = backend.create_run("m31", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});
    const fs::path cache = backend.runtime_dir() / "preview_cache";
    for (int i = 0; i < 6; ++i) {
        make_fits(run / "outputs" / ("f" + std::to_string(i) + ".fits"), 1600, 1200, 1);
        expect_equal(backend.get("/api/runs/m31/image-preview?edge=1600&path=outputs/f" + std::to_string(i) + ".fits").status_code, 200L, "a picture");
        std::uintmax_t bytes = 0;
        for (const auto& entry : fs::recursive_directory_iterator(cache)) bytes += entry.is_regular_file() ? entry.file_size() : 0;
        expect_true(bytes <= 1024 * 1024 && (i > 0 || bytes > 0), "the folder keeps its limit: " + std::to_string(bytes));
    }
    backend.set_env("TILE_COMPILE_PREVIEW_CACHE_MB", "0");
    backend.restart();
    expect_equal(backend.get("/api/runs/m31/image-preview?edge=480&path=outputs/f0.fits").status_code, 200L, "without a folder");
    expect_true(files_in(cache).empty(), "then none is kept there");
}

void check_services(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    const auto run = backend.create_run("m31", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_end"}, {"success", true}}});
    backend.create_run("empty", {});
    for (const char* name : {"stacked_rgb_pcc.fits", "stacked_rgb.fits"}) make_fits(run / "outputs" / name, 800, 600, 3, 0.02f);
    make_fits(run / "outputs" / "canvas_mask.fits", 800, 600, 1, 1.0f);
    const auto before = files_in(run);
    const auto hms = expect_picture(backend, "POST", "/api/runs/m31/hme-preview", json{{"edge", 480}}, 480, 360);
    expect_true(json::parse(header(hms, "X-Preview"))["diagnostics"]["success"] == true, "its diagnostics come along");
    const auto brighter = backend.post("/api/runs/m31/hme-preview", {{"edge", 480}, {"params", {{"target_bg", 0.4}}}});
    expect_true(brighter.status_code == 200 && header(brighter, "ETag") != header(hms, "ETag"), "other values, another picture");
    expect_equal(header(backend.post("/api/runs/m31/hme-preview", json::object()), "Content-Type"), "image/png", "without edge as before");
    expect_picture(backend, "POST", "/api/runs/m31/bge-preview", json{{"edge", 480}, {"view", "original"}}, 480, 360);
    const auto corrected = backend.post("/api/runs/m31/bge-preview", {{"edge", 480}, {"view", "corrected"}});
    expect_equal(corrected.status_code, 200L, "another view: " + corrected.body.substr(0, 200));
    expect_true(files_in(run) == before, "nothing is written into the run");

    for (const std::string which : {"hme", "bge"}) {
        const std::string path = "/api/runs/m31/" + which + "-preview", none = "/api/runs/empty/" + which + "-preview";
        expect_equal(backend.post(path, {{"edge", "big"}}).status_code, 400L, "no size");
        const auto plain = backend.post(none, json::object()), sized = backend.post(none, {{"edge", 480}});
        expect_true(plain.status_code == sized.status_code && plain.body == sized.body, which + ": the same refusal: " + sized.body);
    }
    const auto wrong = backend.post("/api/runs/m31/hme-preview", {{"edge", 480}, {"params", {{"target_bg", 9}}}});
    expect_true(wrong.status_code == 400 && wrong.body.find("HMS_PREVIEW_FAILED") != std::string::npos, "wrong values are told: " + wrong.body);
    expect_equal(backend.post("/api/runs/m31/bge-preview", {{"edge", 480}, {"view", "nonsense"}}).status_code, 400L, "no such view");
}

void check_live_editor(char** argv) {
    BackendHarness backend(argv[1], argv[2], argv[3], argv[4]);
    backend.start();
    const auto run = backend.create_run("live", {{{"ts", "2026-03-10T10:00:00Z"}, {"type", "run_start"}, {"run_id", "live"}}, {{"ts", "2026-03-10T10:05:00Z"}, {"type", "run_end"}, {"success", true}}});
    make_fits(run / "outputs" / "stacked_rgb_hms.fits", 1200, 900, 3);
    const std::string base = "/api/pi/live-image-chat";
    const auto opened = backend.post_json(base + "/create", {{"run_id", "live"}, {"edge", 480}});
    expect_equal(opened["_http_status"].get<long>(), 200L, "opened: " + opened.dump().substr(0, 300));
    expect_equal(static_cast<long>(picture(decoded(opened["image_base64"])).cols), 480L, "in the wished size");
    expect_equal(opened["image_width"].get<long>(), 1200L, "the whole size is told");
    const std::string session = opened["session_id"], image = base + "/image?session_id=" + session, first = opened["image_version"];
    expect_picture(backend, "GET", image + "&edge=480", std::nullopt, 480, 360);
    expect_equal(header(expect_picture(backend, "GET", image, std::nullopt, 1200, 900), "ETag"), first, "the whole picture goes by image_version");

    const json step = {{"session_id", session}, {"origin", "dialog"}, {"image", false},
                       {"operations", json::array({{{"type", "brightness"}, {"params", {{"midtones", 0.2}, {"shadows", 0.0}, {"highlights", 0.0}}}}})}};
    const auto stepped = backend.post_json(base + "/reapply", step);
    expect_true(stepped["_http_status"] == 200 && !stepped.contains("image_base64") && stepped["image_version"] != first, "a step without the picture: " + stepped.dump().substr(0, 300));
    expect_equal(backend.get_with_headers(image, {"If-None-Match: " + first}).status_code, 200L, "which is another now");
    const auto undone = backend.post_json(base + "/undo", {{"session_id", session}, {"image", false}});
    expect_equal(undone["image_version"].get<std::string>(), first, "after an undo it is the former one");
    expect_equal(backend.get_with_headers(image, {"If-None-Match: " + first}).status_code, 304L, "that the phone has still");
    const auto preview = backend.post_json(base + "/preview-operation", {{"session_id", session}, {"operation", step["operations"][0]}, {"edge", 480}});
    expect_equal(static_cast<long>(picture(decoded(preview["image_base64"])).cols), 480L, "a try in the wished size");

    const auto refused = backend.post_json(base + "/redo", {{"session_id", session}, {"edge", -3}});
    expect_equal(refused["_http_status"].get<long>(), 400L, "no size");
    const auto plain = backend.post_json(base + "/redo", {{"session_id", session}});
    expect_true(plain["_http_status"] == 200 && !plain.contains("image_version") && picture(decoded(plain["image_base64"])).cols == 1200, "the refused one did nothing, and without a wish all is as before");
    expect_equal(backend.get(base + "/image?session_id=none").status_code, 404L, "no such session");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int failed = 0;
    for (const auto& [name, check] : std::vector<std::pair<std::string, void (*)(char**)>>{
             {"files", check_files}, {"limit", check_limit}, {"services", check_services}, {"live editor", check_live_editor}}) {
        try {
            check(argv);
        } catch (const std::exception& e) {
            std::cerr << "FAIL " << name << ": " << e.what() << "\n";
            ++failed;
        }
    }
    return failed == 0 ? 0 : 1;
}
