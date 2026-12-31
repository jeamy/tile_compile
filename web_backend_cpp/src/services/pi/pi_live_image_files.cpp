#include "services/pi/pi_live_image_files.hpp"

#include "run_event_file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstring>
#include <fitsio.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace tile_compile::pi {

namespace fs = std::filesystem;

namespace {

long process_id() {
#ifdef _WIN32
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(getpid());
#endif
}

std::string fits_reason(int status) {
    char text[FLEN_STATUS] = {0};
    fits_get_errstatus(status, text);
    fits_clear_errmsg();
    return text;
}

/// Closes on every way out; close() tells how it went, since a full disk may show only then.
class FitsFile {
public:
    ~FitsFile() {
        int ignored = 0;
        if (m_file) fits_close_file(m_file, &ignored);
    }
    fitsfile** receive() { return &m_file; }
    operator fitsfile*() const { return m_file; }
    void close(const std::string& what) {
        int status = 0;
        fitsfile* file = m_file;
        m_file = nullptr;
        if (file && fits_close_file(file, &status))
            throw std::runtime_error(what + ": " + fits_reason(status));
    }

private:
    fitsfile* m_file = nullptr;
};

void check(int status, const std::string& what) {
    if (status) throw std::runtime_error(what + ": " + fits_reason(status));
}

/// The pixels as they stand in the file: R, G, B planes one after the other.
std::vector<float> fits_order(const cv::Mat& img) {
    const size_t plane = img.total();
    std::vector<float> pixels(plane * static_cast<size_t>(img.channels()));
    std::vector<cv::Mat> planes;
    cv::split(img, planes); // B, G, R; each of them continuous
    for (size_t c = 0; c < planes.size(); ++c) {
        const cv::Mat& from = planes[planes.size() - 1 - c];
        std::memcpy(pixels.data() + c * plane, from.data, plane * sizeof(float));
    }
    return pixels;
}

void compare_fits(const fs::path& path, const std::vector<float>& pixels, const std::array<long, 3>& naxes, int naxis) {
    FitsFile file;
    int status = 0;
    check(fits_open_diskfile(file.receive(), path.string().c_str(), READONLY, &status), "Cannot read back the FITS file");
    int found_axes = 0, bitpix = 0;
    std::array<long, 3> found{0, 0, 0};
    fits_get_img_param(file, 3, &bitpix, &found_axes, found.data(), &status);
    check(status, "Cannot read back the FITS header");
    bool same = found_axes == naxis && bitpix == FLOAT_IMG;
    for (int axis = 0; axis < naxis; ++axis) same = same && found[axis] == naxes[axis];
    if (!same) throw std::runtime_error("The FITS file read back has another shape");
    // In pieces: a second whole copy of the image would cost as much memory again.
    std::vector<float> piece(std::min<size_t>(pixels.size(), 1u << 20));
    for (size_t at = 0; at < pixels.size(); at += piece.size()) {
        const size_t count = std::min(piece.size(), pixels.size() - at);
        fits_read_img(file, TFLOAT, static_cast<LONGLONG>(at + 1), static_cast<LONGLONG>(count), nullptr, piece.data(),
                      nullptr, &status);
        check(status, "Cannot read back the FITS data");
        for (size_t i = 0; i < count; ++i) {
            const float wrote = pixels[at + i];
            if (!(piece[i] == wrote || (piece[i] != piece[i] && wrote != wrote)))
                throw std::runtime_error("The FITS data read back differ from what was written");
        }
    }
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool is_fits(const fs::path& path) {
    const std::string ext = lower(path.extension().string());
    return ext == ".fits" || ext == ".fit" || ext == ".fts";
}

/// `path` relative to the run, empty when it is no regular file inside of it (links followed).
std::string inside_run(const fs::path& run_dir, const fs::path& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return {};
    const fs::path root = fs::weakly_canonical(run_dir, ec);
    if (ec) return {};
    const fs::path real = fs::weakly_canonical(path, ec);
    if (ec) return {};
    const fs::path relative = real.lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..") return {};
    return relative.generic_string();
}

/// A file the run names, as it is found in this directory. The runner writes absolute paths: in a copy of a run they
/// still name the original, which must not be opened in its place.
std::string named_file(const fs::path& run_dir, const std::string& named) {
    if (named.empty()) return {};
    const fs::path path(named);
    if (path.is_relative()) return inside_run(run_dir, run_dir / "outputs" / path);
    if (auto file = inside_run(run_dir, path); !file.empty()) return file;
    const std::string text = path.generic_string();
    const auto outputs = text.rfind("/outputs/");
    return outputs == std::string::npos ? std::string() : inside_run(run_dir, run_dir / fs::path(text.substr(outputs + 1)));
}

/// The steps that leave a picture, in their order. A step that begins again supersedes its own picture and all later ones.
enum Step { STACKED, BACKGROUND, COLOR, STRETCH, STEPS };

const std::array<std::vector<const char*>, STEPS>& step_files() {
    static const std::array<std::vector<const char*>, STEPS> files{{
        {"stacked_rgb.fits", "stacked.fits"},
        {"stacked_rgb_bge.fits"},
        {"stacked_rgb_pcc.fits"},
        {"stacked_rgb_hms.fits"},
    }};
    return files;
}

std::string canonical_file(const fs::path& run_dir, int step) {
    for (const char* name : step_files()[static_cast<size_t>(step)]) {
        if (auto file = inside_run(run_dir, run_dir / "outputs" / name); !file.empty()) return file;
    }
    return {};
}

/// The first step a phase's start supersedes, -1 for phases that touch no picture.
int superseded_from(const std::string& phase) {
    if (phase == "HYPERMETRIC_STRETCH" || phase == "HMS") return STRETCH;
    if (phase == "PCC") return COLOR;
    if (phase == "BGE" || phase == "ASTROMETRY") return BACKGROUND;
    static const std::array<const char*, 13> before{
        "SCAN_INPUT", "CHANNEL_SPLIT", "NORMALIZATION", "REGISTRATION", "PREWARP", "NORMALIZED_CACHE", "SAMPLING_GEOMETRY",
        "COMMON_OVERLAP", "SOURCE_QUALITY_MAPS", "GLOBAL_QUALITY", "FORWARD_DRIZZLE", "MULTIBAND", "STACKING"};
    return std::find(before.begin(), before.end(), phase) != before.end() ? static_cast<int>(STACKED) : -1;
}

struct LogView {
    bool tells = false;         ///< A picture's phase ended well at least once.
    bool settled = false;       ///< The last computation ended well.
    std::array<bool, STEPS> made{};
    std::array<bool, STEPS> superseded{}; ///< Made once, and begun again since the last good end.
    std::string stretch_output;
};

LogView read_log(const fs::path& run_dir) {
    LogView view;
    const auto log = find_run_event_file(run_dir);
    if (!log) return view;
    std::ifstream in(*log);
    std::string line;
    while (std::getline(in, line)) {
        // The log of a long run is mostly progress: only what begins and ends is read.
        if (line.find("phase_start") == std::string::npos && line.find("phase_end") == std::string::npos &&
            line.find("run_end") == std::string::npos) continue;
        const auto event = nlohmann::json::parse(line, nullptr, false);
        if (!event.is_object()) continue;
        const auto text = [&](const char* key) {
            const auto it = event.find(key);
            return it != event.end() && it->is_string() ? it->get<std::string>() : std::string();
        };
        const std::string type = text("type");
        if (type == "run_end") {
            const auto success = event.find("success");
            view.settled = success != event.end() && success->is_boolean() && success->get<bool>();
            if (view.settled) view.superseded.fill(false);
            continue;
        }
        const std::string phase = text("phase_name");
        const int from = superseded_from(phase);
        if (from < 0) continue;
        if (type == "phase_start") {
            view.settled = false;
            for (int step = from; step < STEPS; ++step) {
                auto& made = view.made[static_cast<size_t>(step)];
                if (made) view.superseded[static_cast<size_t>(step)] = true;
                made = false;
            }
        } else if (type == "phase_end" && text("status") == "ok") {
            // ASTROMETRY supersedes what follows it and leaves no picture; of the phases before it STACKING alone does.
            const int step = phase == "ASTROMETRY" ? -1 : from == STACKED && phase != "STACKING" ? -1 : from;
            if (step < 0) continue;
            view.made[static_cast<size_t>(step)] = true;
            view.superseded[static_cast<size_t>(step)] = false;
            view.tells = true;
            if (step == STRETCH) view.stretch_output = text("output_rgb");
        }
    }
    return view;
}

RunResult found(const fs::path& run_dir, std::string file, std::string source) {
    RunResult result;
    result.path = run_dir / fs::path(file);
    result.file = std::move(file);
    result.source = std::move(source);
    return result;
}

RunResult refused(std::string code, std::string message, std::vector<std::string> candidates = {}) {
    RunResult result;
    result.code = std::move(code);
    result.message = std::move(message);
    result.candidates = std::move(candidates);
    return result;
}

std::string checkpoint_output(const fs::path& run_dir) {
    std::ifstream in(run_dir / "artifacts" / "forward_drizzle_checkpoint.json");
    if (!in) return {};
    const auto checkpoint = nlohmann::json::parse(in, nullptr, false);
    if (!checkpoint.is_object()) return {};
    const auto output = checkpoint.find("final_output");
    if (output == checkpoint.end() || !output->is_object()) return {};
    const auto path = output->find("path");
    return path != output->end() && path->is_string() ? path->get<std::string>() : std::string();
}

/// Files in `outputs/` that may be a picture of the run: no masks, and nothing the editor wrote.
std::vector<std::string> other_pictures(const fs::path& run_dir) {
    std::vector<std::string> files;
    std::error_code ec;
    for (fs::directory_iterator it(run_dir / "outputs", ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if (!is_fits(it->path()) || name.rfind("live_edit", 0) == 0 || name.rfind("live_image_export_", 0) == 0) continue;
        if (name.find("mask") != std::string::npos || name.find("support") != std::string::npos) continue;
        if (auto file = inside_run(run_dir, it->path()); !file.empty()) files.push_back(file);
    }
    std::sort(files.begin(), files.end());
    return files;
}

} // namespace

ReplacementFile::ReplacementFile(fs::path target) : m_target(std::move(target)) {
    static std::atomic<unsigned long> count{0};
    std::error_code ec;
    fs::create_directories(m_target.parent_path(), ec);
    m_path = m_target.parent_path() /
        ("." + m_target.filename().string() + "." + std::to_string(process_id()) + "-" + std::to_string(++count) + ".part");
    fs::remove(m_path, ec);
}

ReplacementFile::~ReplacementFile() {
    std::error_code ec;
    if (!m_done) fs::remove(m_path, ec);
}

void ReplacementFile::commit() {
    std::error_code ec;
    fs::rename(m_path, m_target, ec);
    if (ec) throw std::runtime_error("Cannot replace " + m_target.filename().string() + ": " + ec.message());
    m_done = true;
}

void replace_file(const fs::path& target, const std::string& bytes) {
    ReplacementFile next(target);
    {
        std::ofstream out(next.path(), std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot create " + target.filename().string());
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (!out) throw std::runtime_error("Cannot write all of " + target.filename().string());
    }
    std::error_code ec;
    const auto size = fs::file_size(next.path(), ec);
    if (ec || size != bytes.size()) throw std::runtime_error("Cannot write all of " + target.filename().string());
    next.commit();
}

void write_verified_fits(const cv::Mat& img, const fs::path& path) {
    if (img.empty() || img.depth() != CV_32F || (img.channels() != 1 && img.channels() != 3))
        throw std::runtime_error("No float image to write");
    const int channels = img.channels();
    const int naxis = channels == 1 ? 2 : 3;
    std::array<long, 3> naxes{img.cols, img.rows, channels};
    const std::vector<float> pixels = fits_order(img);
    {
        FitsFile file;
        int status = 0;
        check(fits_create_diskfile(file.receive(), path.string().c_str(), &status), "Cannot create the FITS file");
        fits_create_img(file, FLOAT_IMG, naxis, naxes.data(), &status);
        double display_min = 0.0, display_max = 1.0;
        fits_update_key(file, TDOUBLE, "DATAMIN", &display_min, "Live editor display minimum", &status);
        fits_update_key(file, TDOUBLE, "DATAMAX", &display_max, "Live editor display maximum", &status);
        if (channels == 3) {
            char rgb[] = "RGB";
            fits_update_key(file, TSTRING, "CTYPE3", rgb, "Color channel", &status);
        }
        check(status, "Cannot write the FITS header");
        fits_write_img(file, TFLOAT, 1, static_cast<LONGLONG>(pixels.size()), const_cast<float*>(pixels.data()), &status);
        check(status, "Cannot write the FITS data");
        file.close("Cannot finish the FITS file");
    }
    compare_fits(path, pixels, naxes, naxis);
}

void replace_fits(const cv::Mat& img, const fs::path& target) {
    ReplacementFile next(target);
    write_verified_fits(img, next.path());
    next.commit();
}

RunResult find_run_result(const fs::path& run_dir) {
    const LogView log = read_log(run_dir);
    if (log.tells) {
        // A resume that didn't end well leaves pictures of two computations.
        std::vector<std::string> old;
        for (int step = 0; step < STEPS; ++step) {
            if (!log.superseded[static_cast<size_t>(step)]) continue;
            const std::string file = step == STRETCH ? named_file(run_dir, log.stretch_output.empty() ? step_files()[STRETCH].front()
                                                                                                     : log.stretch_output)
                                                     : canonical_file(run_dir, step);
            if (!file.empty()) old.push_back(file);
        }
        if (!log.settled && !old.empty()) {
            return refused("RESULT_AMBIGUOUS",
                           "The run was computed again and that did not finish: its pictures may be of two computations", old);
        }
        for (int step = STEPS - 1; step >= 0; --step) {
            if (!log.made[static_cast<size_t>(step)]) continue;
            if (step == STRETCH) {
                const std::string named = log.stretch_output.empty() ? step_files()[STRETCH].front() : log.stretch_output;
                const std::string file = named_file(run_dir, named);
                if (!file.empty()) return found(run_dir, file, "events");
                return refused("RESULT_MISSING", "The run's result is not in its directory: " + named, {named});
            }
            // A step may end well and leave no picture, as BGE does when it changes nothing.
            if (const std::string file = canonical_file(run_dir, step); !file.empty()) return found(run_dir, file, "events");
        }
    }
    // Where the log tells what was computed, a later step's file that is there all the same is an older one.
    if (!log.tells) {
        if (const std::string named = checkpoint_output(run_dir); !named.empty()) {
            if (const std::string file = named_file(run_dir, named); !file.empty()) return found(run_dir, file, "checkpoint");
            return refused("RESULT_MISSING", "The run's result is not in its directory: " + named, {named});
        }
        for (int step = STEPS - 1; step >= 0; --step) {
            if (const std::string file = canonical_file(run_dir, step); !file.empty()) return found(run_dir, file, "name");
        }
    }
    const auto others = other_pictures(run_dir);
    if (others.size() == 1) return found(run_dir, others.front(), "name");
    if (others.empty()) return refused("NO_FITS", "No FITS output found in run directory");
    return refused("RESULT_AMBIGUOUS", "The run does not say which of its FITS files is the result", others);
}

} // namespace tile_compile::pi
