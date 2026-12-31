// The files of the Live Editor: a write that fails leaves the old file whole and is told, and the run's result is the
// file the run itself names. The first part drives a backend, the second the writer with a full disk.
#include "backend_test_harness.hpp"
#include "services/pi/pi_live_image_files.hpp"

#include <csignal>
#include <fitsio.h>
#include <fstream>
#include <iostream>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

const std::string kLive = "/api/pi/live-image-chat";

/// `value`: the level of all pixels, by which a test tells one picture from another. Three planes unless it is a channel.
void picture(const fs::path& path, float value, int planes = 3) {
    fs::create_directories(path.parent_path());
    fs::remove(path);
    fitsfile* file = nullptr;
    int status = 0;
    long axes[3] = {16, 12, planes};
    fits_create_diskfile(&file, path.string().c_str(), &status);
    fits_create_img(file, FLOAT_IMG, planes == 1 ? 2 : 3, axes, &status);
    std::vector<float> pixels(static_cast<size_t>(16 * 12 * planes), value);
    fits_write_img(file, TFLOAT, 1, static_cast<LONGLONG>(pixels.size()), pixels.data(), &status);
    fits_close_file(file, &status);
    if (status) throw TestFailure("cannot make " + path.string());
}

float level(const fs::path& path) {
    fitsfile* file = nullptr;
    int status = 0;
    float value = -1.0f;
    fits_open_diskfile(&file, path.string().c_str(), READONLY, &status);
    fits_read_img(file, TFLOAT, 1, 1, nullptr, &value, nullptr, &status);
    if (file) fits_close_file(file, &status);
    if (status) throw TestFailure("cannot read " + path.string());
    return value;
}

std::string bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::string> names(const fs::path& dir) {
    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(dir)) found.push_back(entry.path().filename().string());
    std::sort(found.begin(), found.end());
    return found;
}

json phase(const std::string& type, const std::string& name, const json& more = json::object()) {
    json event = {{"type", type}, {"phase_name", name}, {"ts", "2030-01-05T20:00:00Z"}};
    event.update(more);
    return event;
}

/// The end of a run's computation from `first` on, each phase well.
void computed(std::vector<json>& events, const fs::path& dir, const std::string& first, bool stretched = true) {
    bool begun = false;
    for (const std::string name : {"STACKING", "ASTROMETRY", "BGE", "PCC", "HYPERMETRIC_STRETCH"}) {
        begun = begun || name == first;
        if (!begun || (name == "HYPERMETRIC_STRETCH" && !stretched)) continue;
        events.push_back(phase("phase_start", name));
        json end = {{"status", "ok"}};
        if (name == "HYPERMETRIC_STRETCH") end["output_rgb"] = (dir / "outputs/stacked_rgb_hms.fits").string();
        events.push_back(phase("phase_end", name, end));
    }
    events.push_back({{"type", "run_end"}, {"success", true}, {"ts", "2030-01-05T21:00:00Z"}});
}

void log_of(const fs::path& dir, const std::vector<json>& events) {
    fs::create_directories(dir / "logs");
    std::ofstream out(dir / "logs/run_events.jsonl", std::ios::trunc);
    for (const auto& event : events) out << event.dump() << "\n";
}

void all_pictures(const fs::path& dir) {
    picture(dir / "outputs/stacked_rgb.fits", 0.1f);
    picture(dir / "outputs/stacked_rgb_bge.fits", 0.2f);
    picture(dir / "outputs/stacked_rgb_pcc.fits", 0.3f);
    picture(dir / "outputs/stacked_rgb_hms.fits", 0.4f);
}

/// The folder of a run whose pictures nobody may write to, given back on the way out.
class Locked {
public:
    explicit Locked(fs::path dir) : m_dir(std::move(dir)) { chmod(m_dir.c_str(), 0555); }
    ~Locked() { chmod(m_dir.c_str(), 0755); }

private:
    fs::path m_dir;
};

json step(BackendHarness& harness, const std::string& session, double midtones) {
    return harness.post_json(kLive + "/reapply", {{"session_id", session}, {"origin", "dialog"},
        {"operations", json::array({{{"type", "brightness"}, {"params", {{"midtones", midtones}, {"shadows", 0}, {"highlights", 0}}}}})}});
}

long saved_steps(BackendHarness& harness, const std::string& run) {
    return static_cast<long>(harness.get_json(kLive + "/history?run_id=" + run)["operation_history"].size());
}

void test_failed_writes(BackendHarness& harness) {
    const fs::path dir = harness.fixture_root() / "runs/locked";
    std::vector<json> events{{{"type", "run_start"}, {"run_id", "locked"}, {"ts", "2030-01-05T19:00:00Z"}}};
    computed(events, dir, "STACKING");
    log_of(dir, events);
    all_pictures(dir);
    const auto created = harness.post_json(kLive + "/create", {{"run_id", "locked"}});
    expect_equal(created["_http_status"].get<long>(), 200L, "create: " + created.dump().substr(0, 300));
    const std::string session = created["session_id"];
    expect_true(step(harness, session, 0.2)["persisted"].get<bool>(), "a step is saved");
    const fs::path copy = dir / "outputs/live_edit.fits";
    const std::string before = bytes(copy);
    const auto listed = names(dir / "outputs");
    expect_equal(saved_steps(harness, "locked"), 1L, "its step is in the list");
    {
        Locked locked(dir / "outputs");
        const auto failed = step(harness, session, 0.3);
        expect_equal(failed["_http_status"].get<long>(), 200L, "the step itself is applied");
        expect_true(!failed["persisted"].get<bool>(), "a copy that could not be written is told: " + failed["persisted"].dump());
        expect_equal(failed["warnings"][0]["code"].get<std::string>(), std::string("LIVE_EDIT_WRITE_FAILED"), "with its code");
        expect_true(bytes(copy) == before, "the old copy is as it was");
        expect_equal(saved_steps(harness, "locked"), 1L, "and so is the list of steps, which belongs to it");
        const auto closed = harness.post_json(kLive + "/close", {{"session_id", session}});
        expect_equal(closed["_http_status"].get<long>(), 500L, "a session that is not saved is not closed");
        expect_equal(closed["code"].get<std::string>(), std::string("LIVE_EDIT_WRITE_FAILED"), "for that reason");
        const auto reset = harness.post_json(kLive + "/reset", {{"session_id", session}});
        expect_true(!reset["persisted"].get<bool>(), "a reset that is not saved is told");
        expect_true(bytes(copy) == before && saved_steps(harness, "locked") == 1, "and changed no file");
        for (const std::string format : {"fits", "png"}) {
            const auto exported = harness.post_json(kLive + "/export", {{"session_id", session}, {"format", format}});
            expect_equal(exported["_http_status"].get<long>(), 500L, "export to " + format + " fails");
            expect_equal(exported["code"].get<std::string>(), std::string("EXPORT_FAILED"), "with its code");
        }
    }
    expect_true(names(dir / "outputs") == listed, "nothing half written is left");
    expect_true(step(harness, session, 0.4)["persisted"].get<bool>(), "the next step is saved again");
    expect_true(bytes(copy) != before, "with its copy");
    expect_equal(saved_steps(harness, "locked"), 1L, "after the reset it is the only one");
    expect_equal(harness.post_json(kLive + "/close", {{"session_id", session}})["_http_status"].get<long>(), 200L, "close");

    // A copy an earlier version left half written: made anew from the steps, not a reason to refuse the editor.
    const std::string whole = bytes(copy);
    std::ofstream(copy, std::ios::binary | std::ios::trunc) << whole.substr(0, 3000);
    const auto again = harness.post_json(kLive + "/create", {{"run_id", "locked"}});
    expect_equal(again["_http_status"].get<long>(), 200L, "a damaged copy: " + again.dump().substr(0, 200));
    expect_equal(again["warnings"][0]["code"].get<std::string>(), std::string("LIVE_EDIT_REBUILT"), "is told");
    expect_true(bytes(copy) == whole, "and written as it was");
}

void test_presets(BackendHarness& harness) {
    const auto created = harness.post_json(kLive + "/create", {{"run_id", "locked"}});
    const std::string session = created["session_id"];
    const auto saved = harness.post_json(kLive + "/presets/save-as", {{"session_id", session}, {"name", "mine"}});
    expect_equal(saved["_http_status"].get<long>(), 200L, "preset: " + saved.dump());
    fs::path file;
    for (const auto& entry : fs::recursive_directory_iterator(harness.fixture_root().parent_path())) {
        if (entry.path().filename() == "mine.json") file = entry.path();
    }
    expect_true(!file.empty(), "the preset's file");
    const std::string before = bytes(file);
    Locked locked(file.parent_path());
    const auto failed = harness.post_json(kLive + "/presets/save", {{"session_id", session}, {"preset_id", "mine"}});
    expect_equal(failed["code"].get<std::string>(), std::string("SAVE_FAILED"), "a preset that is not written is told");
    expect_true(bytes(file) == before, "and stays as it was");
}

void test_choice(BackendHarness& harness) {
    const auto opened = [&](const std::string& run, const std::vector<json>& events, const std::function<void(const fs::path&)>& make) {
        const fs::path dir = harness.fixture_root() / "runs" / run;
        make(dir);
        std::vector<json> all{{{"type", "run_start"}, {"run_id", run}, {"ts", "2030-01-05T19:00:00Z"}}};
        all.insert(all.end(), events.begin(), events.end());
        log_of(dir, all);
        return harness.post_json(kLive + "/create", {{"run_id", run}});
    };
    const auto file = [](const json& answer) { return answer.value("result_file", answer.dump().substr(0, 300)); };
    const fs::path runs = harness.fixture_root() / "runs";

    // Without the stretch: the colour calibration's picture, never one of its channels.
    std::vector<json> events;
    computed(events, runs / "channels", "STACKING", false);
    const auto channels = opened("channels", events, [](const fs::path& dir) {
        all_pictures(dir);
        fs::remove(dir / "outputs/stacked_rgb_hms.fits");
        for (const char* one : {"pcc_R.fit", "pcc_G.fit", "pcc_B.fit"}) picture(dir / "outputs" / one, 0.9f, 1);
    });
    expect_equal(file(channels), std::string("outputs/stacked_rgb_pcc.fits"), "the picture, not a channel");
    expect_equal(channels["result_source"].get<std::string>(), std::string("events"), "as the log names it");
    expect_equal(harness.get_json(kLive + "/state?session_id=" + channels["session_id"].get<std::string>())["result_file"].get<std::string>(),
                 std::string("outputs/stacked_rgb_pcc.fits"), "the session tells it too");

    // Resumed without the stretch: its older picture is still there and no longer the result.
    events.clear();
    computed(events, runs / "resumed", "STACKING");
    computed(events, runs / "resumed", "PCC", false);
    expect_equal(file(opened("resumed", events, all_pictures)), std::string("outputs/stacked_rgb_pcc.fits"), "an older stretch is not taken");

    // Resumed and broken off: pictures of two computations.
    events.clear();
    computed(events, runs / "broken", "STACKING");
    events.push_back(phase("phase_start", "BGE"));
    events.push_back(phase("phase_end", "BGE", {{"status", "ok"}}));
    events.push_back(phase("phase_start", "PCC"));
    const auto broken = opened("broken", events, all_pictures);
    expect_equal(broken["_http_status"].get<long>(), 409L, "a resume that broke off is refused");
    expect_equal(broken["code"].get<std::string>(), std::string("RESULT_AMBIGUOUS"), "as ambiguous");
    expect_equal(static_cast<long>(broken["details"]["candidates"].size()), 2L, "with the pictures in doubt: " + broken.dump());

    // A name of its own, and a copy of a run whose log still names the original.
    events.clear();
    computed(events, runs / "elsewhere", "STACKING");
    events[events.size() - 2]["output_rgb"] = "/made-up/original/outputs/final.fits";
    const auto named = [](const fs::path& dir) { all_pictures(dir); picture(dir / "outputs/final.fits", 0.6f); };
    expect_equal(file(opened("named", events, named)), std::string("outputs/final.fits"), "the name the run gave it");
    const auto gone = opened("gone", events, all_pictures);
    expect_equal(gone["_http_status"].get<long>(), 404L, "a missing result");
    expect_equal(gone["code"].get<std::string>(), std::string("RESULT_MISSING"), "a result that isn't there is no reason to take another");

    // A run that says nothing: the pipeline's own names, and nothing between files that could each be meant.
    expect_equal(file(opened("silent", {}, all_pictures)), std::string("outputs/stacked_rgb_hms.fits"), "by its name");
    const auto unknown = opened("unknown", {}, [](const fs::path& dir) {
        for (const char* one : {"pcc_R.fit", "pcc_G.fit", "pcc_B.fit"}) picture(dir / "outputs" / one, 0.9f, 1);
    });
    expect_equal(unknown["code"].get<std::string>(), std::string("RESULT_AMBIGUOUS"), "three channels are no picture");
}

/// A disk that is full: the system refuses to let a file grow beyond some size.
void test_full_disk(const fs::path& dir) {
    const fs::path target = dir / "full[1].fits"; // a name cfitsio would read as more than a name
    const cv::Mat small(12, 16, CV_32FC3, cv::Scalar(0.1, 0.2, 0.3));
    tile_compile::pi::replace_fits(small, target);
    expect_true(level(target) == 0.3f, "red comes first");
    const std::string before = bytes(target);
    signal(SIGXFSZ, SIG_IGN);
    rlimit old{};
    getrlimit(RLIMIT_FSIZE, &old);
    rlimit tight = old;
    tight.rlim_cur = 40000;
    setrlimit(RLIMIT_FSIZE, &tight);
    std::string said;
    try {
        tile_compile::pi::replace_fits(cv::Mat(200, 200, CV_32FC3, cv::Scalar(0.5, 0.5, 0.5)), target);
    } catch (const std::runtime_error& e) {
        said = e.what();
    }
    std::string text;
    try {
        tile_compile::pi::replace_file(dir / "list.json", std::string(60000, 'x'));
    } catch (const std::runtime_error& e) {
        text = e.what();
    }
    setrlimit(RLIMIT_FSIZE, &old);
    expect_true(!said.empty() && !text.empty(), "a full disk is told: " + said + "; " + text);
    expect_true(bytes(target) == before, "the old file is whole");
    expect_true(names(dir) == std::vector<std::string>{"full[1].fits"}, "nothing else is left");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    if (geteuid() == 0) {
        std::cerr << "run as another user than root: root may write everywhere\n";
        return 77;
    }
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    int failures = 0;
    // Each by itself: one that fails says nothing of the next.
    const auto run = [&](const char* name, const std::function<void()>& test) {
        try {
            test();
            std::cout << "ok " << name << "\n";
        } catch (const std::exception& e) {
            std::cerr << "FAILED " << name << ": " << e.what() << "\n";
            ++failures;
        }
    };
    try {
        harness.start();
        run("failed writes", [&] { test_failed_writes(harness); });
        run("presets", [&] { test_presets(harness); });
        run("the run's result", [&] { test_choice(harness); });
        run("a full disk", [&] {
            const fs::path dir = harness.fixture_root() / "full";
            fs::create_directories(dir);
            test_full_disk(dir);
        });
        harness.stop();
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        harness.stop();
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
