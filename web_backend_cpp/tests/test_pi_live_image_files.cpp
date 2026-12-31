// The files of the Live Editor: a write that fails leaves the old file whole and is told, and the run's result is the
// file the run itself names. The first part drives a backend, the second the writer with a full disk.
#include "backend_test_harness.hpp"
#include "services/pi/pi_live_image_files.hpp"

#include <csignal>
#include <fitsio.h>
#include <fstream>
#include <iostream>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <atomic>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

/// In the place of the C library's, for the writer tested here in this program: what it has the disk take in, in order.
static std::vector<std::string> g_synced;
static bool g_sync_fails = false;
extern "C" int fsync(int fd) {
    char path[4096] = {0};
    if (readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path, sizeof path - 1) > 0) g_synced.emplace_back(path);
    if (g_sync_fails) {
        errno = EIO;
        return -1;
    }
    return static_cast<int>(syscall(SYS_fsync, fd));
}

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
    const float pixel = level(copy);
    std::ofstream(copy, std::ios::binary | std::ios::trunc) << whole.substr(0, 3000);
    const auto again = harness.post_json(kLive + "/create", {{"run_id", "locked"}});
    expect_equal(again["_http_status"].get<long>(), 200L, "a damaged copy: " + again.dump().substr(0, 200));
    expect_equal(again["warnings"][0]["code"].get<std::string>(), std::string("LIVE_EDIT_REBUILT"), "is told");
    expect_equal(level(copy), pixel, "and has the picture it had");
}

/// A finished run with its pictures.
fs::path finished(BackendHarness& harness, const std::string& run) {
    const fs::path dir = harness.fixture_root() / "runs" / run;
    std::vector<json> events{{{"type", "run_start"}, {"run_id", run}, {"ts", "2030-01-05T19:00:00Z"}}};
    computed(events, dir, "STACKING");
    log_of(dir, events);
    all_pictures(dir);
    return dir;
}

json create(BackendHarness& harness, const std::string& run, const json& more = json::object()) {
    json body = {{"run_id", run}};
    body.update(more);
    return harness.post_json(kLive + "/create", body);
}

json choose(BackendHarness& harness, const std::string& run, const std::string& choice, const json& asked) {
    return create(harness, run, {{"choice", choice}, {"choice_token", asked["details"]["choice_token"]}});
}

json end(BackendHarness& harness, const json& opened, const json& more = json::object()) {
    json body = {{"session_id", opened["session_id"]}};
    body.update(more);
    return harness.post_json(kLive + "/close", body);
}

/// `opened` has to be refused with a question for `reason`.
void expect_asked(const json& opened, const std::string& reason, const std::string& what) {
    expect_equal(opened["_http_status"].get<long>(), 409L, what + ": " + opened.dump().substr(0, 300));
    expect_equal(opened["code"].get<std::string>(), std::string("LIVE_EDIT_CHOICE_REQUIRED"), what);
    expect_equal(opened["details"]["reason"].get<std::string>(), reason, what);
}

std::vector<std::string> kept_files(const fs::path& dir) {
    auto all = names(dir / "outputs");
    std::erase_if(all, [](const std::string& name) { return !name.ends_with(".old"); });
    return all;
}

fs::path list_of(BackendHarness& harness, const std::string& run) {
    for (const auto& entry : fs::recursive_directory_iterator(harness.fixture_root().parent_path())) {
        if (entry.path().parent_path().filename() == "live_image_chat" && entry.path().filename().string().rfind(run + "_", 0) == 0) return entry.path();
    }
    throw TestFailure("no list of steps for " + run);
}

/// The steps in the list are those that lead from the result to the picture in the copy: a new session of a second
/// run with the same result, given these steps, comes to the same picture.
void expect_fits_together(BackendHarness& harness, const std::string& run, const std::string& probe, const std::string& what) {
    const fs::path other = finished(harness, probe);
    const auto steps = harness.get_json(kLive + "/history?run_id=" + run)["operation_history"];
    const auto opened = create(harness, probe);
    if (!steps.empty()) harness.post_json(kLive + "/reapply", {{"session_id", opened["session_id"]}, {"operations", steps}});
    const float wanted = steps.empty() ? 0.4f : level(other / "outputs/live_edit.fits");
    expect_equal(level(harness.fixture_root() / "runs" / run / "outputs/live_edit.fits"), wanted, what + " (" + std::to_string(steps.size()) + " steps)");
    end(harness, opened);
}

void test_source(BackendHarness& harness) {
    const fs::path dir = finished(harness, "again");
    const fs::path copy = dir / "outputs/live_edit.fits", result = dir / "outputs/stacked_rgb_hms.fits";
    auto opened = create(harness, "again");
    step(harness, opened["session_id"], 0.2);
    const float edited = level(copy);
    end(harness, opened);
    opened = create(harness, "again");
    expect_equal(opened["_http_status"].get<long>(), 200L, "the same result is gone on with");
    expect_true(!opened.contains("warnings"), "without a word");

    // Computed again while it is open, and then opened anew.
    picture(result, 0.7f);
    const auto warned = step(harness, opened["session_id"], 0.1);
    expect_true(warned["warnings"].dump().find("LIVE_EDIT_SOURCE_CHANGED") != std::string::npos, "an open editor tells: " + warned["warnings"].dump());
    harness.post_json(kLive + "/undo", {{"session_id", opened["session_id"]}});
    end(harness, opened);
    const std::string before = bytes(copy);
    auto asked = create(harness, "again");
    expect_asked(asked, "source_changed", "another result is not taken for the old one's");
    expect_true(asked["details"]["can_keep"].get<bool>() && asked["details"]["can_rebuild"].get<bool>(), "both ways are open");
    expect_equal(static_cast<long>(asked["details"]["operations"].size()), 1L, "with the steps");
    expect_true(bytes(copy) == before, "and nothing is changed by asking");
    expect_asked(create(harness, "again", {{"choice", "rebuild"}, {"choice_token", "made-up"}}), "source_changed", "a choice for something else");
    opened = choose(harness, "again", "rebuild", asked);
    expect_equal(opened["_http_status"].get<long>(), 200L, "made anew: " + opened.dump().substr(0, 300));
    expect_true(opened["persisted"].get<bool>(), "and saved");
    expect_true(level(copy) > 0.7f, "from the new result");
    expect_equal(static_cast<long>(kept_files(dir).size()), 1L, "the old copy stays under another name");
    expect_equal(level(dir / "outputs" / kept_files(dir)[0]), edited, "as it was");
    end(harness, opened);
    expect_equal(create(harness, "again")["_http_status"].get<long>(), 200L, "asked once");

    // The older picture is gone on with: its steps are part of it, and a reset leads to the result of now.
    picture(result, 0.5f);
    asked = create(harness, "again");
    const float older = level(copy);
    opened = choose(harness, "again", "keep", asked);
    expect_true(opened["kept_copy"].get<bool>(), "told: " + opened.dump().substr(0, 300));
    expect_equal(level(copy), older, "the picture is the older one");
    expect_true(!opened["can_undo"].get<bool>(), "its steps can't be taken back one by one");
    step(harness, opened["session_id"], 0.1);
    const float further = level(copy);
    end(harness, opened);
    opened = create(harness, "again");
    expect_equal(opened["_http_status"].get<long>(), 200L, "not asked again while the result stays: " + opened.dump().substr(0, 300));
    expect_true(opened["kept_copy"].get<bool>() && level(copy) == further, "still the older one");
    expect_true(harness.post_json(kLive + "/undo", {{"session_id", opened["session_id"]}})["persisted"].get<bool>(), "undo");
    expect_equal(level(copy), older, "leads back to it");
    harness.post_json(kLive + "/reset", {{"session_id", opened["session_id"]}});
    expect_equal(level(copy), 0.5f, "a reset leads to the result");
    end(harness, opened);
    expect_true(!create(harness, "again")["kept_copy"].get<bool>(), "and to nothing else");

    // Begun afresh.
    picture(result, 0.6f);
    opened = choose(harness, "again", "fresh", create(harness, "again"));
    expect_equal(level(copy), 0.6f, "fresh from the result");
    expect_equal(saved_steps(harness, "again"), 0L, "without steps");

    // A copied run has other times and the same content.
    fs::last_write_time(result, fs::file_time_type::clock::now() - std::chrono::hours(5));
    end(harness, opened);
    expect_equal(create(harness, "again")["_http_status"].get<long>(), 200L, "the content counts, not the time");
}

void test_unknown_origin(BackendHarness& harness) {
    const fs::path dir = finished(harness, "old");
    // As versions before the mark left it.
    picture(dir / "outputs/live_edit.fits", 0.45f);
    const auto asked = create(harness, "old");
    expect_asked(asked, "unknown_origin", "a copy that doesn't say what it is of");
    expect_true(!asked["details"]["can_rebuild"].get<bool>(), "without steps there is nothing to make it of");
    expect_equal(level(dir / "outputs/live_edit.fits"), 0.45f, "it stays");
    const auto opened = choose(harness, "old", "keep", asked);
    expect_equal(opened["_http_status"].get<long>(), 200L, "gone on with");
    end(harness, opened);
    expect_equal(create(harness, "old")["_http_status"].get<long>(), 200L, "and known from then on");
}

void test_two_editors(BackendHarness& harness) {
    const fs::path dir = finished(harness, "shared");
    const auto first = create(harness, "shared"), second = create(harness, "shared");
    expect_true(step(harness, second["session_id"], 0.2)["persisted"].get<bool>(), "the second saves a step");
    const std::string copy = bytes(dir / "outputs/live_edit.fits");
    const auto refused = step(harness, first["session_id"], 0.3);
    expect_equal(refused["_http_status"].get<long>(), 409L, "the first is behind: " + refused.dump().substr(0, 200));
    expect_equal(refused["code"].get<std::string>(), std::string("LIVE_SESSION_OUTDATED"), "and told so");
    for (const std::string route : {"/undo", "/redo", "/reset", "/repeat"})
        expect_equal(harness.post_json(kLive + route, {{"session_id", first["session_id"]}})["_http_status"].get<long>(), 409L, route);
    const auto closed = end(harness, first);
    expect_true(closed["ok"].get<bool>() && closed["outdated"].get<bool>(), "it can be closed: " + closed.dump());
    expect_true(bytes(dir / "outputs/live_edit.fits") == copy, "the copy is the second's");
    expect_equal(saved_steps(harness, "shared"), 1L, "and so is the list");
    expect_fits_together(harness, "shared", "shared_probe", "after two editors");

    // Steps that could never be saved aren't dropped unasked.
    const auto third = create(harness, "shared");
    {
        Locked locked(dir / "outputs");
        step(harness, second["session_id"], 0.1);
    }
    step(harness, third["session_id"], 0.1);
    expect_equal(end(harness, second)["code"].get<std::string>(), std::string("LIVE_SESSION_OUTDATED"), "unsaved steps are told");
    expect_true(end(harness, second, {{"discard", true}})["ok"].get<bool>(), "and dropped when that is wanted");
    end(harness, third);
}

void test_at_once(BackendHarness& harness) {
    finished(harness, "crowd");
    const auto opened = create(harness, "crowd");
    for (int round = 0; round < 6; ++round) {
        std::vector<std::thread> people;
        for (int i = 0; i < 4; ++i)
            people.emplace_back([&, i] {
                try { step(harness, opened["session_id"], 0.01 * (i + 1)); } catch (const std::exception&) {}
            });
        for (auto& one : people) one.join();
        expect_fits_together(harness, "crowd", "crowd_probe" + std::to_string(round), "steps at once, round " + std::to_string(round));
    }
    end(harness, opened);
}

void test_interrupted(BackendHarness& harness) {
    const fs::path dir = finished(harness, "crash"), copy = dir / "outputs/live_edit.fits";
    auto opened = create(harness, "crash");
    step(harness, opened["session_id"], 0.2);
    const std::string one = bytes(copy);
    step(harness, opened["session_id"], 0.1);
    const float two = level(copy);
    const std::string later = bytes(copy);
    end(harness, opened);
    // The list was exchanged and the copy was not.
    std::ofstream(copy, std::ios::binary | std::ios::trunc) << one;
    // Left by a process that is gone, and by one that isn't.
    const pid_t gone = fork();
    if (gone == 0) _exit(0);
    waitpid(gone, nullptr, 0);
    const fs::path left = dir / "outputs" / (".live_edit.fits." + std::to_string(gone) + "-3.part");
    const fs::path in_use = dir / "outputs" / (".live_edit.fits." + std::to_string(getpid()) + "-3.part");
    const fs::path foreign = dir / "outputs" / (".someone." + std::to_string(gone) + "-3.part");
    for (const auto& file : {left, in_use, foreign}) std::ofstream(file) << "half";
    opened = create(harness, "crash");
    expect_equal(opened["warnings"][0]["code"].get<std::string>(), std::string("LIVE_EDIT_REBUILT"), "it shows: " + opened.dump().substr(0, 300));
    expect_equal(opened["warnings"][0]["reason"].get<std::string>(), std::string("interrupted"), "for what it is");
    expect_equal(level(copy), two, "and has the picture of all steps");
    expect_true(!fs::exists(left), "what a crash left is removed");
    expect_true(fs::exists(in_use) && fs::exists(foreign), "nothing else is");
    end(harness, opened);

    // A list from a backup: older than its copy. Which of them counts, nobody can tell.
    const fs::path list = list_of(harness, "crash");
    const std::string old_list = bytes(list);
    opened = create(harness, "crash");
    step(harness, opened["session_id"], 0.05);
    end(harness, opened);
    std::ofstream(list, std::ios::trunc) << old_list;
    expect_asked(create(harness, "crash"), "copy_and_steps_differ", "a copy ahead of its list");
}

void test_many_steps(BackendHarness& harness) {
    const fs::path dir = finished(harness, "many"), copy = dir / "outputs/live_edit.fits";
    auto opened = create(harness, "many");
    json steps = json::array();
    for (int i = 0; i < 101; ++i)
        steps.push_back({{"type", "brightness"}, {"params", {{"midtones", i % 2 ? -0.012 : 0.02}, {"shadows", 0}, {"highlights", 0}}}});
    harness.post_json(kLive + "/reapply", {{"session_id", opened["session_id"]}, {"operations", steps}});
    step(harness, opened["session_id"], 0.05);
    const float pixel = level(copy);
    end(harness, opened);
    expect_equal(saved_steps(harness, "many"), 102L, "all steps are saved");
    const std::string whole = bytes(copy);
    std::ofstream(copy, std::ios::binary | std::ios::trunc) << whole.substr(0, 3000);
    opened = create(harness, "many");
    expect_equal(level(copy), pixel, "made anew of all of them");
    expect_equal(static_cast<long>(kept_files(dir).size()), 1L, "the damaged copy is kept");
    expect_equal(static_cast<long>(fs::file_size(dir / "outputs" / kept_files(dir)[0])), 3000L, "as it was");
    harness.post_json(kLive + "/undo", {{"session_id", opened["session_id"]}});
    expect_equal(saved_steps(harness, "many"), 101L, "the last one is taken back");
    expect_true(level(copy) != pixel, "from the picture too");
    end(harness, opened);
}

fs::path g_meminfo;

/// A session whose last steps could not be saved is kept, told, and saved once that is possible.
void test_unsaved(BackendHarness& harness) {
    const fs::path dir = finished(harness, "unsaved");
    const auto first = create(harness, "unsaved");
    step(harness, first["session_id"], 0.2);
    std::vector<json> others;
    for (int i = 0; i < 6; ++i) {
        finished(harness, "beside" + std::to_string(i));
    }
    {
        Locked locked(dir / "outputs");
        step(harness, first["session_id"], 0.1);
        // More sessions than are kept otherwise.
        for (int i = 0; i < 6; ++i) others.push_back(create(harness, "beside" + std::to_string(i)));
        expect_equal(harness.get_json(kLive + "/state?session_id=" + first["session_id"].get<std::string>())["operation_count"].get<long>(), 2L,
                     "the unsaved session is still there");
        const auto again = create(harness, "unsaved");
        expect_equal(again["warnings"][0]["code"].get<std::string>(), std::string("LIVE_SESSION_UNSAVED"), "and told: " + again["warnings"].dump());
        expect_equal(again["warnings"][0]["session_id"].get<std::string>(), first["session_id"].get<std::string>(), "by its name");
        end(harness, again);
        // Short of memory: nothing more is opened beside it, and it stays.
        std::ofstream(g_meminfo) << "MemTotal: 1000 kB\nMemAvailable: 1 kB\n";
        const auto refused = create(harness, "beside0");
        expect_equal(refused["_http_status"].get<long>(), 503L, "too little memory is told: " + refused.dump().substr(0, 200));
        expect_equal(refused["code"].get<std::string>(), std::string("LIVE_EDIT_MEMORY"), "as that");
        expect_equal(refused["details"]["unsaved"][0]["steps"].get<long>(), 2L, "with what holds it");
    }
    // The next one to open anything has it saved, whatever memory there is.
    expect_equal(create(harness, "beside0")["_http_status"].get<long>(), 200L, "with room on the disk it goes on");
    expect_equal(saved_steps(harness, "unsaved"), 2L, "and the steps are saved");
    fs::remove(g_meminfo);
}

void test_old_copies(BackendHarness& harness) {
    const fs::path dir = finished(harness, "copies"), result = dir / "outputs/stacked_rgb_hms.fits";
    const auto send = [&](const std::string& file) { return harness.post_json(kLive + "/old-copies/delete", {{"run_id", "copies"}, {"file", file}}); };
    auto opened = create(harness, "copies");
    step(harness, opened["session_id"], 0.2);
    end(harness, opened);
    picture(result, 0.7f);
    end(harness, choose(harness, "copies", "fresh", create(harness, "copies")));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    picture(result, 0.6f);
    opened = choose(harness, "copies", "keep", create(harness, "copies"));
    const auto& copies = opened["old_copies"];
    expect_equal(static_cast<long>(copies.size()), 2L, "both are told: " + copies.dump());
    expect_true(copies[0]["bytes"].get<long>() > 2000 && !copies[0]["in_use"].get<bool>() && copies[1]["in_use"].get<bool>(), "with size and use");
    const std::string free = copies[0]["file"], used = copies[1]["file"];
    expect_equal(send(used)["code"].get<std::string>(), std::string("OLD_COPY_IN_USE"), "the one the steps are made on stays");
    end(harness, opened);
    expect_equal(send(used)["code"].get<std::string>(), std::string("OLD_COPY_IN_USE"), "also when no editor is open");
    for (const std::string& wrong : std::vector<std::string>{"outputs/live_edit.fits", "outputs/stacked_rgb_hms.fits", "../copies/" + free, "live_edit.fits.1.old"})
        expect_equal(send(wrong)["_http_status"].get<long>(), 404L, wrong + " is none");
    expect_true(send(free)["ok"].get<bool>(), "another one goes");
    expect_true(!fs::exists(dir / free) && fs::exists(dir / used) && fs::exists(result), "and nothing else");
    expect_equal(static_cast<long>(harness.get_json(kLive + "/old-copies?run_id=copies")["old_copies"].size()), 1L, "one is left");
}

/// The bytes are on the disk before the name is, and a disk that doesn't take them is told.
void test_sync(const fs::path& dir) {
    const fs::path target = dir / "list.json";
    tile_compile::pi::replace_file(target, "one");
    g_synced.clear();
    tile_compile::pi::replace_file(target, "two");
    expect_equal(static_cast<long>(g_synced.size()), 2L, "the file and its folder");
    expect_true(g_synced[0].ends_with(".part"), "the file under its first name: " + g_synced[0]);
    expect_equal(fs::path(g_synced[1]).filename().string(), dir.filename().string(), "then the folder");
    g_sync_fails = true;
    std::string said;
    try { tile_compile::pi::replace_file(target, "three"); } catch (const std::runtime_error& e) { said = e.what(); }
    g_sync_fails = false;
    expect_true(!said.empty() && bytes(target) == "two", "the old file stays: " + said);
    expect_true(names(dir) == std::vector<std::string>{"list.json"}, "and nothing else is left");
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
    // Not there: then the memory isn't known, and nothing is refused for it.
    g_meminfo = fs::temp_directory_path() / ("live_image_files_meminfo_" + std::to_string(getpid()));
    harness.set_env("TILE_COMPILE_MEMINFO_FILE", g_meminfo.string());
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
        run("another result", [&] { test_source(harness); });
        run("unknown origin", [&] { test_unknown_origin(harness); });
        run("two editors", [&] { test_two_editors(harness); });
        run("steps at once", [&] { test_at_once(harness); });
        run("interrupted", [&] { test_interrupted(harness); });
        run("many steps", [&] { test_many_steps(harness); });
        run("unsaved steps", [&] { test_unsaved(harness); });
        run("old copies", [&] { test_old_copies(harness); });
        run("the disk", [&] {
            const fs::path dir = harness.fixture_root() / "sync";
            fs::create_directories(dir);
            test_sync(dir);
        });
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
