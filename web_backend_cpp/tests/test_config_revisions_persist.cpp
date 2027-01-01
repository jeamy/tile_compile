// The versions of the shared config: kept over restarts, bounded, with ids that never come back, and with what someone
// else wrote into the file before the backend writes over it.
#include "backend_test_harness.hpp"

#include <cstdio>
#include <filesystem>
#include <set>

namespace fs = std::filesystem;
using nlohmann::json;

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    BackendHarness harness(argv[1], argv[2], argv[3], argv[4]);
    try {
        harness.start();
        const auto list = [&] { return harness.get_json("/api/config/revisions")["items"]; };
        const auto text_of = [&](const json& item) {
            return harness.get_json("/api/config/revisions/" + item["revision_id"].get<std::string>())
                .value("config", std::string());
        };
        const auto save = [&](const std::string& yaml) {
            const auto answer = harness.post_json("/api/config/save", {{"yaml", yaml}});
            expect_equal(answer["_http_status"].get<long>(), 200L, "save: " + answer.dump());
            return answer["revision_id"].get<std::string>();
        };
        const std::string original = slurp_file(harness.config_path());
        const std::string mono = "data:\n  color_mode: MONO\n";

        const std::string first = save(mono);
        expect_equal(static_cast<long>(list().size()), 2L, "the text found in the file is a version too: " + list().dump());
        expect_equal(list()[1]["source"].get<std::string>(), "found_on_disk", "and says where it is from");
        expect_equal(text_of(list()[1]), original, "with its text");
        expect_equal(save(mono), first, "the same text again is the same version");
        expect_equal(static_cast<long>(list().size()), 2L, "and adds none");

        // Someone else writes the file (an editor, git): kept before the backend writes over it.
        harness.make_file("config.yaml", "data:\n  color_mode: RGB\n");
        save(mono);
        expect_equal(static_cast<long>(list().size()), 4L, "theirs and ours: " + list().dump());
        expect_equal(text_of(list()[1]), "data:\n  color_mode: RGB\n", "theirs");

        const auto before = list();
        harness.restart();
        expect_true(list() == before, "the list is there after a restart: " + list().dump());
        expect_equal(text_of(before[3]), original, "its texts too");
        const std::string after = save("data:\n  color_mode: OSC\n");
        std::set<std::string> ids;
        for (const auto& item : before) ids.insert(item["revision_id"].get<std::string>());
        expect_true(!ids.count(after), "an id of before the restart is not given again: " + after);
        // Ids of earlier releases were cfg_<n> and may stand in runs' provenance: none of that form.
        expect_true(after.find('_', 4) != std::string::npos, "id form: " + after);

        for (int i = 0; i < 205; ++i) save("data:\n  color_mode: MONO\n# " + std::to_string(i) + "\n");
        expect_equal(static_cast<long>(list().size()), 200L, "bounded, the oldest fall away");
        expect_true(text_of(list()[0]).find("# 204") != std::string::npos, "the newest stays");

        const fs::path store = harness.runtime_dir() / "config_revisions.json";
        expect_true(fs::is_regular_file(store), "kept in the runtime folder");
        harness.halt();
        harness.make_file("runtime/config_revisions.json", "{\"revisions\": [ broken");
        harness.restart();
        expect_equal(static_cast<long>(list().size()), 0L, "a damaged file doesn't keep the backend from starting");
        bool aside = false;
        for (const auto& entry : fs::directory_iterator(harness.runtime_dir()))
            aside = aside || entry.path().filename().string().rfind("config_revisions.json.damaged-", 0) == 0;
        expect_true(aside, "and is put aside, not thrown away");
        save(mono);
    } catch (const std::exception& e) {
        harness.stop();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
