// save-config writes no file a run could read no setting from, and leaves the old one as it is.
#if __has_include(<catch2/catch_test_macros.hpp>) && !defined(_WIN32)
#include <catch2/catch_test_macros.hpp>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

std::string slurp(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

struct TempDir {
  fs::path path = fs::temp_directory_path() / ("tc_cli_save_" + std::to_string(::getpid()));
  TempDir() { fs::create_directories(path); }
  ~TempDir() { fs::remove_all(path); }
};

int cli(const std::string &args) {
  const int status = std::system(("'" + std::string(TILE_COMPILE_CLI_PATH) + "' " + args).c_str());
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

} // namespace

TEST_CASE("save-config refuses what is no config", "[cli][config]") {
  TempDir dir;
  const fs::path target = dir.path / "config.yaml";
  const fs::path input = dir.path / "input";
  const std::string old = "data:\n  color_mode: OSC\n";
  const auto save = [&](const std::string &text) {
    std::ofstream(target) << old;
    std::ofstream(input) << text;
    return cli("save-config '" + target.string() + "' --stdin < '" + input.string() + "' > /dev/null 2> '" +
               (dir.path / "why").string() + "'");
  };

  SECTION("the backend's whole answer with the defaults") {
    REQUIRE(cli("dump-default-config > '" + (dir.path / "defaults").string() + "'") == 0);
    const std::string answer = slurp(dir.path / "defaults");
    // JSON is YAML: this is what a page saves that takes the answer for the config.
    CHECK(save(answer) == 3);
    CHECK(slurp(target) == old);
    CHECK(slurp(dir.path / "why").find("'config'") != std::string::npos);
    // The config in it is one.
    CHECK(save(nlohmann::json::parse(answer)["yaml"].get<std::string>()) == 0);
    CHECK(slurp(target) != old);
  }
  SECTION("text that holds no setting") {
    for (const char *text : {"just a sentence", "- a\n- b\n", "ok: true\nyaml: 'x'\n", "a: [1,\n"}) {
      CAPTURE(text);
      CHECK(save(text) == 3);
      CHECK(slurp(target) == old);
    }
  }
  SECTION("an unfinished draft is saved as before") {
    for (const char *text : {"pcc:\n  k_max: no number\n", "{}\n", "# all defaults\n", "my_note: 1\nbge: {}\n"}) {
      CAPTURE(text);
      CHECK(save(text) == 0);
      CHECK(slurp(target) == text);
    }
  }
}
#endif
