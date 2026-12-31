// pcc-run answers with one JSON object on stdout; its log goes to stderr. The web backend parses stdout as a
// whole, so a single log line there costs the page the result.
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

// A catalog whose only chunk is far from the image: the search logs the chunk it misses.
void write_catalog_header(const fs::path &path) {
  std::string header(128, '\0');
  header.replace(0, 4, "test");
  header[48] = 3; // Gaia release
  header[49] = 8; // HEALPix level
  header[51] = 1; // chunked
  header[52] = 1; // chunk level
  std::ofstream(path, std::ios::binary) << header;
}

} // namespace

TEST_CASE("pcc-run keeps its log off stdout", "[cli][pcc]") {
  const fs::path dir = fs::temp_directory_path() / ("tc_cli_pcc_" + std::to_string(::getpid()));
  fs::create_directories(dir / "catalog");
  write_catalog_header(dir / "catalog" / "siril_cat1_healpix8_xpsamp_47.dat");
  std::ofstream(dir / "in.wcs") << "CRPIX1 = 50\nCRPIX2 = 50\nCRVAL1 = 45\nCRVAL2 = 60\n"
                                   "CD1_1 = -0.001\nCD1_2 = 0\nCD2_1 = 0\nCD2_2 = 0.001\n"
                                   "NAXIS1 = 100\nNAXIS2 = 100\n";
  const auto quoted = [](const fs::path &path) { return "'" + path.string() + "'"; };
  const std::string command = quoted(TILE_COMPILE_CLI_PATH) + " pcc-run " + quoted(dir / "in.fits") + " " +
                              quoted(dir / "out.fits") + " --wcs " + quoted(dir / "in.wcs") +
                              " --source siril --siril-catalog-dir " + quoted(dir / "catalog") + " > " +
                              quoted(dir / "stdout") + " 2> " + quoted(dir / "stderr");
  const int status = std::system(command.c_str());
  const std::string out = slurp(dir / "stdout");
  const std::string err = slurp(dir / "stderr");
  fs::remove_all(dir);

  INFO(out);
  REQUIRE(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == 1);
  const auto result = nlohmann::json::parse(out, nullptr, false);
  REQUIRE(result.is_object());
  CHECK(result["ok"] == false);
  CHECK(result["error"] == "No catalog stars found for requested PCC source");
  CHECK(err.find("[PCC] Chunk file not found") != std::string::npos);
}
#endif
