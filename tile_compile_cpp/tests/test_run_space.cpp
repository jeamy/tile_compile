#include <catch2/catch_test_macros.hpp>

#include "tile_compile/core/run_space.hpp"

#include <filesystem>
#include <fstream>
#include <limits>

namespace fs = std::filesystem;
namespace core = tile_compile::core;

TEST_CASE("run_space: a run wants four times its frames, and no size wraps around") {
  const uint64_t most = std::numeric_limits<uint64_t>::max();
  CHECK(core::run_space_required_bytes(0) == 0);
  CHECK(core::run_space_required_bytes(10) == 40);
  CHECK(core::run_space_required_bytes(most / 2) == most);
  CHECK(core::calibrated_frames_bytes(3, 100, 50) == 3u * 100 * 50 * 4);
  CHECK(core::calibrated_frames_bytes(most, 100, 50) == most);

  const fs::path dir = fs::temp_directory_path() / "tile_compile_run_space_test";
  fs::create_directories(dir);
  std::ofstream(dir / "a.fit") << "12345";
  std::ofstream(dir / "empty.fit");
  CHECK(core::total_file_bytes({dir / "a.fit", dir / "empty.fit", dir / "gone.fit"}) == 5);
  fs::remove_all(dir);
}
