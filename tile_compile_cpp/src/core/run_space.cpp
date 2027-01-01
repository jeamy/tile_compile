#include "tile_compile/core/run_space.hpp"

#include <limits>

namespace fs = std::filesystem;

namespace tile_compile::core {

namespace {
constexpr uint64_t kMost = std::numeric_limits<uint64_t>::max();

uint64_t times(uint64_t a, uint64_t b) {
  return b != 0 && a > kMost / b ? kMost : a * b;
}
} // namespace

uint64_t total_file_bytes(const std::vector<fs::path> &paths) {
  uint64_t total = 0;
  for (const auto &p : paths) {
    std::error_code ec;
    const uint64_t size = fs::file_size(p, ec);
    if (ec) continue;
    if (size > kMost - total) return kMost;
    total += size;
  }
  return total;
}

uint64_t run_space_required_bytes(uint64_t frame_bytes) {
  return times(frame_bytes, 4);
}

uint64_t calibrated_frames_bytes(uint64_t frames, uint64_t width, uint64_t height) {
  return times(frames, times(times(width, height), sizeof(float)));
}

} // namespace tile_compile::core
