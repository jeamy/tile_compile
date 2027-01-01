#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tile_compile::core {

/// @brief The size of all files together; one that can't be read counts nothing.
uint64_t total_file_bytes(const std::vector<std::filesystem::path> &paths);

/// @brief The space a run wants free where it writes, for frames of `frame_bytes`.
/// @details The one place of this rule: the runner ends in SCAN_INPUT below it, and the backend tells it before a start.
/// With calibration the frames are the calibrated ones, which are written by then.
uint64_t run_space_required_bytes(uint64_t frame_bytes);

/// @brief The size of `frames` calibrated frames of `width` x `height` pixels, without their headers.
/// @details They are written as 32-bit floats (io::write_fits_float), whatever the lights are.
uint64_t calibrated_frames_bytes(uint64_t frames, uint64_t width, uint64_t height);

} // namespace tile_compile::core
