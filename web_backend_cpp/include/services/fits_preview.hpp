#pragma once
// The picture of a FITS file as the web interface and the report show it.
#include <opencv2/core.hpp>

#include <filesystem>

namespace tile_compile::web {

/// 8 bit BGR, at most `max_edge` long. `same_tone`: brightness and contrast as in the usual size, whatever `max_edge`
/// is. `full` gets the size of the file's picture. Throws when the file can't be read.
cv::Mat render_fits_preview(const std::filesystem::path& path, int max_edge, bool same_tone = false, cv::Size* full = nullptr);

}  // namespace tile_compile::web
