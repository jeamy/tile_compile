#pragma once

#include "tile_compile/core/types.hpp"
#include <map>
#include <optional>
#include <string>

namespace tile_compile::io {

struct FitsHeader {
    std::map<std::string, std::string> string_values;
    std::map<std::string, double> numeric_values;
    std::map<std::string, int> int_values;
    std::map<std::string, bool> bool_values;
    
    std::optional<std::string> get_string(const std::string& key) const;
    std::optional<double> get_double(const std::string& key) const;
    std::optional<int> get_int(const std::string& key) const;
    
    void set(const std::string& key, const std::string& value);
    void set(const std::string& key, double value);
    void set(const std::string& key, int value);
    void set(const std::string& key, bool value);
};

bool is_fits_image_path(const fs::path& path);

FitsHeader read_fits_header(const fs::path& path);
Matrix2Df read_fits_pixels_float(const fs::path& path);
// Rows [row0, row0 + rows) of the first image plane (also tile-compressed
// .fit.fz), as a rows x width matrix; for memory-bounded stripe passes.
Matrix2Df read_fits_rows_float(const fs::path& path, int row0, int rows);
std::pair<Matrix2Df, FitsHeader> read_fits_float(const fs::path& path);

struct RGBImage {
    Matrix2Df R, G, B;
    FitsHeader header;
    int width = 0, height = 0;
};

RGBImage read_fits_rgb(const fs::path& path);

// Float FITS mask export with one row of scratch, atomically published.
// Atomic row-major plane export with only one conversion row of scratch.
void write_fits_float_rows(const fs::path& path, const std::vector<float>& values,
                           int rows, int cols, const FitsHeader& header);

void write_fits_mask_rows(const fs::path& path, const std::vector<uint8_t>& mask,
                          int rows, int cols, const FitsHeader& header);

void write_fits_float(const fs::path& path, const Matrix2Df& data, const FitsHeader& header);

void write_fits_rgb(const fs::path& path, const Matrix2Df& R, const Matrix2Df& G, const Matrix2Df& B, const FitsHeader& header);

void write_fits_rgb_u32(const fs::path& path, const Matrix2Df& R, const Matrix2Df& G, const Matrix2Df& B, const FitsHeader& header);

void update_fits_header_in_place(const fs::path& path, const FitsHeader& header);

BayerPattern detect_bayer_pattern(const FitsHeader& header);

ColorMode detect_color_mode(const FitsHeader& header, int naxis = 2);

std::tuple<int, int, int> get_fits_dimensions(const fs::path& path);

} // namespace tile_compile::io
