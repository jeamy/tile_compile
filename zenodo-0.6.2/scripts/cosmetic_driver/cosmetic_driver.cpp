// Runs the per-frame CFA cosmetic correction of v0.6.1 and of v0.6.2 (the library's) on one frame
// (tile_compile v0.6.2 Zenodo bundle). Input and outputs are raw little-endian float32, row-major.
// Usage: cosmetic_driver IN.f32 ROWS COLS SIGMA OUT_V061.f32 OUT_V062.f32
#include "tile_compile/image/processing.hpp"
#include "tile_compile/core/utils.hpp"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include "old_v061_cfa.inc"

using tile_compile::Matrix2Df;

static Matrix2Df read_f32(const char* p, int r, int c) {
  std::vector<float> v(static_cast<size_t>(r) * c);
  std::ifstream f(p, std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  Matrix2Df m(r, c);
  for (int y = 0; y < r; ++y)
    for (int x = 0; x < c; ++x) m(y, x) = v[static_cast<size_t>(y) * c + x];
  return m;
}

static void write_f32(const char* p, const Matrix2Df& m) {
  std::ofstream f(p, std::ios::binary);
  for (int y = 0; y < m.rows(); ++y)
    for (int x = 0; x < m.cols(); ++x) {
      const float v = m(y, x);
      f.write(reinterpret_cast<const char*>(&v), 4);
    }
}

int main(int argc, char** argv) {
  if (argc != 7) { std::cerr << "usage: cosmetic_driver IN ROWS COLS SIGMA OUT_V061 OUT_V062\n"; return 2; }
  const int r = std::atoi(argv[2]), c = std::atoi(argv[3]);
  const float sigma = static_cast<float>(std::atof(argv[4]));
  const Matrix2Df in = read_f32(argv[1], r, c);
  write_f32(argv[5], old_v061::cosmetic_correction_cfa(in, sigma, true, 0, 0));
  write_f32(argv[6], tile_compile::image::cosmetic_correction_cfa(in, sigma, true, 0, 0));
  return 0;
}
