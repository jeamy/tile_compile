#pragma once

#include "tile_compile/core/atomic_output.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tile_compile::registration::detail {

class CoverageSpool {
  core::AtomicOutput spool{std::filesystem::temp_directory_path() /
                           "drizzle-quantile"};
  struct CloseFile {
    void operator()(FILE *f) const { std::fclose(f); }
  };
  std::unique_ptr<FILE, CloseFile> file{
      std::fopen(spool.path().string().c_str(), "w+b")};
  size_t count = 0;

public:
  CoverageSpool() {
    if (!file)
      throw std::runtime_error("COVERAGE_TEMP_IO: cannot create spool");
  }
  void add(float v) {
    if (!std::isfinite(v) || v < 0 ||
        std::fwrite(&v, sizeof(v), 1, file.get()) != 1)
      throw std::runtime_error(
          "COVERAGE_TEMP_IO: invalid value or write failure");
    ++count;
  }
  size_t size() const { return count; }

  void scan(const auto &visit) const {
    if (std::fseek(file.get(), 0, SEEK_SET))
      throw std::runtime_error("COVERAGE_TEMP_IO");
    std::array<uint32_t, 4096> buffer;
    for (size_t left = count; left;) {
      const size_t n = std::min(left, buffer.size());
      if (std::fread(buffer.data(), sizeof(uint32_t), n, file.get()) != n)
        throw std::runtime_error("COVERAGE_TEMP_IO");
      for (size_t i = 0; i < n; ++i)
        visit(buffer[i]);
      left -= n;
    }
  }
};

// The nonnegative n_eff floats sort by their unsigned bit patterns.
inline double coverage_p10(const std::deque<CoverageSpool> &bands) {
  size_t count = 0;
  for (const auto &band : bands)
    count += band.size();
  if (!count)
    return 0;
  const double rank = 0.1 * static_cast<double>(count - 1);
  const size_t lo = static_cast<size_t>(std::floor(rank));
  size_t lo_offset = lo, hi_offset = static_cast<size_t>(std::ceil(rank));

  std::vector<size_t> bins(1u << 16);
  auto bucket = [&](size_t &offset) -> uint32_t {
    for (uint32_t i = 0; i < bins.size(); ++i) {
      if (offset < bins[i])
        return i;
      offset -= bins[i];
    }
    throw std::logic_error("coverage quantile rank out of range");
  };
  for (const auto &band : bands)
    band.scan([&](uint32_t bits) { ++bins[bits >> 16]; });
  const uint32_t low = bucket(lo_offset), high = bucket(hi_offset);
  uint32_t a_bits, b_bits;
  if (low == high) {
    std::fill(bins.begin(), bins.end(), 0);
    for (const auto &band : bands)
      band.scan([&](uint32_t bits) {
        if ((bits >> 16) == low)
          ++bins[bits & 0xffff];
      });
    a_bits = (low << 16) | bucket(lo_offset);
    b_bits = (low << 16) | bucket(hi_offset);
  } else {
    // Adjacent ranks straddling buckets are their respective maximum/minimum.
    a_bits = 0;
    b_bits = UINT32_MAX;
    for (const auto &band : bands)
      band.scan([&](uint32_t bits) {
        if ((bits >> 16) == low)
          a_bits = std::max(a_bits, bits);
        else if ((bits >> 16) == high)
          b_bits = std::min(b_bits, bits);
      });
  }
  const double a = std::bit_cast<float>(a_bits), b = std::bit_cast<float>(b_bits);
  return a + (b - a) * (rank - lo);
}

} // namespace tile_compile::registration::detail
