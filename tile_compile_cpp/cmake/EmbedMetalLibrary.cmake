# cmake -DINPUT=<x.metallib> -DOUTPUT=<header.hpp> -P EmbedMetalLibrary.cmake
file(READ "${INPUT}" _hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")
file(WRITE "${OUTPUT}"
"// Generated from the compiled Metal library. Do not edit.
#pragma once
#include <cstddef>
namespace tile_compile::reconstruction::generated {
inline constexpr unsigned char kMetalLibrary[] = {
${_bytes}};
inline constexpr std::size_t kMetalLibrarySize = sizeof(kMetalLibrary);
}  // namespace tile_compile::reconstruction::generated
")
