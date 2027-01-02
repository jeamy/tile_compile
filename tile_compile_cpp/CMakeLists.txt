cmake_minimum_required(VERSION 3.16)
project(tile_compile VERSION 0.7.1 LANGUAGES CXX)

include(CheckIncludeFileCXX)

if(POLICY CMP0146)
    set(CMAKE_WARN_DEPRECATED OFF)
    cmake_policy(SET CMP0146 OLD)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# OpenCV_DIR is chosen in the OpenCV section below (after nvcc is known), so
# the OpenCV build whose CUDA major version matches the toolkit wins.
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/TileCompileOpenCV.cmake")

set(_tile_compile_cuda_hints)
if(DEFINED ENV{CUDA_NVCC_EXECUTABLE} AND NOT "$ENV{CUDA_NVCC_EXECUTABLE}" STREQUAL "")
    get_filename_component(_tile_compile_env_nvcc_dir "$ENV{CUDA_NVCC_EXECUTABLE}" DIRECTORY)
    if(_tile_compile_env_nvcc_dir)
        list(APPEND _tile_compile_cuda_hints "${_tile_compile_env_nvcc_dir}")
    endif()
endif()
foreach(_cuda_root "$ENV{CUDA_TOOLKIT_ROOT_DIR}" "$ENV{CUDA_HOME}" "$ENV{CUDA_PATH}"
                   "/usr/local/cuda" "/opt/cuda")
    if(_cuda_root)
        list(APPEND _tile_compile_cuda_hints "${_cuda_root}" "${_cuda_root}/bin")
    endif()
endforeach()
set(_tile_compile_preferred_nvcc "")
foreach(_cuda_hint ${_tile_compile_cuda_hints})
    if(_cuda_hint AND EXISTS "${_cuda_hint}/nvcc")
        set(_tile_compile_preferred_nvcc "${_cuda_hint}/nvcc")
        break()
    endif()
endforeach()
if((NOT DEFINED TILE_COMPILE_NVCC_EXECUTABLE OR
    "${TILE_COMPILE_NVCC_EXECUTABLE}" STREQUAL "") OR
   (DEFINED TILE_COMPILE_NVCC_EXECUTABLE_AUTO_LAST AND
    "${TILE_COMPILE_NVCC_EXECUTABLE}" STREQUAL "${TILE_COMPILE_NVCC_EXECUTABLE_AUTO_LAST}"))
    if(_tile_compile_preferred_nvcc)
        set(TILE_COMPILE_NVCC_EXECUTABLE "${_tile_compile_preferred_nvcc}"
            CACHE FILEPATH "Preferred nvcc executable for tile_compile" FORCE)
    else()
        find_program(TILE_COMPILE_NVCC_EXECUTABLE
                     NAMES nvcc
                     HINTS ${_tile_compile_cuda_hints})
    endif()
endif()
set(TILE_COMPILE_NVCC_EXECUTABLE_AUTO_LAST "${_tile_compile_preferred_nvcc}"
    CACHE INTERNAL "Last auto-detected preferred nvcc executable")
set(_tile_compile_cuda_auto_default OFF)
if(TILE_COMPILE_NVCC_EXECUTABLE)
    set(_tile_compile_cuda_auto_default ON)
endif()
set(_tile_compile_cuda_help
    "Enable experimental custom CUDA backend hooks (auto-defaults to ON when a CUDA compiler is available)")
if(NOT DEFINED TILE_COMPILE_ENABLE_CUDA)
    set(TILE_COMPILE_ENABLE_CUDA ${_tile_compile_cuda_auto_default}
        CACHE BOOL "${_tile_compile_cuda_help}")
elseif(DEFINED TILE_COMPILE_ENABLE_CUDA_AUTO_LAST AND
       "${TILE_COMPILE_ENABLE_CUDA}" STREQUAL "${TILE_COMPILE_ENABLE_CUDA_AUTO_LAST}")
    set(TILE_COMPILE_ENABLE_CUDA ${_tile_compile_cuda_auto_default}
        CACHE BOOL "${_tile_compile_cuda_help}" FORCE)
else()
    set_property(CACHE TILE_COMPILE_ENABLE_CUDA PROPERTY HELPSTRING
                 "${_tile_compile_cuda_help}")
endif()
set(TILE_COMPILE_ENABLE_CUDA_AUTO_LAST "${_tile_compile_cuda_auto_default}"
    CACHE INTERNAL "Last auto-detected CUDA default")
set(TILE_COMPILE_WITH_CUDA OFF)
if(TILE_COMPILE_ENABLE_CUDA)
    # Enable CUDA language and check for nvcc
    find_package(CUDAToolkit REQUIRED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Turing, Ampere; Ada (sm_89, CUDA >= 11.8) and consumer Blackwell
        # (sm_120, CUDA >= 12.8) get native SASS instead of a first-run PTX JIT.
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 11.8)
            list(APPEND CMAKE_CUDA_ARCHITECTURES 89)
        endif()
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
            list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
        endif()
    endif()
    # CUDA 13.x supports GCC up to 15. If the default host compiler is newer,
    # prefer an available g++-15 so the CUDA frontend can parse system headers.
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        if(EXISTS /usr/bin/g++-15)
            set(CMAKE_CUDA_HOST_COMPILER /usr/bin/g++-15 CACHE FILEPATH "CUDA host compiler" FORCE)
        else()
            set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")
        endif()
    endif()
    # Eigen's GPU Complex headers call constexpr __host__ std::complex operators
    # from __host__ __device__ code. Allow this explicitly to avoid warning #20015-D.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    # Hand the detected nvcc to enable_language(CUDA): nvcc need not be on
    # PATH (a toolkit upgrade leaves /usr/local/cuda pointing at the new one).
    if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND TILE_COMPILE_NVCC_EXECUTABLE)
        set(CMAKE_CUDA_COMPILER "${TILE_COMPILE_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler" FORCE)
    endif()
    enable_language(CUDA)

    if(TILE_COMPILE_NVCC_EXECUTABLE)
        set(TILE_COMPILE_WITH_CUDA ON)
    else()
        message(WARNING "TILE_COMPILE_ENABLE_CUDA=ON but nvcc was not found; custom CUDA backend hooks will be compiled out.")
    endif()
endif()

# Metal backend (docs/metal_backend_plan_2026-12-22_de.md). On by default only
# on Apple Silicon when the Metal shader compiler is actually installed (Xcode;
# the Command Line Tools alone do not ship it).
set(_tile_compile_metal_default OFF)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    execute_process(COMMAND xcrun --find metal
                    OUTPUT_VARIABLE _tile_compile_metal_path
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE _tile_compile_metal_result ERROR_QUIET)
    if(_tile_compile_metal_result EQUAL 0)
        set(_tile_compile_metal_default ON)
    else()
        message(STATUS "Metal shader compiler not found (set DEVELOPER_DIR to Xcode): Metal backend off")
    endif()
endif()
option(TILE_COMPILE_ENABLE_METAL "Build the Metal backend (Apple Silicon)"
       ${_tile_compile_metal_default})
set(TILE_COMPILE_WITH_METAL OFF)
if(TILE_COMPILE_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "TILE_COMPILE_ENABLE_METAL requires macOS")
    endif()
    execute_process(COMMAND xcrun --find metal
                    OUTPUT_VARIABLE TILE_COMPILE_METAL_COMPILER
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    enable_language(OBJCXX)
    set(TILE_COMPILE_WITH_METAL ON)
endif()

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
if(MSVC)
    set(CMAKE_CXX_FLAGS_DEBUG "/Od /W4 /MP")
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG /MP")
else()
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -Wpedantic")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

# Find dependencies
find_package(PkgConfig QUIET)
find_package(OpenMP)

# Eigen3 - try find_package first, fallback to pkg-config
find_package(Eigen3 QUIET)
if(NOT Eigen3_FOUND)
    if(PkgConfig_FOUND)
        pkg_check_modules(EIGEN3 REQUIRED eigen3)
        set(EIGEN3_INCLUDE_DIR ${EIGEN3_INCLUDE_DIRS})
    else()
        message(FATAL_ERROR "Eigen3 nicht gefunden und pkg-config ist nicht verfuegbar. Bitte Eigen3 installieren oder CMAKE_PREFIX_PATH entsprechend setzen.")
    endif()
endif()

# OpenCV
tile_compile_select_opencv_dir()
tile_compile_find_opencv(QUIET)
if(NOT OpenCV_FOUND AND WIN32)
    foreach(_opencv_prefix
        "C:/msys64/mingw64"
        "C:/msys64/ucrt64"
        "C:/msys64/clang64"
        "C:/tools/vcpkg/installed/x64-windows"
        "C:/tools/vcpkg/installed/x64-mingw-dynamic"
        "C:/tools/vcpkg/installed/x64-mingw-static"
    )
        if(EXISTS "${_opencv_prefix}/lib/cmake/opencv4/OpenCVConfig.cmake")
            set(OpenCV_DIR "${_opencv_prefix}/lib/cmake/opencv4")
            find_package(OpenCV QUIET)
            if(OpenCV_FOUND)
                break()
            endif()
        endif()
    endforeach()
endif()

if(NOT OpenCV_FOUND)
    if(PkgConfig_FOUND)
        pkg_check_modules(OPENCV4 QUIET opencv4)
    else()
        set(OPENCV4_FOUND FALSE)
    endif()

    if(OPENCV4_FOUND)
        set(OpenCV_INCLUDE_DIRS ${OPENCV4_INCLUDE_DIRS})
        set(OpenCV_LIBS ${OPENCV4_LIBRARIES})
        set(OpenCV_VERSION ${OPENCV4_VERSION})
    else()
        if(PkgConfig_FOUND)
            pkg_check_modules(OPENCV QUIET opencv)
        else()
            set(OPENCV_FOUND FALSE)
        endif()

        if(OPENCV_FOUND)
            set(OpenCV_INCLUDE_DIRS ${OPENCV_INCLUDE_DIRS})
            set(OpenCV_LIBS ${OPENCV_LIBRARIES})
            set(OpenCV_VERSION ${OPENCV_VERSION})
        else()
            # Fallback for non-pkg-config setups (e.g. custom installs)
            find_path(OPENCV_INCLUDE_DIR opencv2/opencv.hpp
                PATHS
                    /opt/local /usr/local /opt/homebrew
                    C:/msys64/mingw64 C:/msys64/ucrt64 C:/msys64/clang64
                    C:/tools/vcpkg/installed/x64-windows
                    C:/tools/vcpkg/installed/x64-mingw-dynamic
                    C:/tools/vcpkg/installed/x64-mingw-static
                PATH_SUFFIXES include/opencv4 include
            )
            find_library(OPENCV_CORE_LIBRARY NAMES opencv_core opencv4_core
                PATHS
                    /opt/local/lib /usr/local/lib /opt/homebrew/lib
                    C:/msys64/mingw64/lib C:/msys64/ucrt64/lib C:/msys64/clang64/lib
                    C:/tools/vcpkg/installed/x64-windows/lib
                    C:/tools/vcpkg/installed/x64-mingw-dynamic/lib
                    C:/tools/vcpkg/installed/x64-mingw-static/lib
            )
            find_library(OPENCV_IMGPROC_LIBRARY NAMES opencv_imgproc opencv4_imgproc
                PATHS
                    /opt/local/lib /usr/local/lib /opt/homebrew/lib
                    C:/msys64/mingw64/lib C:/msys64/ucrt64/lib C:/msys64/clang64/lib
                    C:/tools/vcpkg/installed/x64-windows/lib
                    C:/tools/vcpkg/installed/x64-mingw-dynamic/lib
                    C:/tools/vcpkg/installed/x64-mingw-static/lib
            )
            find_library(OPENCV_IMGCODECS_LIBRARY NAMES opencv_imgcodecs opencv4_imgcodecs
                PATHS
                    /opt/local/lib /usr/local/lib /opt/homebrew/lib
                    C:/msys64/mingw64/lib C:/msys64/ucrt64/lib C:/msys64/clang64/lib
                    C:/tools/vcpkg/installed/x64-windows/lib
                    C:/tools/vcpkg/installed/x64-mingw-dynamic/lib
                    C:/tools/vcpkg/installed/x64-mingw-static/lib
            )
            find_library(OPENCV_VIDEOIO_LIBRARY NAMES opencv_videoio opencv4_videoio
                PATHS
                    /opt/local/lib /usr/local/lib /opt/homebrew/lib
                    C:/msys64/mingw64/lib C:/msys64/ucrt64/lib C:/msys64/clang64/lib
                    C:/tools/vcpkg/installed/x64-windows/lib
                    C:/tools/vcpkg/installed/x64-mingw-dynamic/lib
                    C:/tools/vcpkg/installed/x64-mingw-static/lib
            )

            if(OPENCV_INCLUDE_DIR AND OPENCV_CORE_LIBRARY)
                set(OpenCV_INCLUDE_DIRS ${OPENCV_INCLUDE_DIR})
                set(OpenCV_LIBS ${OPENCV_CORE_LIBRARY})
                if(OPENCV_IMGPROC_LIBRARY)
                    list(APPEND OpenCV_LIBS ${OPENCV_IMGPROC_LIBRARY})
                endif()
                if(OPENCV_IMGCODECS_LIBRARY)
                    list(APPEND OpenCV_LIBS ${OPENCV_IMGCODECS_LIBRARY})
                endif()
                if(OPENCV_VIDEOIO_LIBRARY)
                    list(APPEND OpenCV_LIBS ${OPENCV_VIDEOIO_LIBRARY})
                endif()
                set(OpenCV_VERSION "manual")
            else()
                message(FATAL_ERROR "OpenCV nicht gefunden. Setze OpenCV_DIR oder CMAKE_PREFIX_PATH auf die OpenCV-Installation (oder installiere OpenCV inkl. Dev-Dateien).")
            endif()
        endif()
    endif()
endif()

find_path(CFITSIO_INCLUDE_DIR fitsio.h)
find_library(CFITSIO_LIBRARY NAMES cfitsio)
if(CFITSIO_INCLUDE_DIR AND CFITSIO_LIBRARY)
    set(CFITSIO_INCLUDE_DIRS ${CFITSIO_INCLUDE_DIR})
    set(CFITSIO_LIBRARIES ${CFITSIO_LIBRARY})
else()
    if(PkgConfig_FOUND)
        pkg_check_modules(CFITSIO QUIET cfitsio)
    endif()
    
    if(NOT CFITSIO_FOUND)
        # Manual fallback for MSYS2/MinGW installations
        set(_cfitsio_search_paths
            "C:/msys64/mingw64"
            "C:/msys64/ucrt64"
            "C:/msys64/clang64"
            "/usr/local"
            "/usr"
        )
        foreach(_prefix ${_cfitsio_search_paths})
            if(EXISTS "${_prefix}/include/fitsio.h")
                find_path(CFITSIO_INCLUDE_DIR fitsio.h PATHS "${_prefix}/include" NO_DEFAULT_PATH)
                find_library(CFITSIO_LIBRARY NAMES cfitsio PATHS "${_prefix}/lib" NO_DEFAULT_PATH)
                if(CFITSIO_INCLUDE_DIR AND CFITSIO_LIBRARY)
                    set(CFITSIO_INCLUDE_DIRS ${CFITSIO_INCLUDE_DIR})
                    set(CFITSIO_LIBRARIES ${CFITSIO_LIBRARY})
                    set(CFITSIO_FOUND TRUE)
                    break()
                endif()
            endif()
        endforeach()
        
        if(NOT CFITSIO_FOUND)
            message(FATAL_ERROR "CFITSIO nicht gefunden. Bitte CFITSIO installieren oder CMAKE_PREFIX_PATH setzen.")
        endif()
    endif()
endif()

find_package(yaml-cpp QUIET)
if(yaml-cpp_FOUND)
    # Nicht yaml-cpp::yaml-cpp verwenden - kann defekt sein in Ubuntu 20.04
    # Stattdessen direkt die Bibliothek verlinken
    if(TARGET yaml-cpp::yaml-cpp)
        get_target_property(_yaml_location yaml-cpp::yaml-cpp LOCATION)
        if(_yaml_location)
            set(YAML_CPP_LIBRARIES ${_yaml_location})
        else()
            set(YAML_CPP_LIBRARIES "yaml-cpp")
        endif()
    else()
        set(YAML_CPP_LIBRARIES "yaml-cpp")
    endif()
else()
    if(PkgConfig_FOUND)
        pkg_check_modules(YAML_CPP QUIET yaml-cpp)
    endif()
    
    if(NOT YAML_CPP_FOUND)
        # Manual fallback for MSYS2/MinGW installations
        set(_yamlcpp_search_paths
            "C:/msys64/mingw64"
            "C:/msys64/ucrt64"
            "C:/msys64/clang64"
            "/usr/local"
            "/usr"
        )
        foreach(_prefix ${_yamlcpp_search_paths})
            if(EXISTS "${_prefix}/include/yaml-cpp/yaml.h")
                find_path(YAML_CPP_INCLUDE_DIR yaml-cpp/yaml.h PATHS "${_prefix}/include" NO_DEFAULT_PATH)
                find_library(YAML_CPP_LIBRARY NAMES yaml-cpp PATHS "${_prefix}/lib" NO_DEFAULT_PATH)
                if(YAML_CPP_INCLUDE_DIR AND YAML_CPP_LIBRARY)
                    set(YAML_CPP_INCLUDE_DIRS ${YAML_CPP_INCLUDE_DIR})
                    set(YAML_CPP_LIBRARIES ${YAML_CPP_LIBRARY})
                    set(YAML_CPP_FOUND TRUE)
                    break()
                endif()
            endif()
        endforeach()
        
        if(NOT YAML_CPP_FOUND)
            message(FATAL_ERROR "yaml-cpp nicht gefunden. Bitte yaml-cpp installieren oder CMAKE_PREFIX_PATH setzen.")
        endif()
    endif()
endif()

# nlohmann/json - try find_package first, fallback to pkg-config
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
    if(PkgConfig_FOUND)
        pkg_check_modules(NLOHMANN_JSON QUIET nlohmann_json)
    endif()
    
    if(NOT NLOHMANN_JSON_FOUND)
        find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp)
        if(NLOHMANN_JSON_INCLUDE_DIR)
            set(NLOHMANN_JSON_INCLUDE_DIRS ${NLOHMANN_JSON_INCLUDE_DIR})
            set(NLOHMANN_JSON_FOUND TRUE)
        else()
            # Manual fallback for MSYS2/MinGW installations
            set(_nlohmann_search_paths
                "C:/msys64/mingw64"
                "C:/msys64/ucrt64"
                "C:/msys64/clang64"
                "/usr/local"
                "/usr"
            )
            foreach(_prefix ${_nlohmann_search_paths})
                if(EXISTS "${_prefix}/include/nlohmann/json.hpp")
                    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp PATHS "${_prefix}/include" NO_DEFAULT_PATH)
                    if(NLOHMANN_JSON_INCLUDE_DIR)
                        set(NLOHMANN_JSON_INCLUDE_DIRS ${NLOHMANN_JSON_INCLUDE_DIR})
                        set(NLOHMANN_JSON_FOUND TRUE)
                        break()
                    endif()
                endif()
            endforeach()
            
            if(NOT NLOHMANN_JSON_FOUND)
                message(FATAL_ERROR "nlohmann-json nicht gefunden. Bitte nlohmann-json installieren oder CMAKE_PREFIX_PATH setzen.")
            endif()
        endif()
    endif()
endif()

# OpenSSL for SHA256
find_package(OpenSSL QUIET)
if(NOT OpenSSL_FOUND)
    # Manual fallback for MSYS2/MinGW installations
    set(_openssl_search_paths
        "C:/msys64/mingw64"
        "C:/msys64/ucrt64"
        "C:/msys64/clang64"
        "/usr/local"
        "/usr"
    )
    foreach(_prefix ${_openssl_search_paths})
        if(EXISTS "${_prefix}/include/openssl/ssl.h")
            find_path(OPENSSL_INCLUDE_DIR openssl/ssl.h PATHS "${_prefix}/include" NO_DEFAULT_PATH)
            find_library(OPENSSL_CRYPTO_LIBRARY NAMES crypto libcrypto PATHS "${_prefix}/lib" NO_DEFAULT_PATH)
            find_library(OPENSSL_SSL_LIBRARY NAMES ssl libssl PATHS "${_prefix}/lib" NO_DEFAULT_PATH)
            if(OPENSSL_INCLUDE_DIR AND OPENSSL_CRYPTO_LIBRARY AND OPENSSL_SSL_LIBRARY)
                set(OPENSSL_FOUND TRUE)
                set(OPENSSL_INCLUDE_DIRS ${OPENSSL_INCLUDE_DIR})
                set(OPENSSL_LIBRARIES ${OPENSSL_SSL_LIBRARY} ${OPENSSL_CRYPTO_LIBRARY})
                break()
            endif()
        endif()
    endforeach()
    
    if(NOT OPENSSL_FOUND)
        message(FATAL_ERROR "OpenSSL nicht gefunden. Bitte OpenSSL installieren oder CMAKE_PREFIX_PATH setzen.")
    endif()
endif()

find_package(CURL REQUIRED)

# Optional: spdlog for logging
find_package(spdlog QUIET)

# Optional: CLI11 for argument parsing
find_package(CLI11 QUIET)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${CFITSIO_INCLUDE_DIRS}
    ${YAML_CPP_INCLUDE_DIRS}
)

if(NLOHMANN_JSON_FOUND)
    include_directories(${NLOHMANN_JSON_INCLUDE_DIRS})
endif()

# Library sources
set(LIB_SOURCES
    src/core/utils.cpp
    src/core/run_space.cpp
    src/core/resume_entries.cpp
    src/core/events.cpp
    src/core/acceleration.cpp
    src/core/cfa_warp.cpp
    src/io/fits_io.cpp
    src/io/config.cpp
    src/io/config_path_check.cpp
    src/io/legacy_config_migration.cpp
    src/image/processing.cpp
    src/image/static_defect_map.cpp
    src/image/sensor_pattern.cpp
    src/image/dark_scale.cpp
    src/image/star_profile.cpp
    src/image/cfa_processing.cpp
    src/image/normalization.cpp
    src/image/ensemble_photometry.cpp
    src/image/background_extraction.cpp
    src/image/autobge.cpp
    src/image/hypermetric_stretch.cpp
    src/image/color_cast_correction.cpp
    src/registration/registration.cpp
    src/registration/global_registration.cpp
    src/registration/astrometric_rescue.cpp
    src/registration/registration_sampling_plan.cpp
    src/registration/sampling_geometry.cpp
    src/registration/warp_prediction_gate.cpp
    src/reconstruction/forward_drizzle.cpp
    src/reconstruction/forward_drizzle_contrib_list.cpp
    src/reconstruction/forward_drizzle_v2.cpp
    src/reconstruction/forward_drizzle_v2_store.cpp
    src/reconstruction/forward_drizzle_v2_cpu.cpp
    src/reconstruction/forward_drizzle_v2_driver.cpp
    src/reconstruction/forward_drizzle_v2_production.cpp
    src/reconstruction/drizzle_geometry_stats.cpp
    src/reconstruction/drizzle_geometry_cache.cpp
    src/reconstruction/source_quality_proxy.cpp
    src/reconstruction/source_quality_maps.cpp
    src/reconstruction/source_quality_map_cache.cpp
    src/reconstruction/atrous_decomposition.cpp
    src/reconstruction/multiband_fusion.cpp
    src/reconstruction/adaptive_alpha.cpp
    src/reconstruction/alpha_guard.cpp
    src/reconstruction/alpha_confidence.cpp
    src/reconstruction/multiband_validation.cpp
    src/reconstruction/post_run_star_shape.cpp
    src/reconstruction/global_quality.cpp
    src/reconstruction/quality_frame_weight_plan.cpp
    src/reconstruction/source_quality_artifact.cpp
    src/reconstruction/normalized_source_cache.cpp
    src/reconstruction/forward_drizzle_cuda.cpp
    src/reconstruction/forward_drizzle_metal.cpp
    src/reconstruction/output_scale.cpp
    src/metrics/metrics.cpp
    src/metrics/tile_metrics.cpp
    src/metrics/linearity.cpp
    src/metrics/source_quality_map.cpp
    src/metrics/psf_fit.cpp
    src/metrics/robust_stats.cpp
    src/reconstruction/stack_validation.cpp
    src/reconstruction/chroma_denoise.cpp
    src/reconstruction/luma_denoise.cpp
    src/reconstruction/denoise_common.cpp
    src/image/masked_blur.cpp
    src/image/support_maps.cpp
    src/pipeline/adaptive_tile_grid.cpp
    src/preprocessing/contract.cpp
    src/astrometry/wcs.cpp
    src/astrometry/astap_paths.cpp
    src/astrometry/gaia_catalog.cpp
    src/astrometry/pcc_white_level.cpp
    src/astrometry/photometric_color_cal.cpp
    src/astrometry/annotation.cpp
)

if(TILE_COMPILE_WITH_CUDA)
    list(APPEND LIB_SOURCES
        src/reconstruction/forward_drizzle_cuda_device.cu)
endif()

if(TILE_COMPILE_WITH_METAL)
    list(APPEND LIB_SOURCES
        src/reconstruction/forward_drizzle_metal_device.mm
        src/reconstruction/forward_drizzle_metal_kernel.mm)
    set_source_files_properties(
        src/reconstruction/forward_drizzle_metal_device.mm
        src/reconstruction/forward_drizzle_metal_kernel.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-ffp-contract=off")
endif()

# Plan 19.6 numerical contract --- LOAD-BEARING FOR CORRECTNESS, NOT AN
# OPTIMISATION KNOB. The CFA-forward-drizzle reference path has an EXPLICITLY
# fixed FP-contraction policy so the CPU reference and the CUDA path agree
# BIT-FOR-BIT on the geometry that feeds discrete (clip / veto / mask)
# decisions. CPU: -ffp-contract=off (GCC/Clang default at -O2/-O3 is "fast",
# which fuses a*b+c and breaks CPU<->CUDA bit-exactness). CUDA: --fmad=false.
#
# Any NEW translation unit on this path --- a new src/reconstruction/forward_*
# file, OR a test that re-implements a reference computation inline --- MUST be
# added to the list below, or bit-exactness silently regresses with no failing
# test until a parity case happens to exercise the drifted code.
# The parity gate: tests/test_forward_drizzle.cpp [cuda-parity].
if(NOT MSVC)
    set_source_files_properties(
        src/reconstruction/forward_drizzle.cpp
        # The canonical record-sort/reduce oracle for the v2 gather; shares the
        # FP-contraction contract with the path it validates.
        src/reconstruction/forward_drizzle_contrib_list.cpp
        src/reconstruction/forward_drizzle_v2.cpp
        src/reconstruction/forward_drizzle_v2_cpu.cpp
        # Gate-10 production wiring: sigma2 gradients and transforms feed the
        # kernel's clip/confidence decisions, so it shares the FP-contraction
        # contract with the reference path.
        src/reconstruction/forward_drizzle_v2_production.cpp
        src/reconstruction/forward_drizzle_cuda.cpp
        # P0 geometry instrumentation: integer counters + diagnostic timers
        # only, but it lives on the forward-drizzle path, so pin it identically.
        src/reconstruction/drizzle_geometry_stats.cpp
        # P1/P2 geometry cache: replays the exact leaf-bbox clamp + cell loop
        # the enumerator uses, so it MUST share the FP-contraction contract.
        src/reconstruction/drizzle_geometry_cache.cpp
        # The v2 alpha factors (weighted Hazen percentiles, smoothsteps) have
        # a device twin in d_reduce_profiles; same contract.
        src/reconstruction/alpha_confidence.cpp
        # The parity tests re-implement the CPU reference inline; they must be
        # pinned identically to the path they validate.
        tests/test_forward_drizzle.cpp
        tests/test_forward_drizzle_v2.cpp
        tests/test_forward_drizzle_metal.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(TILE_COMPILE_WITH_CUDA)
    # -lineinfo has no codegen effect; it only makes nsys / compute-sanitizer
    # attribution usable on Release builds (never combined with Debug's -G).
    set_source_files_properties(
        src/reconstruction/forward_drizzle_cuda_device.cu
        # Test-only clip parity harness (compiled into `tests`); shares the
        # clip code with the production TU through forward_drizzle_cuda_clip.cuh.
        tests/support/forward_drizzle_cuda_harness.cu
        PROPERTIES COMPILE_OPTIONS
            "--fmad=false;$<$<CONFIG:Release>:-lineinfo>")
endif()

# Main library
add_library(tile_compile_lib STATIC ${LIB_SOURCES})

# get_schema_json() returns tile_compile.schema.json embedded as bytes (a byte
# array has no string-literal length limit). Editing the schema reconfigures.
set(TC_SCHEMA_JSON ${CMAKE_SOURCE_DIR}/tile_compile.schema.json)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${TC_SCHEMA_JSON})
file(READ ${TC_SCHEMA_JSON} TC_SCHEMA_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," TC_SCHEMA_BYTES "${TC_SCHEMA_HEX}")
string(REGEX REPLACE "(0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],0x[0-9a-f][0-9a-f],)" "\\1\n" TC_SCHEMA_BYTES "${TC_SCHEMA_BYTES}")
set(TC_SCHEMA_HEADER ${CMAKE_BINARY_DIR}/generated/tile_compile/generated/schema_json.hpp)
file(WRITE ${TC_SCHEMA_HEADER}.tmp
"// Generated by CMake from tile_compile.schema.json. Do not edit.
#pragma once
#include <cstddef>
namespace tile_compile::config::generated {
inline constexpr unsigned char kSchemaJson[] = {
${TC_SCHEMA_BYTES}0x00};
inline constexpr std::size_t kSchemaJsonSize = sizeof(kSchemaJson) - 1;
}  // namespace tile_compile::config::generated
")
configure_file(${TC_SCHEMA_HEADER}.tmp ${TC_SCHEMA_HEADER} COPYONLY)
target_include_directories(tile_compile_lib PRIVATE ${CMAKE_BINARY_DIR}/generated)

target_compile_definitions(tile_compile_lib PUBLIC
    TILE_COMPILE_WITH_CUDA=$<BOOL:${TILE_COMPILE_WITH_CUDA}>
    TILE_COMPILE_WITH_METAL=$<BOOL:${TILE_COMPILE_WITH_METAL}>
)

if(TILE_COMPILE_WITH_METAL)
    # Shaders are compiled ahead of time and embedded in the library, so no
    # separate .metallib has to be located at run time.
    set(_tc_metal_src ${CMAKE_SOURCE_DIR}/src/reconstruction/forward_drizzle_metal.metal)
    set(_tc_metal_shared ${CMAKE_SOURCE_DIR}/src/reconstruction/forward_drizzle_metal_shared.h)
    set(_tc_metal_lib ${CMAKE_BINARY_DIR}/generated/forward_drizzle.metallib)
    set(_tc_metal_header ${CMAKE_BINARY_DIR}/generated/tile_compile/generated/metal_library.hpp)
    set(_tc_metal_target ${CMAKE_OSX_DEPLOYMENT_TARGET})
    if(NOT _tc_metal_target)
        set(_tc_metal_target 15.0)
    endif()
    add_custom_command(
        OUTPUT ${_tc_metal_header}
        COMMAND ${TILE_COMPILE_METAL_COMPILER} -mmacosx-version-min=${_tc_metal_target}
                -fno-fast-math -ffp-contract=off -Wall -Werror
                -o ${_tc_metal_lib} ${_tc_metal_src}
        COMMAND ${CMAKE_COMMAND} -DINPUT=${_tc_metal_lib} -DOUTPUT=${_tc_metal_header}
                -P ${CMAKE_SOURCE_DIR}/cmake/EmbedMetalLibrary.cmake
        DEPENDS ${_tc_metal_src} ${_tc_metal_shared}
                ${CMAKE_SOURCE_DIR}/cmake/EmbedMetalLibrary.cmake
        VERBATIM)
    target_sources(tile_compile_lib PRIVATE ${_tc_metal_header})
    target_link_libraries(tile_compile_lib PUBLIC "-framework Metal" "-framework Foundation")
endif()

target_link_libraries(tile_compile_lib PUBLIC
    Eigen3::Eigen
    ${OpenCV_LIBS}
    ${CFITSIO_LIBRARIES}
    ${YAML_CPP_LIBRARIES}
    OpenSSL::Crypto
    CURL::libcurl
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(tile_compile_lib PUBLIC OpenMP::OpenMP_CXX)
endif()
if(TILE_COMPILE_WITH_CUDA AND OpenMP_CUDA_FOUND)
    target_link_libraries(tile_compile_lib PUBLIC OpenMP::OpenMP_CUDA)
endif()

if(nlohmann_json_FOUND)
    target_link_libraries(tile_compile_lib PUBLIC nlohmann_json::nlohmann_json)
else()
    target_link_libraries(tile_compile_lib PUBLIC ${NLOHMANN_JSON_LIBRARIES})
endif()

if(spdlog_FOUND)
    target_link_libraries(tile_compile_lib PUBLIC spdlog::spdlog)
    target_compile_definitions(tile_compile_lib PUBLIC HAVE_SPDLOG)
endif()

if(TILE_COMPILE_WITH_CUDA)
    target_link_libraries(tile_compile_lib PUBLIC CUDA::cudart)
endif()

# CLI Runner executable
set(_tile_compile_runner_sources
    apps/runner_main.cpp
    apps/runner_compare.cpp
    apps/runner_pipeline.cpp
    apps/runner_phase_metrics.cpp
    apps/runner_forward_drizzle.cpp
    apps/runner_photometric_scale.cpp
    apps/runner_downstream.cpp
    apps/runner_forward_output.cpp
    apps/runner_phase_registration.cpp
    apps/runner_phase_preprocess_pipeline.cpp
    apps/runner_phase_quality_analysis.cpp
    apps/runner_preprocess.cpp
    apps/runner_shared.cpp
    apps/runner_phase_post_stack_output.cpp
)

add_executable(tile_compile_runner ${_tile_compile_runner_sources})
target_link_libraries(tile_compile_runner PRIVATE tile_compile_lib)
if(WIN32)
    # GetProcessMemoryInfo (peak/current RSS reporting in runner_forward_drizzle)
    target_link_libraries(tile_compile_runner PRIVATE psapi)
endif()

if(CLI11_FOUND)
    target_link_libraries(tile_compile_runner PRIVATE CLI11::CLI11)
    target_compile_definitions(tile_compile_runner PRIVATE HAVE_CLI11)
endif()

# Backend CLI executable
add_executable(tile_compile_cli apps/cli_main.cpp)
target_link_libraries(tile_compile_cli PRIVATE tile_compile_lib)

# Developer bench: rebuilds only the SOURCE_QUALITY_MAPS cache of an existing
# run into another directory, for profiling (not installed).
add_executable(sqm_bench apps/sqm_bench.cpp)
target_link_libraries(sqm_bench PRIVATE tile_compile_lib)

# Developer check: compares the n_eff of an existing run's v2 store with the
# measured sky noise of its fused image (reads the run only, not installed).
add_executable(support_noise_check apps/support_noise_check.cpp)
target_link_libraries(support_noise_check PRIVATE tile_compile_lib)

if(CLI11_FOUND)
    target_link_libraries(tile_compile_cli PRIVATE CLI11::CLI11)
    target_compile_definitions(tile_compile_cli PRIVATE HAVE_CLI11)
endif()

get_filename_component(TILE_COMPILE_REPOSITORY_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
include("${TILE_COMPILE_REPOSITORY_ROOT}/cmake/TileCompileBuildInfo.cmake")
set(_tile_compile_build_info_source
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core/build_info.cpp")
set(_tile_compile_feature_flags
    "cuda=${TILE_COMPILE_WITH_CUDA}|metal=${TILE_COMPILE_WITH_METAL}|openmp=${OpenMP_CXX_FOUND}|cli11=${CLI11_FOUND}|spdlog=${spdlog_FOUND}")
tile_compile_add_build_info(tile_compile_runner
    COMPONENT tile_compile_runner
    PROJECT_VERSION "${PROJECT_VERSION}"
    SOURCE_ROOT "${TILE_COMPILE_REPOSITORY_ROOT}"
    OPENCV_VERSION "${OpenCV_VERSION}"
    CUDA_VERSION "${CUDAToolkit_VERSION}"
    FEATURE_FLAGS "${_tile_compile_feature_flags}"
    BUILD_INFO_SOURCE "${_tile_compile_build_info_source}")
tile_compile_add_build_info(tile_compile_cli
    COMPONENT tile_compile_cli
    PROJECT_VERSION "${PROJECT_VERSION}"
    SOURCE_ROOT "${TILE_COMPILE_REPOSITORY_ROOT}"
    OPENCV_VERSION "${OpenCV_VERSION}"
    CUDA_VERSION "${CUDAToolkit_VERSION}"
    FEATURE_FLAGS "${_tile_compile_feature_flags}"
    BUILD_INFO_SOURCE "${_tile_compile_build_info_source}")

if(APPLE)
    set(_TC_INSTALL_RPATH "@executable_path/../lib")
elseif(UNIX)
    set(_TC_INSTALL_RPATH "$ORIGIN/../lib")
endif()

if(UNIX)
    set_target_properties(tile_compile_runner tile_compile_cli PROPERTIES
        INSTALL_RPATH "${_TC_INSTALL_RPATH}"
    )
endif()

# Copy config/schema files to build directory on every build
add_custom_command(TARGET tile_compile_runner POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/tile_compile.yaml
        ${CMAKE_BINARY_DIR}/tile_compile.yaml
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/tile_compile.schema.yaml
        ${CMAKE_BINARY_DIR}/tile_compile.schema.yaml
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/tile_compile.schema.json
        ${CMAKE_BINARY_DIR}/tile_compile.schema.json
    COMMENT "Copying config/schema files to build directory"
)

# Tests (optional)
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    find_package(Catch2 QUIET)
    if(Catch2_FOUND)
        enable_testing()
        add_executable(tests
            tests/test_main.cpp
            tests/test_acceleration_backend.cpp
            tests/test_config_path_check.cpp
            tests/test_runner_tee_buf.cpp
            apps/runner_forward_drizzle.cpp
            apps/runner_photometric_scale.cpp
            apps/runner_downstream.cpp
            apps/runner_forward_output.cpp
            apps/runner_shared.cpp
            apps/runner_phase_post_stack_output.cpp
            tests/test_background_extraction.cpp
            tests/test_autobge.cpp
            tests/test_chroma_denoise.cpp
            tests/test_luma_denoise.cpp
            tests/test_support_maps.cpp
            tests/test_luma_denoise_support.cpp
            tests/test_denoise_ground_truth.cpp
            tests/test_utils.cpp
            tests/test_fits.cpp
            tests/test_static_defect_map.cpp
            tests/test_sensor_pattern.cpp
            tests/test_dark_scale.cpp
            tests/test_fits_hdu_selection.cpp
            tests/test_debayer.cpp
            tests/test_linearity.cpp
            tests/test_preprocessing_contract.cpp
            tests/test_registration_cascade.cpp
            tests/test_registration_new_features.cpp
            tests/test_registration_outlier_utils.cpp
            tests/test_registration_sampling_plan.cpp
            tests/test_warp_prediction_gate.cpp
            tests/test_legacy_config_migration.cpp
            tests/test_input_class_policy.cpp
            tests/test_reconstruction_config.cpp
            tests/test_config_schema_contract.cpp
            tests/test_sampling_geometry.cpp
            tests/test_forward_drizzle.cpp
            tests/test_forward_drizzle_v2.cpp
            tests/test_forward_drizzle_metal.cpp
            tests/test_forward_drizzle_synthetic_quality.cpp
            tests/test_forward_drizzle_geometry_scaling.cpp
            tests/test_drizzle_geometry_cache.cpp
            tests/test_geometry_scaling_ladder.cpp
            tests/test_forward_drizzle_local_basis_profile.cpp
            tests/test_coverage_hotspot_profile.cpp
            tests/test_source_quality_proxy.cpp
            tests/test_source_quality_maps.cpp
            tests/test_source_quality_map_cache.cpp
            tests/test_atrous_decomposition.cpp
            tests/test_multiband_fusion.cpp
            tests/test_adaptive_alpha.cpp
            tests/test_alpha_guard.cpp
            tests/test_alpha_confidence.cpp
            tests/test_multiband_validation.cpp
            tests/test_post_run_star_shape.cpp
            tests/test_global_quality.cpp
            tests/test_quality_frame_weight_plan.cpp
            tests/test_runner_forward_drizzle.cpp
            tests/test_source_quality_artifact.cpp
            tests/test_output_scale.cpp
            tests/test_ensemble_photometry.cpp
            tests/test_coverage_filtered_grid.cpp
            tests/test_hypermetric_stretch.cpp
            tests/test_color_cast_correction.cpp
            tests/test_pcc_white_level.cpp
            tests/test_photometric_color_cal.cpp
            tests/test_cli_pcc_stdout.cpp
            tests/test_cli_save_config.cpp
            tests/test_run_space.cpp
            tests/test_preprocess_unused_calibration.cpp
            tests/test_annotation.cpp
            ${_tile_compile_build_info_source}
        )
        # runner_forward_drizzle.cpp (compiled into `tests`) now reports
        # core::build_info_json() in forward_drizzle.json; give the test binary
        # its own generated build-info translation unit, like the other targets.
        tile_compile_add_build_info(tests
            COMPONENT tests
            PROJECT_VERSION "${PROJECT_VERSION}"
            SOURCE_ROOT "${TILE_COMPILE_REPOSITORY_ROOT}"
            OPENCV_VERSION "${OpenCV_VERSION}"
            CUDA_VERSION "${CUDAToolkit_VERSION}"
            FEATURE_FLAGS "${_tile_compile_feature_flags}"
            BUILD_INFO_SOURCE "${_tile_compile_build_info_source}")
        # test_cli_*.cpp and test_preprocess_unused_calibration.cpp run the programs.
        add_dependencies(tests tile_compile_cli tile_compile_runner)
        target_compile_definitions(tests PRIVATE
            TILE_COMPILE_RUNNER_PATH="$<TARGET_FILE:tile_compile_runner>"
            TILE_COMPILE_FRONTEND_TESTS="${CMAKE_CURRENT_SOURCE_DIR}/../web_frontend_v3/tests"
            TILE_COMPILE_CLI_PATH="$<TARGET_FILE:tile_compile_cli>")
        if(TILE_COMPILE_WITH_CUDA)
            target_sources(tests PRIVATE tests/support/forward_drizzle_cuda_harness.cu)
        endif()
        target_link_libraries(tests PRIVATE tile_compile_lib Catch2::Catch2WithMain)
        target_compile_definitions(tests PRIVATE TILE_COMPILE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
        if(WIN32)
            target_link_libraries(tests PRIVATE psapi)
        endif()
        include(CTest)
        include(Catch)
        catch_discover_tests(tests)
    endif()
endif()

# Install targets
if(WIN32)
    set(TILE_COMPILE_RUNTIME_DESTINATION bin)
else()
    set(TILE_COMPILE_RUNTIME_DESTINATION lib)
endif()

# Install executables
install(TARGETS tile_compile_runner tile_compile_cli
    RUNTIME DESTINATION bin
)

# Install runtime dependencies (CMake 3.21+ only)
# For older CMake, runtime dependency copying must be handled externally.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.21" AND WIN32)
    cmake_language(EVAL CODE "
        install(CODE \"
            file(GET_RUNTIME_DEPENDENCIES
                EXECUTABLES
                    \\\${CMAKE_INSTALL_PREFIX}/bin/tile_compile_runner.exe
                    \\\${CMAKE_INSTALL_PREFIX}/bin/tile_compile_cli.exe
                RESOLVED_DEPENDENCIES_VAR resolved_deps
                UNRESOLVED_DEPENDENCIES_VAR unresolved_deps
                PRE_EXCLUDE_REGEXES \\\"api-ms-win-.*\\\" \\\"ext-ms-.*\\\"
                POST_EXCLUDE_REGEXES \\\".*[Ss]ystem32/.*\\\"
            )
            foreach(dep IN LISTS resolved_deps)
                file(INSTALL \\\${dep} DESTINATION \\\${CMAKE_INSTALL_PREFIX}/bin)
            endforeach()
        \")
    ")
endif()

install(DIRECTORY include/tile_compile
    DESTINATION include
)

# Print configuration summary
message(STATUS "")
message(STATUS "=== Tile-Compile C++ Configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "TILE_COMPILE_ENABLE_CUDA: ${TILE_COMPILE_ENABLE_CUDA}")
message(STATUS "TILE_COMPILE_WITH_CUDA: ${TILE_COMPILE_WITH_CUDA}")
message(STATUS "CUDA nvcc: ${TILE_COMPILE_NVCC_EXECUTABLE}")
message(STATUS "TILE_COMPILE_WITH_METAL: ${TILE_COMPILE_WITH_METAL}")
message(STATUS "Eigen3: ${EIGEN3_VERSION}")
message(STATUS "OpenCV: ${OpenCV_VERSION}")

# Detect available GPU acceleration backends from the actual OpenCV include
# directories visible to this build. The previous check used
# `check_include_file_cxx(...)`, which can produce false negatives with custom
# OpenCV CUDA installs even when the headers are present and the project builds.
set(_tile_compile_gpu_backends "")
set(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDA_HEADER FALSE)
set(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDAWARPING_HEADER FALSE)
set(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDAARITHM_HEADER FALSE)
set(TILE_COMPILE_CMAKE_HAS_OPENCV_OPENCL_HEADER FALSE)
set(_tile_compile_opencv_include_dirs ${OpenCV_INCLUDE_DIRS})
foreach(_opencv_target opencv_core OpenCV::opencv_core)
    if(TARGET ${_opencv_target})
        get_target_property(_target_includes ${_opencv_target}
                            INTERFACE_INCLUDE_DIRECTORIES)
        if(_target_includes AND NOT _target_includes STREQUAL "_target_includes-NOTFOUND")
            list(APPEND _tile_compile_opencv_include_dirs ${_target_includes})
        endif()
    endif()
endforeach()
list(REMOVE_DUPLICATES _tile_compile_opencv_include_dirs)

foreach(_inc_dir ${_tile_compile_opencv_include_dirs})
    if(NOT _inc_dir OR _inc_dir MATCHES "^\\$<")
        continue()
    endif()
    if(EXISTS "${_inc_dir}/opencv2/core/cuda.hpp")
        set(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDA_HEADER TRUE)
    endif()
    if(EXISTS "${_inc_dir}/opencv2/cudawarping.hpp")
        set(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDAWARPING_HEADER TRUE)
    endif()
    if(EXISTS "${_inc_dir}/opencv2/cudaarithm.hpp")
        set(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDAARITHM_HEADER TRUE)
    endif()
    if(EXISTS "${_inc_dir}/opencv2/core/ocl.hpp")
        set(TILE_COMPILE_CMAKE_HAS_OPENCV_OPENCL_HEADER TRUE)
    endif()
endforeach()

if(TILE_COMPILE_CMAKE_HAS_OPENCV_CUDA_HEADER AND
   (TILE_COMPILE_CMAKE_HAS_OPENCV_CUDAWARPING_HEADER OR
    TILE_COMPILE_CMAKE_HAS_OPENCV_CUDAARITHM_HEADER))
    list(APPEND _tile_compile_gpu_backends "CUDA")
endif()
if(TILE_COMPILE_CMAKE_HAS_OPENCV_OPENCL_HEADER)
    list(APPEND _tile_compile_gpu_backends "OpenCL")
endif()

if(_tile_compile_gpu_backends)
    string(REPLACE ";" ", " _gpu_backends_str "${_tile_compile_gpu_backends}")
    message(STATUS "GPU acceleration: ${_gpu_backends_str} (runtime detection)")
else()
    message(STATUS "GPU acceleration: CPU-only (no GPU backends available)")
endif()

message(STATUS "CFITSIO: ${CFITSIO_VERSION}")
message(STATUS "yaml-cpp: found")
message(STATUS "nlohmann/json: ${nlohmann_json_FOUND}")
message(STATUS "spdlog: ${spdlog_FOUND}")
message(STATUS "CLI11: ${CLI11_FOUND}")
message(STATUS "Catch2: ${Catch2_FOUND}")
message(STATUS "")
