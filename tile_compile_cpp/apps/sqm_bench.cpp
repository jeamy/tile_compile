// sqm_bench: rebuild the SOURCE_QUALITY_MAPS cache of an existing run into
// another directory, nothing else. It reads the run's config.yaml, sampling
// plan and normalized cache the way resume-reconstruction does and calls
// build_source_quality_map_cache() with the arguments of
// run_forward_drizzle_stages(), so the result is byte-comparable with the
// run's cache/source_quality_maps. The run directory is only read.
//
//   sqm_bench <run dir> <output dir> [workers]
//
// workers defaults to runtime_limits.parallel_workers (TC_SOURCE_QUALITY_WORKERS
// is not read). The output directory must not exist yet.
#include "tile_compile/config/configuration.hpp"
#include "tile_compile/config/legacy_config_migration.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/reconstruction/global_quality.hpp"
#include "tile_compile/reconstruction/normalized_source_cache.hpp"
#include "tile_compile/reconstruction/source_quality_map_cache.hpp"
#include "tile_compile/registration/registration_sampling_plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;
using namespace tile_compile;

int main(int argc, char **argv) {
  if (argc < 3 || argc > 4) {
    std::cerr << "usage: sqm_bench <run dir> <output dir> [workers]\n";
    return 2;
  }
  try {
    const fs::path dir = fs::absolute(argv[1]).lexically_normal();
    const fs::path out = fs::absolute(argv[2]).lexically_normal();
    if (fs::exists(out)) throw std::runtime_error("output exists: " + out.string());

    config::ConfigMigrationReport migration;
    const auto cfg = config::Config::from_yaml_text_migrated(
        core::read_text(dir / "config.yaml"), migration);
    cfg.validate();
    registration::RegistrationSamplingPlan sampling;
    std::string error;
    if (!registration::parse_from_json_string(
            core::read_text(dir / "artifacts/registration_sampling.json"), sampling, error))
      throw std::runtime_error(error);

    // As run_forward_drizzle_stages: drizzle budget defaults to the runtime one.
    auto drizzle = cfg.reconstruction.drizzle;
    if (!drizzle.memory_budget_mb)
      drizzle.memory_budget_mb =
          static_cast<size_t>(std::max(1, cfg.runtime_limits.memory_budget));
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int workers = std::min(std::max(1, cfg.runtime_limits.parallel_workers), hw);
    if (argc == 4) workers = std::max(1, std::atoi(argv[3]));

    reconstruction::VerifiedNormalizedSourceCache cache(
        dir / "cache/normalized_frames", sampling, drizzle.memory_budget_mb);
    // quality_config() leaves the star fields at the GlobalQualityConfig defaults.
    const reconstruction::GlobalQualityConfig qcfg{};
    reconstruction::SourceQualityMapCacheConfig sqm_cfg;
    sqm_cfg.star_max_corners = qcfg.star_max_corners;
    sqm_cfg.star_patch_radius = qcfg.star_patch_radius;

    std::cerr << "sqm_bench: " << sampling.frames.size() << " frames, " << workers
              << " workers -> " << out << "\n";
    const auto t0 = std::chrono::steady_clock::now();
    const auto sqm = reconstruction::build_source_quality_map_cache(
        out, sampling, cache, cfg.reconstruction.quality.pyramid, sqm_cfg, workers);
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "{\"seconds\":" << s << ",\"frames\":" << sqm.frames
              << ",\"computed_scales\":" << sqm.computed_scales << ",\"workers\":" << workers
              << ",\"source_quality_cache_hash\":\"" << sqm.source_quality_cache_hash
              << "\"}" << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
