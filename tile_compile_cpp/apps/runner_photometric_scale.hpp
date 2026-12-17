#pragma once

#include "runner_shared.hpp"

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/events.hpp"
#include "tile_compile/core/utils.hpp"
#include "tile_compile/registration/registration_sampling_plan.hpp"

#include <filesystem>
#include <ostream>
#include <string>

namespace tile_compile::runner {

/// Ensemble star-flux photometric scaling of the normalized cache (Methodik
/// v3.3.9 §5.2 step 3a), run once on a fresh run after registration and
/// before the cache is sealed.
///
/// With `normalization.photometric_scale: ensemble_star_flux` it measures a
/// scale per registered frame and channel from a fixed star set, divides the
/// cached frame by it, multiplies the frame's P_* in
/// artifacts/normalization.json by it (so the output restoration
/// median(P) * X + median(B) stays consistent) and writes
/// artifacts/photometric_scale.json. When too few stars or frames can be
/// measured, nothing changes and the artifact says why. Returns a summary for
/// the NORMALIZED_CACHE phase event.
core::json apply_ensemble_photometric_scale(
    const std::string &run_id, const config::Config &cfg,
    const std::filesystem::path &run_dir,
    const registration::RegistrationSamplingPlan &sampling,
    RunnerFrameCache &cache, core::EventEmitter &emitter, std::ostream &log);

}  // namespace tile_compile::runner
