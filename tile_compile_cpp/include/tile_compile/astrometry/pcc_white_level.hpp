#pragma once

#include "tile_compile/core/types.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace tile_compile::astrometry {

// The sensor's white level in the units of a run's stack, for
// pcc.saturation_rule = white_level. It is taken from what the run recorded
// and from its raw lights, never estimated from the stack: `known` is false
// and `reason` says why whenever one step of the evidence is missing.
struct PccWhiteLevel {
    bool known = false;
    std::string reason;        // "" when known
    double raw_max = 0.0;      // clip level of the raw lights (ADU)
    int raw_frames = 0;        // lights read for it
    double dark_level = 0.0;   // median of what calibration subtracted (ADU)
    std::string dark_source = "none"; // none | calibration_record | dark_master
    double level = 0.0;        // W = raw_max - dark_level
    // Share of the frames whose own white level lies below the rejection
    // threshold once they are brought to the stack's photometric scale.
    double low_frame_fraction = 0.0;
};

// Reads run_dir/logs/run_events.jsonl (calibration of SCAN_INPUT),
// artifacts/run_provenance.json (raw lights) and artifacts/normalization.json.
// `fraction`: pcc.saturation_white_fraction, for the check of mixed scales.
PccWhiteLevel resolve_pcc_white_level(const std::filesystem::path &run_dir,
                                      double fraction);

// What background extraction took off one channel at the 95th percentile of the
// pixels in `mask`, at least 0: by so much the white level lies lower there.
// NaN when the images do not match or hold too few pixels.
double removed_background_level(const Matrix2Df &before, const Matrix2Df &after,
                                const std::vector<uint8_t> *mask);

} // namespace tile_compile::astrometry
