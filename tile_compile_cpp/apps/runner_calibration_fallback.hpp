#pragma once

#include <string>

namespace tile_compile::runner {

/// What the log says when a calibration master came from another source than `calibration.<kind>_use_master` asks for;
/// empty when it came from the one asked for. `why`: what failed at that one, empty when none was set there.
inline std::string calibration_fallback_warning(const std::string &kind, const std::string &dir_key,
                                                bool master_asked, bool master_used,
                                                const std::string &used_path, const std::string &why) {
  if (master_asked == master_used) return {};
  const std::string flag = "calibration." + kind + "_use_master";
  const std::string asked = "calibration." + (master_asked ? kind + "_master" : dir_key);
  return "Calibration " + kind + ": " +
         (master_used ? "the master file " + used_path + " is used although " + flag + " is off"
                      : "the frames in " + used_path + " are used although " + flag + " is on") +
         "; " + asked + (why.empty() ? " is not set" : " failed: " + why);
}

} // namespace tile_compile::runner
