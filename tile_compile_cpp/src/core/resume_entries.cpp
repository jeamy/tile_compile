#include "tile_compile/core/resume_entries.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <nlohmann/json.hpp>

namespace tile_compile::core {

const char *const kReconstructionState = "artifacts/reconstruction_state.json";
const char *const kUnscaledFrames = "cache/normalized_frames/unscaled.json";

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

json read_json(const fs::path &path) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) return json();
  std::ifstream in(path);
  return json::parse(in, nullptr, false);
}

bool is_file(const fs::path &path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec) && fs::file_size(path, ec) > 0 && !ec;
}

bool has_size(const fs::path &path, const json &bytes) {
  std::error_code ec;
  return bytes.is_number_unsigned() && fs::is_regular_file(path, ec) &&
         fs::file_size(path, ec) == bytes.get<std::uintmax_t>() && !ec;
}

const char *const kProvenance = "artifacts/run_provenance.json";
const char *const kCheckpoint = "artifacts/forward_drizzle_checkpoint.json";
const char *const kFrames = "cache/normalized_frames";
const char *const kMaps = "cache/source_quality_maps";

// What a phase leaves for the ones behind it. Each answers the file that is not there, or nothing.

std::string provenance(const fs::path &dir) {
  const auto j = read_json(dir / kProvenance);
  return j.is_object() && j.value("execution_scope", json()) == "forward_drizzle_m1_m3" ? "" : kProvenance;
}

std::string registration(const fs::path &dir) {
  for (const char *name : {"artifacts/registration_sampling.json", "artifacts/global_registration.json"})
    if (!is_file(dir / name)) return name;
  return "";
}

std::string normalization(const fs::path &dir) {
  const char *name = "artifacts/normalization.json";
  return is_file(dir / name) ? "" : name;
}

std::string scan(const fs::path &dir) { return scan_record(dir) ? "" : "logs/run_events.jsonl"; }

std::string calibrated_frames(const fs::path &dir) {
  std::string missing;
  if (const auto found = scan_record(dir); found && found->calibrated) scanned_frames(dir, *found, missing);
  return missing;
}

std::string lights(const fs::path &dir) {
  std::string missing;
  if (const auto found = scan_record(dir); found && !found->calibrated) scanned_frames(dir, *found, missing);
  return missing;
}

std::string metrics(const fs::path &dir) {
  const char *name = "artifacts/global_metrics.json";
  return is_file(dir / name) ? "" : name;
}

std::string unscaled_frames(const fs::path &dir) {
  const auto j = read_json(dir / kUnscaledFrames);
  if (!j.is_object() || !j.value("frames", json()).is_number_unsigned()) return kUnscaledFrames;
  for (std::uint64_t i = 0; i < j["frames"].get<std::uint64_t>(); ++i) {
    const std::string frame = std::string(kFrames) + "/" + std::to_string(i) + ".raw";
    if (!has_size(dir / frame, j.value("bytes", json()))) return frame;
  }
  return "";
}

/// The manifest is written last, over frames that are complete and scaled.
std::string normalized_frames(const fs::path &dir) {
  const std::string manifest = std::string(kFrames) + "/normalized_source_manifest.json";
  // A run that deleted its caches says so.
  const auto checkpoint = read_json(dir / kCheckpoint);
  if (checkpoint.is_object() && checkpoint.value("source_cache_retained", json()) == false) return kFrames;
  const auto j = read_json(dir / manifest);
  if (!j.is_object() || !j.contains("files") || !j["files"].is_array() || j["files"].empty()) return manifest;
  for (const auto &entry : j["files"]) {
    if (!entry.is_object() || !entry.value("source_index", json()).is_number_unsigned()) return manifest;
    const std::string frame =
        std::string(kFrames) + "/" + std::to_string(entry["source_index"].get<std::uint64_t>()) + ".raw";
    if (!has_size(dir / frame, entry.value("bytes", json()))) return frame;
  }
  return "";
}

/// The checkpoint is written at the end of COMMON_OVERLAP and vouches for the geometry.
std::string geometry(const fs::path &dir) {
  const auto j = read_json(dir / kCheckpoint);
  if (!j.is_object() || !j.contains("artifacts") || !j["artifacts"].is_object() || j["artifacts"].empty())
    return kCheckpoint;
  for (const auto &[name, bytes] : j["artifacts"].items())
    if (!has_size(dir / "artifacts" / name, bytes)) return "artifacts/" + name;
  const auto cache = j.value("geometry_cache", json());
  if (cache.is_object()) {
    const std::string manifest = "artifacts/forward_drizzle_geometry/" +
                                 (cache.value("generation", json()).is_string()
                                      ? cache["generation"].get<std::string>()
                                      : std::string("generation")) +
                                 "/manifest.json";
    if (!has_size(dir / manifest, cache.value("manifest_bytes", json()))) return manifest;
  }
  return "";
}

std::string quality_maps(const fs::path &dir) {
  const auto j = read_json(dir / kCheckpoint);
  if (!j.is_object() || !j.value("source_quality_cache_hash", json()).is_string()) return kCheckpoint;
  return is_file(dir / kMaps / "metadata.json") ? "" : std::string(kMaps) + "/metadata.json";
}

std::string quality_plan(const fs::path &dir) {
  const auto j = read_json(dir / kCheckpoint);
  if (!j.is_object() || !j.value("quality_plan_hash", json()).is_string()) return kCheckpoint;
  const char *name = "artifacts/source_quality_plan.json";
  return is_file(dir / name) ? "" : name;
}

std::string stacked_image(const fs::path &dir) {
  return is_file(dir / "outputs/stacked_rgb.fits") || is_file(dir / "outputs/stacked_rgb_solve.fits")
             ? ""
             : "outputs/stacked_rgb.fits";
}

std::string pcc_image(const fs::path &dir) {
  const char *name = "outputs/stacked_rgb_pcc.fits";
  return is_file(dir / name) ? "" : name;
}

struct Need {
  const char *reason;
  std::string (*missing)(const fs::path &);
};
const Need kScope{"run_scope_unsupported", provenance};
const Need kScan{"scan_missing", scan};
const Need kCalibrated{"calibrated_frames_missing", calibrated_frames};
const Need kLights{"lights_missing", lights};
const Need kMetrics{"normalization_missing", metrics};
const Need kUnscaled{"unscaled_frames_missing", unscaled_frames};
const Need kRegistration{"registration_missing", registration};
const Need kNormalization{"normalization_missing", normalization};
const Need kNormalizedFrames{"normalized_source_cache_missing", normalized_frames};
const Need kGeometry{"geometry_missing", geometry};
const Need kQualityMaps{"quality_maps_missing", quality_maps};
const Need kQualityPlan{"quality_plan_missing", quality_plan};
const Need kStackedImage{"stacked_image_missing", stacked_image};
const Need kPccImage{"pcc_image_missing", pcc_image};

// What is read after the reconstruction, or changes how a phase computes and not what.
const std::set<std::string> kAfterwards = {"astrometry",     "pcc",        "bge",           "chroma_denoise", "luma_denoise",
                                           "hypermetric_stretch", "annotation", "runtime_limits"};

// The entries behind NORMALIZED_CACHE: the reused predecessors are validated against their own records, so a change
// confined to these sections cannot desync them from the config. `reconstruction` passes only where all that reads it
// runs again.
const std::set<std::string> kReconstructionSections = {
    "output", "data", "linearity", "calibration", "normalization", "registration", "dithering", "chroma_denoise",
    "luma_denoise", "astrometry", "pcc", "hypermetric_stretch", "annotation", "bge", "stacking", "runtime_limits"};

std::set<std::string> with(std::set<std::string> sections, std::initializer_list<const char *> more) {
  sections.insert(more.begin(), more.end());
  return sections;
}

struct Entry {
  std::string phase;
  bool reconstruction;
  std::vector<Need> needs; // in the order they are made
  std::set<std::string> sections;
};

/// The table: each entry with what it needs of the phases before it, and what may be changed for it.
const std::vector<Entry> &table() {
  static const std::vector<Entry> t = {
      {"NORMALIZATION", true,
       {kScope, kScan, kCalibrated, kLights},
       with(kAfterwards, {"output", "normalization", "stacking", "registration", "dithering", "global_metrics",
                          "reconstruction"})},
      // The weights of global_metrics count from GLOBAL_QUALITY on.
      {"REGISTRATION", true,
       {kScope, kScan, kCalibrated, kLights, kNormalization, kMetrics, kUnscaled},
       with(kAfterwards, {"output", "registration", "dithering", "global_metrics", "reconstruction"})},
      {"NORMALIZED_CACHE", true,
       {kScope, kScan, kCalibrated, kLights, kNormalization, kMetrics, kUnscaled, kRegistration},
       with(kAfterwards, {"global_metrics", "reconstruction"})},
      {"SAMPLING_GEOMETRY", true,
       {kScope, kRegistration, kNormalization, kNormalizedFrames},
       with(kReconstructionSections, {"global_metrics", "reconstruction"})},
      {"SOURCE_QUALITY_MAPS", true,
       {kScope, kRegistration, kNormalization, kNormalizedFrames, kGeometry},
       with(kReconstructionSections, {"global_metrics"})},
      {"GLOBAL_QUALITY", true,
       {kScope, kRegistration, kNormalization, kNormalizedFrames, kGeometry, kQualityMaps},
       with(kReconstructionSections, {"global_metrics"})},
      // It does not recompute GLOBAL_QUALITY, so a change of global_metrics would be ignored.
      {"FORWARD_DRIZZLE", true,
       {kScope, kRegistration, kNormalization, kNormalizedFrames, kGeometry, kQualityMaps, kQualityPlan},
       kReconstructionSections},
      {"ASTROMETRY", false,
       {kScope, kStackedImage},
       {"astrometry", "bge", "pcc", "chroma_denoise", "luma_denoise", "hypermetric_stretch", "annotation",
        "runtime_limits"}},
      {"BGE", false,
       {kScope, kStackedImage},
       {"bge", "pcc", "chroma_denoise", "luma_denoise", "hypermetric_stretch", "annotation", "runtime_limits"}},
      {"PCC", false,
       {kScope, kStackedImage},
       {"pcc", "chroma_denoise", "hypermetric_stretch", "annotation", "runtime_limits"}},
      {"HYPERMETRIC_STRETCH", false,
       {kScope, kStackedImage, kPccImage},
       {"hypermetric_stretch", "annotation", "runtime_limits"}},
  };
  return t;
}

const Entry *entry_of(const std::string &phase) {
  const auto it = std::find_if(table().begin(), table().end(), [&](const Entry &e) { return e.phase == phase; });
  return it == table().end() ? nullptr : &*it;
}

} // namespace

const std::vector<std::string> &resume_phases() {
  static const std::vector<std::string> phases = [] {
    std::vector<std::string> out;
    for (const auto &e : table()) out.push_back(e.phase);
    return out;
  }();
  return phases;
}

bool is_reconstruction_resume_phase(const std::string &phase) {
  const auto *e = entry_of(phase);
  return e != nullptr && e->reconstruction;
}

const std::set<std::string> *resume_config_sections(const std::string &phase) {
  const auto *e = entry_of(phase);
  return e == nullptr ? nullptr : &e->sections;
}

std::set<std::string> resume_effective_sections(const std::string &phase) {
  const auto *e = entry_of(phase);
  if (e == nullptr) return {};
  auto out = e->sections;
  // Let pass, and read only by phases that don't run again.
  const bool passes = out.count("data") > 0;
  if (passes)
    for (const char *name : {"output", "data", "linearity", "calibration", "normalization", "registration", "dithering",
                             "stacking"})
      out.erase(name);
  return out;
}

std::string reconstruction_reference_yaml(const fs::path &run_dir) {
  const auto j = read_json(run_dir / kReconstructionState);
  return j.is_object() && j.value("config_yaml", json()).is_string() ? j["config_yaml"].get<std::string>() : "";
}

std::optional<ScanRecord> scan_record(const fs::path &run_dir) {
  std::ifstream log(run_dir / "logs/run_events.jsonl");
  std::string line;
  while (std::getline(log, line)) {
    if (line.find("\"phase_end\"") == std::string::npos || line.find("\"SCAN_INPUT\"") == std::string::npos) continue;
    const auto e = json::parse(line, nullptr, false);
    if (!e.is_object() || e.value("type", json()) != "phase_end" || e.value("phase_name", json()) != "SCAN_INPUT") continue;
    if (e.value("status", json()) != "ok") return std::nullopt;
    try {
      ScanRecord scan;
      scan.width = e.at("image_width").get<int>();
      scan.height = e.at("image_height").get<int>();
      scan.color_mode = e.at("color_mode").get<std::string>();
      scan.bayer_pattern = e.at("bayer_pattern").get<std::string>();
      scan.frames = e.at("frames_scanned").get<std::size_t>();
      const auto calibration = e.value("calibration", json());
      scan.calibrated = calibration.is_object() && calibration.value("applied", false);
      if (scan.width <= 0 || scan.height <= 0 || scan.frames == 0) return std::nullopt;
      return scan;
    } catch (const std::exception &) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::vector<fs::path> scanned_frames(const fs::path &run_dir, const ScanRecord &scan, std::string &missing) {
  std::vector<fs::path> frames;
  std::error_code ec;
  if (scan.calibrated) {
    // They are written as 32-bit floats, all with the same header.
    const std::uintmax_t pixels = static_cast<std::uintmax_t>(scan.width) * static_cast<std::uintmax_t>(scan.height) * 4;
    for (std::size_t i = 1; i <= scan.frames; ++i) {
      std::string number = std::to_string(i);
      if (number.size() < 5) number.insert(0, 5 - number.size(), '0');
      const std::string name = "outputs/calibrated/cal_" + number + ".fit";
      if (!fs::is_regular_file(run_dir / name, ec) || fs::file_size(run_dir / name, ec) < pixels) {
        missing = name;
        return {};
      }
      frames.push_back(run_dir / name);
    }
    return frames;
  }
  const auto j = read_json(run_dir / kProvenance);
  try {
    for (const auto &entry : j.at("input_manifest").at("entries")) {
      const auto path = entry.at("path").get<std::string>();
      if (!has_size(path, entry.at("size_bytes"))) {
        missing = path;
        return {};
      }
      frames.emplace_back(path);
    }
  } catch (const std::exception &) {
    frames.clear();
  }
  if (frames.size() != scan.frames) {
    missing = kProvenance;
    return {};
  }
  return frames;
}

std::optional<ResumeObstacle> resume_obstacle(const fs::path &run_dir, const std::string &phase) {
  const auto *e = entry_of(phase);
  if (e == nullptr) return ResumeObstacle{"unsupported_resume_phase", ""};
  for (const auto &need : e->needs)
    if (auto file = need.missing(run_dir); !file.empty()) return ResumeObstacle{need.reason, std::move(file)};
  return std::nullopt;
}

} // namespace tile_compile::core
