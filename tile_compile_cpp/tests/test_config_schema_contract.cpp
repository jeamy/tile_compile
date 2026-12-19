// The schema the CLI hands to the GUI is tile_compile.schema.json itself, every
// value Config::to_yaml() writes is in it with the C++ default, and the
// validation added after the 2026-12-19 parameter review holds.

#include "tile_compile/config/configuration.hpp"
#include "tile_compile/core/errors.hpp"

#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace tile_compile;
using namespace tile_compile::config;

namespace {

using nlohmann::json;

const json *schema_leaf(const json &schema, const std::string &path) {
  const json *node = &schema;
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t dot = path.find('.', start);
    const std::string key = path.substr(start, dot - start);
    if (!node->contains("properties") || !(*node)["properties"].contains(key))
      return nullptr;
    node = &(*node)["properties"][key];
    if (dot == std::string::npos) break;
    start = dot + 1;
  }
  return node;
}

bool same_value(const YAML::Node &value, const json &dflt) {
  if (value.IsSequence()) {
    if (!dflt.is_array() || dflt.size() != value.size()) return false;
    for (std::size_t i = 0; i < value.size(); ++i)
      if (!same_value(value[i], dflt[i])) return false;
    return true;
  }
  if (dflt.is_boolean()) return value.as<bool>() == dflt.get<bool>();
  if (dflt.is_number()) {
    const double a = value.as<double>();
    const double b = dflt.get<double>();
    return std::abs(a - b) <= 1e-6 * std::max(1.0, std::abs(b));
  }
  if (dflt.is_string()) return value.as<std::string>() == dflt.get<std::string>();
  return false;
}

void walk(const YAML::Node &node, const std::string &prefix, const json &schema,
          std::vector<std::string> &problems) {
  for (auto it = node.begin(); it != node.end(); ++it) {
    const std::string path = prefix + it->first.as<std::string>();
    if (it->second.IsMap()) {
      walk(it->second, path + ".", schema, problems);
      continue;
    }
    const json *leaf = schema_leaf(schema, path);
    if (!leaf) {
      problems.push_back(path + ": not in the schema");
    } else if (!leaf->contains("default")) {
      problems.push_back(path + ": no default in the schema");
    } else if (!same_value(it->second, (*leaf)["default"])) {
      problems.push_back(path + ": schema default " + (*leaf)["default"].dump() +
                         " differs from C++");
    }
  }
}

Config parse(const std::string &data_block, const std::string &rest = "") {
  return Config::from_yaml_text("data:\n" + data_block + rest);
}

}  // namespace

TEST_CASE("schema: get_schema_json is the complete schema with the C++ defaults") {
  const json schema = json::parse(get_schema_json());
  REQUIRE(schema.contains("properties"));
  std::vector<std::string> problems;
  walk(Config{}.to_yaml(), "", schema, problems);
  INFO([&] {
    std::string all;
    for (const auto &p : problems) all += p + "\n";
    return all;
  }());
  CHECK(problems.empty());
}

TEST_CASE("validation: data.bayer_pattern names a pattern or leaves it to the header") {
  for (const char *ok : {"auto", "AUTO", "NONE", "\"\"", "RGGB", "gbrg", " GRBG "}) {
    INFO(ok);
    CHECK_NOTHROW(parse(std::string("  color_mode: OSC\n  bayer_pattern: ") + ok + "\n").validate());
  }
  CHECK_THROWS_AS(parse("  color_mode: OSC\n  bayer_pattern: RGBG\n").validate(),
                  ValidationError);
}

TEST_CASE("validation: astrometry.search_radius, bge polynomial order, common overlap") {
  const std::string data = "  color_mode: MONO\n";
  CHECK_NOTHROW(parse(data, "astrometry:\n  search_radius: 360\n").validate());
  CHECK_THROWS_AS(parse(data, "astrometry:\n  search_radius: 0\n").validate(),
                  ValidationError);
  CHECK_THROWS_AS(parse(data, "astrometry:\n  search_radius: 361\n").validate(),
                  ValidationError);
  CHECK_THROWS_AS(
      parse(data, "bge:\n  fit:\n    polynomial_order: 4\n").validate(),
      ValidationError);
  CHECK_NOTHROW(parse(data, "bge:\n  fit:\n    polynomial_order: 3\n").validate());
  CHECK_THROWS_AS(
      parse(data, "reconstruction:\n  common_overlap_required_fraction: 0\n").validate(),
      ValidationError);
  CHECK_THROWS_AS(
      parse(data, "luma_denoise:\n  wavelet:\n    boost: -0.5\n").validate(),
      ValidationError);
  // bge.autobge ranges hold for every bge.method, not only autobge/auto.
  for (const char *method : {"none", "classic", "autobge"}) {
    INFO(method);
    CHECK_THROWS_AS(parse(data, std::string("bge:\n  method: ") + method +
                                    "\n  autobge:\n    poly_degree: 9\n")
                        .validate(),
                    ValidationError);
  }
}

TEST_CASE("to_yaml writes luma_denoise.wavelet.boost, so a saved config keeps it") {
  Config c = parse("  color_mode: MONO\n", "luma_denoise:\n  wavelet:\n    boost: 0.75\n");
  CHECK(c.luma_denoise.wavelet.boost == 0.75f);
  const Config again = Config::from_yaml(c.to_yaml());
  CHECK(again.luma_denoise.wavelet.boost == 0.75f);
}

namespace {

// YAML scalars carry no type; compare them to the JSON value by its type.
bool yaml_equals_json(const YAML::Node &y, const json &j, const std::string &at,
                      std::string &diff) {
  auto fail = [&](const std::string &why) {
    if (diff.empty()) diff = at + ": " + why;
    return false;
  };
  if (j.is_object()) {
    if (!y.IsMap()) return fail("not a map in the yaml");
    if (y.size() != j.size()) return fail("different keys");
    for (auto it = j.begin(); it != j.end(); ++it)
      if (!y[it.key()] || !yaml_equals_json(y[it.key()], it.value(), at + "." + it.key(), diff))
        return fail("key " + it.key());
    return true;
  }
  if (j.is_array()) {
    if (!y.IsSequence() || y.size() != j.size()) return fail("different list");
    for (std::size_t i = 0; i < j.size(); ++i)
      if (!yaml_equals_json(y[i], j[i], at + "[" + std::to_string(i) + "]", diff)) return false;
    return true;
  }
  if (!y.IsScalar()) return fail("not a scalar in the yaml");
  if (j.is_boolean()) return y.as<bool>() == j.get<bool>() || fail("bool");
  if (j.is_number()) {
    const double a = y.as<double>(), b = j.get<double>();
    return std::abs(a - b) <= 1e-12 * std::max(1.0, std::abs(b)) || fail("number");
  }
  if (j.is_string()) return y.as<std::string>() == j.get<std::string>() || fail("string");
  if (j.is_null()) return y.IsNull() || y.as<std::string>() == "null" || fail("null");
  return fail("unknown type");
}

}  // namespace

TEST_CASE("schema: tile_compile.schema.yaml holds the same schema as the json") {
  std::ifstream in(std::string(TILE_COMPILE_SOURCE_DIR) + "/tile_compile.schema.yaml");
  REQUIRE(in);
  std::stringstream text;
  text << in.rdbuf();
  const YAML::Node yaml = YAML::Load(text.str());
  const json schema = json::parse(get_schema_json());
  std::string diff;
  INFO(diff);
  CHECK(yaml_equals_json(yaml, schema, "", diff));
  INFO(diff);
  CHECK(diff.empty());
}
