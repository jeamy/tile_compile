#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace tile_compile::pi {

// YAML text as JSON: scalar types are recovered (bool/int64/double/null), quoted scalars stay
// strings. Effective-config snapshots and their hashes are built on exactly this conversion.
// Throws on malformed YAML.
nlohmann::json yaml_text_to_json(const std::string& yaml_text);

} // namespace tile_compile::pi
