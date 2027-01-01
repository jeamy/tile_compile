#pragma once
// Which programs a config makes this computer run. The runner hands astap_bin to the shell and looks for
// astap in astap_data_dir: whoever writes them decides what runs here, so a device from the network may not.
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>

/// The program paths a config text names.
std::set<std::string> program_paths(const std::string& yaml);

/// The first field of `body` that names a program other than those `known`; also in configs written as text, in
/// the parts of a queue and in lists of changes ({"path" or "pfad", "value" or "wert"}). "body" if it can't be told.
std::optional<std::string> foreign_program(const nlohmann::json& body, const std::set<std::string>& known);
