#include "program_paths.hpp"

#include <yaml-cpp/yaml.h>

#include <stdexcept>

using nlohmann::json;

namespace {

constexpr int kMaxNodes = 200000;  // aliases can make a small text endless
constexpr int kMaxDepth = 100;     // and nesting can use up the stack

/// The program field that `key` is, or a dotted path ends with; empty for any other.
std::string program_field(const std::string& key) {
    // Empty parts are left out where such a path is set (set_dotted), so they name nothing here either.
    const auto end = key.find_last_not_of('.');
    if (end == std::string::npos) return std::string();
    const auto dot = key.find_last_of('.', end);
    const std::size_t from = dot == std::string::npos ? 0 : dot + 1;
    const std::string last = key.substr(from, end + 1 - from);
    return last == "astap_bin" || last == "astap_cli" || last == "astap_data_dir" ? last : std::string();
}

template <class Found>
void walk_yaml(const YAML::Node& node, const std::string& field, int& left, const Found& found, int depth = 0) {
    if (--left < 0 || depth > kMaxDepth) throw std::length_error("too large");
    if (!field.empty() && !node.IsNull()) found(field, node.IsScalar() ? node.Scalar() : std::string("?"));
    if (node.IsMap()) {
        for (const auto& item : node) walk_yaml(item.second, item.first.IsScalar() ? program_field(item.first.Scalar()) : std::string(), left, found, depth + 1);
    } else if (node.IsSequence()) {
        for (const auto& item : node) walk_yaml(item, "", left, found, depth + 1);
    }
}

template <class Found>
void walk_text(const std::string& text, int& left, const Found& found) {
    if (text.find(':') == std::string::npos) return;  // no mapping without one
    YAML::Node node;
    try {
        node = YAML::Load(text);
    } catch (const YAML::Exception&) {
        return;  // no config for anyone who reads it with the same parser
    }
    if (!node.IsScalar()) walk_yaml(node, "", left, found);
}

template <class Found>
void walk_json(const json& value, const std::string& field, int& left, const Found& found, int depth = 0) {
    if (--left < 0 || depth > kMaxDepth) throw std::length_error("too large");
    if (!field.empty() && !value.is_null()) found(field, value.is_string() ? value.get<std::string>() : std::string("?"));
    if (value.is_string()) return walk_text(value.get_ref<const std::string&>(), left, found);
    if (value.is_array())
        for (const auto& item : value) walk_json(item, "", left, found, depth + 1);
    if (!value.is_object()) return;
    std::string changed;  // the program that an entry of a list of changes is about
    for (const char* name : {"path", "pfad"})
        if (value.contains(name) && value[name].is_string() && changed.empty()) changed = program_field(value[name].get<std::string>());
    for (const auto& [name, item] : value.items())
        walk_json(item, name == "value" || name == "wert" ? changed : program_field(name), left, found, depth + 1);
}

}  // namespace

std::set<std::string> program_paths(const std::string& yaml) {
    std::set<std::string> out;
    int left = kMaxNodes;
    try {
        walk_text(yaml, left, [&](const std::string&, const std::string& value) { out.insert(value); });
    } catch (const std::exception&) {
    }
    return out;
}

std::optional<std::string> foreign_program(const json& body, const std::set<std::string>& known) {
    std::optional<std::string> out;
    int left = kMaxNodes;
    try {
        walk_json(body, "", left, [&](const std::string& field, const std::string& value) {
            if (!out && !value.empty() && !known.count(value)) out = field;
        });
    } catch (const std::exception&) {
        return "body";
    }
    return out;
}
