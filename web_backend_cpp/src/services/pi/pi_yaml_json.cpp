#include "services/pi/pi_yaml_json.hpp"

#include <yaml-cpp/yaml.h>

#include <regex>

namespace tile_compile::pi {

using nlohmann::json;

namespace {

json yaml_to_json(const YAML::Node& n) {
    switch (n.Type()) {
        case YAML::NodeType::Null: return nullptr;
        case YAML::NodeType::Map: {
            json o = json::object();
            for (const auto& kv : n) o[kv.first.as<std::string>()] = yaml_to_json(kv.second);
            return o;
        }
        case YAML::NodeType::Sequence: {
            json a = json::array();
            for (const auto& v : n) a.push_back(yaml_to_json(v));
            return a;
        }
        case YAML::NodeType::Scalar: {
            const std::string s = n.Scalar();
            if (n.Tag() == "!") return s;  // quoted scalar stays a string
            if (s == "true" || s == "True" || s == "TRUE") return true;
            if (s == "false" || s == "False" || s == "FALSE") return false;
            if (s == "null" || s == "~") return nullptr;
            static const std::regex kInt(R"(^[-+]?[0-9]+$)");
            static const std::regex kFloat(R"(^[-+]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)([eE][-+]?[0-9]+)?$)");
            if (std::regex_match(s, kInt)) return std::stoll(s);
            if (std::regex_match(s, kFloat)) return std::stod(s);
            return s;
        }
        default: return nullptr;
    }
}

} // namespace

json yaml_text_to_json(const std::string& yaml_text) { return yaml_to_json(YAML::Load(yaml_text)); }

} // namespace tile_compile::pi
