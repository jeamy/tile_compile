#include "services/report_generator.hpp"
#include "backend_runtime.hpp"
#include "run_id.hpp"
#include "services/run_inspector.hpp"
#include "time_utils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

struct BasicStats {
    int n = 0;
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double median = 0.0;
    double std_dev = 0.0;
    double p01 = 0.0;
    double p99 = 0.0;
};

struct ChartBlock {
    std::string svg;
    std::string explanation_html;
};

struct ReportSection {
    std::string title;
    std::string cards_html;
};

struct ColorStop {
    double pos;
    const char* hex;
};

struct TileSeries {
    std::string title;
    std::vector<double> values;
    std::string cmap;
    std::string label;
};

/// @brief Implements html escape.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string html_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

/// @brief Trims trailing zeros.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string trim_trailing_zeros(std::string s) {
    auto pos = s.find('.');
    if (pos == std::string::npos) return s;
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    if (s == "-0") return "0";
    return s;
}

/// @brief Formats number.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string format_number(double v, int prec = 3) {
    if (!std::isfinite(v)) return "n/a";
    std::ostringstream ss;
    const double av = std::fabs(v);
    if (av >= 10000.0 || (av > 0.0 && av < 0.001)) {
        ss << std::scientific << std::setprecision(2) << v;
        return ss.str();
    }
    ss << std::fixed << std::setprecision(prec) << v;
    return trim_trailing_zeros(ss.str());
}

/// @brief Implements sanitize label.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string sanitize_label(std::string s) {
    std::replace(s.begin(), s.end(), '\n', ' ');
    return s;
}

/// @brief Normalizes channel label.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string normalize_channel_label(std::string s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) || c == '-' || c == '_') continue;
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    return out;
}

/// @brief Implements preferred channel rank.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
int preferred_channel_rank(const std::string& label) {
    const std::string normalized = normalize_channel_label(label);
    if (normalized == "R" || normalized == "RED") return 0;
    if (normalized == "G" || normalized == "GREEN") return 1;
    if (normalized == "B" || normalized == "BLUE") return 2;
    return 100;
}

/// @brief Implements preferred channel color.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string preferred_channel_color(const std::string& label) {
    const std::string normalized = normalize_channel_label(label);
    if (normalized == "R" || normalized == "RED") return "#ef4444";
    if (normalized == "G" || normalized == "GREEN") return "#22c55e";
    if (normalized == "B" || normalized == "BLUE") return "#3b82f6";
    return "";
}

/// @brief Reads text.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string read_text(const fs::path& path) {
    const BackendGuardLimits limits = backend_guard_limits_from_env();
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    std::string out;
    out.resize(limits.report_text_bytes);
    in.read(out.data(), static_cast<std::streamsize>(out.size()));
    out.resize(static_cast<size_t>(in.gcount()));
    if (in.peek() != EOF) out += "\n...[truncated]";
    return out;
}

/// @brief Implements env or.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string env_or(const char* key, const std::string& fallback = "") {
    if (!key || !*key) return fallback;
    const char* value = std::getenv(key);
    if (!value || !*value) return fallback;
    return std::string(value);
}

/// @brief Normalizes report locale.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string normalize_report_locale(std::string locale) {
    std::transform(locale.begin(), locale.end(), locale.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (locale == "en" || locale.rfind("en_", 0) == 0 || locale.rfind("en-", 0) == 0) return "en";
    return "de";
}

/// @brief Implements report i18n path.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
fs::path report_i18n_path(const std::string& locale) {
    const std::string ui_dir = env_or("TILE_COMPILE_UI_DIR", "");
    if (!ui_dir.empty()) return fs::path(ui_dir) / "i18n" / ("report_" + locale + ".json");
    const std::string project_root = env_or("TILE_COMPILE_PROJECT_ROOT", "");
    if (!project_root.empty()) return fs::path(project_root) / "web_frontend_v3" / "i18n" / ("report_" + locale + ".json");
    return fs::path("web_frontend_v3") / "i18n" / ("report_" + locale + ".json");
}

json read_json_if_exists(const fs::path& path);

/// @brief Loads report translations.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json load_report_translations(const std::string& locale) {
    const json parsed = read_json_if_exists(report_i18n_path(locale));
    if (parsed.is_object() && parsed.contains("translations") && parsed["translations"].is_object()) {
        return parsed["translations"];
    }
    if (parsed.is_object()) return parsed;
    return json::object();
}

/// Single-pass multi-replacement: builds the output string in one scan.
/// Pairs must be sorted longest-key-first to avoid partial matches.
std::string apply_replacements(const std::string& text,
                               const std::vector<std::pair<std::string, std::string>>& pairs) {
    std::array<std::vector<size_t>, 256> buckets;
    for (size_t i = 0; i < pairs.size(); ++i) {
        if (pairs[i].first.empty()) continue;
        buckets[static_cast<unsigned char>(pairs[i].first.front())].push_back(i);
    }

    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        bool matched = false;
        const auto& candidates = buckets[static_cast<unsigned char>(text[pos])];
        for (const size_t pair_idx : candidates) {
            const auto& [needle, replacement] = pairs[pair_idx];
            if (needle.empty()) continue;
            if (text.compare(pos, needle.size(), needle) == 0) {
                out.append(replacement);
                pos += needle.size();
                matched = true;
                break;
            }
        }
        if (!matched) out.push_back(text[pos++]);
    }
    return out;
}

/// Texts with a key. Report code writes a mark into the HTML (`tr`, `tr_num`,
/// `tr_int`); the mark is filled in per language from the block "texts" of
/// report_<lang>.json, and what stands in it is not touched by the replacement
/// of "translations". A mark is: BEGIN key (SEP argument)* END. Arguments may
/// hold marks themselves.
constexpr char kTextBegin = '\x01';
constexpr char kTextSep = '\x02';
constexpr char kTextEnd = '\x03';

std::string text_mark(const std::string& key, const std::vector<std::string>& args) {
    std::string out(1, kTextBegin);
    out += key;
    for (const auto& arg : args) {
        out.push_back(kTextSep);
        out += arg;
    }
    out.push_back(kTextEnd);
    return out;
}

/// The text `key`, with {0}, {1}, ... replaced by the arguments. Arguments are HTML.
std::string tr(const std::string& key, const std::vector<std::string>& args = {}) {
    return text_mark(key, args);
}

/// A number in the way of the language: 3.77 / 3,77. Not measured stays not measured, never 0.
std::string tr_num(double v, int prec = 2) {
    if (!std::isfinite(v)) return tr("not_measured");
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(prec) << v;
    return text_mark("#num", {ss.str()});
}

/// A whole number with separators between the thousands.
std::string tr_int(double v) {
    if (!std::isfinite(v)) return tr("not_measured");
    return tr_num(v, 0);
}

std::string localized_number(const std::string& plain, const std::string& locale) {
    const bool de = locale == "de";
    const size_t dot = plain.find('.');
    const size_t first = !plain.empty() && plain.front() == '-' ? 1 : 0;
    const size_t whole_end = dot == std::string::npos ? plain.size() : dot;
    std::string out = plain.substr(0, first);
    for (size_t i = first; i < whole_end; ++i) {
        // Four digits are read well without a separator.
        if (i > first && whole_end - first > 4 && (whole_end - i) % 3 == 0) out.push_back(de ? '.' : ',');
        out.push_back(plain[i]);
    }
    if (dot != std::string::npos) {
        out.push_back(de ? ',' : '.');
        out += plain.substr(dot + 1);
    }
    return out;
}

/// Fills in the mark that begins at `pos` and sets `pos` behind it.
std::string resolve_text_mark(const std::string& html, size_t& pos, const json& texts,
                              const std::string& locale) {
    std::vector<std::string> parts(1);
    ++pos;
    while (pos < html.size() && html[pos] != kTextEnd) {
        if (html[pos] == kTextBegin) {
            parts.back() += resolve_text_mark(html, pos, texts, locale);
        } else if (html[pos] == kTextSep) {
            parts.emplace_back();
            ++pos;
        } else {
            parts.back().push_back(html[pos++]);
        }
    }
    if (pos < html.size()) ++pos;
    if (parts[0] == "#num") return parts.size() > 1 ? localized_number(parts[1], locale) : std::string();
    const std::string text = texts.is_object() && texts.contains(parts[0]) && texts[parts[0]].is_string()
        ? texts[parts[0]].get<std::string>() : parts[0];
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '{' && i + 2 < text.size() && text[i + 2] == '}' &&
            std::isdigit(static_cast<unsigned char>(text[i + 1]))) {
            const size_t n = static_cast<size_t>(text[i + 1] - '0') + 1;
            if (n < parts.size()) out += parts[n];
            i += 2;
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

/// @brief Applies report translations.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string apply_report_translations(std::string html, const std::string& locale) {
    const json translations = load_report_translations(locale);
    const json file = read_json_if_exists(report_i18n_path(locale));
    const json texts = file.is_object() && file.contains("texts") ? file["texts"] : json::object();

    std::vector<std::pair<std::string, std::string>> pairs;
    pairs.reserve(translations.size() + 1);
    for (auto it = translations.begin(); it != translations.end(); ++it) {
        if (!it.value().is_string()) continue;
        const std::string& key = it.key();
        const std::string value = it.value().get<std::string>();
        pairs.emplace_back(key, value);
        // Most report text goes through html_escape, so a plain-text key with
        // <, >, & or " (e.g. "frames with CC < 0.5") only occurs escaped in
        // the HTML. Keys that carry markup (<span ...>) are matched as written.
        const bool markup = key.find("<span") != std::string::npos ||
                            key.find("</") != std::string::npos ||
                            key.find("<br") != std::string::npos ||
                            key.find("<b>") != std::string::npos ||
                            key.find("<code") != std::string::npos ||
                            key.find("<html") != std::string::npos;
        if (!markup && key.find_first_of("<>&\"") != std::string::npos)
            pairs.emplace_back(html_escape(key), html_escape(value));
    }
    pairs.emplace_back("<html lang=\"en\"", "<html lang=\"" + locale + "\"");
    // Sort longest key first to avoid partial-match shadowing.
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });
    std::string out;
    size_t pos = 0;
    while (pos < html.size()) {
        const size_t mark = std::min(html.find(kTextBegin, pos), html.size());
        out += apply_replacements(html.substr(pos, mark - pos), pairs);
        pos = mark;
        if (pos < html.size()) out += resolve_text_mark(html, pos, texts, locale);
    }
    return out;
}

std::string escape_script_json(std::string text) {
    size_t pos = 0;
    while ((pos = text.find("</", pos)) != std::string::npos) {
        text.replace(pos, 2, "<\\/");
        pos += 3;
    }
    return text;
}

std::string extract_between(const std::string& text, const std::string& begin, const std::string& end) {
    const auto begin_pos = text.find(begin);
    if (begin_pos == std::string::npos) return {};
    const auto content_pos = begin_pos + begin.size();
    const auto end_pos = text.find(end, content_pos);
    if (end_pos == std::string::npos) return {};
    return text.substr(content_pos, end_pos - content_pos);
}

std::string build_language_switch_script(const std::string& locale, const json& templates) {
    std::ostringstream js;
    js << "<script>(function(){";
    js << "const templates=" << escape_script_json(templates.dump()) << ";";
    js << "let current='" << html_escape(locale) << "';";
    js << "function setActive(){document.querySelectorAll('[data-report-lang]').forEach(function(btn){btn.classList.toggle('active',btn.getAttribute('data-report-lang')===current);});}";
    js << "function bind(){document.querySelectorAll('[data-report-lang]').forEach(function(btn){btn.onclick=function(){setLanguage(btn.getAttribute('data-report-lang'));};});setActive();}";
    js << "function setLanguage(lang){const tpl=templates[lang];if(!tpl)return;if(tpl.header!=null){const h=document.getElementById('report-header-content');if(h)h.innerHTML=tpl.header;}if(tpl.content!=null){const c=document.getElementById('report-content');if(c)c.innerHTML=tpl.content;}current=lang;try{localStorage.setItem('tile_compile_report_lang',lang);}catch(e){}bind();}";
    js << "window.tileCompileReportSetLanguage=setLanguage;";
    js << "bind();";
    js << "try{const saved=localStorage.getItem('tile_compile_report_lang');if(saved&&saved!==current&&templates[saved])setLanguage(saved);}catch(e){}";
    js << "})();</script>";
    return js.str();
}

/// @brief Reads json if exists.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
json read_json_if_exists(const fs::path& path) {
    const BackendGuardLimits limits = backend_guard_limits_from_env();
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (!ec && size > limits.report_json_file_bytes) {
        return json{
            {"_truncated", true},
            {"_reason", "file_too_large"},
            {"_size_bytes", static_cast<unsigned long long>(size)}
        };
    }
    std::ifstream in(path);
    if (!in) return json::object();
    auto parsed = json::parse(in, nullptr, false);
    if (parsed.is_discarded()) return json::object();
    return parsed;
}

/// @brief Reads jsonl if exists.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::vector<json> read_jsonl_if_exists(const fs::path& path, int max_lines = 100000) {
    const BackendGuardLimits limits = backend_guard_limits_from_env();
    std::ifstream in(path);
    std::vector<json> items;
    if (!in) return items;
    std::deque<json> log_tail;
    std::map<std::string, int> phase_progress_buckets;
    std::map<std::string, int> queue_progress_buckets;
    const auto raw_string = [](const json& obj, const char* key) {
        return obj.contains(key) && obj[key].is_string() ? obj[key].get<std::string>() : std::string();
    };
    const auto raw_number = [](const json& obj, const char* key) {
        return obj.contains(key) && obj[key].is_number() ? obj[key].get<double>() : 0.0;
    };
    const auto raw_percent = [&](const json& obj) {
        double value = raw_number(obj, "progress");
        if (value == 0.0) value = raw_number(obj, "pct");
        return value >= 0.0 && value <= 1.0 ? value * 100.0 : value;
    };
    std::string line;
    int n = 0;
    while (std::getline(in, line) && n < max_lines) {
        if (line.empty()) continue;
        auto j = json::parse(line, nullptr, false);
        if (j.is_discarded() || !j.is_object()) {
            ++n;
            continue;
        }

        const std::string type = raw_string(j, "type");
        if (type == "log_line") {
            log_tail.push_back(std::move(j));
            if (log_tail.size() > limits.report_log_tail) log_tail.pop_front();
            ++n;
            continue;
        }

        if (type == "phase_progress") {
            std::string phase = raw_string(j, "phase");
            if (phase.empty()) phase = raw_string(j, "phase_name");
            int bucket = static_cast<int>(raw_percent(j) / 5.0);
            auto it = phase_progress_buckets.find(phase);
            if (it != phase_progress_buckets.end() && it->second == bucket) {
                ++n;
                continue;
            }
            phase_progress_buckets[phase] = bucket;
        } else if (type == "queue_progress") {
            std::string filter = raw_string(j, "filter");
            int bucket = static_cast<int>(raw_percent(j) / 5.0);
            auto it = queue_progress_buckets.find(filter);
            if (it != queue_progress_buckets.end() && it->second == bucket) {
                ++n;
                continue;
            }
            queue_progress_buckets[filter] = bucket;
        }

        if (items.size() < limits.report_events_max) items.push_back(std::move(j));
        ++n;
    }
    for (const auto& item : log_tail) {
        if (items.size() >= limits.report_events_max) break;
        items.push_back(item);
    }
    return items;
}

/// @brief Implements json string or.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string json_string_or(const json& obj, const char* key, const std::string& fallback = "") {
    if (!obj.is_object() || !obj.contains(key) || obj.at(key).is_null()) return fallback;
    const auto& value = obj.at(key);
    try {
        if (value.is_string()) return value.get<std::string>();
        if (value.is_boolean()) return value.get<bool>() ? "true" : "false";
        if (value.is_number_integer()) return std::to_string(value.get<long long>());
        if (value.is_number_unsigned()) return std::to_string(value.get<unsigned long long>());
        if (value.is_number_float()) return format_number(value.get<double>());
    } catch (...) {}
    return fallback;
}

/// @brief Implements json number or.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double json_number_or(const json& obj, const char* key, double fallback = 0.0) {
    if (!obj.is_object() || !obj.contains(key) || obj.at(key).is_null()) return fallback;
    const auto& value = obj.at(key);
    try {
        if (value.is_number()) return value.get<double>();
        if (value.is_string()) return std::stod(value.get<std::string>());
    } catch (...) {}
    return fallback;
}

/// @brief Implements json bool or.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
bool json_bool_or(const json& obj, const char* key, bool fallback = false) {
    if (!obj.is_object() || !obj.contains(key) || obj.at(key).is_null()) return fallback;
    const auto& value = obj.at(key);
    try {
        if (value.is_boolean()) return value.get<bool>();
        if (value.is_number_integer()) return value.get<long long>() != 0;
        if (value.is_string()) {
            const auto s = value.get<std::string>();
            return s == "1" || s == "true" || s == "TRUE" || s == "yes";
        }
    } catch (...) {}
    return fallback;
}

/// Returns nullopt when key is absent or null, otherwise the bool value.
std::optional<bool> json_optional_bool(const json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || obj.at(key).is_null()) return std::nullopt;
    const auto& value = obj.at(key);
    try {
        if (value.is_boolean()) return value.get<bool>();
        if (value.is_number_integer()) return value.get<long long>() != 0;
    } catch (...) {}
    return std::nullopt;
}

/// @brief Implements json double array.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::vector<double> json_double_array(const json& arr) {
    std::vector<double> out;
    if (!arr.is_array()) return out;
    out.reserve(arr.size());
    for (const auto& item : arr) {
        try {
            if (item.is_number()) out.push_back(item.get<double>());
            else if (item.is_string()) out.push_back(std::stod(item.get<std::string>()));
        } catch (...) {}
    }
    return out;
}

/// @brief Implements percent value.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double percent_value(double raw) {
    if (raw >= 0.0 && raw <= 1.0) return raw * 100.0;
    return raw;
}

/// @brief Implements clamp01.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double clamp01(double v) {
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

/// @brief Implements percentile sorted.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double percentile_sorted(const std::vector<double>& vals, double q) {
    if (vals.empty()) return 0.0;
    if (vals.size() == 1) return vals.front();
    q = std::clamp(q, 0.0, 1.0);
    const double pos = q * static_cast<double>(vals.size() - 1);
    const auto lo = static_cast<size_t>(std::floor(pos));
    const auto hi = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) return vals[lo];
    const double t = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - t) + vals[hi] * t;
}

/// @brief Implements basic stats.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
BasicStats basic_stats(std::vector<double> vals) {
    vals.erase(std::remove_if(vals.begin(), vals.end(),
                              [](double v) { return !std::isfinite(v); }),
               vals.end());
    BasicStats s;
    s.n = static_cast<int>(vals.size());
    if (vals.empty()) return s;
    std::sort(vals.begin(), vals.end());
    s.min = vals.front();
    s.max = vals.back();
    s.median = percentile_sorted(vals, 0.5);
    s.p01 = percentile_sorted(vals, 0.01);
    s.p99 = percentile_sorted(vals, 0.99);
    s.mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    double var = 0.0;
    for (double v : vals) {
        const double d = v - s.mean;
        var += d * d;
    }
    s.std_dev = vals.size() > 1 ? std::sqrt(var / static_cast<double>(vals.size())) : 0.0;
    return s;
}

/// @brief Implements plot bounds.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::pair<double, double> plot_bounds(const std::vector<double>& vals, bool force_unit_range = false) {
    auto s = basic_stats(vals);
    if (s.n == 0) return {0.0, 1.0};
    double lo = s.min;
    double hi = s.max;
    if (force_unit_range && s.min >= 0.0 && s.max <= 1.0) {
        lo = 0.0;
        hi = 1.0;
    } else if (s.n >= 20 && s.p99 > s.p01) {
        lo = s.p01;
        hi = s.p99;
    }
    if (!(hi > lo)) {
        const double pad = std::fabs(lo) > 1e-9 ? std::fabs(lo) * 0.1 : 1.0;
        lo -= pad;
        hi += pad;
    } else {
        const double pad = (hi - lo) * 0.05;
        lo -= pad;
        hi += pad;
    }
    return {lo, hi};
}

/// @brief Implements scale linear.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
double scale_linear(double v, double in_min, double in_max, double out_min, double out_max) {
    if (!(in_max > in_min)) return (out_min + out_max) * 0.5;
    const double t = (v - in_min) / (in_max - in_min);
    return out_min + t * (out_max - out_min);
}

/// @brief Implements phase name from event.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string phase_name_from_event(const json& ev) {
    if (ev.contains("phase_name") && ev["phase_name"].is_string()) return ev["phase_name"].get<std::string>();
    if (ev.contains("phase")) {
        if (ev["phase"].is_string()) return ev["phase"].get<std::string>();
        if (ev["phase"].is_number_integer()) return std::to_string(ev["phase"].get<int>());
    }
    return "";
}

/// @brief Returns a stable match key for phase start/end pairing.
/// @details Uses the integer phase number when available; falls back to
/// phase_name string.
std::string phase_match_key(const json& ev) {
    if (ev.contains("phase") && ev["phase"].is_number_integer()) {
        return "#" + std::to_string(ev["phase"].get<int>());
    }
    return phase_name_from_event(ev);
}

/// @brief Formats event line.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string format_event_line(const json& ev) {
    std::vector<std::string> parts;
    const std::string ts = json_string_or(ev, "ts", json_string_or(ev, "timestamp", ""));
    const std::string type = json_string_or(ev, "type", "event");
    const std::string phase = phase_name_from_event(ev);
    const std::string status = json_string_or(ev, "status", "");
    const std::string message = json_string_or(ev, "message", "");
    if (!ts.empty()) parts.push_back(ts);
    parts.push_back(type);
    if (!phase.empty()) parts.push_back(phase);
    if (!status.empty()) parts.push_back("status=" + status);
    if (ev.contains("progress")) {
        parts.push_back(format_number(percent_value(json_number_or(ev, "progress", 0.0)), 1) + "%");
    }
    if (!message.empty()) parts.push_back(message);
    std::ostringstream out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out << " | ";
        out << parts[i];
    }
    return out.str();
}

/// @brief Implements rgb from hex.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::array<int, 3> rgb_from_hex(const std::string& hex) {
    if (hex.size() != 7 || hex[0] != '#') return {122, 162, 247};
    auto from_pair = [&](size_t pos) {
        return static_cast<int>(std::strtol(hex.substr(pos, 2).c_str(), nullptr, 16));
    };
    return {from_pair(1), from_pair(3), from_pair(5)};
}

/// @brief Implements rgb hex.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string rgb_hex(const std::array<int, 3>& rgb) {
    std::ostringstream ss;
    ss << '#'
       << std::hex << std::setw(2) << std::setfill('0') << std::clamp(rgb[0], 0, 255)
       << std::setw(2) << std::setfill('0') << std::clamp(rgb[1], 0, 255)
       << std::setw(2) << std::setfill('0') << std::clamp(rgb[2], 0, 255);
    return ss.str();
}

/// @brief Implements interpolate color.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string interpolate_color(const std::vector<ColorStop>& stops, double t) {
    if (stops.empty()) return "#7aa2f7";
    t = clamp01(t);
    if (t <= stops.front().pos) return stops.front().hex;
    if (t >= stops.back().pos) return stops.back().hex;
    for (size_t i = 1; i < stops.size(); ++i) {
        if (t > stops[i].pos) continue;
        const auto& a = stops[i - 1];
        const auto& b = stops[i];
        const double span = b.pos - a.pos;
        const double u = span > 0.0 ? (t - a.pos) / span : 0.0;
        const auto ca = rgb_from_hex(a.hex);
        const auto cb = rgb_from_hex(b.hex);
        std::array<int, 3> mixed{};
        for (int k = 0; k < 3; ++k) {
            mixed[k] = static_cast<int>(std::round(ca[k] * (1.0 - u) + cb[k] * u));
        }
        return rgb_hex(mixed);
    }
    return stops.back().hex;
}

/// @brief Implements colormap hex.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string colormap_hex(const std::string& name, double t) {
    static const std::vector<ColorStop> viridis = {
        {0.00, "#440154"}, {0.25, "#3b528b"}, {0.50, "#21918c"}, {0.75, "#5ec962"}, {1.00, "#fde725"}
    };
    static const std::vector<ColorStop> plasma = {
        {0.00, "#0d0887"}, {0.25, "#7e03a8"}, {0.50, "#cc4778"}, {0.75, "#f89441"}, {1.00, "#f0f921"}
    };
    static const std::vector<ColorStop> inferno = {
        {0.00, "#000004"}, {0.25, "#57106e"}, {0.50, "#bc3754"}, {0.75, "#f98e09"}, {1.00, "#fcffa4"}
    };
    static const std::vector<ColorStop> magma = {
        {0.00, "#000004"}, {0.25, "#51127c"}, {0.50, "#b5367a"}, {0.75, "#fb8861"}, {1.00, "#fcfdbf"}
    };
    static const std::vector<ColorStop> cividis = {
        {0.00, "#00204c"}, {0.25, "#434e6c"}, {0.50, "#7c7b78"}, {0.75, "#b7a86d"}, {1.00, "#fee838"}
    };
    static const std::vector<ColorStop> ylgn = {
        {0.00, "#ffffe5"}, {0.25, "#d9f0a3"}, {0.50, "#addd8e"}, {0.75, "#78c679"}, {1.00, "#238443"}
    };
    static const std::vector<ColorStop> ylgnbu = {
        {0.00, "#ffffd9"}, {0.25, "#c7e9b4"}, {0.50, "#7fcdbb"}, {0.75, "#41b6c4"}, {1.00, "#225ea8"}
    };
    static const std::vector<ColorStop> gray = {
        {0.00, "#111827"}, {1.00, "#f8fafc"}
    };
    const auto key = name;
    if (key == "plasma") return interpolate_color(plasma, t);
    if (key == "inferno") return interpolate_color(inferno, t);
    if (key == "magma") return interpolate_color(magma, t);
    if (key == "cividis") return interpolate_color(cividis, t);
    if (key == "YlGn") return interpolate_color(ylgn, t);
    if (key == "YlGnBu") return interpolate_color(ylgnbu, t);
    if (key == "gray") return interpolate_color(gray, t);
    return interpolate_color(viridis, t);
}

/// @brief Implements svg begin.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string svg_begin(int width, int height, const std::string& title) {
    std::ostringstream out;
    out << "<svg class=\"report-chart\" viewBox=\"0 0 " << width << ' ' << height
        << "\" xmlns=\"http://www.w3.org/2000/svg\" role=\"img\" aria-label=\""
        << html_escape(title) << "\">";
    out << "<title>" << html_escape(title) << "</title>";
    out << "<rect x=\"0\" y=\"0\" width=\"" << width << "\" height=\"" << height
        << "\" rx=\"14\" fill=\"#020617\" stroke=\"#1e293b\"/>";
    return out.str();
}

/// @brief Implements svg message.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string svg_message(const std::string& title, const std::string& message, int width = 720, int height = 220) {
    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"42\" class=\"svg-title\">" << html_escape(title) << "</text>";
    out << "<text x=\"24\" y=\"110\" class=\"svg-note\">" << html_escape(message) << "</text>";
    out << "</svg>";
    return out.str();
}

void append_y_grid(std::ostringstream& out,
                   double x0,
                   double y0,
                   double width,
                   double height,
                   double min_v,
                   double max_v,
                   int ticks) {
    for (int i = 0; i <= ticks; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(ticks);
        const double y = y0 + height - t * height;
        const double v = min_v + t * (max_v - min_v);
        out << "<line x1=\"" << x0 << "\" y1=\"" << y << "\" x2=\"" << (x0 + width)
            << "\" y2=\"" << y << "\" class=\"svg-grid\"/>";
        out << "<text x=\"" << (x0 - 10) << "\" y=\"" << (y + 4)
            << "\" class=\"svg-tick\" text-anchor=\"end\">" << html_escape(format_number(v, 2))
            << "</text>";
    }
}

void append_x_ticks(std::ostringstream& out,
                    double x0,
                    double y0,
                    double width,
                    int max_index,
                    int ticks) {
    if (max_index <= 0) return;
    for (int i = 0; i <= ticks; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(ticks);
        const double x = x0 + t * width;
        const int idx = static_cast<int>(std::round(t * static_cast<double>(max_index)));
        out << "<line x1=\"" << x << "\" y1=\"" << y0 << "\" x2=\"" << x
            << "\" y2=\"" << (y0 + 6) << "\" class=\"svg-axis\"/>";
        out << "<text x=\"" << x << "\" y=\"" << (y0 + 22)
            << "\" class=\"svg-tick\" text-anchor=\"middle\">" << idx << "</text>";
    }
}

std::string svg_timeseries(const std::vector<double>& raw_values,
                           const std::string& title,
                           const std::string& ylabel,
                           const std::string& color = "#7aa2f7",
                           bool median_line = true,
                           int width = 720,
                           int height = 300) {
    std::vector<std::pair<int, double>> values;
    values.reserve(raw_values.size());
    for (size_t i = 0; i < raw_values.size(); ++i) {
        if (std::isfinite(raw_values[i])) values.push_back({static_cast<int>(i), raw_values[i]});
    }
    if (values.empty()) return svg_message(title, "No data", width, height);

    std::vector<double> ys;
    ys.reserve(values.size());
    for (const auto& item : values) ys.push_back(item.second);
    const auto bounds = plot_bounds(ys, false);
    const auto stats = basic_stats(ys);

    const double x0 = 58.0;
    const double y0 = 34.0;
    const double pw = width - 84.0;
    const double ph = height - 74.0;
    const int max_index = static_cast<int>(raw_values.size() > 1 ? raw_values.size() - 1 : 1);

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    out << "<text x=\"24\" y=\"" << (y0 + ph * 0.5) << "\" class=\"svg-label\" transform=\"rotate(-90 24 "
        << (y0 + ph * 0.5) << ")\">" << html_escape(ylabel) << "</text>";
    append_y_grid(out, x0, y0, pw, ph, bounds.first, bounds.second, 4);
    append_x_ticks(out, x0, y0 + ph, pw, max_index, 5);
    out << "<line x1=\"" << x0 << "\" y1=\"" << (y0 + ph) << "\" x2=\"" << (x0 + pw)
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<line x1=\"" << x0 << "\" y1=\"" << y0 << "\" x2=\"" << x0
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<text x=\"" << (x0 + pw * 0.5) << "\" y=\"" << (height - 8)
        << "\" class=\"svg-label\" text-anchor=\"middle\">frame index</text>";

    if (median_line && stats.n > 0) {
        const double ym = scale_linear(stats.median, bounds.first, bounds.second, y0 + ph, y0);
        out << "<line x1=\"" << x0 << "\" y1=\"" << ym << "\" x2=\"" << (x0 + pw)
            << "\" y2=\"" << ym << "\" stroke=\"#f87171\" stroke-dasharray=\"6 4\" stroke-width=\"0.9\" opacity=\"0.9\" vector-effect=\"non-scaling-stroke\"/>";
    }

    std::ostringstream poly;
    for (const auto& [idx, val] : values) {
        const double x = scale_linear(static_cast<double>(idx), 0.0, static_cast<double>(max_index), x0, x0 + pw);
        const double y = scale_linear(val, bounds.first, bounds.second, y0 + ph, y0);
        poly << x << ',' << y << ' ';
    }
    out << "<polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"0.85\" vector-effect=\"non-scaling-stroke\" points=\""
        << poly.str() << "\"/>";
    if (values.size() <= 80) {
        for (const auto& [idx, val] : values) {
            const double x = scale_linear(static_cast<double>(idx), 0.0, static_cast<double>(max_index), x0, x0 + pw);
            const double y = scale_linear(val, bounds.first, bounds.second, y0 + ph, y0);
            out << "<circle cx=\"" << x << "\" cy=\"" << y << "\" r=\"1.4\" fill=\"" << color << "\"/>";
        }
    }
    out << "</svg>";
    return out.str();
}

std::string svg_multi_timeseries(const std::map<std::string, std::vector<double>>& series,
                                 const std::string& title,
                                 const std::string& ylabel,
                                 int width = 720,
                                 int height = 320) {
    std::vector<double> all_values;
    size_t max_len = 0;
    for (const auto& [_, vals] : series) {
        max_len = std::max(max_len, vals.size());
        for (double v : vals) if (std::isfinite(v)) all_values.push_back(v);
    }
    if (all_values.empty() || max_len == 0) return svg_message(title, "No data", width, height);

    static const std::vector<std::string> palette = {
        "#f87171", "#4ade80", "#60a5fa", "#fbbf24", "#c084fc", "#22d3ee", "#fb7185", "#a3e635"
    };
    const auto bounds = plot_bounds(all_values, false);
    const double x0 = 58.0;
    const double y0 = 42.0;
    const double pw = width - 84.0;
    const double ph = height - 88.0;
    const int max_index = static_cast<int>(max_len > 1 ? max_len - 1 : 1);

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    out << "<text x=\"24\" y=\"" << (y0 + ph * 0.5) << "\" class=\"svg-label\" transform=\"rotate(-90 24 "
        << (y0 + ph * 0.5) << ")\">" << html_escape(ylabel) << "</text>";
    append_y_grid(out, x0, y0, pw, ph, bounds.first, bounds.second, 4);
    append_x_ticks(out, x0, y0 + ph, pw, max_index, 5);
    out << "<line x1=\"" << x0 << "\" y1=\"" << (y0 + ph) << "\" x2=\"" << (x0 + pw)
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<line x1=\"" << x0 << "\" y1=\"" << y0 << "\" x2=\"" << x0
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<text x=\"" << (x0 + pw * 0.5) << "\" y=\"" << (height - 8)
        << "\" class=\"svg-label\" text-anchor=\"middle\">frame index</text>";

    std::vector<std::pair<std::string, const std::vector<double>*>> ordered_series;
    ordered_series.reserve(series.size());
    for (const auto& [name, vals] : series) ordered_series.push_back({name, &vals});
    std::stable_sort(ordered_series.begin(), ordered_series.end(),
                     [](const auto& a, const auto& b) {
                         return preferred_channel_rank(a.first) < preferred_channel_rank(b.first);
                     });

    size_t color_index = 0;
    double legend_x = x0 + 6.0;
    const double legend_y = 32.0;
    for (const auto& [name, vals_ptr] : ordered_series) {
        const auto& vals = *vals_ptr;
        std::ostringstream poly;
        bool has_any = false;
        for (size_t i = 0; i < vals.size(); ++i) {
            if (!std::isfinite(vals[i])) continue;
            has_any = true;
            const double x = scale_linear(static_cast<double>(i), 0.0, static_cast<double>(max_index), x0, x0 + pw);
            const double y = scale_linear(vals[i], bounds.first, bounds.second, y0 + ph, y0);
            poly << x << ',' << y << ' ';
        }
        if (!has_any) continue;
        const std::string color = [&]() {
            const std::string preferred = preferred_channel_color(name);
            if (!preferred.empty()) return preferred;
            return palette[color_index % palette.size()];
        }();
        out << "<polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"0.85\" vector-effect=\"non-scaling-stroke\" points=\""
            << poly.str() << "\"/>";
        out << "<line x1=\"" << legend_x << "\" y1=\"" << legend_y << "\" x2=\"" << (legend_x + 16)
            << "\" y2=\"" << legend_y << "\" stroke=\"" << color << "\" stroke-width=\"1.2\" vector-effect=\"non-scaling-stroke\"/>";
        out << "<text x=\"" << (legend_x + 22) << "\" y=\"" << (legend_y + 4)
            << "\" class=\"svg-tick\">" << html_escape(name) << "</text>";
        legend_x += 92.0;
        ++color_index;
    }
    out << "</svg>";
    return out.str();
}

std::string svg_histogram(const std::vector<double>& raw_values,
                          const std::string& title,
                          const std::string& xlabel,
                          const std::string& color = "#7aa2f7",
                          int bins = 50,
                          int width = 640,
                          int height = 300) {
    std::vector<double> values;
    values.reserve(raw_values.size());
    for (double v : raw_values) if (std::isfinite(v)) values.push_back(v);
    if (values.size() < 2) return svg_message(title, "Not enough data", width, height);

    const auto stats = basic_stats(values);
    double lo = stats.n >= 20 ? stats.p01 : stats.min;
    double hi = stats.n >= 20 ? stats.p99 : stats.max;
    if (!(hi > lo)) {
        lo = stats.min - 0.5;
        hi = stats.max + 0.5;
    }
    bins = std::clamp(bins, 5, 80);
    std::vector<int> counts(static_cast<size_t>(bins), 0);
    for (double v : values) {
        if (v < lo || v > hi) continue;
        double t = (v - lo) / (hi - lo);
        if (t >= 1.0) t = 0.999999;
        const int idx = static_cast<int>(t * bins);
        counts[static_cast<size_t>(std::clamp(idx, 0, bins - 1))] += 1;
    }
    const int max_count = *std::max_element(counts.begin(), counts.end());
    if (max_count <= 0) return svg_message(title, "No values within histogram range", width, height);

    const double x0 = 54.0;
    const double y0 = 34.0;
    const double pw = width - 78.0;
    const double ph = height - 74.0;
    const double bin_w = pw / static_cast<double>(bins);

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    append_y_grid(out, x0, y0, pw, ph, 0.0, static_cast<double>(max_count), 4);
    out << "<line x1=\"" << x0 << "\" y1=\"" << (y0 + ph) << "\" x2=\"" << (x0 + pw)
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<line x1=\"" << x0 << "\" y1=\"" << y0 << "\" x2=\"" << x0
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    for (int i = 0; i < bins; ++i) {
        const double h = scale_linear(static_cast<double>(counts[static_cast<size_t>(i)]), 0.0,
                                      static_cast<double>(max_count), 0.0, ph);
        const double x = x0 + i * bin_w;
        const double y = y0 + ph - h;
        out << "<rect x=\"" << x << "\" y=\"" << y << "\" width=\"" << std::max(1.0, bin_w - 1.0)
            << "\" height=\"" << h << "\" fill=\"" << color << "\" opacity=\"0.88\"/>";
    }
    const double median_x = scale_linear(stats.median, lo, hi, x0, x0 + pw);
    out << "<line x1=\"" << median_x << "\" y1=\"" << y0 << "\" x2=\"" << median_x
        << "\" y2=\"" << (y0 + ph) << "\" stroke=\"#f87171\" stroke-dasharray=\"6 4\" stroke-width=\"0.9\" vector-effect=\"non-scaling-stroke\"/>";
    out << "<text x=\"" << x0 << "\" y=\"" << (height - 8)
        << "\" class=\"svg-tick\" text-anchor=\"start\">" << html_escape(format_number(lo, 2)) << "</text>";
    out << "<text x=\"" << (x0 + pw * 0.5) << "\" y=\"" << (height - 8)
        << "\" class=\"svg-label\" text-anchor=\"middle\">" << html_escape(xlabel) << "</text>";
    out << "<text x=\"" << (x0 + pw) << "\" y=\"" << (height - 8)
        << "\" class=\"svg-tick\" text-anchor=\"end\">" << html_escape(format_number(hi, 2)) << "</text>";
    out << "</svg>";
    return out.str();
}

std::string svg_scatter(const std::vector<double>& raw_x,
                        const std::vector<double>& raw_y,
                        const std::optional<std::vector<double>>& color_values,
                        const std::string& title,
                        const std::string& xlabel,
                        const std::string& ylabel,
                        const std::string& cmap = "plasma",
                        const std::string& clabel = "",
                        int width = 620,
                        int height = 420) {
    struct Point {
        double x;
        double y;
        double c;
    };
    std::vector<Point> pts;
    const size_t n = std::min(raw_x.size(), raw_y.size());
    pts.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(raw_x[i]) || !std::isfinite(raw_y[i])) continue;
        const double c = color_values && i < color_values->size() && std::isfinite((*color_values)[i])
            ? (*color_values)[i]
            : static_cast<double>(i);
        pts.push_back({raw_x[i], raw_y[i], c});
    }
    if (pts.size() < 2) return svg_message(title, "Not enough data", width, height);

    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> cs;
    xs.reserve(pts.size());
    ys.reserve(pts.size());
    cs.reserve(pts.size());
    for (const auto& p : pts) {
        xs.push_back(p.x);
        ys.push_back(p.y);
        cs.push_back(p.c);
    }
    const auto xb = plot_bounds(xs, false);
    const auto yb = plot_bounds(ys, false);
    const auto cb = plot_bounds(cs, false);

    const double x0 = 58.0;
    const double y0 = 34.0;
    const double pw = width - 108.0;
    const double ph = height - 72.0;
    const double cbx = x0 + pw + 24.0;
    const double cbw = 12.0;

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    append_y_grid(out, x0, y0, pw, ph, yb.first, yb.second, 4);
    out << "<line x1=\"" << x0 << "\" y1=\"" << (y0 + ph) << "\" x2=\"" << (x0 + pw)
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<line x1=\"" << x0 << "\" y1=\"" << y0 << "\" x2=\"" << x0
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<text x=\"" << (x0 + pw * 0.5) << "\" y=\"" << (height - 8)
        << "\" class=\"svg-label\" text-anchor=\"middle\">" << html_escape(xlabel) << "</text>";
    out << "<text x=\"24\" y=\"" << (y0 + ph * 0.5) << "\" class=\"svg-label\" transform=\"rotate(-90 24 "
        << (y0 + ph * 0.5) << ")\">" << html_escape(ylabel) << "</text>";
    out << "<text x=\"" << x0 << "\" y=\"" << (height - 8)
        << "\" class=\"svg-tick\" text-anchor=\"start\">" << html_escape(format_number(xb.first, 2)) << "</text>";
    out << "<text x=\"" << (x0 + pw) << "\" y=\"" << (height - 8)
        << "\" class=\"svg-tick\" text-anchor=\"end\">" << html_escape(format_number(xb.second, 2)) << "</text>";

    const double radius = pts.size() > 600 ? 1.6 : 2.4;
    for (const auto& p : pts) {
        const double x = scale_linear(p.x, xb.first, xb.second, x0, x0 + pw);
        const double y = scale_linear(p.y, yb.first, yb.second, y0 + ph, y0);
        const double t = cb.second > cb.first ? (p.c - cb.first) / (cb.second - cb.first) : 0.5;
        out << "<circle cx=\"" << x << "\" cy=\"" << y << "\" r=\"" << radius
            << "\" fill=\"" << colormap_hex(cmap, t) << "\" opacity=\"0.82\"><title>"
            << html_escape(xlabel + "=" + format_number(p.x, 3) + ", " + ylabel + "=" + format_number(p.y, 3) +
                           (clabel.empty() ? "" : ", " + clabel + "=" + format_number(p.c, 3)))
            << "</title></circle>";
    }

    if (!clabel.empty()) {
        out << "<text x=\"" << (cbx + cbw * 0.5) << "\" y=\"" << (y0 - 8)
            << "\" class=\"svg-tick\" text-anchor=\"middle\">" << html_escape(clabel) << "</text>";
    }
    for (int i = 0; i < 64; ++i) {
        const double t0 = static_cast<double>(i) / 64.0;
        const double y = y0 + ph - t0 * ph;
        out << "<rect x=\"" << cbx << "\" y=\"" << y << "\" width=\"" << cbw << "\" height=\"" << (ph / 64.0 + 1.0)
            << "\" fill=\"" << colormap_hex(cmap, t0) << "\"/>";
    }
    out << "<rect x=\"" << cbx << "\" y=\"" << y0 << "\" width=\"" << cbw << "\" height=\"" << ph
        << "\" fill=\"none\" class=\"svg-axis\"/>";
    out << "<text x=\"" << (cbx + cbw + 6) << "\" y=\"" << (y0 + 4)
        << "\" class=\"svg-tick\">" << html_escape(format_number(cb.second, 2)) << "</text>";
    out << "<text x=\"" << (cbx + cbw + 6) << "\" y=\"" << (y0 + ph)
        << "\" class=\"svg-tick\">" << html_escape(format_number(cb.first, 2)) << "</text>";
    out << "</svg>";
    return out.str();
}

std::string svg_bar(const std::vector<std::string>& labels,
                    const std::vector<double>& values,
                    const std::string& title,
                    const std::string& ylabel,
                    const std::vector<std::string>& colors = {},
                    int width = 660,
                    int height = 320) {
    if (labels.empty() || labels.size() != values.size()) return svg_message(title, "No data", width, height);
    const double max_val = std::max(0.0, *std::max_element(values.begin(), values.end()));
    const double top_val = max_val > 0.0 ? max_val * 1.12 : 1.0;
    const double x0 = 52.0;
    const double y0 = 34.0;
    const double pw = width - 76.0;
    const double ph = height - 92.0;
    const double step = pw / static_cast<double>(labels.size());
    const double bar_w = std::max(6.0, step * 0.72);
    const double min_visible_h = 2.0;

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    append_y_grid(out, x0, y0, pw, ph, 0.0, top_val, 4);
    out << "<line x1=\"" << x0 << "\" y1=\"" << (y0 + ph) << "\" x2=\"" << (x0 + pw)
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<line x1=\"" << x0 << "\" y1=\"" << y0 << "\" x2=\"" << x0
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<text x=\"24\" y=\"" << (y0 + ph * 0.5) << "\" class=\"svg-label\" transform=\"rotate(-90 24 "
        << (y0 + ph * 0.5) << ")\">" << html_escape(ylabel) << "</text>";

    for (size_t i = 0; i < labels.size(); ++i) {
        const double x = x0 + i * step + (step - bar_w) * 0.5;
        const std::string color = [&]() {
            if (i < colors.size()) return colors[i];
            const std::string preferred = preferred_channel_color(labels[i]);
            if (!preferred.empty()) return preferred;
            return colormap_hex("plasma", static_cast<double>(i) / std::max<size_t>(1, labels.size() - 1));
        }();
        const double raw_h = std::max(0.0, scale_linear(values[i], 0.0, top_val, 0.0, ph));
        const double draw_h = raw_h > 0.0 ? std::max(raw_h, min_visible_h) : 0.0;
        const double y = y0 + ph - draw_h;
        out << "<rect x=\"" << x << "\" y=\"" << y0 << "\" width=\"" << bar_w << "\" height=\"" << ph
            << "\" rx=\"3\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"0.8\" opacity=\"0.55\"/>";
        if (draw_h > 0.0) {
            out << "<rect x=\"" << x << "\" y=\"" << y << "\" width=\"" << bar_w << "\" height=\"" << draw_h
                << "\" rx=\"3\" fill=\"" << color << "\" opacity=\"0.9\"/>";
        } else {
            out << "<line x1=\"" << (x + 1.0) << "\" y1=\"" << (y0 + ph - 1.0) << "\" x2=\"" << (x + bar_w - 1.0)
                << "\" y2=\"" << (y0 + ph - 1.0) << "\" stroke=\"" << color << "\" stroke-width=\"2\" opacity=\"0.9\"/>";
        }
        if (labels.size() <= 12) {
            out << "<text x=\"" << (x + bar_w * 0.5) << "\" y=\"" << (y - 6)
                << "\" class=\"svg-tick\" text-anchor=\"middle\">" << html_escape(format_number(values[i], 2))
                << "</text>";
        }
        const std::string label = sanitize_label(labels[i]);
        const double lx = x + bar_w * 0.5;
        const double ly = y0 + ph + 18.0;
        out << "<text x=\"" << lx << "\" y=\"" << ly
            << "\" class=\"svg-tick\" text-anchor=\"end\" transform=\"rotate(-25 " << lx << ' ' << ly << ")\">"
            << html_escape(label) << "</text>";
    }
    out << "</svg>";
    return out.str();
}

std::string svg_bar_horizontal(const std::vector<std::string>& labels,
                               const std::vector<double>& values,
                               const std::string& title,
                               const std::string& xlabel,
                               const std::vector<std::string>& colors = {},
                               int width = 760) {
    if (labels.empty() || labels.size() != values.size()) return svg_message(title, "No data", width, 220);
    const int height = std::max(180, 88 + static_cast<int>(labels.size()) * 36);
    const double max_val = std::max(1.0, *std::max_element(values.begin(), values.end()) * 1.18);
    size_t max_label_len = 0;
    for (const auto& l : labels) max_label_len = std::max(max_label_len, sanitize_label(l).size());
    const double x0 = std::clamp(static_cast<double>(max_label_len) * 6.8 + 24.0, 160.0, 260.0);
    const double y0 = 36.0;
    const double pw = std::max(160.0, static_cast<double>(width) - x0 - 48.0);
    const double ph = height - 74.0;
    const double step = ph / static_cast<double>(labels.size());
    const double bar_h = std::max(14.0, step * 0.68);
    const double min_visible_w = 2.0;

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    for (int i = 0; i <= 4; ++i) {
        const double t = static_cast<double>(i) / 4.0;
        const double x = x0 + t * pw;
        const double v = t * max_val;
        out << "<line x1=\"" << x << "\" y1=\"" << y0 << "\" x2=\"" << x << "\" y2=\"" << (y0 + ph)
            << "\" class=\"svg-grid\"/>";
        out << "<text x=\"" << x << "\" y=\"" << (height - 10)
            << "\" class=\"svg-tick\" text-anchor=\"middle\">" << html_escape(format_number(v, 2)) << "</text>";
    }
    out << "<line x1=\"" << x0 << "\" y1=\"" << y0 << "\" x2=\"" << x0
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<line x1=\"" << x0 << "\" y1=\"" << (y0 + ph) << "\" x2=\"" << (x0 + pw)
        << "\" y2=\"" << (y0 + ph) << "\" class=\"svg-axis\"/>";
    out << "<text x=\"" << (x0 + pw * 0.5) << "\" y=\"" << (height - 10)
        << "\" class=\"svg-label\" text-anchor=\"middle\">" << html_escape(xlabel) << "</text>";

    for (size_t i = 0; i < labels.size(); ++i) {
        const double y = y0 + i * step + (step - bar_h) * 0.5;
        const std::string color = i < colors.size() ? colors[i] : colormap_hex("viridis", static_cast<double>(i) / std::max<size_t>(1, labels.size() - 1));
        const double raw_w = std::max(0.0, scale_linear(values[i], 0.0, max_val, 0.0, pw));
        const double draw_w = raw_w > 0.0 ? std::max(raw_w, min_visible_w) : 0.0;
        out << "<rect x=\"" << x0 << "\" y=\"" << y << "\" width=\"" << pw << "\" height=\"" << bar_h
            << "\" rx=\"4\" fill=\"none\" stroke=\"#1e293b\" stroke-width=\"0.8\" opacity=\"0.55\"/>";
        if (draw_w > 0.0) {
            out << "<rect x=\"" << x0 << "\" y=\"" << y << "\" width=\"" << draw_w << "\" height=\"" << bar_h
                << "\" rx=\"4\" fill=\"" << color << "\" opacity=\"0.9\"/>";
        } else {
            out << "<line x1=\"" << (x0 + 1.0) << "\" y1=\"" << (y + 1.0) << "\" x2=\"" << (x0 + 1.0)
                << "\" y2=\"" << (y + bar_h - 1.0) << "\" stroke=\"" << color << "\" stroke-width=\"2\" opacity=\"0.9\"/>";
        }
        out << "<text x=\"" << (x0 - 10) << "\" y=\"" << (y + bar_h * 0.5 + 4)
            << "\" class=\"svg-tick\" text-anchor=\"end\">" << html_escape(sanitize_label(labels[i]))
            << "</text>";
        out << "<text x=\"" << (x0 + draw_w + 8) << "\" y=\"" << (y + bar_h * 0.5 + 4)
            << "\" class=\"svg-tick\">" << html_escape(format_number(values[i], 2)) << "</text>";
    }
    out << "</svg>";
    return out.str();
}

std::string svg_pie(const std::vector<std::string>& labels,
                    const std::vector<double>& values,
                    const std::vector<std::string>& colors,
                    const std::string& title,
                    int width = 620,
                    int height = 320) {
    if (labels.empty() || labels.size() != values.size()) return svg_message(title, "No data", width, height);
    double total = 0.0;
    for (double v : values) if (v > 0.0 && std::isfinite(v)) total += v;
    if (total <= 0.0) return svg_message(title, "No positive values", width, height);
    const double cx = 150.0;
    const double cy = height * 0.56;
    const double r = 84.0;
    const double legend_x = 290.0;
    constexpr double pi = 3.14159265358979323846;

    auto polar_x = [&](double angle) { return cx + std::cos(angle) * r; };
    auto polar_y = [&](double angle) { return cy + std::sin(angle) * r; };

    std::ostringstream out;
    out << svg_begin(width, height, title);
    out << "<text x=\"24\" y=\"26\" class=\"svg-title\">" << html_escape(title) << "</text>";
    double angle = -pi * 0.5;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (!(values[i] > 0.0) || !std::isfinite(values[i])) continue;
        const double span = (values[i] / total) * pi * 2.0;
        const double end = angle + span;
        const int large_arc = span > pi ? 1 : 0;
        const std::string color = i < colors.size() ? colors[i] : colormap_hex("plasma", static_cast<double>(i) / std::max<size_t>(1, labels.size() - 1));
        if (span >= pi * 2.0 - 1e-6) {
            out << "<circle cx=\"" << cx << "\" cy=\"" << cy << "\" r=\"" << r << "\" fill=\"" << color << "\"/>";
        } else {
            out << "<path d=\"M " << cx << ' ' << cy << " L " << polar_x(angle) << ' ' << polar_y(angle)
                << " A " << r << ' ' << r << " 0 " << large_arc << " 1 " << polar_x(end) << ' ' << polar_y(end)
                << " Z\" fill=\"" << color << "\" opacity=\"0.92\"/>";
        }
        const double ly = 72.0 + i * 22.0;
        out << "<rect x=\"" << legend_x << "\" y=\"" << (ly - 11) << "\" width=\"12\" height=\"12\" rx=\"2\" fill=\"" << color << "\"/>";
        out << "<text x=\"" << (legend_x + 20) << "\" y=\"" << ly
            << "\" class=\"svg-tick\">" << html_escape(sanitize_label(labels[i])) << " ("
            << html_escape(format_number(values[i], 1)) << ", " << html_escape(format_number(values[i] / total * 100.0, 1))
            << "%)</text>";
        angle = end;
    }
    out << "<circle cx=\"" << cx << "\" cy=\"" << cy << "\" r=\"" << (r * 0.42) << "\" fill=\"#020617\" stroke=\"#1e293b\"/>";
    out << "<text x=\"" << cx << "\" y=\"" << (cy - 2) << "\" class=\"svg-label\" text-anchor=\"middle\">total</text>";
    out << "<text x=\"" << cx << "\" y=\"" << (cy + 18) << "\" class=\"svg-title-small\" text-anchor=\"middle\">"
        << html_escape(format_number(total, 0)) << "</text>";
    out << "</svg>";
    return out.str();
}

/// @brief Implements svg tile overlay.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<double> finite_json_number(const json& j, const std::string& key) {
    if (!j.contains(key) || !j[key].is_number()) return std::nullopt;
    const double value = j[key].get<double>();
    if (!std::isfinite(value)) return std::nullopt;
    return value;
}

std::vector<double> json_diag_values(const json& diagnostics, const std::string& key) {
    std::vector<double> values;
    if (!diagnostics.is_array()) return values;
    for (const auto& item : diagnostics) {
        if (!item.is_object() || !item.value("written", true)) continue;
        if (auto value = finite_json_number(item, key)) values.push_back(*value);
    }
    return values;
}

std::vector<fs::path> sample_evenly(const std::vector<fs::path>& files, size_t max_count) {
    if (max_count == 0 || files.size() <= max_count) return files;
    std::vector<fs::path> sampled;
    sampled.reserve(max_count);
    for (size_t i = 0; i < max_count; ++i) {
        const size_t idx = static_cast<size_t>(std::llround(
            static_cast<double>(i) * static_cast<double>(files.size() - 1) /
            static_cast<double>(max_count - 1)));
        if (sampled.empty() || sampled.back() != files[idx]) sampled.push_back(files[idx]);
    }
    return sampled;
}

/// @brief Renders kv table.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string render_kv_table(const std::vector<std::pair<std::string, std::string>>& rows) {
    std::ostringstream html;
    html << "<table class=\"kv\"><tbody>";
    for (const auto& [key, value] : rows) {
        html << "<tr><th>" << html_escape(key) << "</th><td>" << html_escape(value) << "</td></tr>";
    }
    html << "</tbody></table>";
    return html.str();
}

/// @brief Renders artifacts list.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string render_artifacts_list(const json& artifacts, size_t max_items = 40) {
    std::ostringstream html;
    html << "<ul class=\"artifact-list\">";
    size_t count = 0;
    if (artifacts.is_array()) {
        for (const auto& item : artifacts) {
            if (count >= max_items) break;
            const std::string path = json_string_or(item, "path", "");
            const auto size = static_cast<long long>(json_number_or(item, "size", 0.0));
            html << "<li><code>" << html_escape(path) << "</code> <span class=\"muted\">("
                 << size << " bytes)</span></li>";
            ++count;
        }
    }
    if (count == 0) html << "<li class=\"muted\">No artifacts found</li>";
    if (artifacts.is_array() && artifacts.size() > count) {
        html << "<li class=\"muted\">+" << (artifacts.size() - count) << " more files</li>";
    }
    html << "</ul>";
    return html.str();
}

/// @brief Renders phase summary.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string render_phase_summary(const json& status) {
    if (!status.contains("phases") || !status["phases"].is_array()) {
        return "<p class=\"muted\">No phase information available.</p>";
    }
    std::ostringstream html;
    html << "<table class=\"phases\"><thead><tr><th>Phase</th><th>Status</th><th>Progress</th></tr></thead><tbody>";
    for (const auto& phase : status["phases"]) {
        html << "<tr><td>" << html_escape(json_string_or(phase, "phase", "")) << "</td>"
             << "<td>" << html_escape(json_string_or(phase, "status", "")) << "</td>"
             << "<td>" << html_escape(format_number(percent_value(json_number_or(phase, "pct", 0.0)), 1)) << "%</td></tr>";
    }
    html << "</tbody></table>";
    return html.str();
}

/// @brief Renders event tail.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string render_event_tail(const std::vector<json>& events, size_t max_lines = 24) {
    std::ostringstream text;
    const size_t start = events.size() > max_lines ? events.size() - max_lines : 0;
    for (size_t i = start; i < events.size(); ++i) {
        text << format_event_line(events[i]) << '\n';
    }
    return "<pre class=\"log-tail\">" + html_escape(text.str()) + "</pre>";
}

/// @brief Implements infer status.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string infer_status(const std::vector<std::string>& evals) {
    std::string text;
    for (const auto& line : evals) {
        text += line;
        text.push_back('\n');
    }
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (text.find("fail") != std::string::npos || text.find("error") != std::string::npos) return "bad";
    if (text.find("warning") != std::string::npos || text.find("skipped") != std::string::npos) return "warn";
    return "ok";
}

std::string explain_panel(const std::string& title,
                          const std::vector<std::string>& paragraphs,
                          const std::vector<std::string>& bullets = {},
                          const std::string& metric_box_html = "") {
    std::ostringstream html;
    html << "<h4>" << html_escape(title) << "</h4>";
    for (const auto& paragraph : paragraphs) {
        if (paragraph.empty()) continue;
        html << "<p>" << paragraph << "</p>";
    }
    if (!bullets.empty()) {
        html << "<ul>";
        for (const auto& bullet : bullets) {
            if (bullet.empty()) continue;
            html << "<li>" << bullet << "</li>";
        }
        html << "</ul>";
    }
    if (!metric_box_html.empty()) {
        html << "<div class=\"metric-box\">" << metric_box_html << "</div>";
    }
    return html.str();
}

/// @brief Builds chart row.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::string make_chart_row(const ChartBlock& chart) {
    std::ostringstream html;
    html << "<div class=\"chart-row\"><div class=\"chart-col\">" << chart.svg << "</div>";
    if (!chart.explanation_html.empty()) {
        html << "<div class=\"explain-col\">" << chart.explanation_html << "</div>";
    }
    html << "</div>";
    return html.str();
}

std::string make_card_html(const std::string& title,
                           const std::vector<ChartBlock>& charts,
                           const std::vector<std::string>& evals,
                           const std::string& status = "") {
    std::ostringstream html;
    std::string badge;
    if (!status.empty()) {
        badge = "<span class=\"badge " + status + "\">" + html_escape(status) + "</span>";
    }
    html << "<article class=\"card " << html_escape(status) << "\"><h3>" << html_escape(title) << badge << "</h3>";
    for (const auto& chart : charts) {
        if (!chart.svg.empty()) html << make_chart_row(chart);
    }
    if (!evals.empty()) {
        html << "<div class=\"metric-box\"><ul>";
        for (const auto& line : evals) {
            if (line.empty()) continue;
            const bool warn = line.find("WARNING") != std::string::npos ||
                              line.find("FAIL") != std::string::npos ||
                              line.find("ERROR") != std::string::npos;
            html << "<li" << (warn ? " class=\"warn\"" : "") << ">" << html_escape(line) << "</li>";
        }
        html << "</ul></div>";
    }
    html << "</article>";
    return html.str();
}

std::string make_plain_card_html(const std::string& title,
                                 const std::string& body_html,
                                 const std::string& status = "") {
    std::ostringstream html;
    std::string badge;
    if (!status.empty()) {
        badge = "<span class=\"badge " + status + "\">" + html_escape(status) + "</span>";
    }
    html << "<article class=\"card " << html_escape(status) << "\"><h3>" << html_escape(title) << badge << "</h3>";
    html << body_html;
    html << "</article>";
    return html.str();
}

std::string human_phase_reason(const std::string& phase,
                               const std::string& status,
                               const std::string& reason) {
    if (phase == "BGE" && reason == "surface_fit_failed") {
        return "BGE wurde angefordert und gestartet, aber kein Kanal konnte einen belastbaren Hintergrund-Surface-Fit anwenden.";
    }
    if (phase == "ASTROMETRY" && reason == "disabled") {
        return "Astrometrie war in der Konfiguration deaktiviert.";
    }
    if (phase == "ASTROMETRY" && reason == "existing_wcs") {
        return "Astrometrie wurde übersprungen, weil bereits eine WCS-Lösung vorhanden war.";
    }
    if (!reason.empty()) {
        return "Die Phase meldete als Grund: " + reason + ".";
    }
    if (status == "skipped") {
        return "Die Phase wurde übersprungen; das Event enthält keinen spezifischeren Grund.";
    }
    if (status == "error" || status == "failed" || status == "aborted") {
        return "Die Phase wurde abgebrochen oder fehlerhaft beendet; Details stehen in den Event-Feldern und Logs.";
    }
    return "Die Phase endete nicht mit Status ok.";
}

std::vector<std::pair<std::string, std::string>> scalar_event_details(const json& ev) {
    static const std::vector<std::string> preferred = {
        "reason", "error", "message", "artifact", "requested", "attempted", "success",
        "have_tile_data",
        "frames_usable", "reg_rejected_frames", "source",
        "stars_used", "stars_matched", "residual_rms"
    };
    std::vector<std::pair<std::string, std::string>> rows;
    for (const auto& key : preferred) {
        if (!ev.contains(key) || ev.at(key).is_null()) continue;
        const std::string value = json_string_or(ev, key.c_str(), "");
        if (!value.empty()) rows.push_back({key, value});
    }
    return rows;
}

std::string render_bge_phase_details(const json& bge) {
    if (!bge.is_object() || bge.empty()) return "";

    std::ostringstream html;
    const json summary = bge.contains("summary") && bge["summary"].is_object()
        ? bge["summary"] : json::object();
    const json cfg = bge.contains("config") && bge["config"].is_object()
        ? bge["config"] : json::object();
    const json classic_cfg = cfg.contains("classic") && cfg["classic"].is_object()
        ? cfg["classic"] : json::object();
    const double min_fraction = classic_cfg.contains("min_valid_sample_fraction_for_apply")
        ? json_number_or(classic_cfg, "min_valid_sample_fraction_for_apply", 0.0)
        : json_number_or(cfg, "min_valid_sample_fraction_for_apply", 0.0);
    const int min_samples = static_cast<int>(classic_cfg.contains("min_valid_samples_for_apply")
        ? json_number_or(classic_cfg, "min_valid_samples_for_apply", 0.0)
        : json_number_or(cfg, "min_valid_samples_for_apply", 0.0));
    
    const std::string tile_metrics_source = json_string_or(bge, "tile_metrics_source", "");
    if (!tile_metrics_source.empty() && tile_metrics_source != "none") {
        const std::string source_label = tile_metrics_source == "reconstruction_output"
            ? "reconstruction output" : tile_metrics_source;
        html << "<p class=\"muted\">BGE input source: <strong>" << html_escape(source_label) << "</strong>.</p>";
    }

    html << "<p class=\"muted\">BGE artifact summary: channels applied "
         << html_escape(json_string_or(summary, "channels_applied", "0")) << "/"
         << html_escape(json_string_or(summary, "channels_total", "0"))
         << ", fit success " << html_escape(json_string_or(summary, "channels_fit_success", "0"))
         << ", valid tile samples " << html_escape(json_string_or(summary, "tile_samples_valid", "0"))
         << "/" << html_escape(json_string_or(summary, "tile_samples_total", "0")) << ".</p>";

    if (min_fraction > 0.0 || min_samples > 0) {
        html << "<p class=\"muted\">Apply guard: mindestens "
             << min_samples << " valide Samples und "
             << format_number(min_fraction * 100.0, 1) << "% valide Sample-Quote pro Kanal.</p>";
    }

    if (bge.contains("channels") && bge["channels"].is_array() && !bge["channels"].empty()) {
        html << "<table class=\"phases\"><thead><tr><th>Channel</th><th>Samples</th><th>Fit</th><th>Applied</th></tr></thead><tbody>";
        for (const auto& ch : bge["channels"]) {
            const double total = json_number_or(ch, "tile_samples_total", 0.0);
            const double valid = json_number_or(ch, "tile_samples_valid", 0.0);
            const double ratio = total > 0.0 ? valid / total : 0.0;
            html << "<tr><td>" << html_escape(json_string_or(ch, "channel", "?")) << "</td>"
                 << "<td>" << html_escape(format_number(valid, 0)) << "/"
                 << html_escape(format_number(total, 0)) << " ("
                 << html_escape(format_number(ratio * 100.0, 1)) << "%)</td>"
                 << "<td>" << (json_bool_or(ch, "fit_success", false) ? "true" : "false") << "</td>"
                 << "<td>" << (json_bool_or(ch, "applied", false) ? "true" : "false") << "</td></tr>";
        }
        html << "</tbody></table>";
    }
    return html.str();
}

std::optional<ReportSection> gen_phase_issue_summary(const std::vector<json>& events,
                                                     const json& status_now,
                                                     const json& bge) {
    struct Issue {
        std::string phase;
        std::string status;
        std::string ts;
        std::string reason;
        std::string description;
        std::vector<std::pair<std::string, std::string>> details;
        std::string extra_html;
    };

    std::vector<Issue> issues;
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") != "phase_end") continue;
        const std::string status = json_string_or(ev, "status", "");
        if (status.empty() || status == "ok") continue;
        const std::string phase = phase_name_from_event(ev);
        const std::string reason = json_string_or(ev, "reason", json_string_or(ev, "error", ""));
        Issue item;
        item.phase = phase.empty() ? "unknown" : phase;
        item.status = status;
        item.ts = json_string_or(ev, "ts", json_string_or(ev, "timestamp", ""));
        item.reason = reason;
        item.description = human_phase_reason(item.phase, status, reason);
        item.details = scalar_event_details(ev);
        if (item.phase == "BGE") item.extra_html = render_bge_phase_details(bge);
        issues.push_back(std::move(item));
    }

    // The phase a run was broken off in has no end in the log.
    if (status_now.contains("phases") && status_now["phases"].is_array()) {
        for (const auto& phase : status_now["phases"]) {
            if (json_string_or(phase, "status", "") != "aborted") continue;
            Issue item;
            item.phase = json_string_or(phase, "phase", "unknown");
            item.status = "aborted";
            item.description = human_phase_reason(item.phase, item.status, "");
            issues.push_back(std::move(item));
        }
    }

    if (issues.empty()) {
        return ReportSection{
            "Phase Issues Summary",
            make_plain_card_html(
                "Abgebrochene oder übersprungene Phasen",
                "<p class=\"muted\">Keine Phase wurde abgebrochen oder übersprungen.</p>",
                "ok")
        };
    }

    std::ostringstream cards;
    for (const auto& issue : issues) {
        std::ostringstream body;
        body << "<p><strong>Status:</strong> " << html_escape(issue.status);
        if (!issue.reason.empty()) body << " · <strong>Reason:</strong> <code>" << html_escape(issue.reason) << "</code>";
        if (!issue.ts.empty()) body << " · <span class=\"muted\">" << html_escape(issue.ts) << "</span>";
        body << "</p>";
        body << "<p>" << html_escape(issue.description) << "</p>";
        if (!issue.details.empty()) {
            body << "<table class=\"kv\"><tbody>";
            for (const auto& [key, value] : issue.details) {
                body << "<tr><th>" << html_escape(key) << "</th><td>" << html_escape(value) << "</td></tr>";
            }
            body << "</tbody></table>";
        }
        body << issue.extra_html;
        const std::string severity = issue.status == "skipped" ? "warn" : "bad";
        cards << make_plain_card_html(issue.phase, body.str(), severity);
    }

    return ReportSection{"Phase Issues Summary", cards.str()};
}

json build_report_summary_json(const fs::path& run_dir,
                               const json& status,
                               const json& artifacts,
                               const std::vector<json>& events) {
    json phase_items = json::array();
    if (status.contains("phases") && status["phases"].is_array()) {
        for (const auto& p : status["phases"]) {
            phase_items.push_back({
                {"phase", json_string_or(p, "phase", "")},
                {"status", json_string_or(p, "status", "")},
                {"progress_percent", percent_value(json_number_or(p, "pct", 0.0))}
            });
        }
    }

    std::map<std::string, int> event_counts;
    for (const auto& ev : events) event_counts[json_string_or(ev, "type", "unknown")] += 1;
    json event_count_items = json::object();
    for (const auto& [key, value] : event_counts) event_count_items[key] = value;

    json artifact_items = json::array();
    if (artifacts.is_array()) {
        for (const auto& item : artifacts) {
            artifact_items.push_back({
                {"path", json_string_or(item, "path", "")},
                {"size_bytes", static_cast<long long>(json_number_or(item, "size", 0.0))}
            });
        }
    }

    return {
        {"run_id", tile_compile::run_id_of_directory(run_dir)},
        {"run_dir", run_dir.string()},
        {"status", json_string_or(status, "status", "unknown")},
        {"current_phase", json_string_or(status, "current_phase", "")},
        {"progress_percent", percent_value(json_number_or(status, "progress", 0.0))},
        {"artifact_count", artifacts.is_array() ? static_cast<int>(artifacts.size()) : 0},
        {"event_count", static_cast<int>(events.size())},
        {"event_counts", event_count_items},
        {"phases", phase_items},
        {"artifacts", artifact_items},
        {"report_format", "inline_svg"},
    };
}

/// The log of a run whose resume was broken off, or still goes on, holds an earlier end. It isn't the last word.
bool has_ended(const json& status) {
    const std::string told = json_string_or(status, "status", "unknown");
    return told == "completed" || told == "failed";
}

std::optional<ReportSection> gen_overview(const fs::path& run_dir,
                                          const json& status,
                                          const json& artifacts,
                                          const std::vector<json>& events) {
    std::vector<std::pair<std::string, std::string>> rows = {
        {"run_id", tile_compile::run_id_of_directory(run_dir)},
        {"run_dir", run_dir.string()},
        {"status", json_string_or(status, "status", "unknown")},
        {"current_phase", json_string_or(status, "current_phase", "")},
        {"progress", format_number(percent_value(json_number_or(status, "progress", 0.0)), 1) + "%"},
    };
    for (const auto& ev : events) {
        const auto type = json_string_or(ev, "type", "");
        if (type == "run_start") {
            const auto input_dir = json_string_or(ev, "input_dir", "");
            const auto discovered = json_string_or(ev, "frames_discovered", "");
            const auto ts = json_string_or(ev, "ts", "");
            if (!input_dir.empty()) rows.push_back({"input_dir", input_dir});
            if (!discovered.empty()) rows.push_back({"frames_discovered", discovered});
            if (!ts.empty()) rows.push_back({"started", ts});
        }
        if (type == "run_end" && has_ended(status)) {
            const auto ts = json_string_or(ev, "ts", "");
            const auto st = json_string_or(ev, "status", "");
            if (!ts.empty()) rows.push_back({"finished", ts});
            if (!st.empty()) rows.push_back({"final_status", st});
        }
    }

    std::ostringstream cards;
    cards << make_plain_card_html("Run Summary", render_kv_table(rows));
    cards << make_plain_card_html("Pipeline Phases", render_phase_summary(status));
    cards << make_plain_card_html("Artifacts", render_artifacts_list(artifacts));
    if (!events.empty()) cards << make_plain_card_html("Recent Events", render_event_tail(events));

    if (cards.str().empty()) return std::nullopt;
    return ReportSection{"Overview", cards.str()};
}

/// @brief Generates timeline.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ReportSection> gen_timeline(const std::vector<json>& events) {
    struct PhaseStart { std::string display_name; double secs; };
    std::map<std::string, PhaseStart> phase_starts;
    std::vector<std::string> labels;
    std::vector<double> durations;
    std::vector<std::string> evals;
    for (const auto& ev : events) {
        const auto type = json_string_or(ev, "type", "");
        const auto display = phase_name_from_event(ev);
        const auto key = phase_match_key(ev);
        const auto ts = json_string_or(ev, "ts", json_string_or(ev, "timestamp", ""));
        if (key.empty() || ts.empty()) continue;
        const auto secs = parse_iso_utc_seconds(ts);
        if (!secs) continue;
        if (type == "phase_start") {
            phase_starts[key] = {display, *secs};
        } else if (type == "phase_end") {
            auto it = phase_starts.find(key);
            if (it == phase_starts.end()) continue;
            const double dt = std::max(0.0, *secs - it->second.secs);
            labels.push_back(it->second.display_name);
            durations.push_back(dt);
            evals.push_back(it->second.display_name + ": " + format_number(dt, 1) + " s");
        }
    }
    if (labels.empty()) return std::nullopt;
    const double total = std::accumulate(durations.begin(), durations.end(), 0.0);
    evals.insert(evals.begin(), "total pipeline time: " + format_number(total, 1) + " s");
    std::vector<ChartBlock> charts = {{
        svg_bar_horizontal(labels, durations, "Pipeline phase durations", "seconds"),
        explain_panel(
            "Pipeline-Laufzeit pro Phase",
            {
                "Jeder Balken zeigt die gemessene Netto-Dauer einer Pipeline-Phase zwischen <code>phase_start</code> und <code>phase_end</code>.",
                "Der Plot beantwortet primär die Frage, <em>wo</em> die Laufzeit verbrannt wird: I/O, Registrierung, lokale Metriken, Rekonstruktion oder nachgelagerte Korrekturen."
            },
            {
                "<span class=\"good\">Unauffälliger Befund:</span> Die meiste Laufzeit liegt in fachlich erwartbaren Phasen wie Registrierung, lokalen Metriken oder Rekonstruktion; diese Schritte skalieren direkt mit Frameanzahl, Bildgröße und Tilezahl.",
                "<span class=\"neutral\">Normaler Befund:</span> Einzelne lange Balken sind plausibel, wenn viele Frames, große Bilder oder viele Tiles verarbeitet wurden; entscheidend ist, ob die lange Phase zum Datenumfang passt.",
                "<span class=\"bad\">Prüfbedarf:</span> Unverhältnismäßig lange Scan-, Load- oder PREWARP-Phasen sprechen eher für I/O-, Pfad- oder Datenlayout-Probleme als für normalen Bildinhalt.",
                "Starke Unterschiede zwischen nominal ähnlichen Phasen können auf Fallbacks, Wiederholungen oder instabile Eingangsdaten hinweisen."
            }
        )
    }};
    return ReportSection{"Pipeline Timeline", make_card_html("Phase durations", charts, evals, "ok")};
}

/// @brief Generates frame usage.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ReportSection> gen_frame_usage(const std::vector<json>& events,
                                             const json& reg,
                                             const json& reg_sampling,
                                             const json& fwd_drizzle) {
    json run_start = json::object();
    json scan_end = json::object();
    json reg_end = json::object();
    json fd_end = json::object();
    for (const auto& ev : events) {
        const auto type = json_string_or(ev, "type", "");
        const auto phase = phase_name_from_event(ev);
        if (type == "run_start") run_start = ev;
        if (type == "phase_end" && phase == "SCAN_INPUT") scan_end = ev;
        if (type == "phase_end" && phase == "REGISTRATION") reg_end = ev;
        if (type == "phase_end" && phase == "FORWARD_DRIZZLE") fd_end = ev;
    }

    const int frames_discovered = static_cast<int>(json_number_or(run_start, "frames_discovered", 0.0));
    const json linearity = scan_end.is_object() && scan_end.contains("linearity") && scan_end["linearity"].is_object()
        ? scan_end["linearity"] : json::object();
    const bool linearity_enabled = json_bool_or(linearity, "enabled", false);
    const int linearity_failed = static_cast<int>(json_number_or(linearity, "failed_frames", 0.0));
    const std::string linearity_action = json_string_or(linearity, "action", "");
    const int frames_after_scan = static_cast<int>(json_number_or(scan_end, "frames_scanned", frames_discovered));

    const json reg_extra = reg.is_object() && reg.contains("extra") && reg["extra"].is_object()
        ? reg["extra"] : json::object();
    const int reg_rejected = static_cast<int>(reg_extra.contains("reg_rejected_frames")
        ? json_number_or(reg_extra, "reg_rejected_frames", 0.0)
        : json_number_or(reg_end, "reg_rejected_frames", 0.0));
    const int frames_cc_negative = static_cast<int>(reg_extra.contains("frames_cc_negative")
        ? json_number_or(reg_extra, "frames_cc_negative", 0.0)
        : json_number_or(reg_end, "frames_cc_negative", 0.0));

    int frames_usable_reg = 0;
    if (reg_sampling.is_object() && reg_sampling.contains("frames") && reg_sampling["frames"].is_array()) {
        for (const auto& f : reg_sampling["frames"]) {
            if (json_bool_or(f, "valid", false)) ++frames_usable_reg;
        }
    }
    if (frames_usable_reg == 0) {
        frames_usable_reg = static_cast<int>(json_number_or(reg_end, "frames_usable", 0.0));
    }
    if (frames_usable_reg == 0) {
        const int num_frames = reg.is_object() && reg.contains("warps") && reg["warps"].is_array()
            ? static_cast<int>(reg["warps"].size())
            : static_cast<int>(json_number_or(reg_end, "num_frames", 0.0));
        if (num_frames > 0) frames_usable_reg = std::max(0, num_frames - reg_rejected);
    }
    const int frames_excluded_negative = static_cast<int>(json_number_or(reg_end, "frames_excluded_negative", frames_cc_negative));
    const int frames_excluded_identity = std::max(0, reg_rejected - frames_excluded_negative);
    int frames_participating = static_cast<int>(json_number_or(fd_end, "v2_frames_participating", 0.0));
    if (frames_participating == 0 && fwd_drizzle.is_object() && fwd_drizzle.contains("throughput") && fwd_drizzle["throughput"].is_object()) {
        frames_participating = static_cast<int>(json_number_or(fwd_drizzle["throughput"], "frames_used", 0.0));
    }

    struct Stage {
        std::string label;
        double count;
        std::string reason;
    };
    std::vector<Stage> stages;
    if (frames_discovered > 0) stages.push_back({"Discovered", static_cast<double>(frames_discovered), "Input scan"});
    if (linearity_enabled) {
        if (linearity_action == "removed" && linearity_failed > 0) {
            stages.push_back({"After linearity", static_cast<double>(frames_after_scan),
                              std::to_string(linearity_failed) + " removed"});
        } else {
            stages.push_back({"After linearity", static_cast<double>(frames_after_scan), "Linearity checked"});
        }
    }
    if (frames_usable_reg > 0) {
        std::vector<std::string> reasons;
        if (frames_excluded_identity > 0) reasons.push_back(std::to_string(frames_excluded_identity) + " rejected/identity");
        if (frames_excluded_negative > 0) reasons.push_back(std::to_string(frames_excluded_negative) + " negative CC");
        const std::string reason = reasons.empty()
            ? "All usable"
            : reasons.front() + (reasons.size() > 1 ? std::string(", ") + reasons.back() : std::string());
        stages.push_back({"Registered usable", static_cast<double>(frames_usable_reg), reason});
    }
    if (frames_participating > 0) {
        stages.push_back({"Forward drizzle", static_cast<double>(frames_participating), "Participating frames"});
    }
    if (stages.size() < 2) return std::nullopt;

    std::vector<std::string> evals;
    std::vector<std::string> labels;
    std::vector<double> counts;
    std::vector<std::string> colors;
    const double max_count = stages.front().count > 0.0 ? stages.front().count : 1.0;
    for (const auto& stage : stages) {
        labels.push_back(stage.label);
        counts.push_back(stage.count);
        const double retention = stage.count / max_count;
        colors.push_back(retention > 0.8 ? "#4ade80" : retention > 0.5 ? "#fbbf24" : "#f87171");
        evals.push_back(stage.label + ": " + format_number(stage.count, 0) + " (" + stage.reason + ")");
    }

    std::vector<std::string> loss_labels;
    std::vector<double> loss_values;
    std::vector<std::string> loss_colors;
    if (linearity_enabled && linearity_action == "removed" && linearity_failed > 0) {
        loss_labels.push_back("Linearity");
        loss_values.push_back(static_cast<double>(linearity_failed));
        loss_colors.push_back("#f87171");
    }
    if (frames_excluded_identity > 0) {
        loss_labels.push_back("Identity fallback");
        loss_values.push_back(static_cast<double>(frames_excluded_identity));
        loss_colors.push_back("#fbbf24");
    }
    if (frames_excluded_negative > 0) {
        loss_labels.push_back("Negative CC");
        loss_values.push_back(static_cast<double>(frames_excluded_negative));
        loss_colors.push_back("#f472b6");
    }
    if (frames_usable_reg > 0) {
        loss_labels.push_back("Used");
        loss_values.push_back(static_cast<double>(frames_usable_reg));
        loss_colors.push_back("#4ade80");
    }

    std::vector<ChartBlock> charts = {{
        svg_bar_horizontal(labels, counts, "Frame usage funnel", "frames", colors),
        explain_panel(
            "Frame-Funnel",
            {
                "Der Funnel zeigt, wie viele Frames nach den wichtigsten Akzeptanzstufen übrig bleiben: entdeckt, nach Scan/Linearity, nach Registrierung und ggf. vor der Synthetik.",
                "Damit wird sofort sichtbar, ob Verluste früh im Intake oder erst später durch Registrierung und Qualitätsfilter entstehen."
            },
            {
                "<span class=\"good\">Unauffälliger Befund:</span> Die Framezahl fällt von links nach rechts nur moderat ab; besonders zwischen Scan und Registrierung bleibt der größte Teil des Materials nutzbar.",
                "<span class=\"neutral\">Normaler Befund:</span> Kleine Verluste durch Linearity-Checks oder CC-basierte Ablehnung sind erwartbar, weil die Pipeline einzelne problematische Frames bewusst aussortiert.",
                "<span class=\"bad\">Prüfbedarf:</span> Ein starker Einbruch vor oder nach der Registrierung bedeutet, dass ein großer Teil des Datensatzes geometrisch oder photometrisch nicht robust verwertbar war.",
                "Die Balkenfarbe codiert die Retention relativ zur Anfangsmenge: grün = hoch, gelb = merklicher Verlust, rot = kritischer Verlust."
            }
        )
    }};
    if (!loss_labels.empty()) {
        charts.push_back({
            svg_pie(loss_labels, loss_values, loss_colors, "Frame loss breakdown"),
            explain_panel(
                "Verlustursachen",
                {
                    "Das Kreisdiagramm zerlegt alle erkannten Frames in effektiv genutztes Material und die wichtigsten Verlustursachen, etwa Linearity-Ausschluss, Identity-Fallbacks oder negative Registrierungs-CC-Werte.",
                    "Damit wird nicht nur sichtbar, <em>wie viel</em> Material verloren ging, sondern auch, <em>warum</em> es aus der weiteren Verarbeitung herausgefallen ist."
                },
                {
                    "<span class=\"good\">Unauffälliger Befund:</span> Ein großer grüner Anteil bedeutet, dass viele Frames effektiv genutzt wurden und die späteren Pipeline-Stufen statistisch gut abgestützt sind.",
                    "<span class=\"neutral\">Normaler Befund:</span> Kleinere gelbe Segmente sind typische Verluste durch vorsichtige Linearity-Prüfung, Registrierung oder konservative Qualitätsfilter.",
                    "<span class=\"bad\">Prüfbedarf:</span> Große nicht-grüne Segmente weisen auf Akquisitionsprobleme, Wolken, Drift, starke Transparenzwechsel oder eine schwache Registrierbarkeit des Materials hin."
                }
            )
        });
    }
    return ReportSection{"Frame Usage", make_card_html("Frame retention", charts, evals, infer_status(evals))};
}

/// @brief Generates normalization.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ReportSection> gen_normalization(const json& norm) {
    if (!norm.is_object() || norm.empty()) return std::nullopt;
    const std::string mode = json_string_or(norm, "mode", "MONO");
    std::vector<std::string> evals = {"mode: " + mode};
    std::vector<ChartBlock> charts;

    const auto b_mono = json_double_array(norm.value("B_mono", json::array()));
    const auto b_r = json_double_array(norm.value("B_r", json::array()));
    const auto b_g = json_double_array(norm.value("B_g", json::array()));
    const auto b_b = json_double_array(norm.value("B_b", json::array()));

    if (mode == "OSC" && (!b_r.empty() || !b_g.empty() || !b_b.empty())) {
        charts.push_back({
            svg_multi_timeseries({{"R", b_r}, {"G", b_g}, {"B", b_b}}, "Per-channel background level", "background"),
            explain_panel(
                "Hintergrund pro OSC-Kanal",
                {
                    "Der Plot zeigt den geschätzten Himmelshintergrund pro Frame getrennt nach R-, G- und B-Kanal.",
                    "Er ist wichtig, um Transparenzwechsel, Mondlicht, Farbgradienten und kanalabhängige Hintergrundverschiebungen früh zu erkennen."
                },
                {
                    "<span class=\"good\">Unauffälliger Befund:</span> Die R-, G- und B-Kanäle bleiben über die Session relativ stabil und zeigen eine ähnliche zeitliche Form; die spätere Normalisierung muss dann nur moderate Korrekturen leisten.",
                    "<span class=\"neutral\">Normaler Befund:</span> Driften alle Kanäle gemeinsam und langsam in dieselbe Richtung, passt das häufig zu langsam veränderlichen Aufnahmebedingungen wie zunehmender Luftfeuchte, sinkender Objekt-Höhe, Mondlicht oder Himmelsaufhellung.",
                    "<span class=\"bad\">Prüfbedarf:</span> Harte Sprünge, voneinander entkoppelte Kanäle oder große Offset-Unterschiede sprechen für Wolken, Gradienten, Farbverschiebungen oder einzelne problematische Aufnahmeabschnitte.",
                    "Die Normalisierung muss genau diese Unterschiede später kompensieren; je stärker die Schwankung, desto wichtiger ist der Schritt."
                }
            )
        });
        for (const auto& item : std::vector<std::pair<std::string, std::vector<double>>>{{"R", b_r}, {"G", b_g}, {"B", b_b}}) {
            const auto s = basic_stats(item.second);
            if (s.n > 0) {
                evals.push_back(item.first + ": median=" + format_number(s.median, 4) +
                                ", std=" + format_number(s.std_dev, 4) +
                                ", range=[" + format_number(s.min, 4) + ", " + format_number(s.max, 4) + "]");
            }
        }
    } else if (!b_mono.empty()) {
        charts.push_back({
            svg_timeseries(b_mono, "Background level", "background"),
            explain_panel(
                "Mono-Hintergrund",
                {
                    "Dies ist der globale Hintergrundschätzer pro Frame für MONO-Daten.",
                    "Der Verlauf zeigt, ob der Datensatz über die Session hinweg photometrisch stabil geblieben ist."
                },
                {
                    "<span class=\"good\">Unauffälliger Befund:</span> Der Hintergrund bleibt nahe am Median und schwankt nur kleinräumig; der Stack wird dadurch photometrisch gleichmäßig gestützt.",
                    "<span class=\"neutral\">Normaler Befund:</span> Eine langsame Drift ist oft noch gut handhabbar, weil sie durch Hintergrundnormalisierung und Gewichtung abgefedert werden kann.",
                    "<span class=\"bad\">Prüfbedarf:</span> Harte Peaks oder Einbrüche deuten typischerweise auf Wolken, wechselnde Lichtverschmutzung, Tau oder andere Transparenzsprünge hin."
                }
            )
        });
        const auto s = basic_stats(b_mono);
        if (s.n > 0) {
            evals.push_back("mono: median=" + format_number(s.median, 4) +
                            ", std=" + format_number(s.std_dev, 4));
        }
    }

    const auto p_mono = json_double_array(norm.value("P_mono", json::array()));
    const auto p_r = json_double_array(norm.value("P_r", json::array()));
    const auto p_g = json_double_array(norm.value("P_g", json::array()));
    const auto p_b = json_double_array(norm.value("P_b", json::array()));
    if (mode == "OSC" && (!p_r.empty() || !p_g.empty() || !p_b.empty())) {
        charts.push_back({
            svg_multi_timeseries({{"R", p_r}, {"G", p_g}, {"B", p_b}}, "Per-channel photometric scale", "scale P"),
            explain_panel(
                "Photometrische Skalierung pro OSC-Kanal",
                {
                    "Zeigt den multiplikativen Transparenz-/Skalenfaktor P pro Frame getrennt für R, G und B.",
                    "Abweichungen spiegeln Luftmasse, dünne Bewölkung oder Transparenzwechsel wider."
                },
                {
                    "<span class=\"good\">Unauffälliger Befund:</span> Werte nahe 1 mit ruhigem Verlauf.",
                    "<span class=\"bad\">Prüfbedarf:</span> Starke Einbrüche oder Ausreißer deuten auf Wolken oder Extinktionssprünge hin."
                }
            )
        });
        for (const auto& item : std::vector<std::pair<std::string, std::vector<double>>>{{"P_R", p_r}, {"P_G", p_g}, {"P_B", p_b}}) {
            const auto s = basic_stats(item.second);
            if (s.n > 0) evals.push_back(item.first + ": median=" + format_number(s.median, 4) + ", std=" + format_number(s.std_dev, 4));
        }
    } else if (!p_mono.empty()) {
        charts.push_back({
            svg_timeseries(p_mono, "Photometric scale", "scale P"),
            explain_panel(
                "Photometrische Skalierung (MONO)",
                {
                    "Multiplikativer Skalenfaktor P pro Frame für MONO-Daten.",
                    "Macht Transparenz- und Extinktionsschwankungen über die Session sichtbar."
                },
                {
                    "<span class=\"good\">Unauffälliger Befund:</span> Stabil nahe 1.",
                    "<span class=\"bad\">Prüfbedarf:</span> Starke Einbrüche sprechen für Wolken oder Tau."
                }
            )
        });
        const auto s = basic_stats(p_mono);
        if (s.n > 0) evals.push_back("P_mono: median=" + format_number(s.median, 4) + ", std=" + format_number(s.std_dev, 4));
    }

    if (charts.empty()) return std::nullopt;
    return ReportSection{"Normalization", make_card_html("Background levels", charts, evals, infer_status(evals))};
}

/// @brief Generates global metrics.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ReportSection> gen_global_metrics(const json& gm) {
    if (!gm.is_object() || !gm.contains("metrics") || !gm["metrics"].is_array() || gm["metrics"].empty()) return std::nullopt;

    std::vector<double> bg, noise, grad, gw, fwhm, wfwhm, fwhm_x, fwhm_y, roundness, star_count, sky_grad;
    for (const auto& m : gm["metrics"]) {
        bg.push_back(json_number_or(m, "background", NAN));
        noise.push_back(json_number_or(m, "noise", NAN));
        grad.push_back(json_number_or(m, "gradient_energy", NAN));
        gw.push_back(json_number_or(m, "global_weight", NAN));
        fwhm.push_back(json_number_or(m, "fwhm", NAN));
        wfwhm.push_back(json_number_or(m, "wfwhm", NAN));
        fwhm_x.push_back(json_number_or(m, "fwhm_x", NAN));
        fwhm_y.push_back(json_number_or(m, "fwhm_y", NAN));
        roundness.push_back(json_number_or(m, "roundness", NAN));
        star_count.push_back(json_number_or(m, "star_count", NAN));
        sky_grad.push_back(json_number_or(m, "sky_gradient", NAN));
    }

    std::vector<ChartBlock> charts = {
        {svg_timeseries(bg, "Frame background level", "background"), explain_panel(
            "Frame-Hintergrund",
            {
                "Zeigt den mittleren Hintergrund jedes Frames nach dem Scan-/Metrikschritt.",
                "Der Plot beantwortet, wie stabil der Himmelshintergrund über die Session war und welche Frames photometrisch auffällig sind."
            },
            {
                "<span class=\"good\">Gut:</span> Gleichmäßiger Verlauf nahe am Median.",
                "<span class=\"bad\">Auffällig:</span> Peaks oder starke Drift sprechen für Wolken, Tau, Mondlicht oder Lichtverschmutzungswechsel.",
                "Frames mit problematischem Hintergrund werden im globalen Gewicht später deutlich abgestraft."
            }
        )},
        {svg_timeseries(noise, "Frame noise level", "noise", "#f87171"), explain_panel(
            "Rauschpegel pro Frame",
            {
                "Dies ist ein robuster Rauschschätzer für jedes Einzelbild.",
                "Hohe Werte bedeuten nicht automatisch schlechte Sterne, aber ein schlechteres Signal-Rausch-Verhältnis und damit geringeren Nutzwert im Stack."
            },
            {
                "<span class=\"good\">Gut:</span> Niedriger und relativ stabiler Rauschlevel.",
                "<span class=\"neutral\">Neutral:</span> Etwas Streuung ist bei realen Bedingungen normal.",
                "<span class=\"bad\">Auffällig:</span> Einzelne hohe Spitzen deuten oft auf Wolken, instabile Transparenz oder sehr schwache Frames."
            }
        )},
        {svg_timeseries(grad, "Frame gradient energy", "gradient", "#4ade80"), explain_panel(
            "Gradientenenergie",
            {
                "Die Gradientenenergie misst, wie viel Struktur, Kantenenergie und lokaler Detailkontrast im Frame steckt.",
                "Sie reagiert sowohl auf echte Schärfe als auch auf störende Strukturen wie Wolkenkanten und ist deshalb bewusst nur als Einzelmetrik zu lesen, nicht als Gesamtnote."
            },
            {
                "<span class=\"good\">Gut:</span> Hohe Werte sind nur dann positiv, wenn gleichzeitig FWHM, Hintergrund und Rauschen ebenfalls plausibel gut aussehen.",
                "<span class=\"neutral\">Neutral:</span> Ein isoliert hoher Gradient ist noch kein Qualitätsbeweis, sondern nur ein Hinweis auf viel lokale Struktur.",
                "<span class=\"bad\">Auffällig:</span> Hohe Gradientenspitzen bei gleichzeitig schlechtem Hintergrund oder hohem Rauschen kommen oft von Wolken, Gradienten oder unruhigen Strukturen und nicht von echter Bildqualität."
            }
        )},
        {svg_timeseries(gw, "Global frame weight", "weight", "#fbbf24"), explain_panel(
            "Globales Frame-Gewicht",
            {
                "Dies ist das kombinierte globale Qualitätsgewicht, mit dem der Frame später in der Pipeline bewertet wird.",
                "Es verdichtet Hintergrund, Rauschen und Strukturinformation zu einer einzelnen Nutzbarkeitskennzahl und ist damit die bereinigte Gesamtaussage über die Verwendbarkeit eines Frames."
            },
            {
                "<span class=\"good\">Gut:</span> Hohe Werte markieren Frames, bei denen die Gesamtkombination aus niedrigem Hintergrund, niedrigem Rauschen und brauchbarer Struktur stimmt.",
                "<span class=\"neutral\">Neutral:</span> Eine gewisse Streuung ist bei wechselnden Bedingungen normal, weil nicht jeder Frame gleich gut ist.",
                "<span class=\"bad\">Auffällig:</span> Viele sehr niedrige Gewichte bedeuten, dass ein relevanter Teil des Datensatzes in der Gesamtschau nur schwach oder problematisch ist, selbst wenn einzelne Einzelmetriken zeitweise gut aussahen."
            }
        )},
        {svg_histogram(gw, "Global weight distribution", "weight", "#fbbf24"), explain_panel(
            "Verteilung der globalen Gewichte",
            {
                "Das Histogramm zeigt, wie die Einzelgewichte über alle Frames verteilt sind.",
                "Es hilft zu unterscheiden, ob der Datensatz homogen gut, zweigeteilt oder breit streuend problematisch ist."
            },
            {
                "<span class=\"good\">Gut:</span> Ein kompakter Peak im oberen Bereich bedeutet gleichmäßig gutes Material.",
                "<span class=\"neutral\">Neutral:</span> Eine zweigipflige Verteilung weist oft auf gute und schlechte Subsets innerhalb derselben Session hin.",
                "<span class=\"bad\">Auffällig:</span> Eine breite linke Flanke oder viele sehr kleine Gewichte sprechen für viele schwache Frames."
            }
        )},
        {svg_timeseries(fwhm, "FWHM per frame", "FWHM (px)", "#c084fc"), explain_panel(
            "FWHM pro Frame",
            {
                "Die FWHM beschreibt die Sternbreite in Pixeln und ist einer der direktesten Schärfe-Indikatoren im Datensatz.",
                "Niedrige FWHM bedeutet kompakte Sterne, hohe FWHM steht für Seeing-, Fokus- oder Nachführprobleme."
            },
            {
                "<span class=\"good\">Gut:</span> Niedrige und möglichst stabile Werte.",
                "<span class=\"neutral\">Neutral:</span> Sanfte Trends können echtes Seeing-Drift über die Nacht zeigen.",
                "<span class=\"bad\">Auffällig:</span> Hohe Peaks oder breite Streuung bedeuten deutliche Unschärfephasen."
            }
        )},
        {svg_timeseries(roundness, "Roundness per frame", "roundness", "#22d3ee"), explain_panel(
            "Sternrundheit",
            {
                "Die Rundheit beschreibt, wie kreisförmig die Sternprofile sind; Werte nahe 1 sind ideal.",
                "Sie reagiert besonders auf Trackingfehler, Wind, Verkippung oder systematische Sternelongation."
            },
            {
                "<span class=\"good\">Gut:</span> Werte nahe 1 mit geringer Streuung.",
                "<span class=\"neutral\">Neutral:</span> Leichte Abweichungen sind tolerierbar, wenn sie nicht systematisch wegdriften.",
                "<span class=\"bad\">Auffällig:</span> Niedrige oder stark schwankende Werte deuten auf elongierte Sterne und mechanische/geometrische Probleme hin."
            }
        )},
        {svg_timeseries(star_count, "Detected stars per frame", "stars", "#fde047"), explain_panel(
            "Erkannte Sterne",
            {
                "Der Plot zeigt, wie viele Sterne im jeweiligen Frame robust detektiert wurden.",
                "Er ist ein schneller Proxy für Transparenz, Fokus und Nutzbarkeit des Materials."
            },
            {
                "<span class=\"good\">Gut:</span> Hohe und stabile Sternanzahl.",
                "<span class=\"neutral\">Neutral:</span> Moderate Schwankungen je nach Feldinhalt oder Seeing sind normal.",
                "<span class=\"bad\">Auffällig:</span> Einbrüche sprechen oft für Wolken, Defokus, Tau oder starke Hintergrundprobleme."
            }
        )},
        {svg_scatter(fwhm, roundness, star_count, "FWHM vs roundness", "FWHM (px)", "roundness", "plasma", "Stars"), explain_panel(
            "FWHM gegen Rundheit",
            {
                "Jeder Punkt repräsentiert einen Frame. Die Position kombiniert zwei zentrale Sternqualitätsmetriken: Schärfe und Form.",
                "Die Farbskala codiert die detektierte Sternanzahl pro Frame (niedrig bis hoch)."
            },
            {
                "<span class=\"good\">Gut:</span> Ein kompakter Cluster bei niedriger FWHM, hoher Sternanzahl und Rundheit nahe 1.",
                "<span class=\"neutral\">Neutral:</span> Mehrere Cluster können auf unterschiedliche Wetter- oder Fokusphasen hindeuten.",
                "<span class=\"bad\">Auffällig:</span> Ausreißer mit hoher FWHM, geringer Sternanzahl und schlechter Rundheit sind die schwächsten Frames im Datensatz."
            }
        )},
    };

    std::vector<std::string> evals;
    evals.push_back("frames: " + std::to_string(gm["metrics"].size()));
    if (gm.contains("weights") && gm["weights"].is_object()) {
        const auto& w = gm["weights"];
        std::string ws = "weights: bg=" + json_string_or(w, "background", "?") +
                         ", noise=" + json_string_or(w, "noise", "?") +
                         ", grad=" + json_string_or(w, "gradient", "?");
        if (w.contains("fwhm")) ws += ", fwhm=" + json_string_or(w, "fwhm", "?");
        if (w.contains("roundness")) ws += ", roundness=" + json_string_or(w, "roundness", "?");
        if (w.contains("star_count")) ws += ", stars=" + json_string_or(w, "star_count", "?");
        evals.push_back(ws);
    }
    const auto s_w = basic_stats(gw);
    if (s_w.n > 0) {
        evals.push_back("G(f): median=" + format_number(s_w.median, 4) +
                        ", min=" + format_number(s_w.min, 4) +
                        ", max=" + format_number(s_w.max, 4));
        if (s_w.min > 0.0 && s_w.max / s_w.min > 50.0) evals.push_back("WARNING: extremely wide weight distribution");
    }
    const auto s_f = basic_stats(fwhm);
    if (s_f.n > 0) evals.push_back("FWHM: median=" + format_number(s_f.median, 2) + " px");
    const auto s_wf = basic_stats(wfwhm);
    if (s_wf.n > 0) evals.push_back("wFWHM: median=" + format_number(s_wf.median, 2) + " px");
    const auto s_fx = basic_stats(fwhm_x);
    const auto s_fy = basic_stats(fwhm_y);
    if (s_fx.n > 0 && s_fy.n > 0) {
        evals.push_back("FWHM_x / FWHM_y: median=" + format_number(s_fx.median, 2) + " / " + format_number(s_fy.median, 2) + " px");
    }
    const auto s_r = basic_stats(roundness);
    if (s_r.n > 0) {
        evals.push_back("roundness: median=" + format_number(s_r.median, 3));
        if (s_r.median < 0.7) evals.push_back("WARNING: low median roundness");
    }
    const auto s_s = basic_stats(star_count);
    if (s_s.n > 0) evals.push_back("star count: median=" + format_number(s_s.median, 0));
    const auto s_sg = basic_stats(sky_grad);
    if (s_sg.n > 0) evals.push_back("sky gradient: median=" + format_number(s_sg.median, 4));

    return ReportSection{"Pipeline-wide Frame Metrics", make_card_html("Input-frame quality metrics", charts, evals, infer_status(evals))};
}

/// @brief Generates registration.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ReportSection> gen_registration(const json& reg) {
    if (!reg.is_object() || !reg.contains("warps") || !reg["warps"].is_array() || reg["warps"].empty()) return std::nullopt;
    std::vector<double> ccs = json_double_array(reg.value("cc", json::array()));
    std::vector<double> tx, ty, rotations, scales;
    for (const auto& w : reg["warps"]) {
        const double tx_v = json_number_or(w, "tx", NAN);
        const double ty_v = json_number_or(w, "ty", NAN);
        const double a00 = json_number_or(w, "a00", 1.0);
        const double a01 = json_number_or(w, "a01", 0.0);
        tx.push_back(tx_v);
        ty.push_back(ty_v);
        rotations.push_back(std::atan2(a01, a00) * 180.0 / 3.14159265358979323846);
        scales.push_back(std::sqrt(a00 * a00 + a01 * a01));
    }

    std::vector<ChartBlock> charts = {
        {svg_scatter(tx, ty, ccs, "Translation scatter", "tx (px)", "ty (px)", "plasma", "CC"), explain_panel(
            "Translations-Scatter",
            {
                "Jeder Punkt zeigt die erkannte Verschiebung eines Frames relativ zum Referenzframe in x- und y-Richtung.",
                "Die Farbskala codiert den Registrierungs-Korrelationskoeffizienten (CC) jedes Frames."
            },
            {
                "<span class=\"good\">Gut:</span> Kompakte Punktwolke mit hohen CC-Werten ohne starke Ausreißer.",
                "<span class=\"neutral\">Neutral:</span> Eine langsame gerichtete Drift ist bei Session-Drift möglich.",
                "<span class=\"bad\">Auffällig:</span> Große Streuung, isolierte Cluster oder niedrige CC-Werte sprechen für instabile Nachführung, Wind oder problematische Registrierung."
            }
        )},
        {svg_multi_timeseries({{"tx", tx}, {"ty", ty}}, "Translation over time", "shift (px)"), explain_panel(
            "Translation über die Zeit",
            {
                "Hier werden die Registrierungsverschiebungen als Zeitreihe getrennt für tx und ty gezeigt.",
                "Das macht sichtbar, ob die Montierung gleichmäßig driftet oder ob es abrupte Sprünge gab."
            },
            {
                "<span class=\"good\">Gut:</span> Ruhige, langsam verlaufende Kurven.",
                "<span class=\"bad\">Auffällig:</span> Stufen, Sprünge oder chaotische Zickzack-Muster deuten auf Tracking- oder Matching-Probleme hin."
            }
        )},
        {svg_histogram(ccs, "Registration CC distribution", "CC", "#4ade80"), explain_panel(
            "Registrierungs-CC",
            {
                "Das Histogramm zeigt die Verteilung des Registrierungs-Korrelationskoeffizienten über alle Einzelbilder.",
                "Der CC-Wert beschreibt, wie zuverlässig ein Einzelbild geometrisch und photometrisch zum Referenzbild passt."
            },
            {
                "<span class=\"good\">Unauffälliger Befund:</span> Eine enge Häufung bei hohen CC-Werten bedeutet, dass die meisten Einzelbilder stabil und eindeutig auf das Referenzbild registriert werden konnten.",
                "<span class=\"neutral\">Normaler Befund:</span> Ein kleiner linker Ausläufer ist bei schwierigen Sessions plausibel, solange nur wenige Einzelbilder deutlich schwächer korrelieren.",
                "<span class=\"bad\">Prüfbedarf:</span> Viele niedrige CC-Werte bedeuten, dass zahlreiche Einzelbilder geometrisch oder photometrisch nur unsicher zum Referenzbild passen; typische Ursachen sind Wolken, Drift, schwache Sterne, Fokusänderungen oder wechselnde Transparenz."
            }
        )},
        {svg_timeseries(rotations, "Rotation angle", "deg", "#f87171"), explain_panel(
            "Rotation pro Frame",
            {
                "Zeigt den relativen Rotationswinkel jedes Frames gegenüber dem Referenzframe.",
                "Besonders relevant bei Feldrotation, Alt/Az-Aufnahmen oder langen Sessions mit Rotationsanteil."
            },
            {
                "<span class=\"good\">Gut:</span> Kleiner und glatter Verlauf, wenn kaum Rotation erwartet wird.",
                "<span class=\"neutral\">Neutral:</span> Gleichmaessige monotone Rotation kann physikalisch normal sein.",
                "<span class=\"bad\">Auffällig:</span> Sprunghafte Richtungswechsel oder starke Ausreißer sprechen eher für Registrierungsinstabilität als für echte Geometrie."
            }
        )},
        {svg_timeseries(scales, "Scale factor", "scale", "#fbbf24"), explain_panel(
            "Skalenfaktor",
            {
                "Der Plot zeigt, ob Frames relativ zum Referenzframe vergrößert oder verkleinert werden mussten.",
                "Skalendrift ist oft ein Hinweis auf Fokuswanderung, Atmosphaerik oder inkonsistente Geometrie."
            },
            {
                "<span class=\"good\">Gut:</span> Werte nahe 1 mit geringer Streuung.",
                "<span class=\"bad\">Auffällig:</span> Systematische Drift oder starke Ausreißer deuten auf optische/geometrische Instabilität hin."
            }
        )},
    };

    std::vector<std::string> evals = {
        "frames: " + json_string_or(reg, "num_frames", "?") +
        ", scale: " + json_string_or(reg, "scale", "?") +
        ", ref_frame: " + json_string_or(reg, "ref_frame", "?")
    };
    const auto s_cc = basic_stats(ccs);
    if (s_cc.n > 0) {
        evals.push_back("CC: median=" + format_number(s_cc.median, 4) +
                        ", min=" + format_number(s_cc.min, 4) +
                        ", max=" + format_number(s_cc.max, 4));
        int bad = 0;
        for (double v : ccs) if (std::isfinite(v) && v < 0.5) ++bad;
        if (bad > 0) evals.push_back("WARNING: " + std::to_string(bad) + " frames with CC < 0.5");
    }
    const auto s_tx = basic_stats(tx);
    const auto s_ty = basic_stats(ty);
    if (s_tx.n > 0) evals.push_back("tx range=[" + format_number(s_tx.min, 2) + ", " + format_number(s_tx.max, 2) + "]");
    if (s_ty.n > 0) evals.push_back("ty range=[" + format_number(s_ty.min, 2) + ", " + format_number(s_ty.max, 2) + "]");

    const json extra = reg.contains("extra") && reg["extra"].is_object() ? reg["extra"] : json::object();
    const json diag = extra.contains("diag") && extra["diag"].is_object() ? extra["diag"] : json::object();
    if (diag.contains("reg_source_counts") && diag["reg_source_counts"].is_object() && !diag["reg_source_counts"].empty()) {
        std::vector<std::string> src_labels;
        std::vector<double> src_vals;
        for (auto it = diag["reg_source_counts"].begin(); it != diag["reg_source_counts"].end(); ++it) {
            if (!it.value().is_number()) continue;
            const double v = it.value().get<double>();
            if (v > 0.0) {
                src_labels.push_back(it.key());
                src_vals.push_back(v);
            }
        }
        if (!src_labels.empty()) {
            charts.push_back({svg_bar_horizontal(src_labels, src_vals, "Registration cascade sources", "frames"), explain_panel(
                "Registrierungs-Kaskade",
                {
                    "Zeigt, über welche Stufe der Registrierungs-Kaskade die einzelnen Frames erfolgreich ausgerichtet wurden."
                },
                {
                    "<span class=\"good\">Gut:</span> Hoher Anteil über direkte globale Registrierung.",
                    "<span class=\"bad\">Auffällig:</span> Viele Fallback- oder ungelöste Frames weisen auf schwache Sterne, starke Rotation oder Wolken hin."
                }
            )});
        }
    }
    if (reg.contains("star_residuals") && reg["star_residuals"].is_array() && !reg["star_residuals"].empty()) {
        std::vector<double> res_med, res_p90;
        for (const auto& sr : reg["star_residuals"]) {
            res_med.push_back(json_number_or(sr, "median_px", NAN));
            res_p90.push_back(json_number_or(sr, "p90_px", NAN));
        }
        const auto s_rm = basic_stats(res_med);
        if (s_rm.n > 0) {
            charts.push_back({svg_multi_timeseries({{"median_px", res_med}, {"p90_px", res_p90}}, "Star registration residuals", "residual (px)"), explain_panel(
                "Stern-Registrierungsresiduen",
                {
                    "Median und p90 der Stern-Ausrichtungsfehler (in Pixeln) pro Frame nach der Registrierung."
                },
                {
                    "<span class=\"good\">Gut:</span> Subpixel-Residuen (< 0,5 px).",
                    "<span class=\"bad\">Auffällig:</span> Hohe p90-Residuen deuten auf Feldverzerrung, Nachführfehler oder ungenaues Modell hin."
                }
            )});
            evals.push_back("star residual median: " + format_number(s_rm.median, 3) + " px (max=" + format_number(s_rm.max, 3) + " px)");
        }
    }
    if (diag.contains("effective_engine") && diag["effective_engine"].is_string()) {
        evals.push_back("engine: " + diag["effective_engine"].get<std::string>() +
                        ", model: " + json_string_or(diag, "effective_transform_model", "?"));
    }
    if (extra.contains("reg_rejected_frames")) {
        evals.push_back("rejected frames: " + json_string_or(extra, "reg_rejected_frames", "0"));
    }
    if (diag.contains("meridian_flip_detected") && json_bool_or(diag, "meridian_flip_detected", false)) {
        evals.push_back("meridian flip detected: true");
    }
    if (extra.contains("dithering") && extra["dithering"].is_object()) {
        evals.push_back("dithering detected fraction: " + format_number(json_number_or(extra["dithering"], "detected_fraction", 0.0) * 100.0, 1) + "%");
    }

    return ReportSection{"Global Registration", make_card_html("Frame alignment", charts, evals, infer_status(evals))};
}

/// @brief Generates the single-method CFA-forward-drizzle / multiband section.
/// @details Plan M8 (§23.1): surface the reconstruction contract from
/// `forward_drizzle.json` (+ the coverage gate from `sampling_geometry.json`) so
/// the displayed numbers can be checked against the actual run artifacts ---
/// coverage & geometry, candidate selection & gates, flux space & pixel scale,
/// noise diagnostics, resources & throughput, per-band alpha confidence.
std::optional<ReportSection> gen_forward_drizzle(const json& fd, const json& sg,
                                                 const std::vector<json>& events) {
    if (!fd.is_object() || !fd.contains("geometry")) return std::nullopt;
    json fd_end = json::object();
    json astrometry_end = json::object();
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") != "phase_end") continue;
        const auto ph = phase_name_from_event(ev);
        if (ph == "FORWARD_DRIZZLE") fd_end = ev;
        else if (ph == "ASTROMETRY") astrometry_end = ev;
    }

    auto row = [](const std::string& k, const std::string& v) {
        return std::make_pair(k, v);
    };
    auto num = [](const json& o, const char* k, int prec = 3) -> std::string {
        if (!o.is_object() || !o.contains(k) || !o[k].is_number()) return "n/a";
        return format_number(o[k].get<double>(), prec);
    };
    auto b2s = [](bool v) { return std::string(v ? "yes" : "no"); };
    // A validation metric serialises {value:null|number, applicable, sample_count,
    // reason_if_not_applicable?}. Render the number, or "n/a" plus the reason.
    auto metric_cell = [&](const json& m) -> std::string {
        if (!m.is_object()) return "&mdash;";
        if (m.value("applicable", false) && m.contains("value") && m["value"].is_number()) {
            std::string s = format_number(m["value"].get<double>(), 4);
            if (m.contains("ci_low") && m.contains("ci_high") && m["ci_low"].is_number()) {
                s += " [" + format_number(m["ci_low"].get<double>(), 3) + ", " +
                     format_number(m["ci_high"].get<double>(), 3) + "]";
            }
            return s;
        }
        std::string r = m.value("reason_if_not_applicable", std::string());
        return r.empty() ? std::string("n/a") : ("n/a (" + r + ")");
    };

    const json& geom = fd["geometry"];
    const json cg = (sg.is_object() && sg.contains("coverage_gate")) ? sg["coverage_gate"]
                                                                     : json::object();
    std::ostringstream cards;

    // ---- Card 1: Coverage & geometry -------------------------------------------
    {
        std::vector<std::pair<std::string, std::string>> kv = {
            row("Pipeline method", json_string_or(fd, "pipeline_method", "?")),
            row("Contract version", std::to_string(static_cast<long long>(
                    json_number_or(fd, "pipeline_contract_version", 0.0)))),
            row("Source (px)", num(geom, "source_width", 0) + " x " + num(geom, "source_height", 0)),
            row("Reconstruction (px)", num(geom, "reconstruction_width", 0) + " x " +
                    num(geom, "reconstruction_height", 0)),
            row("Internal scale", num(geom, "internal_scale", 0)),
            row("Output scale", num(geom, "output_scale", 0) + " (applied: " +
                    b2s(json_bool_or(geom, "output_scale_applied", false)) + ")"),
            row("Kernel", json_string_or(geom, "kernel", "?")),
            row("pixfrac", num(geom, "pixfrac", 3)),
            row("Pixels supported", std::to_string(static_cast<long long>(
                    json_number_or(fd, "pixels_supported", 0.0)))),
            row("Luma definition", json_string_or(fd, "luma_definition", "?")),
            row("Coverage geometry hash", json_string_or(fd, "coverage_geometry_hash", "?").substr(0, 16)),
        };
        std::vector<std::string> evals;
        std::string status = "ok";
        if (cg.is_object() && !cg.empty()) {
            const bool passed = json_bool_or(cg, "passed", false);
            evals.push_back(std::string("coverage gate: ") + (passed ? "PASS" : "FAIL"));
            if (!passed) status = "bad";
            evals.push_back("min supported fraction: " + num(cg, "min_supported_fraction", 4));
            evals.push_back("min channel n_eff p10: " + num(cg, "min_channel_n_eff_p10", 3));
            evals.push_back("largest internal hole (px): " + num(cg, "largest_internal_hole_area_px", 0));
            evals.push_back("analysis pixels: " + num(cg, "analysis_pixels", 0));
            evals.push_back("valid frames: " + num(cg, "valid_frames", 0));
            if (cg.contains("supported_fraction") && cg["supported_fraction"].is_object()) {
                for (auto it = cg["supported_fraction"].begin(); it != cg["supported_fraction"].end(); ++it)
                    kv.push_back(row("Supported fraction " + it.key(),
                                     it.value().is_number() ? format_number(it.value().get<double>(), 5) : "?"));
            }
            if (cg.contains("geometric_uniform_neff_p10") && cg["geometric_uniform_neff_p10"].is_object()) {
                for (auto it = cg["geometric_uniform_neff_p10"].begin();
                     it != cg["geometric_uniform_neff_p10"].end(); ++it)
                    kv.push_back(row("n_eff p10 " + it.key(),
                                     it.value().is_number() ? format_number(it.value().get<double>(), 3) : "?"));
            }
            if (cg.contains("violations") && cg["violations"].is_array() && !cg["violations"].empty()) {
                for (const auto& v : cg["violations"])
                    if (v.is_string()) evals.push_back("VIOLATION: " + v.get<std::string>());
            }
        } else {
            evals.push_back("coverage gate: not available (sampling_geometry.json missing)");
            status = "warn";
        }
        cards << make_plain_card_html("Coverage and geometry",
                                      render_kv_table(kv) +
                                          "<div class=\"metric-box\"><ul>" + [&] {
                                              std::string li;
                                              for (const auto& e : evals) li += "<li>" + html_escape(e) + "</li>";
                                              return li;
                                          }() + "</ul></div>",
                                      status);
    }

    // ---- Card 2: Candidate selection & gates ---------------------------------
    {
        const std::string sel = json_string_or(fd, "selected_candidate", "?");
        const std::string status = (sel == "drizzle_multiband") ? "ok" : "warn";
        std::ostringstream body;
        body << "<table class=\"kv\"><tbody>"
             << "<tr><th>Selected candidate</th><td>" << html_escape(sel) << "</td></tr>"
             << "<tr><th>Selection reason</th><td>" << html_escape(json_string_or(fd, "selection_reason", "?")) << "</td></tr>";
        if (fd.contains("fallback_reason") && fd["fallback_reason"].is_string())
            body << "<tr><th>Fallback reason</th><td>" << html_escape(fd["fallback_reason"].get<std::string>()) << "</td></tr>";
        body << "</tbody></table>";

        const json v = fd.value("validation", json::object());
        const std::array<std::pair<const char*, const char*>, 3> cols = {{
            {"drizzle_uniform", "Uniform"}, {"drizzle_raw", "Raw"}, {"drizzle_multiband", "Multiband"}}};
        const std::array<const char*, 6> metrics = {
            "median_fwhm", "p90_fwhm", "tail", "elongation", "background_rms", "seam_score"};
        body << "<table class=\"data-table\"><thead><tr><th>Metric</th>";
        for (const auto& c : cols) body << "<th>" << c.second << "</th>";
        body << "</tr></thead><tbody>";
        const json uni_cand = v.value("drizzle_uniform", json::object());
        for (const char* mk : metrics) {
            body << "<tr><th>" << mk << "</th>";
            const json uni_m = uni_cand.value(mk, json());
            const bool uni_valid = uni_m.is_object() && uni_m.value("applicable", false) &&
                                   uni_m.contains("value") && uni_m["value"].is_number() &&
                                   std::abs(uni_m["value"].get<double>()) > 1e-12;
            const double uni_val = uni_valid ? uni_m["value"].get<double>() : 0.0;
            for (const auto& c : cols) {
                const json cand = v.value(c.first, json::object());
                const json cm = cand.value(mk, json());
                std::string cell = metric_cell(cm);
                if (std::string(c.first) != "drizzle_uniform" && uni_valid &&
                    cm.is_object() && cm.value("applicable", false) &&
                    cm.contains("value") && cm["value"].is_number()) {
                    const double pct = (cm["value"].get<double>() - uni_val) / std::abs(uni_val) * 100.0;
                    const char* cls = pct < -0.2 ? "delta-good" : (pct > 0.2 ? "delta-bad" : "delta-neutral");
                    cell += " <span class=\"" + std::string(cls) + "\">(" +
                            (pct >= 0.0 ? "+" : "") + format_number(pct, 1) + "%)</span>";
                }
                body << "<td>" << cell << "</td>";
            }
            body << "</tr>";
        }
        body << "<tr><th>support_ok / numerics_ok</th>";
        for (const auto& c : cols) {
            const json cand = v.value(c.first, json::object());
            body << "<td>" << b2s(json_bool_or(cand, "support_ok", false)) << " / "
                 << b2s(json_bool_or(cand, "numerics_ok", false)) << "</td>";
        }
        body << "</tr></tbody></table>";
        body << "<div class=\"metric-box\"><ul><li>"
             << html_escape("stars total: " + std::to_string(static_cast<long long>(json_number_or(v, "stars_total", 0.0))) +
                            ", multiband-effective: " + std::to_string(static_cast<long long>(json_number_or(v, "stars_multiband_effective", 0.0))))
             << "</li></ul></div>";
        cards << make_plain_card_html("Candidate selection and gates", body.str(), status);
    }

    // ---- Card 3: Flux space & pixel scale ----------------------------------
    {
        const json fx = fd.value("flux_space", json::object());
        const double sx = json_number_or(geom, "source_width", 0.0);
        const double rx = json_number_or(geom, "reconstruction_width", 0.0);
        std::vector<std::pair<std::string, std::string>> kv = {
            row("Flux space", json_string_or(fx, "space", "n/a")),
            row("Luma definition", json_string_or(fx, "luma_definition", json_string_or(fd, "luma_definition", "?"))),
            row("Same space as", json_string_or(fx, "same_space_as", "n/a")),
            row("STACKING normalisation undo applied",
                b2s(json_bool_or(fx, "stacking_normalisation_undo_applied", false))),
            row("Note", json_string_or(fx, "note", "")),
            row("Pixel scale (recon / source)", (sx > 0.0) ? format_number(rx / sx, 4) + " x" : "n/a"),
            row("Internal x output", num(geom, "internal_scale", 0) + " x " + num(geom, "output_scale", 0)),
            row("Sky pixel scale (WCS)", [&]() -> std::string {
                const double ps = json_number_or(astrometry_end, "pixel_scale_arcsec", 0.0);
                if (std::isfinite(ps) && ps > 0.0) {
                    const std::string solver = json_string_or(astrometry_end, "solver", "");
                    return format_number(ps, 3) + " arcsec/px" + (solver.empty() ? "" : " (" + solver + ")");
                }
                return "n/a (astrometry not run)";
            }()),
        };
        cards << make_plain_card_html("Flux space and pixel scale", render_kv_table(kv), "ok");
    }

    // ---- Card 4: Noise, estimator & clipping diagnostics -----------------
    {
        const json v = fd.value("validation", json::object());
        const json fd_v2 = fd.value("forward_drizzle_v2", json::object());
        std::ostringstream body;
        body << "<table class=\"data-table\"><thead><tr><th>Candidate</th><th>background_rms</th><th>seam_score</th></tr></thead><tbody>";
        for (const char* ck : {"drizzle_uniform", "drizzle_raw", "drizzle_multiband"}) {
            const json cand = v.value(ck, json::object());
            body << "<tr><th>" << ck << "</th><td>" << metric_cell(cand.value("background_rms", json()))
                 << "</td><td>" << metric_cell(cand.value("seam_score", json())) << "</td></tr>";
        }
        body << "</tbody></table>";

        std::vector<std::pair<std::string, std::string>> v2_kv;
        if (fd_end.contains("v2_estimator")) {
            v2_kv.push_back(row("v2 estimator", json_string_or(fd_end, "v2_estimator", "?")));
        }
        const double acc_n = json_number_or(fd_end, "v2_full_frame_accepted", -1.0);
        const double rej_n = json_number_or(fd_end, "v2_full_frame_rejected", -1.0);
        if (acc_n >= 0.0 && rej_n >= 0.0) {
            const double tot = acc_n + rej_n;
            const double rej_pct = tot > 0.0 ? (rej_n / tot * 100.0) : 0.0;
            v2_kv.push_back(row("Full-frame accepted / rejected",
                                format_number(acc_n, 0) + " / " + format_number(rej_n, 0) +
                                " (" + format_number(rej_pct, 2) + "% rejected)"));
        }
        if (fd_end.contains("v2_bimodal_veto_pixels")) {
            v2_kv.push_back(row("Bimodal veto (pixels / candidates)",
                                num(fd_end, "v2_bimodal_veto_pixels", 0) + " / " +
                                num(fd_end, "v2_bimodal_veto_rejected_candidates", 0)));
        }
        if (fd_end.contains("v2_bands_committed") || fd_end.contains("v2_bands_reused")) {
            v2_kv.push_back(row("Bands committed / reused",
                                num(fd_end, "v2_bands_committed", 0) + " / " +
                                num(fd_end, "v2_bands_reused", 0)));
        }
        if (fd_v2.contains("read_amplification") && fd_v2["read_amplification"].is_number()) {
            v2_kv.push_back(row("Read amplification", num(fd_v2, "read_amplification", 2) + "x"));
        }
        if (fd_v2.contains("alpha_near_zero_fraction") && fd_v2["alpha_near_zero_fraction"].is_number()) {
            v2_kv.push_back(row("Alpha near-zero fraction",
                                format_number(fd_v2["alpha_near_zero_fraction"].get<double>() * 100.0, 2) + "%"));
        }
        if (!v2_kv.empty()) {
            body << "<div style=\"margin-top:10px\">" << render_kv_table(v2_kv) << "</div>";
        }
        std::vector<std::string> t_labels;
        std::vector<double> t_vals;
        for (const auto& [k, lbl] : std::vector<std::pair<const char*, const char*>>{
                 {"v2_upload_seconds", "GPU upload"},
                 {"v2_kernel_seconds", "GPU kernel"},
                 {"v2_download_seconds", "GPU download"},
                 {"v2_cpu_scatter_seconds", "CPU scatter"},
                 {"v2_cpu_fold_seconds", "CPU fold"},
                 {"v2_commit_seconds", "Commit"},
                 {"v2_finalize_seconds", "Finalize"}}) {
            const double sec = json_number_or(fd_end, k, 0.0);
            if (sec > 0.0) { t_labels.push_back(lbl); t_vals.push_back(sec); }
        }
        if (!t_labels.empty()) {
            body << "<div style=\"margin-top:10px\">"
                 << svg_bar_horizontal(t_labels, t_vals, "Forward Drizzle v2 sub-timings", "seconds")
                 << "</div>";
        }
        body << "<div class=\"metric-box\"><ul><li>"
             << html_escape("Lower background_rms and seam_score near 1.0 indicate a flat background and no visible band seams. "
                            "background_rms is in the normalised linear working space, not ADU.")
             << "</li></ul></div>";
        cards << make_plain_card_html("Noise diagnostics", body.str(), "ok");
    }

    // ---- Card 5: Resources & throughput --------------------------------
    {
        const json tp = fd.value("throughput", json::object());
        const json re = fd.value("runtime_environment", json::object());
        const json res = fd.value("resources", json::object());
        const json acc = fd.value("acceleration", json::object());
        const json hw = re.value("hardware", json::object());
        const json th = re.value("threads", json::object());
        const json bld = re.value("build", json::object());
        std::vector<std::pair<std::string, std::string>> kv = {
            row("Backend", json_string_or(acc, "forward_drizzle_backend", "?")),
            row("Processed source samples", std::to_string(static_cast<long long>(
                    json_number_or(tp, "processed_source_samples", 0.0)))),
            row("FORWARD_DRIZZLE wall (s)", num(tp, "forward_drizzle_wall_seconds", 2)),
            row("Source samples / s", num(tp, "source_samples_per_second", 0)),
            row("Frames used", num(tp, "frames_used", 0)),
            row("CPU model", json_string_or(hw, "cpu_model", "?")),
            row("Logical cores", num(hw, "logical_cores", 0)),
            row("GPU", hw.contains("gpu") && hw["gpu"].is_string() ? hw["gpu"].get<std::string>() : std::string("-")),
            row("Workers used", num(th, "workers_used", 0)),
            row("Build",
                json_string_or(bld.value("toolchain", json::object()), "build_type", "?") + " / " +
                    json_string_or(bld.value("source", json::object()), "git_describe", "?") +
                    (json_bool_or(bld.value("source", json::object()), "git_dirty", false) ? " (dirty)" : "")),
            row("Peak RSS (KiB)", num(res, "rss_process_peak_kib", 0)),
        };
        if (acc.contains("cuda_fallback_reason") && acc["cuda_fallback_reason"].is_string() &&
            !acc["cuda_fallback_reason"].get<std::string>().empty()) {
            kv.push_back(row("CUDA fallback reason", acc["cuda_fallback_reason"].get<std::string>()));
        }
        if (res.contains("multiband_phase_rss_growth_kib") && res["multiband_phase_rss_growth_kib"].is_number()) {
            kv.push_back(row("Multiband RSS growth / envelope (KiB)",
                             num(res, "multiband_phase_rss_growth_kib", 0) + " / " +
                             num(res, "multiband_phase_rss_envelope_kib", 0)));
        }
        std::vector<std::string> evals;
        std::string status = "ok";
        const bool env_ok = json_bool_or(res, "multiband_phase_rss_within_envelope", false);
        const bool temp_ok = json_bool_or(res, "multiband_temp_space_ok", false);
        const bool ws_ok = json_bool_or(res, "multiband_working_set_fits_budget", false);
        evals.push_back(std::string("phase RSS within envelope: ") + (env_ok ? "yes" : "NO"));
        evals.push_back(std::string("temp space ok: ") + (temp_ok ? "yes" : "NO"));
        evals.push_back(std::string("working set fits budget: ") + (ws_ok ? "yes" : "NO"));
        if (!(env_ok && temp_ok && ws_ok)) status = "bad";
        if (acc.contains("cuda_stripe_path") && acc["cuda_stripe_path"].is_object()) {
            const json& csp = acc["cuda_stripe_path"];
            evals.push_back("cuda bands: " + num(csp, "bands", 0) +
                            ", resolved chunk rows: " + num(csp, "resolved_chunk_rows", 0));
            if (json_number_or(csp, "hybrid_local_frames", 0.0) > 0.0) {
                evals.push_back("hybrid local frames: " + num(csp, "hybrid_local_frames", 0) +
                                " (cpu " + num(csp, "hybrid_cpu_seconds", 1) + " s vs gpu-raster " +
                                num(csp, "hybrid_gpu_raster_seconds", 2) + " s)");
            }
        }
        cards << make_plain_card_html("Resources and throughput",
                                      render_kv_table(kv) + "<div class=\"metric-box\"><ul>" + [&] {
                                          std::string li;
                                          for (const auto& e : evals) {
                                              const bool w = e.find("NO") != std::string::npos;
                                              li += std::string("<li") + (w ? " class=\"warn\"" : "") + ">" +
                                                    html_escape(e) + "</li>";
                                          }
                                          return li;
                                      }() + "</ul></div>",
                                      status);
    }

    // ---- Card 6: Alpha confidence ------------------------------------
    if (fd.contains("alpha_confidence_summary") && fd["alpha_confidence_summary"].is_array() &&
        !fd["alpha_confidence_summary"].empty()) {
        std::ostringstream body;
        body << "<table class=\"kv\"><thead><tr><th>Band</th><th>Support px</th>"
             << "<th>alpha &lt; 1 fraction</th><th>mean alpha</th><th>min alpha</th></tr></thead><tbody>";
        for (const auto& band : fd["alpha_confidence_summary"]) {
            body << "<tr><th>" << num(band, "band", 0) << "</th><td>"
                 << std::to_string(static_cast<long long>(json_number_or(band, "support_px", 0.0)))
                 << "</td><td>" << num(band, "alpha_below_one_fraction", 4)
                 << "</td><td>" << num(band, "mean_alpha_on_support", 4)
                 << "</td><td>" << num(band, "min_alpha_on_support", 4) << "</td></tr>";
        }
        body << "</tbody></table>";
        body << "<div class=\"metric-box\"><ul><li>"
             << html_escape("alpha < 1 marks pixels where the multiband detail was pulled back toward the raw/uniform "
                            "estimate because per-band confidence was low. A high fraction in a fine band is expected "
                            "on sparse CFA coverage; a high fraction in the coarsest band is a coverage warning.")
             << "</li></ul></div>";
        cards << make_plain_card_html("Alpha confidence", body.str(), "ok");
    }

    return ReportSection{"CFA Forward Drizzle / Multiband", cards.str()};
}

/// @brief Generates the sampling-geometry / common-overlap section.
/// @details Surfaces `registration_sampling.json` (frozen canvas plan, CFA
/// origin, warp provenance) and `forward_common_overlap.json` (analysis mask
/// extent) produced by SAMPLING_GEOMETRY/COMMON_OVERLAP.
std::optional<ReportSection> gen_sampling_geometry(const json& rs, const json& co) {
    const bool have_rs = rs.is_object() && !rs.empty();
    const bool have_co = co.is_object() && !co.empty();
    if (!have_rs && !have_co) return std::nullopt;

    auto num = [](const json& o, const char* k, int prec = 3) -> std::string {
        if (!o.is_object() || !o.contains(k) || !o[k].is_number()) return "n/a";
        return format_number(o[k].get<double>(), prec);
    };
    auto row = [](const std::string& k, const std::string& v) {
        return std::make_pair(k, v);
    };

    std::ostringstream cards;

    if (have_rs) {
        const json frames = rs.value("frames", json::array());
        std::map<std::string, int> provenance;
        int local_models = 0, predicted = 0, valid = 0;
        for (const auto& f : frames) {
            if (!f.is_object()) continue;
            provenance[json_string_or(f, "provenance", "unknown")] += 1;
            if (json_bool_or(f, "has_smooth_local_model", false)) ++local_models;
            if (json_bool_or(f, "model_predicted", false)) ++predicted;
            if (json_bool_or(f, "valid", false)) ++valid;
        }
        std::vector<std::pair<std::string, std::string>> kv = {
            row("Color mode", json_string_or(rs, "color_mode", "?")),
            row("Bayer pattern", json_string_or(rs, "bayer_pattern", "?")),
            row("Source (px)", num(rs, "source_width", 0) + " x " + num(rs, "source_height", 0)),
            row("Canvas native (px)", num(rs, "canvas_width_native", 0) + " x " +
                    num(rs, "canvas_height_native", 0)),
            row("Canvas offset (px)", num(rs, "canvas_offset_x_native", 0) + ", " +
                    num(rs, "canvas_offset_y_native", 0)),
            row("CFA origin", num(rs, "cfa_origin_x", 0) + ", " + num(rs, "cfa_origin_y", 0)),
            row("Internal scale", num(rs, "internal_scale", 0)),
            row("Output scale", num(rs, "output_scale", 0)),
            row("Warp convention", json_string_or(rs, "warp_convention", "?")),
            row("Frames in plan", std::to_string(frames.size())),
            row("Valid frames", std::to_string(valid)),
            row("Smooth local models", std::to_string(local_models)),
            row("Model-predicted warps", std::to_string(predicted)),
            row("Plan hash", json_string_or(rs, "plan_hash", "?").substr(0, 16)),
        };
        std::ostringstream prov;
        bool first = true;
        for (const auto& [k, v] : provenance) {
            if (!first) prov << ", ";
            prov << k << ": " << v;
            first = false;
        }
        if (!provenance.empty()) kv.push_back(row("Warp provenance", prov.str()));
        cards << make_plain_card_html("Sampling plan", render_kv_table(kv));
    }

    if (have_co) {
        std::vector<std::pair<std::string, std::string>> kv = {
            row("Analysis pixels", num(co, "analysis_pixels", 0)),
            row("Extent (px)", num(co, "width", 0) + " x " + num(co, "height", 0)),
            row("Analysis mask", json_string_or(co, "analysis_mask", "?")),
            row("Support mask", json_string_or(co, "support_mask", "?")),
            row("Source", json_string_or(co, "source", "?")),
            row("Geometry hash", json_string_or(co, "geometry_hash", "?").substr(0, 16)),
        };
        cards << make_plain_card_html("Common overlap", render_kv_table(kv));
    }

    if (cards.str().empty()) return std::nullopt;
    return ReportSection{"Sampling geometry and common overlap", cards.str()};
}

/// @brief Generates the source-quality-plan section.
/// @details Surfaces `source_quality_plan.json` (per-frame `g_quality`/`g_eff`
/// weights plus registration-residual and model-prediction factors) produced
/// by SOURCE_QUALITY_MAPS/GLOBAL_QUALITY.
std::optional<ReportSection> gen_source_quality(const json& sqp) {
    if (!sqp.is_object() || !sqp.contains("quality_plan")) return std::nullopt;
    const json qp = sqp["quality_plan"];
    const json frames = qp.value("frames", json::array());
    if (frames.empty()) return std::nullopt;

    std::vector<double> gq, ge, resid, model;
    for (const auto& f : frames) {
        if (!f.is_object()) continue;
        if (f.contains("g_quality") && f["g_quality"].is_number())
            gq.push_back(f["g_quality"].get<double>());
        if (f.contains("g_eff") && f["g_eff"].is_number())
            ge.push_back(f["g_eff"].get<double>());
        if (f.contains("registration_residual_factor") &&
            f["registration_residual_factor"].is_number())
            resid.push_back(f["registration_residual_factor"].get<double>());
        if (f.contains("model_prediction_factor") &&
            f["model_prediction_factor"].is_number())
            model.push_back(f["model_prediction_factor"].get<double>());
    }
    if (gq.empty()) return std::nullopt;

    const auto sq = basic_stats(gq);
    const auto se = basic_stats(ge);
    const auto sr = basic_stats(resid);
    const auto sm = basic_stats(model);
    const long below_one_r = static_cast<long>(std::count_if(
        resid.begin(), resid.end(), [](double v) { return v < 0.999; }));
    const long below_one_m = static_cast<long>(std::count_if(
        model.begin(), model.end(), [](double v) { return v < 0.999; }));

    std::vector<std::pair<std::string, std::string>> kv = {
        {"Frames", std::to_string(frames.size())},
        {"Metrics source", json_string_or(sqp, "metrics_source", "?")},
        {"g_quality median", format_number(sq.median, 3)},
        {"g_quality p01 / p99", format_number(sq.p01, 3) + " / " + format_number(sq.p99, 3)},
        {"g_quality min / max", format_number(sq.min, 3) + " / " + format_number(sq.max, 3)},
        {"g_eff median", format_number(se.median, 3)},
        {"g_eff p01 / p99", format_number(se.p01, 3) + " / " + format_number(se.p99, 3)},
        {"Plan hash", json_string_or(qp, "plan_hash", "?").substr(0, 16)},
    };
    if (sr.n > 0) {
        kv.push_back({"Registration residual median", format_number(sr.median, 3)});
        kv.push_back({"Frames with residual < 1", std::to_string(below_one_r)});
    }
    if (sm.n > 0) {
        kv.push_back({"Model prediction median", format_number(sm.median, 3)});
        kv.push_back({"Frames with model factor < 1", std::to_string(below_one_m)});
    }

    std::vector<ChartBlock> charts = {{
        svg_histogram(gq, "g_quality distribution", "g_quality", "#4ade80"),
        explain_panel("Source quality",
            {
                "<span class=\"good\">Good:</span> Tight g_quality distribution with a high median - all frames contribute similarly.",
                "<span class=\"neutral\">Neutral:</span> Wide spread - weak frames are down-weighted automatically instead of being rejected.",
                "<span class=\"bad\">Notable:</span> Median near 0 or many frames with g_eff far below g_quality - registration residuals are suppressing effective quality."
            })
    }};
    if (!ge.empty()) {
        charts.push_back({
            svg_histogram(ge, "g_eff distribution", "g_eff", "#fbbf24"),
            explain_panel("Effective weight",
                {
                    "<span class=\"good\">Good:</span> g_eff close to g_quality - registration did not downgrade the frames.",
                    "<span class=\"neutral\">Neutral:</span> g_eff noticeably below g_quality - residuals or model predictions reduce the effective weight."
                })
        });
    }

    std::ostringstream cards;
    cards << make_plain_card_html("Source quality weights", render_kv_table(kv));
    cards << make_card_html("Weight distributions", charts, {}, "ok");
    return ReportSection{"Source quality plan", cards.str()};
}

/// @brief Generates the acceleration section.
/// @details Surfaces `acceleration_context.json` (requested vs. selected
/// backend per phase, device, runtime availability).
std::optional<ReportSection> gen_acceleration(const json& acc) {
    if (!acc.is_object() || acc.empty()) return std::nullopt;

    auto b2s = [](bool v) { return std::string(v ? "yes" : "no"); };
    std::vector<std::pair<std::string, std::string>> kv = {
        {"Requested backend", json_string_or(acc, "requested_backend", "?")},
        {"Device", json_string_or(acc, "device_name", "?")},
        {"CUDA runtime", b2s(json_bool_or(acc, "opencv_cuda_runtime", false))},
        {"OpenCL runtime", b2s(json_bool_or(acc, "opencv_opencl_runtime", false))},
    };

    std::ostringstream body;
    body << render_kv_table(kv);
    if (acc.contains("phases") && acc["phases"].is_object()) {
        body << "<table class=\"kv\"><thead><tr><th>Phase</th><th>Requested</th>"
                "<th>Selected</th><th>GPU</th><th>Honored</th></tr></thead><tbody>";
        for (auto it = acc["phases"].begin(); it != acc["phases"].end(); ++it) {
            const json& p = it.value();
            body << "<tr><th>" << html_escape(json_string_or(p, "phase", it.key())) << "</th>"
                 << "<td>" << html_escape(json_string_or(p, "requested_backend", "?")) << "</td>"
                 << "<td>" << html_escape(json_string_or(p, "selected_backend", "?")) << "</td>"
                 << "<td>" << html_escape(b2s(json_bool_or(p, "using_gpu", false))) << "</td>"
                 << "<td>" << html_escape(b2s(json_bool_or(p, "request_honored", false))) << "</td></tr>";
        }
        body << "</tbody></table>";
    }

    std::ostringstream cards;
    cards << make_plain_card_html("Backend selection", body.str());
    return ReportSection{"Acceleration", cards.str()};
}

/// @brief Generates bge.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
std::optional<ReportSection> gen_bge(const json& bge) {
    if (!bge.is_object() || bge.empty()) return std::nullopt;
    std::vector<std::string> evals = {
        "requested=" + std::string(json_bool_or(bge, "requested", false) ? "true" : "false") +
        ", attempted=" + std::string(json_bool_or(bge, "attempted", false) ? "true" : "false") +
        ", success=" + std::string(json_bool_or(bge, "success", false) ? "true" : "false")
    };

    if (bge.contains("summary") && bge["summary"].is_object()) {
        const auto& s = bge["summary"];
        evals.push_back("channels applied: " + json_string_or(s, "channels_applied", "0") + "/" + json_string_or(s, "channels_total", "0"));
        evals.push_back("fit success: " + json_string_or(s, "channels_fit_success", "0"));
        evals.push_back("valid tile samples: " + json_string_or(s, "tile_samples_valid", "0") + "/" + json_string_or(s, "tile_samples_total", "0"));
    }

    std::vector<ChartBlock> charts;
    if (bge.contains("channels") && bge["channels"].is_array() && !bge["channels"].empty()) {
        std::vector<std::string> labels;
        std::vector<double> mean_shifts;
        std::vector<double> residual_stds;
        std::vector<double> valid_ratios;
        for (const auto& ch : bge["channels"]) {
            labels.push_back(json_string_or(ch, "channel", "?"));
            mean_shifts.push_back(json_number_or(ch, "mean_shift", 0.0));
            residual_stds.push_back(ch.contains("residual_stats") && ch["residual_stats"].is_object()
                ? json_number_or(ch["residual_stats"], "std", 0.0) : 0.0);
            const double total = json_number_or(ch, "tile_samples_total", 0.0);
            const double valid = json_number_or(ch, "tile_samples_valid", 0.0);
            valid_ratios.push_back(total > 0.0 ? valid / total : 0.0);
        }
        charts.push_back({svg_bar(labels, mean_shifts, "BGE mean shift", "shift"), explain_panel(
            "BGE Mean Shift",
            {
                "Dieser Balkenplot zeigt die additive Hintergrundverschiebung, die BGE pro Kanal schätzen musste.",
                "Er beschreibt also, wie stark der lokale Hintergrund vor der Korrektur versetzt war."
            },
            {
                "Größere Werte bedeuten stärkere Korrektureingriffe.",
                "<span class=\"bad\">Prüfbedarf:</span> Sehr ungleiche Kanäle oder extreme Shifts deuten auf deutliche Gradienten, Kanalversätze oder Farbhintergrundprobleme hin; solche Fälle sollten gegen das lineare Zwischenbild geprüft werden."
            }
        )});
        charts.push_back({svg_bar(labels, residual_stds, "BGE residual std", "std"), explain_panel(
            "BGE Residual-Spread",
            {
                "Zeigt die Streuung der Residuen an den BGE-Stützpunkten nach dem Fit.",
                "Damit wird bewertet, wie sauber das Modell den Hintergrund erklären konnte."
            },
            {
                "<span class=\"good\">Unauffälliger Befund:</span> Eine kleine Residual-Standardabweichung bedeutet, dass die modellierte Hintergrundfläche die Stützpunkte konsistent erklärt und nur geringe Restfehler bleiben.",
                "<span class=\"bad\">Prüfbedarf:</span> Hohe Residuen sprechen für zu komplexe Bildstrukturen, zu wenig gültige Hintergrundsamples oder ein Modell, das den realen Gradienten nicht angemessen beschreibt."
            }
        )});
        charts.push_back({svg_bar(labels, valid_ratios, "Valid tile-sample ratio", "ratio"), explain_panel(
            "Anteil gültiger BGE-Samples",
            {
                "Dieser Plot zeigt, welcher Anteil der theoretisch verfügbaren BGE-Samples pro Kanal tatsächlich als gültig in den Fit einging.",
                "Ein niedriger Anteil bedeutet, dass der Fit auf wenig belastbare Stützpunkte zurückgreifen musste."
            },
            {
                "<span class=\"good\">Unauffälliger Befund:</span> Ein hoher gültiger Anteil pro Kanal bedeutet, dass BGE über das Feld ausreichend viele robuste Hintergrundstützpunkte hatte.",
                "<span class=\"bad\">Prüfbedarf:</span> Niedrige Werte reduzieren die Stabilität des Fits; die Pipeline kann die Korrektur dann überspringen oder sichtbare Restgradienten zurücklassen."
            }
        )});
    }

    if (bge.contains("bge_method") && bge["bge_method"].is_string()) {
        evals.push_back("bge_method: " + bge["bge_method"].get<std::string>());
    }
    if (bge.contains("safety_fallback") && json_bool_or(bge, "safety_fallback", false)) {
        evals.push_back("WARNING: safety_fallback triggered");
    }
    if (bge.contains("auto_detect") && bge["auto_detect"].is_object()) {
        const auto& ad = bge["auto_detect"];
        evals.push_back("auto_detect gradient: " + format_number(json_number_or(ad, "gradient_strength", 0.0), 4) +
                        " (threshold=" + format_number(json_number_or(ad, "gradient_threshold", 0.0), 4) + ")");
    }
    if (bge.contains("autotune") && bge["autotune"].is_object() &&
        bge["autotune"].contains("best") && bge["autotune"]["best"].is_object()) {
        const auto& best = bge["autotune"]["best"];
        evals.push_back("autotune best: " + json_string_or(best, "fit_method", "?") +
                        ", cv_rms=" + format_number(json_number_or(best, "cv_rms", 0.0), 4) +
                        ", flatness=" + format_number(json_number_or(best, "flatness", 0.0), 4));
    }

    return ReportSection{"Background Gradient Extraction (BGE)", make_card_html("BGE diagnostics", charts, evals, infer_status(evals))};
}

std::optional<ReportSection> gen_astrometry_pcc(const std::vector<json>& events) {
    json astro = json::object();
    json pcc = json::object();
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") != "phase_end") continue;
        const auto ph = phase_name_from_event(ev);
        if (ph == "ASTROMETRY") astro = ev;
        else if (ph == "PCC") pcc = ev;
    }
    if (astro.empty() && pcc.empty()) return std::nullopt;
    std::ostringstream cards;
    if (!astro.empty()) {
        const std::string st = json_string_or(astro, "status", "ok");
        std::vector<std::pair<std::string, std::string>> kv = {
            {"Status", st},
            {"Solver", json_string_or(astro, "solver", "n/a")},
            {"RA / Dec (deg)", format_number(json_number_or(astro, "ra", NAN), 4) + " / " + format_number(json_number_or(astro, "dec", NAN), 4)},
            {"Pixel scale (arcsec/px)", format_number(json_number_or(astro, "pixel_scale_arcsec", NAN), 3)},
            {"Rotation (deg)", format_number(json_number_or(astro, "rotation_deg", NAN), 2)},
        };
        if (astro.contains("local_gaia_inlier_stars")) {
            kv.push_back({"Gaia inliers / image stars",
                          json_string_or(astro, "local_gaia_inlier_stars", "0") + " / " +
                          json_string_or(astro, "local_gaia_image_stars", "0")});
        }
        cards << make_plain_card_html("Astrometry and WCS", render_kv_table(kv),
                                      (st == "ok" ? "ok" : (st == "skipped" ? "warn" : "bad")));
    }
    if (!pcc.empty()) {
        const std::string st = json_string_or(pcc, "status", "ok");
        std::vector<std::pair<std::string, std::string>> kv = {
            {"Status", st},
            {"Catalog source", json_string_or(pcc, "source", "n/a")},
            {"Stars matched / used", json_string_or(pcc, "stars_matched", "0") + " / " + json_string_or(pcc, "stars_used", "0")},
            {"Residual RMS", format_number(json_number_or(pcc, "residual_rms", NAN), 4)},
            {"Matrix determinant / cond", format_number(json_number_or(pcc, "determinant", NAN), 4) + " / " +
                                          format_number(json_number_or(pcc, "condition_number", NAN), 2)},
            {"Apply mode", json_string_or(pcc, "apply_mode", "n/a")},
        };
        if (pcc.contains("isolated_chroma_speckles_corrected")) {
            kv.push_back({"Chroma speckles corrected", json_string_or(pcc, "isolated_chroma_speckles_corrected", "0")});
        }
        cards << make_plain_card_html("Photometric Color Calibration (PCC)", render_kv_table(kv),
                                      (st == "ok" ? "ok" : (st == "skipped" ? "warn" : "bad")));
    }
    return ReportSection{"Astrometry and PCC", cards.str()};
}

std::optional<ReportSection> gen_static_defect_map(const json& sdm) {
    if (!sdm.is_object() || sdm.empty()) return std::nullopt;
    const std::string st = json_string_or(sdm, "status", "unknown");
    auto count = [](const json& j, const char* key) {
        return std::to_string(static_cast<long long>(json_number_or(j, key, 0.0)));
    };
    std::vector<std::pair<std::string, std::string>> kv = {{"Status", st}};
    const std::string reason = json_string_or(sdm, "reason", "");
    if (!reason.empty()) kv.push_back({"Reason", reason});
    kv.push_back({"Repaired hot / cold pixels",
                  count(sdm, "hot") + " / " +
                  count(sdm, "cold")});
    kv.push_back({"Candidates", count(sdm, "candidates")});
    if (sdm.contains("rejected") && sdm["rejected"].is_object()) {
        const auto& r = sdm["rejected"];
        kv.push_back({"Rejected (rest zone / isolation / dust / presence)",
                      count(r, "rest_zone") + " / " +
                      count(r, "isolation") + " / " +
                      count(r, "dust") + " / " +
                      count(r, "presence")});
    }
    kv.push_back({"Pilot frames", count(sdm, "pilot_frames")});
    kv.push_back({"Drift min / max (px)", format_number(json_number_or(sdm, "d_min_px", NAN), 2) + " / " +
                                         format_number(json_number_or(sdm, "d_max_px", NAN), 2)});
    if (sdm.contains("zone_fraction") && sdm["zone_fraction"].is_object()) {
        const auto& z = sdm["zone_fraction"];
        kv.push_back({"Zones rest / transition / moving",
                      format_number(json_number_or(z, "rest", NAN) * 100.0, 1) + "% / " +
                      format_number(json_number_or(z, "transition", NAN) * 100.0, 1) + "% / " +
                      format_number(json_number_or(z, "moving", NAN) * 100.0, 1) + "%"});
    }
    const std::string hash = json_string_or(sdm, "defect_map_hash", "");
    if (!hash.empty()) kv.push_back({"Defect map hash", hash.substr(0, 16)});
    const std::string tone = (st == "ok" || st == "capped") ? "ok" : (st == "vetoed_excessive_candidates" ? "bad" : "warn");
    return ReportSection{"Static Defect Map",
                         make_plain_card_html("Static defect map (sensor space)", render_kv_table(kv), tone)};
}

std::optional<ReportSection> gen_hms_denoise(const std::vector<json>& events,
                                             const json& luma_denoise,
                                             const json& chroma_denoise) {
    json hms = json::object();
    for (const auto& ev : events) {
        if (json_string_or(ev, "type", "") == "phase_end" &&
            phase_name_from_event(ev) == "HYPERMETRIC_STRETCH") {
            hms = ev;
        }
    }
    const bool has_luma = luma_denoise.is_object() && !luma_denoise.empty();
    const bool has_chroma = chroma_denoise.is_object() && !chroma_denoise.empty();
    if (hms.empty() && !has_luma && !has_chroma) return std::nullopt;

    std::ostringstream cards;
    if (!hms.empty()) {
        const std::string st = json_string_or(hms, "status", "ok");
        std::vector<std::pair<std::string, std::string>> kv = {
            {"Status", st},
            {"Profile", json_string_or(hms, "profile", "n/a") + " (" + json_string_or(hms, "profile_source", "?") + ")"},
            {"Anchor / log D", format_number(json_number_or(hms, "anchor", NAN), 4) + " / " + format_number(json_number_or(hms, "log_d", NAN), 3)},
            {"Target background", format_number(json_number_or(hms, "target_bg", NAN), 3)},
            {"Black / white clip (%)", format_number(json_number_or(hms, "black_clip_percent", NAN), 3) + "% / " +
                                       format_number(json_number_or(hms, "white_clip_percent", NAN), 3) + "%"},
            {"Color strategy", json_string_or(hms, "color_strategy", "n/a")},
        };
        if (hms.contains("color_cast_correction") && hms["color_cast_correction"].is_object()) {
            const auto& ccc = hms["color_cast_correction"];
            kv.push_back({"Color cast correction",
                          json_string_or(ccc, "status", "?") + " (applied=" +
                          (json_bool_or(ccc, "applied", false) ? "yes" : "no") + ")"});
        }
        if (hms.contains("large_scale_contrast") && hms["large_scale_contrast"].is_object()) {
            const auto& lsc = hms["large_scale_contrast"];
            kv.push_back({"Large-scale contrast",
                          json_string_or(lsc, "status", "?") + " (applied=" +
                          (json_bool_or(lsc, "applied", false) ? "yes" : "no") + ")"});
        }
        const std::string shrink = json_string_or(hms, "local_noise_shrink", "");
        if (!shrink.empty() && shrink != "off") {
            std::string v = shrink;
            const std::string src = json_string_or(hms, "support_source", "");
            if (!src.empty() && src != "disabled") {
                v += " (support: " + src + ", low coverage " +
                     format_number(json_number_or(hms, "low_support_pixel_fraction", NAN) * 100.0, 1) + "%";
                const double dcore = json_number_or(hms, "detail_noise_core", NAN);
                if (std::isfinite(dcore) && dcore > 0.0) v += ", core detail sigma " + format_number(dcore, 5);
                v += ")";
            }
            kv.push_back({"Local noise shrink", v});
        }
        cards << make_plain_card_html("HyperMetric Stretch (HMS)", render_kv_table(kv),
                                      (st == "ok" ? "ok" : (st == "skipped" ? "warn" : "bad")));
    }
    if (has_luma || has_chroma) {
        std::ostringstream tbl;
        tbl << "<table class=\"data-table\"><thead><tr><th>Pass</th><th>Stage</th><th>Applied</th><th>Input sigma</th><th>Protected</th><th>Mean denoise</th><th>Auto / Sharpness Guard</th></tr></thead><tbody>";
        auto emit_passes = [&](const char* kind, const json& doc) {
            if (!doc.is_object()) return;
            const json arr = doc.contains("passes") && doc["passes"].is_array()
                ? doc["passes"] : json::array({doc});
            for (const auto& p : arr) {
                if (!p.is_object()) continue;
                const double sigma = p.contains("input_chroma_sigma")
                    ? json_number_or(p, "input_chroma_sigma", NAN)
                    : json_number_or(p, "input_luma_sigma", NAN);
                std::ostringstream detail;
                if (std::string(kind) == "Chroma") {
                    if (p.contains("guided_applied")) {
                        detail << "guided=" << (json_bool_or(p, "guided_applied", false) ? "yes" : "no");
                    }
                    if (p.contains("auto_mode_scale")) {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "auto_scale=" << format_number(json_number_or(p, "auto_mode_scale", NAN), 2);
                    }
                    if (p.contains("measured_chroma_to_luma_ratio")) {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "ratio=" << format_number(json_number_or(p, "measured_chroma_to_luma_ratio", NAN), 2);
                    }
                    if (p.contains("chroma_noise_excess")) {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "excess=" << format_number(json_number_or(p, "chroma_noise_excess", NAN), 2);
                    }
                    const std::string skip_r = json_string_or(p, "skip_reason", "");
                    if (!skip_r.empty()) {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "skip=" << skip_r;
                    }
                } else {
                    const int mstars = static_cast<int>(json_number_or(p, "matched_stars", 0.0));
                    if (mstars > 0 && p.contains("fwhm_before") && p.contains("fwhm_after")) {
                        detail << "FWHM " << format_number(json_number_or(p, "fwhm_before", NAN), 2)
                               << " -> " << format_number(json_number_or(p, "fwhm_after", NAN), 2)
                               << " (" << format_number(json_number_or(p, "fwhm_delta_pct", NAN), 2) << "%, n=" << mstars << ")";
                    }
                    const int bsteps = static_cast<int>(json_number_or(p, "backoff_steps", 0.0));
                    if (bsteps > 0) {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "backoff=" << bsteps;
                    }
                    if (json_bool_or(p, "guard_rejected", false)) {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "REJECTED (" << json_string_or(p, "guard_reason", "guard") << ")";
                    }
                    const std::string nsrc = json_string_or(p, "noise_source_used", "");
                    if (!nsrc.empty() && nsrc != "global") {
                        if (!detail.str().empty()) detail << ", ";
                        detail << "noise source=" << nsrc;
                        if (p.contains("low_support_fraction"))
                            detail << ", low coverage="
                                   << format_number(json_number_or(p, "low_support_fraction", NAN) * 100.0, 1) << "%";
                        if (p.contains("guard_band_px"))
                            detail << ", guard band="
                                   << static_cast<int>(json_number_or(p, "guard_band_px", 0.0)) << " px";
                        const int esteps = static_cast<int>(json_number_or(p, "edge_backoff_steps", 0.0));
                        if (esteps > 0) detail << ", edge backoff=" << esteps;
                        const std::string ereason = json_string_or(p, "edge_guard_reason", "");
                        if (!ereason.empty()) detail << ", edge guard=" << ereason;
                    }
                }
                const std::string detail_str = detail.str().empty() ? "-" : detail.str();
                tbl << "<tr><th>" << kind << "</th>"
                    << "<td>" << html_escape(json_string_or(p, "stage", "-")) << "</td>"
                    << "<td>" << (json_bool_or(p, "applied", false) ? "yes" : "no") << "</td>"
                    << "<td>" << html_escape(format_number(sigma, 4)) << "</td>"
                    << "<td>" << html_escape(format_number(json_number_or(p, "combined_protected_fraction", NAN) * 100.0, 1)) << "%</td>"
                    << "<td>" << html_escape(format_number(json_number_or(p, "mean_denoise_fraction", NAN) * 100.0, 1)) << "%</td>"
                    << "<td>" << html_escape(detail_str) << "</td></tr>";
            }
        };
        if (has_luma) emit_passes("Luma", luma_denoise);
        if (has_chroma) emit_passes("Chroma", chroma_denoise);
        tbl << "</tbody></table>";
        cards << make_plain_card_html("Luma and Chroma Denoise", tbl.str(), "ok");
    }
    return ReportSection{"Post-Processing (HMS and Denoise)", cards.str()};
}

std::string build_report_html(const fs::path& run_dir,
                              const json& status,
                              const json& artifacts,
                              const std::vector<json>& events,
                              const json& norm,
                              const json& gm,
                              const json& reg,
                              const json& fwd_drizzle,
                              const json& sampling_geometry,
                              const json& registration_sampling,
                              const json& common_overlap,
                              const json& source_quality_plan,
                              const json& acceleration_context,
                              const json& bge,
                              const json& luma_denoise,
                              const json& chroma_denoise,
                              const std::string& config_yaml,
                              const std::string& locale) {
    std::vector<std::string> meta_lines = {
        "run_id: " + tile_compile::run_id_of_directory(run_dir),
        "run_dir: " + run_dir.string(),
    };
    std::string final_status = json_string_or(status, "status", "unknown");
    std::string frames_meta = "-";
    double wcs_scale = NAN;
    for (const auto& ev : events) {
        const auto type = json_string_or(ev, "type", "");
        if (type == "run_start") {
            const auto input_dir = json_string_or(ev, "input_dir", "");
            const auto frames = json_string_or(ev, "frames_discovered", "");
            const auto ts = json_string_or(ev, "ts", "");
            if (!input_dir.empty()) meta_lines.push_back("input_dir: " + input_dir);
            if (!frames.empty()) { meta_lines.push_back("frames: " + frames); frames_meta = frames; }
            if (!ts.empty()) meta_lines.push_back("timestamp: " + ts);
        }
        if (type == "run_end" && has_ended(status)) {
            const auto st = json_string_or(ev, "status", "");
            if (!st.empty()) { meta_lines.push_back("final status: " + st); final_status = st; }
        }
        if (type == "phase_end" && phase_name_from_event(ev) == "ASTROMETRY") {
            const double ps = json_number_or(ev, "pixel_scale_arcsec", NAN);
            if (std::isfinite(ps) && ps > 0.0) wcs_scale = ps;
        }
    }

    std::vector<ReportSection> sections;
    auto add = [&](std::optional<ReportSection> sec) {
        if (sec && !sec->cards_html.empty()) sections.push_back(std::move(*sec));
    };
    add(gen_overview(run_dir, status, artifacts, events));
    add(gen_timeline(events));
    add(gen_frame_usage(events, reg, registration_sampling, fwd_drizzle));
    add(gen_normalization(norm));
    add(gen_global_metrics(gm));
    add(gen_static_defect_map(read_json_if_exists(run_dir / "artifacts" / "static_defect_map.json")));
    add(gen_registration(reg));
    add(gen_sampling_geometry(registration_sampling, common_overlap));
    add(gen_source_quality(source_quality_plan));
    add(gen_forward_drizzle(fwd_drizzle, sampling_geometry, events));
    add(gen_acceleration(acceleration_context));
    add(gen_astrometry_pcc(events));
    add(gen_bge(bge));
    add(gen_hms_denoise(events, luma_denoise, chroma_denoise));
    add(gen_phase_issue_summary(events, status, bge));

    // Build Executive KPI Ribbon + Section TOC inside report-content
    std::ostringstream header_inner;
    header_inner << "<h1>Tile-Compile Report</h1><div class=\"meta\">";
    for (const auto& line : meta_lines) header_inner << "<span>" << html_escape(line) << "</span>";
    header_inner << "</div>";

    std::ostringstream content_inner;
    {
        const std::string sel_cand = fwd_drizzle.is_object() ? json_string_or(fwd_drizzle, "selected_candidate", "-") : "-";
        const std::string cov_gate = (sampling_geometry.is_object() && sampling_geometry.contains("coverage_gate") &&
                                      sampling_geometry["coverage_gate"].is_object())
            ? (json_bool_or(sampling_geometry["coverage_gate"], "passed", false) ? "PASS" : "FAIL")
            : "-";
        const double peak_kib = (fwd_drizzle.is_object() && fwd_drizzle.contains("resources") && fwd_drizzle["resources"].is_object())
            ? json_number_or(fwd_drizzle["resources"], "rss_process_peak_kib", 0.0) : 0.0;
        content_inner << "<div class=\"kpi-ribbon\">"
                      << "<div class=\"kpi\"><div class=\"kpi-label\">Status</div><div class=\"kpi-val\">" << html_escape(final_status) << "</div></div>"
                      << "<div class=\"kpi\"><div class=\"kpi-label\">Frames</div><div class=\"kpi-val\">" << html_escape(frames_meta) << "</div></div>"
                      << "<div class=\"kpi\"><div class=\"kpi-label\">Selected candidate</div><div class=\"kpi-val\">" << html_escape(sel_cand) << "</div></div>"
                      << "<div class=\"kpi\"><div class=\"kpi-label\">Coverage gate</div><div class=\"kpi-val\">" << html_escape(cov_gate) << "</div></div>"
                      << "<div class=\"kpi\"><div class=\"kpi-label\">WCS scale</div><div class=\"kpi-val\">"
                      << (std::isfinite(wcs_scale) ? html_escape(format_number(wcs_scale, 2) + "\"/px") : std::string("-")) << "</div></div>"
                      << "<div class=\"kpi\"><div class=\"kpi-label\">Peak RSS</div><div class=\"kpi-val\">"
                      << (peak_kib > 0.0 ? html_escape(format_number(peak_kib / 1024.0, 0) + " MiB") : std::string("-")) << "</div></div>"
                      << "</div>";
    }
    if (!sections.empty()) {
        content_inner << "<nav class=\"toc\" aria-label=\"Sections\">";
        for (size_t i = 0; i < sections.size(); ++i) {
            content_inner << "<a href=\"#sec-" << i << "\">" << html_escape(sections[i].title) << "</a>";
        }
        content_inner << "</nav>";
    }
    for (size_t i = 0; i < sections.size(); ++i) {
        content_inner << "<section id=\"sec-" << i << "\"><h2>" << html_escape(sections[i].title)
                      << "</h2><div class=\"grid\">" << sections[i].cards_html << "</div></section>";
    }

    // Translate ONLY the header and content fragments so <style> (180deg) and
    // <pre>config.yaml</pre> (internal_scale, output_scale) are never corrupted.
    json templates = json::object();
    std::string active_header;
    std::string active_content;
    for (const std::string lang : {"de", "en"}) {
        const std::string loc_header = apply_report_translations(header_inner.str(), lang);
        const std::string loc_content = apply_report_translations(content_inner.str(), lang);
        templates[lang] = {
            {"header", loc_header},
            {"content", loc_content}
        };
        if (lang == locale) {
            active_header = loc_header;
            active_content = loc_content;
        }
    }
    if (active_header.empty()) {
        active_header = apply_report_translations(header_inner.str(), locale);
        active_content = apply_report_translations(content_inner.str(), locale);
    }

    std::ostringstream html;
    html << "<!doctype html><html lang=\"" << html_escape(locale) << "\"><head><meta charset=\"utf-8\"/>"
         << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>"
         << "<title>" << html_escape("Tile-Compile Report - " + tile_compile::run_id_of_directory(run_dir)) << "</title>"
         << "<style>"
         << ":root{color-scheme:dark;--bg:#020617;--panel:#0f172a;--panel2:#111827;--line:#334155;--text:#e2e8f0;--muted:#94a3b8;--good:#4ade80;--warn:#fbbf24;--bad:#f87171;--accent:#2dd4bf;}"
         << "*{box-sizing:border-box;}body{margin:0;background:radial-gradient(circle at top,#0f172a,#020617 60%);color:var(--text);font:14px/1.5 ui-sans-serif,system-ui,sans-serif;}"
         << "header{padding:24px 28px 16px;border-bottom:1px solid rgba(148,163,184,.16);background:linear-gradient(180deg,rgba(15,23,42,.88),rgba(2,6,23,.96));position:sticky;top:0;backdrop-filter:blur(10px);z-index:5;}"
         << "header h1{margin:0 0 8px;font-size:26px;}header .meta{color:var(--muted);font-size:13px;display:flex;flex-wrap:wrap;gap:8px 16px;}"
         << ".header-top{display:flex;align-items:flex-start;justify-content:space-between;gap:18px;}.language-switch{display:inline-flex;align-items:center;gap:4px;padding:3px;border:1px solid rgba(148,163,184,.24);border-radius:999px;background:rgba(2,6,23,.55);flex:0 0 auto;}"
         << ".language-switch button{border:0;border-radius:999px;background:transparent;color:var(--muted);font:600 12px/1 ui-sans-serif,system-ui,sans-serif;padding:7px 10px;cursor:pointer;}.language-switch button.active{background:#2563eb;color:#fff;}.language-switch button:focus-visible{outline:2px solid #93c5fd;outline-offset:2px;}"
         << "main{padding:20px 22px 34px;max-width:1600px;margin:0 auto;}section{margin:0 0 28px;scroll-margin-top:110px;}section h2{margin:0 0 14px;font-size:19px;}"
         << ".kpi-ribbon{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:0 0 16px;}"
         << ".kpi{background:rgba(15,23,42,.92);border:1px solid rgba(148,163,184,.18);border-radius:12px;padding:10px 14px;}"
         << ".kpi-label{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);}"
         << ".kpi-val{font-size:16px;font-weight:700;font-family:ui-monospace,SFMono-Regular,monospace;font-variant-numeric:tabular-nums;margin-top:3px;overflow-wrap:anywhere;}"
         << ".toc{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 22px;padding:10px 12px;background:rgba(15,23,42,.75);border:1px solid rgba(148,163,184,.14);border-radius:12px;}"
         << ".toc a{color:var(--text);text-decoration:none;font-size:12px;padding:4px 10px;border-radius:999px;background:rgba(30,41,59,.8);border:1px solid rgba(148,163,184,.16);}"
         << ".toc a:hover{border-color:var(--accent);color:var(--accent);}"
         << ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px;align-items:start;}"
         << ".card{background:linear-gradient(180deg,rgba(17,24,39,.96),rgba(15,23,42,.96));border:1px solid rgba(148,163,184,.15);border-radius:16px;padding:16px 16px 12px;box-shadow:0 8px 28px rgba(0,0,0,.18);}"
         << ".card h3{margin:0 0 12px;font-size:16px;display:flex;align-items:center;gap:10px;}"
         << ".badge{display:inline-flex;align-items:center;border-radius:999px;padding:2px 8px;font-size:11px;text-transform:uppercase;border:1px solid currentColor;}"
         << ".badge.ok,.card.ok .badge{color:var(--good);} .badge.warn,.card.warn .badge{color:var(--warn);} .badge.bad,.card.bad .badge{color:var(--bad);}"
         << ".delta-good{color:var(--good);font-weight:600;font-size:12px;} .delta-bad{color:var(--bad);font-weight:600;font-size:12px;} .delta-neutral{color:var(--muted);font-size:12px;}"
         << ".chart-row{display:grid;grid-template-columns:minmax(0,1fr);gap:10px;margin:0 0 14px;align-items:start;}"
         << ".chart-col{min-width:0;}"
         << ".explain-col{color:var(--muted);font-size:13px;background:rgba(255,255,255,.025);border:1px solid rgba(148,163,184,.12);border-radius:12px;padding:12px 13px;}"
         << ".explain-col h4{margin:0 0 8px;font-size:12px;color:#93c5fd;text-transform:uppercase;letter-spacing:.04em;}"
         << ".explain-col p{margin:0 0 8px;line-height:1.55;} .explain-col ul{margin:4px 0 0 16px;padding:0;} .explain-col li{margin:4px 0;line-height:1.5;} .explain-col .good{color:var(--good);font-weight:600;} .explain-col .neutral{color:var(--warn);font-weight:600;} .explain-col .bad{color:var(--bad);font-weight:600;}"
         << ".metric-box{border-top:1px solid rgba(148,163,184,.12);padding-top:10px;margin-top:6px;} .metric-box ul{margin:0;padding-left:18px;} .metric-box li{margin:3px 0;} .metric-box li.warn{color:#fecaca;}"
         << ".kv,.phases,.data-table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;} .kv th,.kv td,.phases th,.phases td,.data-table th,.data-table td{padding:8px 10px;border-bottom:1px solid rgba(148,163,184,.12);text-align:left;vertical-align:top;} .kv th,.phases th{color:#cbd5e1;width:36%;font-weight:600;} .data-table th{color:#cbd5e1;font-weight:600;}"
         << ".artifact-list{margin:0;padding-left:18px;} .artifact-list li{margin:3px 0;} .muted{color:var(--muted);} code,pre{font-family:ui-monospace,SFMono-Regular,monospace;} pre{margin:0;white-space:pre-wrap;overflow:auto;background:#020617;border:1px solid rgba(148,163,184,.14);border-radius:12px;padding:12px;}"
         << "details.config{margin-top:26px;background:rgba(15,23,42,.92);border:1px solid rgba(148,163,184,.15);border-radius:14px;padding:14px 16px;} details summary{cursor:pointer;font-weight:600;}"
         << ".footer{margin-top:18px;color:var(--muted);font-size:12px;}"
         << "svg.report-chart{width:100%;height:auto;display:block;} svg.report-chart line,svg.report-chart polyline,svg.report-chart path{vector-effect:non-scaling-stroke;} .svg-title{fill:#e2e8f0;font-size:14px;font-weight:700;} .svg-title-small{fill:#e2e8f0;font-size:18px;font-weight:700;} .svg-label{fill:#94a3b8;font-size:11px;} .svg-note{fill:#94a3b8;font-size:13px;} .svg-tick{fill:#94a3b8;font-size:10px;} .svg-axis{stroke:#64748b;stroke-width:0.8;} .svg-grid{stroke:#1e293b;stroke-width:0.7;}"
         << "@media (min-width:1100px){.chart-row{grid-template-columns:minmax(0,1fr) minmax(0,1fr);}}"
         << "@media (max-width:720px){.header-top{flex-direction:column;}.language-switch{align-self:flex-start;}}"
         << "@media print{header{position:static;backdrop-filter:none;}.language-switch,.toc{display:none;}.card{break-inside:avoid;box-shadow:none;}}"
         << "</style></head><body>";
    html << "<header><div class=\"header-top\"><div id=\"report-header-content\"><!--REPORT_HEADER_BEGIN-->"
         << active_header
         << "<!--REPORT_HEADER_END--></div><nav class=\"language-switch\" aria-label=\"Report language\"><button type=\"button\" data-report-lang=\"de\">Deutsch</button><button type=\"button\" data-report-lang=\"en\">English</button></nav></div></header><main><div id=\"report-content\"><!--REPORT_CONTENT_BEGIN-->"
         << active_content
         << "<!--REPORT_CONTENT_END--></div>";
    if (!config_yaml.empty()) {
        html << "<details class=\"config\"><summary>Config (config.yaml)</summary><pre>" << html_escape(config_yaml) << "</pre></details>";
    }
    html << "<div class=\"footer\">Generated by tile_compile_web_backend (C++ inline SVG report)</div>";
    html << "</main>" << build_language_switch_script(locale, templates) << "</body></html>";
    return html.str();
}

} // namespace

/// @brief Generates run report.
/// @details This implementation turns run artifacts and events into the generated HTML report payload; it keeps JSON shapes, filesystem
/// access, process handling, and error reporting localized to this backend component.
nlohmann::json generate_run_report(const fs::path& run_dir, const nlohmann::json& status) {
    try {
        const std::string locale = normalize_report_locale(env_or("TILE_COMPILE_REPORT_LOCALE", "de"));
        const fs::path artifacts_dir = run_dir / "artifacts";
        fs::create_directories(artifacts_dir);

        const fs::path report_path = artifacts_dir / "report.html";
        const fs::path summary_path = artifacts_dir / "stats.json";

        auto artifacts_before = list_run_artifacts(run_dir);

        std::vector<json> events;
        for (const auto& candidate : {
                run_dir / "logs" / "run_events.jsonl",
                run_dir / "events.jsonl",
                run_dir / "logs" / "events.jsonl",
            }) {
            events = read_jsonl_if_exists(candidate);
            if (!events.empty()) break;
        }

        const json norm = read_json_if_exists(artifacts_dir / "normalization.json");
        const json gm = read_json_if_exists(artifacts_dir / "global_metrics.json");
        const json reg = read_json_if_exists(artifacts_dir / "global_registration.json");
        const json bge = read_json_if_exists(artifacts_dir / "bge.json");
        const json luma_denoise = read_json_if_exists(artifacts_dir / "luma_denoise.json");
        const json chroma_denoise = read_json_if_exists(artifacts_dir / "chroma_denoise.json");
        const json fwd_drizzle = read_json_if_exists(artifacts_dir / "forward_drizzle.json");
        const json sampling_geometry = read_json_if_exists(artifacts_dir / "sampling_geometry.json");
        const json registration_sampling = read_json_if_exists(artifacts_dir / "registration_sampling.json");
        const json common_overlap = read_json_if_exists(artifacts_dir / "forward_common_overlap.json");
        const json source_quality_plan = read_json_if_exists(artifacts_dir / "source_quality_plan.json");
        const json acceleration_context = read_json_if_exists(artifacts_dir / "acceleration_context.json");
        const std::string config_yaml = read_text(run_dir / "config.yaml");

        const std::string report_html = build_report_html(run_dir, status, artifacts_before, events,
                                                          norm, gm, reg,
                                                          fwd_drizzle, sampling_geometry,
                                                          registration_sampling, common_overlap,
                                                          source_quality_plan, acceleration_context,
                                                          bge, luma_denoise, chroma_denoise,
                                                          config_yaml, locale);

        std::ofstream report_out(report_path, std::ios::binary);
        if (!report_out) {
            return {
                {"ok", false},
                {"error", "cannot write report.html"},
                {"report_path", report_path.string()},
                {"summary_path", summary_path.string()},
            };
        }
        report_out << report_html;
        report_out.close();

        const auto artifacts_after = list_run_artifacts(run_dir);
        const json summary = build_report_summary_json(run_dir, status, artifacts_after, events);

        std::ofstream summary_out(summary_path, std::ios::binary);
        if (!summary_out) {
            return {
                {"ok", false},
                {"error", "cannot write stats.json"},
                {"report_path", report_path.string()},
                {"summary_path", summary_path.string()},
            };
        }
        summary_out << summary.dump(2);

        return {
            {"ok", true},
            {"run_id", tile_compile::run_id_of_directory(run_dir)},
            {"output_dir", artifacts_dir.string()},
            {"report_path", report_path.string()},
            {"summary_path", summary_path.string()},
            {"artifact_count", artifacts_after.is_array() ? artifacts_after.size() : 0},
            {"event_count", events.size()},
            {"report_format", "inline_svg"},
            {"report_locale", locale},
        };
    } catch (const std::exception& e) {
        return {
            {"ok", false},
            {"run_id", tile_compile::run_id_of_directory(run_dir)},
            {"output_dir", (run_dir / "artifacts").string()},
            {"report_path", (run_dir / "artifacts" / "report.html").string()},
            {"summary_path", (run_dir / "artifacts" / "stats.json").string()},
            {"error", e.what()},
        };
    } catch (...) {
        return {
            {"ok", false},
            {"run_id", tile_compile::run_id_of_directory(run_dir)},
            {"output_dir", (run_dir / "artifacts").string()},
            {"report_path", (run_dir / "artifacts" / "report.html").string()},
            {"summary_path", (run_dir / "artifacts" / "stats.json").string()},
            {"error", "unknown report generation error"},
        };
    }
}
