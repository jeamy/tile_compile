#pragma once
// JSON may nest as deep as it likes, and who writes it out again goes down level by level until the stack is used up.
#include <cstddef>
#include <string_view>

inline constexpr std::size_t kMaxJsonDepth = 200;

/// True when `text` opens more than `limit` levels of arrays and objects. Of text that is no JSON it may say anything.
inline bool json_nested_too_deep(std::string_view text, std::size_t limit = kMaxJsonDepth) {
    std::size_t depth = 0;
    bool in_string = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (c == '\\') ++i;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            if (++depth > limit) return true;
        } else if ((c == '}' || c == ']') && depth > 0) {
            --depth;
        }
    }
    return false;
}
