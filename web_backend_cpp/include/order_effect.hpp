#pragma once
// What a route says about its effect, where its status doesn't (docs/api/v4_state_orders_de.md, section 2). By the status,
// 5xx may have had one, and 4xx has none. OrderMiddleware takes the mark off every answer.
#include <crow.h>

inline constexpr const char* kOrderEffectHeader = "X-Tile-Compile-Order-Effect";

/// Only where it is certain: whoever gets this answer may try again at once.
inline crow::response had_no_effect(crow::response res) {
    res.set_header(kOrderEffectHeader, "none");
    return res;
}

/// For a refusal that comes in the middle of the work.
inline crow::response may_have_had_effect(crow::response res) {
    res.set_header(kOrderEffectHeader, "unknown");
    return res;
}
