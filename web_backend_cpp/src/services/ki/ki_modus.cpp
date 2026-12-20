#include "services/ki/ki_modus.hpp"

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace tile_compile::ki {

namespace {

std::string env_text(const char* name) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

}  // namespace

std::string modus_name(KiModus modus) {
    switch (modus) {
        case KiModus::aus: return "aus";
        case KiModus::schreiben: return "schreiben";
        default: return "lesen";
    }
}

KiModus modus_aus_text(const std::string& text, KiModus vorgabe) {
    if (text == "aus") return KiModus::aus;
    if (text == "lesen") return KiModus::lesen;
    if (text == "schreiben") return KiModus::schreiben;
    return vorgabe;
}

fs::path ki_config_dir() {
    const std::string override_dir = env_text("TILE_COMPILE_KI_CONFIG_DIR");
    if (!override_dir.empty()) return fs::path(override_dir);
#ifdef _WIN32
    const std::string appdata = env_text("APPDATA");
    if (!appdata.empty()) return fs::path(appdata) / "tile_compile";
    return fs::path("tile_compile_config");
#elif defined(__APPLE__)
    return fs::path(env_text("HOME")) / "Library" / "Application Support" / "tile_compile";
#else
    const std::string xdg = env_text("XDG_CONFIG_HOME");
    if (!xdg.empty()) return fs::path(xdg) / "tile_compile";
    return fs::path(env_text("HOME")) / ".config" / "tile_compile";
#endif
}

KiModus modus_obergrenze() {
    // Ein unlesbarer Wert begrenzt auf "lesen": Wer die Variable setzt, will einschraenken.
    const std::string text = env_text("TILE_COMPILE_KI_MODUS");
    if (text.empty()) return KiModus::schreiben;
    return modus_aus_text(text, KiModus::lesen);
}

namespace {
std::atomic<bool>& modus_sperre() { static std::atomic<bool> s{false}; return s; }
}  // namespace

void modus_sperren(bool gesperrt) { modus_sperre().store(gesperrt); }

KiModus aktueller_modus() {
    if (modus_sperre().load()) return KiModus::aus;
    KiModus modus = KiModus::lesen;
    std::ifstream in(ki_config_dir() / "ki_einstellungen.json");
    if (in) {
        const auto parsed = nlohmann::json::parse(in, nullptr, false);
        if (parsed.is_object() && parsed.contains("modus") && parsed["modus"].is_string())
            modus = modus_aus_text(parsed["modus"].get<std::string>(), KiModus::lesen);
    }
    const KiModus grenze = modus_obergrenze();
    return static_cast<int>(modus) > static_cast<int>(grenze) ? grenze : modus;
}

}  // namespace tile_compile::ki
