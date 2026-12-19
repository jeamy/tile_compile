#include "../apps/runner_forward_drizzle.hpp"
#include "tile_compile/config/configuration.hpp"
#include "tile_compile/config/legacy_config_migration.hpp"
#include "tile_compile/astrometry/wcs.hpp"
#include "tile_compile/registration/global_registration.hpp"
#include "tile_compile/registration/astrometric_rescue.hpp"

#if __has_include(<catch2/catch_test_macros.hpp>)
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace tile_compile::config {

// §4.1, §8.B — get_effective_chain_depth: N/10, at least 12, at most 50
TEST_CASE("get_effective_chain_depth auto calculation") {
    REQUIRE(get_effective_chain_depth(100) == 12);
    REQUIRE(get_effective_chain_depth(200) == 20);
    REQUIRE(get_effective_chain_depth(500) == 50);
    REQUIRE(get_effective_chain_depth(1000) == 50);
    REQUIRE(get_effective_chain_depth(50) == 12);
}

TEST_CASE("RegistrationConfig new parameter defaults") {
    RegistrationConfig cfg;
    
    // §4.13 — Astrometrische Rescue
    REQUIRE(cfg.use_astrometry == true);
    
    // §4.4, §8.D — Lokale Hintergrundsubtraktion
    REQUIRE(cfg.enable_local_background_subtraction == false);

    // Gated post-registration refinements are enabled by default.
    REQUIRE(cfg.affine_refinement_enabled == true);
    REQUIRE(cfg.smooth_local_refinement_enabled == true);
}

TEST_CASE("ASTAP WCS parser accepts FITS card blocks without newlines") {
    auto card = [](const std::string& text) {
        std::string out = text.substr(0, 80);
        out.resize(80, ' ');
        return out;
    };

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "tile_compile_astap_card_block_test.wcs";
    {
        std::ofstream out(path, std::ios::binary);
        out << card("SIMPLE  =                    T");
        out << card("NAXIS   =                    0");
        out << card("CRPIX1  =  3.066000000000E+003");
        out << card("CRPIX2  =  2.548000000000E+003");
        out << card("CRVAL1  =  3.131875872374E+002");
        out << card("CRVAL2  =  4.481452317469E+001");
        out << card("CD1_1   = -1.398426438181E-004");
        out << card("CD1_2   =  8.162100089949E-004");
        out << card("CD2_1   = -8.162729908422E-004");
        out << card("CD2_2   = -1.397843182575E-004");
        out << card("END");
    }

    const auto wcs = tile_compile::astrometry::parse_wcs_file(path.string());
    std::filesystem::remove(path);

    REQUIRE(wcs.valid());
    REQUIRE(wcs.naxis1 == 6132);
    REQUIRE(wcs.naxis2 == 5096);
    REQUIRE(wcs.crval1 == Catch::Approx(313.1875872374));
    REQUIRE(wcs.pixel_scale_arcsec() == Catch::Approx(2.981).margin(0.002));
}

TEST_CASE("RegistrationConfig refinement flags parse and roundtrip") {
    const YAML::Node node = YAML::Load(R"(
registration:
  affine_refinement_enabled: true
  smooth_local_refinement_enabled: true
)");
    const Config cfg = Config::from_yaml(node);
    REQUIRE(cfg.registration.affine_refinement_enabled);
    REQUIRE(cfg.registration.smooth_local_refinement_enabled);
    REQUIRE_NOTHROW(cfg.validate());

    const YAML::Node serialized = cfg.to_yaml();
    REQUIRE(serialized["registration"]["affine_refinement_enabled"].as<bool>());
    REQUIRE(serialized["registration"]["smooth_local_refinement_enabled"].as<bool>());
    const Config reparsed = Config::from_yaml(serialized);
    REQUIRE(reparsed.registration.affine_refinement_enabled);
    REQUIRE(reparsed.registration.smooth_local_refinement_enabled);
    REQUIRE_NOTHROW(reparsed.validate());
}

TEST_CASE("Removed dead switches are stripped by the migration") {
    ConfigMigrationReport report;
    const Config cfg = Config::from_yaml_text_migrated(
        "data:\n  color_mode: MONO\n  bayer_pattern: auto\n"
        "registration:\n"
        "  max_blind_chain_depth: 7\n"
        "  blind_chain_strong_anchor_cc: 0.05\n"
        "pcc:\n"
        "  apply_attenuation: true\n"
        "hypermetric_stretch:\n"
        "  color_strategy: auto\n",
        report);
    REQUIRE(report.applied);
    for (const char* key : {"registration.max_blind_chain_depth",
                            "registration.blind_chain_strong_anchor_cc",
                            "pcc.apply_attenuation",
                            "hypermetric_stretch.color_strategy"}) {
        INFO(key);
        REQUIRE(std::find(report.stripped_keys.begin(), report.stripped_keys.end(),
                          std::string(key)) != report.stripped_keys.end());
    }
    const YAML::Node dumped = cfg.to_yaml();
    REQUIRE_FALSE(dumped["registration"]["max_blind_chain_depth"].IsDefined());
    REQUIRE_FALSE(dumped["pcc"]["apply_attenuation"].IsDefined());
    REQUIRE_FALSE(dumped["hypermetric_stretch"]["color_strategy"].IsDefined());
}

TEST_CASE("per_frame_cosmetic_correction: resume guard refuses a change") {
    Config a, b;
    REQUIRE_NOTHROW(tile_compile::runner::require_same_static_defect_map(a, b));
    b.stacking.per_frame_cosmetic_correction = true;
    try {
        tile_compile::runner::require_same_static_defect_map(a, b);
        FAIL("expected a throw");
    } catch (const std::runtime_error &e) {
        REQUIRE(std::string(e.what()).rfind(
                    "PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION", 0) == 0);
    }
    a.stacking.per_frame_cosmetic_correction = true;
    REQUIRE_NOTHROW(tile_compile::runner::require_same_static_defect_map(a, b));
    b.stacking.per_frame_cosmetic_correction_sigma = 3.0f;
    REQUIRE_THROWS(tile_compile::runner::require_same_static_defect_map(a, b));
}

} // namespace tile_compile::config

namespace tile_compile::registration {

// §4.4, §8.D — Test für lokale Hintergrundsubtraktion
TEST_CASE("detect_stars_simple with local background subtraction") {
    // Erstelle ein Bild mit Gradient (simuliert Mondlicht)
    const int h = 64, w = 64;
    Matrix2Df img(h, w);
    
    // Horizontaler Gradient + einige Sterne
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float gradient = static_cast<float>(x) / w * 50.0f;  // Gradient 0-50
            img(y, x) = gradient + 10.0f;  // Basis + Gradient
        }
    }
    
    // Füge einige realistischere Sterne als Gauß-Peaks hinzu.
    // Einzelpixel würden von der Hotpixel-Filterung korrekt verworfen.
    auto add_star = [&](int cx, int cy, float amplitude) {
        for (int y = std::max(0, cy - 3); y < std::min(h, cy + 4); ++y) {
            for (int x = std::max(0, cx - 3); x < std::min(w, cx + 4); ++x) {
                float dx = static_cast<float>(x - cx);
                float dy = static_cast<float>(y - cy);
                img(y, x) += amplitude * std::exp(-(dx * dx + dy * dy) / 2.0f);
            }
        }
    };

    add_star(w / 4, h / 4, 100.0f);
    add_star(w / 2, h / 2, 150.0f);
    add_star(3 * w / 4, 3 * h / 4, 120.0f);
    
    // Ohne Hintergrundsubtraktion sollten weniger Sterne gefunden werden
    // (wegen des hohen Gradienten)
    auto stars_no_bg = detect_stars_simple(img, 10, false);
    
    // Mit Hintergrundsubtraktion sollten mehr Sterne gefunden werden
    auto stars_with_bg = detect_stars_simple(img, 10, true);
    
    // Mit Hintergrundsubtraktion sollten mindestens so viele Sterne gefunden werden
    REQUIRE(stars_with_bg.size() >= stars_no_bg.size());
    REQUIRE(stars_with_bg.size() >= 3);
}

TEST_CASE("detect_stars_simple basic functionality") {
    // Erstelle ein einfaches Sternfeld
    const int h = 64, w = 64;
    Matrix2Df img = Matrix2Df::Zero(h, w);
    
    // Füge einige Sterne als Gauß-Peaks hinzu
    auto add_star = [&](int cx, int cy, float amplitude) {
        for (int y = std::max(0, cy-3); y < std::min(h, cy+4); ++y) {
            for (int x = std::max(0, cx-3); x < std::min(w, cx+4); ++x) {
                float dx = static_cast<float>(x - cx);
                float dy = static_cast<float>(y - cy);
                img(y, x) += amplitude * std::exp(-(dx*dx + dy*dy) / 2.0f);
            }
        }
    };
    
    add_star(16, 16, 100.0f);
    add_star(48, 16, 80.0f);
    add_star(32, 48, 90.0f);
    add_star(16, 48, 70.0f);
    add_star(48, 48, 85.0f);
    
    auto stars = detect_stars_simple(img, 10, false);
    
    // Sollte mindestens 3 Sterne finden
    REQUIRE(stars.size() >= 3);
    
    // Sollte höchstens topk Sterne zurückgeben
    REQUIRE(stars.size() <= 10);
}

// §4.13 — Tests für astrometrische Rescue (ohne ASTAP-Abhängigkeit)
TEST_CASE("is_astap_available returns false when binary missing") {
    // Leere Pfade fallen auf $HOME zurück und hängen damit von der Maschine
    // ab; hier nur explizite, nicht existierende Pfade prüfen.
    REQUIRE_FALSE(is_astap_available("/nonexistent/astap_cli", "/nonexistent"));
    REQUIRE_FALSE(is_astap_available("", "/nonexistent"));
}

TEST_CASE("is_astap_available accepts .290 and D-series .1476 catalogs") {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() /
        ("tc_astap_avail_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    std::ofstream(dir / "astap_cli") << "x";
    const std::string bin = (dir / "astap_cli").string();

    CHECK_FALSE(is_astap_available(bin, dir.string()));  // binary, no catalog
    std::ofstream(dir / "d50_0101.1476") << "x";
    CHECK(is_astap_available(bin, dir.string()));
    fs::remove(dir / "d50_0101.1476");
    std::ofstream(dir / "h18_0101.290") << "x";
    CHECK(is_astap_available(bin, dir.string()));

    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("wcs_to_similarity_warp basic transformation") {
    using namespace tile_compile::astrometry;
    
    // Erstelle zwei identische WCS (keine Transformation)
    WCS wcs_mov;
    wcs_mov.crpix1 = 256.0;
    wcs_mov.crpix2 = 256.0;
    wcs_mov.crval1 = 100.0;
    wcs_mov.crval2 = 20.0;
    wcs_mov.cd1_1 = 0.001;  // ~3.6 arcsec/pixel
    wcs_mov.cd1_2 = 0.0;
    wcs_mov.cd2_1 = 0.0;
    wcs_mov.cd2_2 = 0.001;
    wcs_mov.naxis1 = 512;
    wcs_mov.naxis2 = 512;
    
    WCS wcs_ref = wcs_mov;
    
    auto warp = wcs_to_similarity_warp(wcs_mov, wcs_ref, 1.0f);
    
    // Bei identischen WCS sollte der Warp nahezu Identity sein
    REQUIRE(warp(0, 0) == Catch::Approx(1.0f).margin(0.01f));
    REQUIRE(warp(1, 1) == Catch::Approx(1.0f).margin(0.01f));
    REQUIRE(warp(0, 1) == Catch::Approx(0.0f).margin(0.01f));
    REQUIRE(warp(1, 0) == Catch::Approx(0.0f).margin(0.01f));
}

} // namespace tile_compile::registration

#else
// Stub when Catch2 is not available
int tile_compile_registration_new_features_tests_bootstrap() { return 0; }
#endif
