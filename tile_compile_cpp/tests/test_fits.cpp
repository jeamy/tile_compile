 #if __has_include(<catch2/catch_test_macros.hpp>)
 #include "tile_compile/metrics/metrics.hpp"
 #include "tile_compile/core/types.hpp"
 #include "tile_compile/io/fits_io.hpp"
#include "tile_compile/core/atomic_output.hpp"

 #include <algorithm>
 #include <cmath>
 #include <filesystem>
 #include <fstream>
 #include <vector>

 #include <catch2/catch_approx.hpp>
 #include <catch2/catch_test_macros.hpp>

 TEST_CASE("calculate_frame_metrics_background_matches_median") {
     tile_compile::Matrix2Df frame(2, 2);
     frame << 1.0f, 2.0f,
              3.0f, 4.0f;

     auto m = tile_compile::metrics::calculate_frame_metrics(frame);

     REQUIRE(m.background == Catch::Approx(2.5f).epsilon(1e-5));
 }

TEST_CASE("write_fits_rgb_u32_preserves_full_range_presentation_values") {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "tile_compile_fits_rgb_u32_test.fits";
    std::filesystem::remove(path);

    tile_compile::Matrix2Df R(1, 3);
    R << 0.0f, 2147483648.0f, 4294967295.0f;
    const auto G = R;
    const auto B = R;
    tile_compile::io::FitsHeader header;

    tile_compile::io::write_fits_rgb_u32(path, R, G, B, header);
    const auto written_header = tile_compile::io::read_fits_header(path);
    const auto written = tile_compile::io::read_fits_rgb(path);

    REQUIRE(written_header.get_int("BITPIX") == 32);
    REQUIRE(written_header.get_double("BZERO").value_or(
                static_cast<double>(written_header.get_int("BZERO").value_or(0))) ==
            Catch::Approx(2147483648.0));
    REQUIRE(written.R(0, 0) == Catch::Approx(0.0f));
    REQUIRE(written.R(0, 1) == Catch::Approx(2147483648.0f).margin(1024.0f));
    REQUIRE(written.R(0, 2) == Catch::Approx(4294967295.0f).margin(1024.0f));

    std::filesystem::remove(path);
}

TEST_CASE("fits_header_preserves_dwarf2_style_keyword_types") {
    // DWARF II FITS files trigger CFITSIO fits_get_keytype to return wrong
    // types (e.g. FOCALLEN=100. as 'L', FILTER='Astro' as 'L',
    // DATE-OBS='2026-...' as 'F').  The reader must detect the actual type
    // from the value, not from fits_get_keytype.
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "tile_compile_fits_hdr_type_test.fit";
    std::filesystem::remove(path);

    tile_compile::Matrix2Df data(2, 2);
    data << 1.0f, 2.0f, 3.0f, 4.0f;
    tile_compile::io::FitsHeader hdr;
    hdr.set("FOCALLEN", 100.0);      // float — was misclassified as 'L'
    hdr.set("GAIN", 80);             // int — correctly classified
    hdr.set("EXPTIME", 10.0);        // float — correctly classified
    hdr.set("FILTER", std::string("Astro"));   // string — was misclassified as 'L'
    hdr.set("FIRMWARE", std::string("2.2.18")); // string — was misclassified as 'L'
    hdr.set("TELESCOP", std::string("DWARF II")); // string — was misclassified as 'L'
    hdr.set("INSTRUME", std::string("DWARF II")); // string — was 'F' but stod fallback worked
    hdr.set("DATE-OBS", std::string("2026-08-13T22:16:21.136")); // string — was 'F', stod parsed 2026
    hdr.set("RA", 274.704);          // float
    hdr.set("DEC", -13.80589);       // float
    hdr.set("RESTACK", 0);           // int
    hdr.set("EQMODE", 0);            // int

    tile_compile::io::write_fits_float(path, data, hdr);
    const auto read_hdr = tile_compile::io::read_fits_header(path);

    // FOCALLEN must be numeric 100.0, not bool false
    REQUIRE(read_hdr.get_double("FOCALLEN").has_value());
    REQUIRE(read_hdr.get_double("FOCALLEN").value() == Catch::Approx(100.0));
    REQUIRE(!read_hdr.get_string("FOCALLEN").has_value());

    // GAIN must be int 80
    REQUIRE(read_hdr.get_int("GAIN").has_value());
    REQUIRE(read_hdr.get_int("GAIN").value() == 80);

    // FILTER must be string "Astro", not bool false
    REQUIRE(read_hdr.get_string("FILTER").has_value());
    REQUIRE(read_hdr.get_string("FILTER").value() == "Astro");

    // FIRMWARE must be string "2.2.18", not bool false
    REQUIRE(read_hdr.get_string("FIRMWARE").has_value());
    REQUIRE(read_hdr.get_string("FIRMWARE").value() == "2.2.18");

    // TELESCOP must be string "DWARF II", not bool false
    REQUIRE(read_hdr.get_string("TELESCOP").has_value());
    REQUIRE(read_hdr.get_string("TELESCOP").value() == "DWARF II");

    // INSTRUME must be string "DWARF II"
    REQUIRE(read_hdr.get_string("INSTRUME").has_value());
    REQUIRE(read_hdr.get_string("INSTRUME").value() == "DWARF II");

    // DATE-OBS must be full string, not truncated float 2026.0
    REQUIRE(read_hdr.get_string("DATE-OBS").has_value());
    REQUIRE(read_hdr.get_string("DATE-OBS").value() == "2026-08-13T22:16:21.136");
    REQUIRE(!read_hdr.get_double("DATE-OBS").has_value());

    // RA/DEC must be float
    REQUIRE(read_hdr.get_double("RA").has_value());
    REQUIRE(read_hdr.get_double("RA").value() == Catch::Approx(274.704));
    REQUIRE(read_hdr.get_double("DEC").has_value());
    REQUIRE(read_hdr.get_double("DEC").value() == Catch::Approx(-13.80589));

    // RESTACK/EQMODE must be int
    REQUIRE(read_hdr.get_int("RESTACK").has_value());
    REQUIRE(read_hdr.get_int("RESTACK").value() == 0);
    REQUIRE(read_hdr.get_int("EQMODE").has_value());
    REQUIRE(read_hdr.get_int("EQMODE").value() == 0);

    std::filesystem::remove(path);
}

TEST_CASE("calculate_global_weights_are_positive_and_not_normalized") {
    std::vector<tile_compile::FrameMetrics> ms(3);
    ms[0] = {1.0f, 1.0f, 1.0f, 1.0f};
    ms[1] = {2.0f, 2.0f, 2.0f, 1.0f};
    ms[2] = {3.0f, 3.0f, 3.0f, 1.0f};

    auto w = tile_compile::metrics::calculate_global_weights(ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f);

    REQUIRE(w.size() == 3);
    REQUIRE(w[0] > 0.0f);
    REQUIRE(w[1] > 0.0f);
    REQUIRE(w[2] > 0.0f);

    // With these synthetic metrics, the first frame should get the highest weight
    // (lower background/noise), and the third the lowest.
    REQUIRE(w[0] > w[1]);
    REQUIRE(w[1] > w[2]);

    // Must not be normalized to sum=1.
    REQUIRE(w.sum() != Catch::Approx(1.0f).epsilon(1e-5));
}

TEST_CASE("global star weights penalize worse fwhm") {
    std::vector<tile_compile::FrameMetrics> ms(3);
    ms[0] = {1.0f, 1.0f, 1.0f, 1.0f};
    ms[1] = {1.0f, 1.0f, 1.0f, 1.0f};
    ms[2] = {1.0f, 1.0f, 1.0f, 1.0f};

    std::vector<tile_compile::metrics::FrameStarMetrics> stars(3);
    stars[0] = {8.0f, 8.0f, 8.0f, 1.0f, 8.0f, 100};
    stars[1] = {10.0f, 10.0f, 10.0f, 1.0f, 10.0f, 100};
    stars[2] = {14.0f, 14.0f, 14.0f, 1.0f, 14.0f, 100};

    auto w = tile_compile::metrics::calculate_global_weights_with_stars(
        ms, stars, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -3.0f, 3.0f,
        false, 1.0f);

    REQUIRE(w.size() == 3);
    REQUIRE(w[0] > w[1]);
    REQUIRE(w[1] > w[2]);
}

TEST_CASE("adaptive global weights fall back to static weights on tied predictive utility") {
    std::vector<tile_compile::FrameMetrics> ms(5);
    ms[0] = {1.0f, 1.0f, 5.0f, 1.0f};
    ms[1] = {2.0f, 2.0f, 4.0f, 1.0f};
    ms[2] = {3.0f, 3.0f, 3.0f, 1.0f};
    ms[3] = {4.0f, 4.0f, 2.0f, 1.0f};
    ms[4] = {5.0f, 5.0f, 1.0f, 1.0f};

    const auto w_static = tile_compile::metrics::calculate_global_weights(
        ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f, false, 1.0f);
    const auto w_adaptive = tile_compile::metrics::calculate_global_weights(
        ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f, true, 1.0f);

    REQUIRE(w_static.size() == w_adaptive.size());
    for (int i = 0; i < w_static.size(); ++i) {
        REQUIRE(w_adaptive[i] == Catch::Approx(w_static[i]).margin(1.0e-6));
    }
}

TEST_CASE("adaptive global weights respond to asymmetric predictive utility") {
    // 40 frames: noise and gradient energy move together (each predicts the
    // other), the background is unrelated. The correlations are far above
    // 3/sqrt(n), so the utilities are informative and the weights move.
    std::vector<tile_compile::FrameMetrics> ms(40);
    unsigned state = 7u;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state) / static_cast<float>(0xFFFFFFFFu);
    };
    for (int i = 0; i < 40; ++i) {
        const float t = static_cast<float>(i);
        ms[static_cast<size_t>(i)] = {10.0f + 5.0f * next(), 1.0f + 0.1f * t + 0.05f * next(),
                                      10.0f - 0.2f * t + 0.1f * next(), 1.0f};
    }

    const auto w_static = tile_compile::metrics::calculate_global_weights(
        ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f, false, 1.0f);
    const auto w_adaptive = tile_compile::metrics::calculate_global_weights(
        ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f, true, 1.0f);

    REQUIRE(w_static.size() == w_adaptive.size());
    float max_abs_delta = 0.0f;
    for (int i = 0; i < w_static.size(); ++i) {
        max_abs_delta = std::max(max_abs_delta, std::fabs(w_adaptive[i] - w_static[i]));
        REQUIRE(w_adaptive[i] > 0.0f);
    }
    REQUIRE(max_abs_delta > 1.0e-4f);
}

TEST_CASE("adaptive global weights fall back to static weights on uninformative "
          "predictive utility (Methodik 5.3.3 point 3)") {
    // 400 frames of unrelated metrics: every correlation stays near
    // 1/sqrt(n), below the 3/sqrt(n) needed to count as informative.
    std::vector<tile_compile::FrameMetrics> ms(400);
    unsigned state = 12345u;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / static_cast<float>(1u << 24);
    };
    for (auto &m : ms) m = {10.0f + next(), 3.0f + 0.1f * next(), 100.0f + 5.0f * next(), 1.0f};

    const auto w_static = tile_compile::metrics::calculate_global_weights(
        ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f, false, 1.0f);
    const auto w_adaptive = tile_compile::metrics::calculate_global_weights(
        ms, 0.4f, 0.3f, 0.3f, -3.0f, 3.0f, true, 1.0f);
    for (int i = 0; i < w_static.size(); ++i)
        REQUIRE(w_adaptive[i] == Catch::Approx(w_static[i]).margin(1.0e-6));
}
TEST_CASE("FITS audit: streamed byte mask preserves rows and atomic output", "[drizzle-audit]") {
    using namespace tile_compile;
    core::AtomicOutput fixture(std::filesystem::temp_directory_path()/"drizzle-mask-test");
    const std::vector<uint8_t> mask={0,1,0,1,1,1,0,0,1,0,1,0};
    io::FitsHeader header;
    io::write_fits_mask_rows(fixture.path(),mask,3,4,header);
    auto [pixels,stored_header]=io::read_fits_float(fixture.path());
    REQUIRE(pixels.rows()==3);REQUIRE(pixels.cols()==4);
    for(int y=0;y<3;++y) for(int x=0;x<4;++x)
        REQUIRE(pixels(y,x)==static_cast<float>(mask[y*4+x]));
    REQUIRE(stored_header.get_string("ROWORDER").value_or("")=="TOP-DOWN");
    REQUIRE_THROWS(io::write_fits_mask_rows(fixture.path(),mask,4,4,header));
    auto unchanged=io::read_fits_pixels_float(fixture.path());
    REQUIRE(unchanged==pixels);
}

TEST_CASE("FITS audit: write_fits_float is atomic (M2 forward-drizzle store, "
          "audit 2026-09-05 A6)", "[drizzle-audit]") {
    using namespace tile_compile;
    const auto target =
        std::filesystem::temp_directory_path() / "drizzle-float-atomic-test";
    std::filesystem::remove(target);

    Matrix2Df first(2, 3);
    first << 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f;
    io::FitsHeader header;
    io::write_fits_float(target, first, header);
    auto [pixels, stored_header] = io::read_fits_float(target);
    REQUIRE(pixels.rows() == 2);
    REQUIRE(pixels.cols() == 3);
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 3; ++x)
        REQUIRE(pixels(y, x) == first(y, x));

    // Simulate a crash mid-write: stage a competing, incomplete file under
    // the same target and never commit it (mirrors the generic AtomicOutput
    // "abandoned staging" test above, but for the float-plane writer this
    // M2 store actually depends on).
    {
      core::AtomicOutput interrupted(target);
      std::ofstream partial(interrupted.path());
      partial << "not a valid FITS file";
    }
    auto [unchanged, unchanged_header] = io::read_fits_float(target);
    REQUIRE(unchanged.rows() == 2);
    REQUIRE(unchanged.cols() == 3);
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 3; ++x)
        REQUIRE(unchanged(y, x) == first(y, x));
    // No abandoned staging directory left behind next to the target.
    bool found_stage = false;
    for (const auto &entry :
        std::filesystem::directory_iterator(target.parent_path()))
      if (entry.path().filename().string().rfind(
              target.filename().string() + ".stage-", 0) == 0)
        found_stage = true;
    REQUIRE_FALSE(found_stage);

    // A valid second write replaces the first commit atomically.
    Matrix2Df second(1, 1);
    second << 42.0f;
    io::write_fits_float(target, second, header);
    auto [replaced, replaced_header] = io::read_fits_float(target);
    REQUIRE(replaced.rows() == 1);
    REQUIRE(replaced.cols() == 1);
    REQUIRE(replaced(0, 0) == 42.0f);

    std::filesystem::remove(target);
}

TEST_CASE("FITS audit: float row export preserves values and failed rewrites", "[drizzle-audit]") {
    using namespace tile_compile;
    core::AtomicOutput fixture(std::filesystem::temp_directory_path()/"drizzle-float-row-test");
    const std::vector<float> values = {-7.0f, 0.125f, 9.5f, 100.0f, -0.5f, 2.0f};
    io::FitsHeader header;
    io::write_fits_float_rows(fixture.path(), values, 2, 3, header);
    auto [pixels, stored] = io::read_fits_float(fixture.path());
    REQUIRE(stored.get_string("ROWORDER").value_or("") == "TOP-DOWN");
    for (int y = 0; y < 2; ++y) for (int x = 0; x < 3; ++x)
        REQUIRE(pixels(y, x) == values[y * 3 + x]);
    REQUIRE_THROWS(io::write_fits_float_rows(fixture.path(), values, 3, 3, header));
    REQUIRE(io::read_fits_pixels_float(fixture.path()) == pixels);
}

 #else
 int tile_compile_tests_metrics_stub() { return 0; }

#endif
