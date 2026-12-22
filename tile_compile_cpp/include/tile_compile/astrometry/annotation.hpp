#pragma once

// Annotated preview of the final image: the stretched RGB as a JPEG with
// deep-sky objects, the brightest stars and the faintest stars detected and
// identified, beside a panel with the main image data (field, scale, noise,
// star count, FWHM, faintest star found). Uses the image's WCS, the local
// Siril Gaia catalog and, when Siril is installed, its object catalogs
// (Messier, NGC, IC, Sh2, named stars). Never changes any FITS output.

#include "tile_compile/astrometry/wcs.hpp"
#include "tile_compile/core/types.hpp"
#include "tile_compile/io/fits_io.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace tile_compile::astrometry {

struct AnnotationOptions {
    int max_width = 2400;          // image part of the JPEG, px
    int bright_stars = 12;         // labelled brightest stars
    int faint_stars = 8;           // marked faintest identified stars
    double detect_sigma = 5.0;     // detection threshold (aperture S/N)
    int jpeg_quality = 92;
    std::string gaia_catalog_dir;    // empty: default Siril Gaia XP directory
    std::string object_catalog_dir;  // empty: Siril's installed catalogue
};

struct AnnotationInputs {
    // Stretched display image, values 0..1, FITS row order (row 0 = bottom).
    const Matrix2Df *R = nullptr;
    const Matrix2Df *G = nullptr;
    const Matrix2Df *B = nullptr;
    // Linear luminance for detection, noise and FWHM (same size).
    const Matrix2Df *linear_luminance = nullptr;
    // Optional masks (rows*cols, nonzero = valid): the output canvas, and the
    // area every frame covers (the faintest stars are taken only there).
    const std::vector<uint8_t> *valid_mask = nullptr;
    const std::vector<uint8_t> *overlap_mask = nullptr;
    WCS wcs;
    std::string title;
    // Rows the caller adds to the panel's first block (key, value).
    std::vector<std::pair<std::string, std::string>> info_rows;
    // Rows the caller adds after the measured block (e.g. PCC).
    std::vector<std::pair<std::string, std::string>> process_rows;
};

struct AnnotatedStar {
    double x = 0.0, y = 0.0;  // FITS pixel (0-based, row 0 = bottom)
    double ra = 0.0, dec = 0.0;
    double mag = 0.0;
    std::string band;  // "V" (named-star catalog) or "G" (Gaia)
    std::string name;
    double snr = 0.0;        // measured S/N (0 = not measured)
    double offset_px = 0.0;  // catalog position - measured centroid
    double mag_measured = 0.0;  // zero_point - 2.5 log10(flux), faint stars
};

struct AnnotatedObject {
    double x = 0.0, y = 0.0;
    double ra = 0.0, dec = 0.0;
    double diameter_arcmin = 0.0;
    double mag = 0.0;  // 0 = unknown
    std::string name;
    std::string alias;
    std::string catalog;
};

struct StarProfileSummary {
    std::size_t count = 0;
    double halfmax_px = 0, halfmax_p25_px = 0, halfmax_p75_px = 0;
    double moment_fwhm_px = 0;
};

struct AnnotationResult {
    std::string status = "not_run";  // ok | no_wcs | no_image | write_failed | error
    std::string error;
    std::string output;
    int width = 0, height = 0;
    double pixel_scale_arcsec = 0.0;
    double center_ra = 0.0, center_dec = 0.0;
    double background = 0.0;
    double noise_sigma = 0.0;
    int stars_verified = 0;          // matched in position and brightness
    double position_rms_px = 0.0;    // catalog - centroid, S/N >= 20 stars
    int position_stars = 0;
    double zero_point = 0.0;         // G = zero_point - 2.5 log10(flux)
    double zero_point_scatter = 0.0; // robust sigma of the zero point
    int zero_point_stars = 0;
    StarProfileSummary star_profiles;
    double fwhm_px = 0.0;
    int gaia_stars = 0;
    double gaia_faintest_mag = 0.0;  // the catalog's depth in this field
    double faintest_mag = 0.0;       // faintest verified star (overlap)
    bool limit_capped_by_catalog = false;
    int bright_unconfirmed = 0;      // catalog stars with no star at their place
    std::string object_catalog_dir;  // empty: none found
    std::vector<AnnotatedStar> bright;
    std::vector<AnnotatedStar> faint;
    std::vector<AnnotatedObject> objects;
};

AnnotationResult render_annotated_preview(const AnnotationInputs &in,
                                          const AnnotationOptions &opt,
                                          const std::filesystem::path &out_jpg);

// WCS from the CRVAL/CRPIX/CD (or CDELT/CROTA) keys of a FITS header; invalid
// (valid() false) when the header carries none.
WCS wcs_from_fits_header(const io::FitsHeader &hdr, int naxis1, int naxis2);

namespace detail {

struct CatalogRow {
    std::string name;
    double ra = 0.0, dec = 0.0;
    double diameter = 0.0;  // arcmin, 0 = unknown
    double mag = 99.0;      // 99 = unknown
    std::string alias;
};

// Siril catalogue CSV (header line with name,ra,dec[,diameter][,mag][,alias]
// in any order; stars.csv also has pmra,pmdec). Missing file: empty.
std::vector<CatalogRow> read_siril_catalog_csv(const std::filesystem::path &path);

// Siril's installed catalogue directory (holds messier.csv), or empty.
std::string find_siril_object_catalog_dir();

struct DetectedStar {
    int x = 0, y = 0;          // peak pixel
    double cx = 0.0, cy = 0.0; // centroid
    double flux = 0.0;         // 9x9 sum minus the 13x13 ring's mean level
    double snr = 0.0;          // flux / measured flux noise
};

struct DetectionResult {
    std::vector<DetectedStar> stars;
    // 3x3 mean of the image minus the background map (0 outside the valid
    // pixels); used to confirm the brightest stars, whose saturated cores
    // are noisy plateaus without a clean maximum.
    Matrix2Df smoothed_residual;
    double background = 0.0;  // median of the background map over valid pixels
    double sigma = 0.0;       // pixel noise
    // Noise of the flux estimator, measured at sky positions: the stacked
    // image's noise is correlated (drizzle, interpolation), so it is well
    // above sigma * 9.
    double flux_noise = 0.0;
    StarProfileSummary star_profiles;
    double fwhm_px = 0.0;     // median of stars with S/N > 30, 0 if none
};

DetectionResult detect_stars(const Matrix2Df &L, const std::vector<uint8_t> *valid,
                             double detect_sigma);

// Places a w x h label near the anchor (x, y) at one of eight positions
// around it, the first that stays inside [0, bound_w) x [0, bound_h) and
// overlaps none of `taken`; returns its top-left corner and adds it to
// `taken`. When all eight are taken, the label steps up or down by its height
// (up to eight steps); when that fails too, returns the first position inside
// the bounds and sets *collided.
// A bright catalog star at (x, y) is confirmed when the smoothed residual
// there is at least 10 sigma and at least half the highest value within
// 12 px (the place is in a star's core, not in a neighbour's wing). Returns
// the distance from (x, y) to the centroid of that core (pixels at half the
// highest value or more), or a negative value when not confirmed.
double confirm_bright_star(const DetectionResult &det, double x, double y);

std::pair<int, int> place_label(int x, int y, int w, int h, int gap,
                                int bound_w, int bound_h,
                                std::vector<std::array<int, 4>> &taken,
                                bool *collided = nullptr);

}  // namespace detail

}  // namespace tile_compile::astrometry
