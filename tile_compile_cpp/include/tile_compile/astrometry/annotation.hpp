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
    double snr = 0.0;  // faint stars only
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

struct AnnotationResult {
    std::string status = "not_run";  // ok | no_wcs | no_image | write_failed | error
    std::string error;
    std::string output;
    int width = 0, height = 0;
    double pixel_scale_arcsec = 0.0;
    double center_ra = 0.0, center_dec = 0.0;
    double background = 0.0;
    double noise_sigma = 0.0;
    int stars_detected = 0;
    int stars_matched = 0;
    double fwhm_px = 0.0;
    int gaia_stars = 0;
    double gaia_faintest_mag = 0.0;  // the catalog's depth in this field
    double faintest_mag = 0.0;       // faintest identified star (overlap)
    double limit90_mag = 0.0;        // 90th percentile of identified stars
    bool limit_capped_by_catalog = false;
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
    int x = 0, y = 0;
    double flux = 0.0;
    double snr = 0.0;
};

struct DetectionResult {
    std::vector<DetectedStar> stars;
    double background = 0.0;  // median of the background map over valid pixels
    double sigma = 0.0;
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
std::pair<int, int> place_label(int x, int y, int w, int h, int gap,
                                int bound_w, int bound_h,
                                std::vector<std::array<int, 4>> &taken,
                                bool *collided = nullptr);

}  // namespace detail

}  // namespace tile_compile::astrometry
