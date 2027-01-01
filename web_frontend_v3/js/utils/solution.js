// js/utils/solution.js – Die Lösung eines Plate Solve als Anzeige

/** What a solved job tells (`parse_astrometry_wcs_summary` in the backend), as rows of a label and its value. */
export function solutionFields(solution) {
  const { ra_deg, dec_deg, pixel_scale_arcsec, rotation_deg } = solution || {};
  const shown = (value, digits, unit) => (Number.isFinite(value) ? `${value.toFixed(digits)}${unit}` : "\u2014");
  // A scale of 0 stands for none, and there is no rotation without one.
  const hasScale = pixel_scale_arcsec > 0;
  return [
    ["RA", shown(ra_deg, 5, "\u00b0")],
    ["DEC", shown(dec_deg, 5, "\u00b0")],
    ["Scale", hasScale ? shown(pixel_scale_arcsec, 3, "\u2033/px") : "\u2014"],
    ["Rotation", hasScale ? shown(rotation_deg, 2, "\u00b0") : "\u2014"],
  ];
}
