// The HMS preview reads and patches hypermetric_stretch in the run's YAML,
// including the local_contrast sub-block. No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = { location: { protocol: "http:", host: "localhost:8080", hostname: "localhost", port: "8080" } };
globalThis.localStorage ??= { getItem() { return null; }, setItem() {} };

const { readHmsYaml, patchHmsYaml, nestParams } = await import("../js/components/hms-preview.js");

const YAML = [
  "pipeline:",
  "  mode: production",
  "hypermetric_stretch:",
  "  enabled: true",
  "  target_bg: 0.2",
  "  color_cast_correction:",
  "    enabled: true",
  "    strength: 0.9",
  "  local_contrast:",
  "    enabled: true",
  "    radius_px: 24",
  "",
  "chroma_denoise:",
  "  enabled: false",
  "",
].join("\n");

test("reads local_contrast from its own sub-block, defaults for the rest", () => {
  const v = readHmsYaml(YAML);
  assert.equal(v.target_bg, 0.2);
  assert.equal(v["local_contrast.enabled"], true);
  assert.equal(v["local_contrast.radius_px"], 24);
  // strength of color_cast_correction must not stand in for it
  assert.equal(v["local_contrast.strength"], 0.6);
  assert.equal(v["local_contrast.local_noise_shrink"], false);
  assert.equal(v["local_contrast.detail_noise_k"], 1);
  assert.equal(v["local_contrast.protect_highlights"], true);
});

test("patches existing keys in place and adds missing ones inside the sub-block", () => {
  const out = patchHmsYaml(YAML, {
    target_bg: 0.25,
    "local_contrast.radius_px": 32,
    "local_contrast.local_noise_shrink": true,
  });
  const lines = out.split("\n");
  assert.ok(lines.includes("  target_bg: 0.25"));
  assert.ok(lines.includes("    radius_px: 32"));
  const lc = lines.indexOf("  local_contrast:");
  const shrink = lines.indexOf("    local_noise_shrink: true");
  const chroma = lines.indexOf("chroma_denoise:");
  assert.ok(lc >= 0 && shrink > lc && shrink < chroma, out);
  assert.ok(lines.includes("    strength: 0.9"), "color_cast_correction untouched");
  assert.ok(lines.includes("  enabled: false"), "chroma_denoise untouched");
  const again = readHmsYaml(out);
  assert.equal(again["local_contrast.local_noise_shrink"], true);
  assert.equal(again["local_contrast.radius_px"], 32);
});

test("creates the sub-block when it is missing", () => {
  const yaml = "hypermetric_stretch:\n  target_bg: 0.15\nbge:\n  enabled: true\n";
  const out = patchHmsYaml(yaml, { "local_contrast.enabled": true, "local_contrast.detail_noise_k": 2 });
  assert.equal(out, "hypermetric_stretch:\n  target_bg: 0.15\n  local_contrast:\n    enabled: true\n    detail_noise_k: 2\nbge:\n  enabled: true\n");
});

test("nests dotted parameters for the preview request", () => {
  assert.deepEqual(nestParams({ target_bg: 0.2, "local_contrast.enabled": true, "local_contrast.strength": 0.5 }),
    { target_bg: 0.2, local_contrast: { enabled: true, strength: 0.5 } });
});
