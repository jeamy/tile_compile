// Every configuration parameter of the schema has its GUI texts (label,
// tooltip, explain) in German and English, no text names a parameter the
// schema no longer has, and a default stated in a text is the schema's
// default (which the C++ config defaults are held to). No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const here = (p) => new URL(p, import.meta.url);
const schema = JSON.parse(readFileSync(here("../../tile_compile_cpp/tile_compile.schema.json"), "utf8"));
const LANGS = ["de", "en"];
const KINDS = ["label", "short_help", "explain"];
const texts = Object.fromEntries(LANGS.map((l) => [l, JSON.parse(readFileSync(here(`../i18n/${l}.json`), "utf8"))]));

function leafPaths(node, prefix = "", out = new Map()) {
  for (const [key, child] of Object.entries(node.properties || {})) {
    const path = prefix + key;
    if (child.type === "object" && child.properties) leafPaths(child, path + ".", out);
    else out.set(path, child);
  }
  return out;
}
const leaves = leafPaths(schema);

test("every schema parameter has label, tooltip and explain in de and en", () => {
  const missing = [];
  for (const lang of LANGS)
    for (const path of leaves.keys())
      for (const kind of KINDS) {
        const value = texts[lang][`param.${path}.${kind}`];
        if (typeof value !== "string" || !value.trim()) missing.push(`${lang}: param.${path}.${kind}`);
      }
  assert.deepEqual(missing, []);
});

test("no parameter text for a path the schema does not have", () => {
  const stale = [];
  for (const lang of LANGS)
    for (const key of Object.keys(texts[lang])) {
      const m = /^param\.(.+)\.(label|short_help|explain)$/.exec(key);
      if (m && !leaves.has(m[1])) stale.push(`${lang}: ${key}`);
    }
  assert.deepEqual(stale, []);
});

const TRUE_WORDS = new Set(["true", "an", "on", "ein"]);
const FALSE_WORDS = new Set(["false", "aus", "off"]);
const EMPTY_WORDS = new Set(['""', "leer", "empty", "(leer)", "(empty)"]);

function statedMatches(stated, dflt) {
  // A remark in parentheses after the value ("false (opt-in)") is allowed.
  const s = stated.trim().replace(/\s*\([^()]*\)$/, "").replace(/^`(.*)`$/, "$1").replace(/^"(.+)"$/, "$1");
  const low = s.toLowerCase();
  if (typeof dflt === "boolean") return dflt ? TRUE_WORDS.has(low) : FALSE_WORDS.has(low);
  if (typeof dflt === "number") {
    const n = Number(s.replace(",", "."));
    return Number.isFinite(n) && Math.abs(n - dflt) <= 1e-9 * Math.max(1, Math.abs(dflt));
  }
  if (typeof dflt === "string") return dflt === "" ? EMPTY_WORDS.has(low) : s === dflt;
  if (Array.isArray(dflt)) {
    try { return JSON.stringify(JSON.parse(s)) === JSON.stringify(dflt); } catch { return false; }
  }
  return true;
}

test("a default named in a parameter text is the schema default", () => {
  const wrong = [];
  for (const lang of LANGS)
    for (const [path, node] of leaves) {
      if (!("default" in node)) continue;
      for (const kind of ["short_help", "explain"]) {
        const text = texts[lang][`param.${path}.${kind}`] || "";
        for (const m of text.matchAll(/Default:\s*(.+?)(?:\.\s|\.?$)/g))
          // "Default: false, so existing configurations ..." names the value first.
          if (!statedMatches(m[1], node.default) && !statedMatches(m[1].split(", ")[0], node.default))
            wrong.push(`${lang}: param.${path}.${kind} says "${m[1]}", schema ${JSON.stringify(node.default)}`);
      }
    }
  assert.deepEqual(wrong, []);
});

test("no parameter text names a path of one machine", () => {
  const local = [];
  for (const lang of LANGS)
    for (const [key, value] of Object.entries(texts[lang]))
      if (key.startsWith("param.") && /\/(home|media)\/\w/.test(String(value))) local.push(`${lang}: ${key}`);
  assert.deepEqual(local, []);
});

test("a default named in a schema description is the schema default", () => {
  const wrong = [];
  for (const [path, node] of leaves) {
    if (!("default" in node) || typeof node.description !== "string") continue;
    for (const m of node.description.matchAll(/Default:\s*(.+?)(?:\.\s|\.?$)/g))
      if (!statedMatches(m[1], node.default) && !statedMatches(m[1].split(", ")[0], node.default))
        wrong.push(`${path} says "${m[1]}", default ${JSON.stringify(node.default)}`);
  }
  assert.deepEqual(wrong, []);
});

test("no schema description names a path of one machine", () => {
  const local = [...leaves].filter(([, node]) => /\/(home|media)\/\w/.test(String(node.description || "")))
    .map(([path]) => path);
  assert.deepEqual(local, []);
});
