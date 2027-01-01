// Plays the interface with a mouse or a finger and photographs it frame by frame, for film.html.
//   node website/film/capture.mjs <address> <de|en> <desktop|phone|hand> <out folder> [scene,scene]
// <address>: a tile_compile backend with example runs, never one with real data: a run is started on it. It has to offer
// the lights folder LIGHTS (default /aufnahmen/M42/lights). Written are <out>/<lang>-<device>/<scene>/NNNN.jpg and
// scenes.json: for every film frame the picture, the pointer and what the camera looks at.
//   desktop: the scenes of the landscape film. phone: those of the portrait one. hand: the phone within the landscape film.
// Needs a Chromium (CHROME, default /usr/bin/chromium-browser).
import { spawn } from 'node:child_process'; import fs from 'node:fs'; import os from 'node:os'; import path from 'node:path';
const [address, lang, device, outRoot, only] = process.argv.slice(2);
const LIGHTS = process.env.LIGHTS || '/aufnahmen/M42/lights';
const DEV = { desktop: { w: 1440, h: 684, s: 2 }, phone: { w: 432, h: 656, s: 2.5, touch: true }, hand: { w: 390, h: 844, s: 2, touch: true } }[device];
const out = path.join(outRoot, `${lang}-${device}`); fs.mkdirSync(out, { recursive: true });
const ms = n => new Promise(r => setTimeout(r, n)), ease = x => x * x * (3 - 2 * x);

const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'film-'));
const ch = spawn(process.env.CHROME || '/usr/bin/chromium-browser', ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${prof}`, '--no-first-run', '--hide-scrollbars', '--force-color-profile=srgb', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wsu = await new Promise(r => { let b = ''; ch.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) r(m[0]); }); });
const tab = (await (await fetch(`http://127.0.0.1:${new URL(wsu).port}/json`)).json()).find(t => t.type === 'page');
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
let id = 0; const open = new Map();
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) { open.get(d.id)?.(d); open.delete(d.id); } };
const cmd = (method, params = {}) => new Promise(r => { open.set(++id, r); ws.send(JSON.stringify({ id, method, params })); }).then(d => { if (d.error) throw new Error(`${method} ${d.error.message}`); return d.result; });
const ev = async (f, ...a) => { const r = await cmd('Runtime.evaluate', { expression: `(${f})(...${JSON.stringify(a)})`, returnByValue: true, awaitPromise: true, userGesture: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
const has = sel => ev('s => !!document.querySelector(s)?.checkVisibility()', sel);
const until = async (test, s = 60) => { const end = Date.now() + s * 1000; while (!(typeof test === 'string' ? await has(test) : await test())) { if (Date.now() > end) throw new Error(`not there: ${test}`); await ms(120); } };
const box = async sel => { await until(sel); return ev('s => { const b = document.querySelector(s).getBoundingClientRect(); return { x: b.x, y: b.y, w: b.width, h: b.height }; }', sel); };
const go = async (hash, wait = 2500) => { await cmd('Page.navigate', { url: address + hash }); await ms(300); await until('[data-tile-compile]'); await ms(wait); };

// --- what is filmed
const scenes = {}; let S = null, dir = '', shots = 0, px = DEV.w * .62, py = DEV.h * .55, down = 0;
const scene = async (name, f) => {
  if (only && !only.split(',').includes(name)) return;
  S = { w: DEV.w, h: DEV.h, frames: [], cams: [], marks: [] }; dir = path.join(out, name); fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir); shots = 0;
  await f(); scenes[name] = S; console.log(name, S.frames.length, 'frames', shots, 'pictures'); S = null;
};
const shoot = async () => { fs.writeFileSync(path.join(dir, String(++shots).padStart(4, '0') + '.jpg'), Buffer.from((await cmd('Page.captureScreenshot', { format: 'jpeg', quality: 90 })).data, 'base64')); };
const frame = async () => { if (!S) return; await shoot(); S.frames.push([shots, Math.round(px), Math.round(py), down]); };
/** The picture stands: one photograph for all frames. */
const hold = async (n, settle = 250) => { if (!S) return; await ms(settle); await shoot(); for (let i = 0; i < n; i++) S.frames.push([shots, Math.round(px), Math.round(py), down]); };
/** From here on the camera moves to the middle of `sel`, enlarged `z` times; without it to the whole. */
const cam = async (sel, z = 1, dx = 0, dy = 0) => { if (!S) return; const b = sel ? await box(sel) : { x: 0, y: 0, w: DEV.w, h: DEV.h }; S.cams.push([S.frames.length, (b.x + b.w / 2) / DEV.w + dx, (b.y + b.h / 2) / DEV.h + dy, z]); };
/** From here on the next caption counts. */
const mark = () => S?.marks.push(S.frames.length);
const mouse = (type, more = {}) => cmd('Input.dispatchMouseEvent', { type, x: px, y: py, button: type === 'mouseMoved' && !down ? 'none' : 'left', buttons: down ? 1 : 0, clickCount: type === 'mouseMoved' ? 0 : 1, ...more });
const touch = (type, pts) => cmd('Input.dispatchTouchEvent', { type, touchPoints: pts });
let byMouse = !DEV.touch;
const moveTo = async (x, y, n) => {
  const [x0, y0] = [px, py], d = Math.hypot(x - x0, y - y0), k = n ?? Math.round(Math.min(34, Math.max(10, d / (DEV.touch ? 14 : 24))));
  for (let i = 1; i <= k; i++) { const f = ease(i / k); px = x0 + (x - x0) * f; py = y0 + (y - y0) * f; if (byMouse) await mouse('mouseMoved'); else if (down) await touch('touchMove', [{ x: px, y: py }]); await frame(); }
};
const press = async on => { down = on ? 1 : 0; if (!byMouse) await touch(on ? 'touchStart' : 'touchEnd', on ? [{ x: px, y: py }] : []); else await mouse(on ? 'mousePressed' : 'mouseReleased', { buttons: on ? 1 : 0 }); };
/**
 * Holds what is below the pointer while `f` draws it. A finger's is sent as a mouse's: headless Chromium puts touches that
 * go on during a photograph at the wrong place. What the page does is the same.
 */
const grab = async f => { byMouse = true; await press(true); await f(); await press(false); byMouse = !DEV.touch; };
const click = async (sel, after = 400) => { const b = await box(sel); await moveTo(b.x + b.w / 2, b.y + b.h / 2); await hold(4, 0); await press(true); await hold(3, 60); await press(false); await ms(after); };
const type = async (sel, text) => { await click(sel, 200); await ev('s => document.querySelector(s).select?.()', sel); for (const c of text) { await cmd('Input.insertText', { text: c }); await frame(); } await hold(6, 50); for (const t of ['keyDown', 'keyUp']) await cmd('Input.dispatchKeyEvent', { type: t, key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, ...(t === 'keyDown' ? { text: '\r' } : {}) }); await ms(300); };
/** The slider `sel` is drawn from its middle to the share `to`. */
const slide = async (sel, to) => { const b = await box(sel), y = b.y + b.h / 2; await moveTo(b.x + b.w / 2, y); await grab(async () => { await moveTo(b.x + b.w * to, y, 34); }); };
/** A finger pushes the page up by `dy`. */
const swipe = async dy => { await moveTo(DEV.w * .8, DEV.h * (dy > 0 ? .78 : .3)); await press(true); await moveTo(px, py - dy, Math.round(Math.min(30, Math.max(12, Math.abs(dy) / 12)))); await hold(3, 120); await press(false); await ms(200); };
/** Until `end`, one photograph after the other, spread over `n` frames. */
const live = async (end, n) => { const from = S.frames.length, list = []; let more = 2; while (more > 0) { await ms(60); await shoot(); list.push(shots); if (await end()) more--; } S.frames.length = from; for (let i = 0; i < n; i++) S.frames.push([list[Math.floor(i * list.length / n)], Math.round(px), Math.round(py), 0]); };
/** Before the film begins: the name of the run that will be started. */
const name = async () => { await go('#/lights'); await type('[data-large] [data-field=runName]', lang === 'de' ? 'M42_Beispiel' : 'M42_Example'); await ms(800); };
const text = (sel, t) => () => ev('(s, t) => (document.querySelector(s)?.textContent ?? "").includes(t)', sel, t);
const openEditor = async () => { for (let n = 0; n < 40 && !(await has('[data-command]')); n++) { await ev('() => document.querySelector("[data-take-over]:not(:disabled),[data-editor-open]:not(:disabled)")?.click()'); await ms(1200); } await until('[data-viewer] img[data-loaded]'); await ms(1500); };
/** The run that was started is over and its result is there. */
const over = async () => !(await has('[data-stop]')) && ev('() => document.querySelectorAll("[data-large] [data-phase][data-tone=good]").length >= 15');

try {
  await cmd('Page.enable'); await cmd('Runtime.enable');
  await cmd('Emulation.setDeviceMetricsOverride', { width: DEV.w, height: DEV.h, deviceScaleFactor: DEV.s, mobile: !!DEV.touch });
  if (DEV.touch) await cmd('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
  await cmd('Emulation.setTimezoneOverride', { timezoneId: 'Europe/Vienna' });
  await cmd('Page.addScriptToEvaluateOnNewDocument', { source: `try { localStorage.setItem('tile-compile.look', 'dark'); localStorage.setItem('tile-compile.language', '${lang}'); } catch {}` });

  if (device === 'desktop') {
    if (!only) await name(); await go('', 4500); px = DEV.w * .62; py = DEV.h * .55;
    await scene('table', async () => { await cam(null); await hold(45); await moveTo(DEV.w * .3, DEV.h * .3, 30); await hold(10); });
    await scene('lights', async () => {
      await cam('[data-tile=lights]', 2.1, .04, .06); await hold(22); await type('[data-tile=lights] [data-field=input]', LIGHTS); await click('[data-tile=lights] [data-scan]');
      await until(text('[data-tile=lights]', '240')); await ms(600); await moveTo(px + 130, py + 60, 14); await hold(70); });
    await scene('parameters', async () => {
      await cam('[data-tile=parameters]', 2.0, .04, .04); await hold(24); await click('[data-tile=parameters] [data-situation=altaz]', 1200); await moveTo(px + 120, py + 50, 12); await hold(80); });
    await scene('start', async () => {
      await cam('[data-tile=monitor]', 1.9, 0, .0); await hold(34); await cam(null); await hold(14); await click('[data-tile=monitor] [data-new-run]', 200); await until('[data-start=ready]'); await ms(300); await hold(30); await cam('[data-start=ready]', 1.3, -.5, -.5); await hold(45);
      await cam('[data-start-go]', 1.5); mark(); await click('[data-start-go]', 900); await cam('[data-start-confirm]', 1.8); await hold(58); await click('[data-start-confirm] [data-confirm]', 300); });
    await scene('run', async () => { await until('[data-large=monitor] [data-stop]'); px = DEV.w * .64; py = DEV.h * .66; await cam('[data-large=monitor]', 1.42, -.5, -.5); await live(over, 235); });
    await scene('result', async () => {
      await until('[data-large] img'); await ms(2500); await cam('[data-large=monitor]', 1.42, -.5, -.5); await hold(45); await cam(null); mark(); await click('[data-view=statistics]', 2500); await cam('[data-large=statistics]', 1.3, -.2, -.5); await hold(68); await cam(null); mark(); await click('[data-part=frames]', 1500);
      const b = await box('[data-timeline]'); await ev('() => document.querySelector("[data-readout]").scrollIntoView({ block: "start" })'); await ms(300); const c = await box('[data-timeline]'); await moveTo(c.x + c.w * .15, c.y + 50); await grab(() => moveTo(c.x + c.w * .9, c.y + 50, 55)); await hold(15); });
    await scene('editor', async () => {
      await click('[data-view=editor]', 1500); await openEditor(); await cam(null); await hold(25); await click('[data-command=contrast]', 900);
      await cam('[data-set=amount]', 1.45, -.12, .12); await slide('[data-set=amount]', .64); await ms(2500); await hold(20); await click('[data-apply]', 2500);
      await cam(null); mark(); await click('[data-compare=split]', 2500); await cam('[data-viewer]', 1.3); const l = await box('[data-split-line]'); await hold(12); await moveTo(l.x + l.w / 2, l.y + l.h / 2); await grab(async () => { await moveTo(px - 300, py, 42); await moveTo(px + 250, py, 48); await moveTo(px - 130, py, 26); }); await hold(25); });
  } else if (device === 'phone') {
    if (!only) await name(); await go('', 3500); px = DEV.w * .7; py = DEV.h * .6;
    await scene('table', async () => { await hold(40); await swipe(260); await hold(12); await swipe(-300); await hold(6); });
    await scene('lights', async () => {
      await click('[data-card=lights]', 900); await hold(12); await type('[data-large] [data-field=input]', LIGHTS); await hold(8); await click('[data-scan]'); await until(text('[data-large=lights]', '240')); await ms(700);
      await swipe(430); await swipe(170); await hold(60); });
    await scene('parameters', async () => {
      await click('[data-step-tab=parameters]', 1500); await hold(30); await ev('() => { const fold = document.querySelector("[data-situation=altaz]").closest("details").querySelector("summary"); fold.dataset.film = ""; fold.scrollIntoView({ block: "center", behavior: "smooth" }); }'); for (let i = 0; i < 12; i++) await frame();
      await click('[data-film]', 500); await ev('() => document.querySelector("[data-situation=altaz]").scrollIntoView({ block: "center", behavior: "smooth" })'); for (let i = 0; i < 10; i++) await frame();
      await click('[data-situation=altaz]', 1000); await hold(18); await ev('() => document.querySelector("[data-field=\'registration.star_topk\']").scrollIntoView({ block: "center", behavior: "smooth" })'); for (let i = 0; i < 12; i++) await frame(); await hold(45); });
    await scene('start', async () => { await click('[data-step-tab=monitor]', 1200); await hold(12); await click('[data-new-run]', 300); await until('[data-start=ready]'); await ms(400); await hold(50); mark(); await click('[data-start-go]', 900); await hold(45); await click('[data-start-confirm] [data-confirm]', 300); });
    await scene('run', async () => { await until('[data-foot] [data-stop]'); px = DEV.w * 1.3; py = DEV.h * .8; await live(over, 235); });
    await scene('result', async () => {
      px = DEV.w * .7; await click('[data-step-tab=statistics]', 2500); await hold(60); mark(); await click('[data-part=frames]', 1500); await ev('() => document.querySelector("[data-timeline]").scrollIntoView({ block: "start" })'); await ms(500);
      const c = await box('[data-timeline]'); await moveTo(c.x + c.w * .2, c.y + 70); await grab(() => moveTo(c.x + c.w * .88, c.y + 70, 55)); await hold(15); });
    await scene('editor', async () => {
      await click('[data-step-tab=editor]', 1500); await openEditor(); await hold(20); await click('[data-command=contrast]', 1200); await slide('[data-set=amount]', .64); await ms(2500); await hold(15); await click('[data-apply]', 2500);
      mark(); await click('[data-compare=split]', 2500); const l = await box('[data-split-line]'); await hold(12); await moveTo(l.x + l.w / 2, l.y + l.h / 2); await grab(async () => { await moveTo(px - 110, py, 36); await moveTo(px + 200, py, 46); await moveTo(px - 100, py, 26); }); await hold(25); });
    await scene('other', async () => { await click('[data-steps=home]', 1200); await hold(10); await click('[data-home=board]', 2500); await hold(75); });
  } else {
    await go('', 3500); px = DEV.w * .7; py = DEV.h * .62;
    await scene('hand', async () => { await hold(40); await swipe(330); await hold(12); await click('[data-card=editor]', 1500); await openEditor(); await hold(60); await click('[data-steps=run]', 1500); await hold(45); });
  }
  const file = path.join(out, 'scenes.json'), before = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {};
  fs.writeFileSync(file, JSON.stringify({ ...before, ...scenes }));
} catch (error) { console.log('FAILED', error.message); fs.writeFileSync(path.join(out, 'failed.jpg'), Buffer.from((await cmd('Page.captureScreenshot', { format: 'jpeg' })).data, 'base64')); process.exitCode = 1;
} finally { ws.close(); ch.kill(); await new Promise(r => ch.on('close', r)); fs.rmSync(prof, { recursive: true, force: true }); }
