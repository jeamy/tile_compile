// Records film.html headless, frame by frame, into an mp4 (H.264, no sound) and writes its poster.
//   node website/film/record.mjs video <de|en> <wide|tall> <out.mp4> <clips folder>
//   node website/film/record.mjs stills <de|en> <wide|tall> <out prefix> <clips folder> [t1,t2,...]   (default: every scene)
// The clips are what capture.mjs photographed: <lang>-desktop and <lang>-hand for wide, <lang>-phone for tall.
// Needs a Chromium (CHROME, default /usr/bin/chromium-browser) and ffmpeg with libx264.
import { spawn } from 'node:child_process'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os';
const [mode, lang, fmt, out, clips, arg] = process.argv.slice(2);
const [W, H] = fmt === 'tall' ? [1080, 1920] : [1920, 1080];
const page = `file://${path.join(import.meta.dirname, 'film.html')}?rec=1&lang=${lang}&fmt=${fmt}&clips=${encodeURIComponent('file://' + path.resolve(clips))}`;
const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'film-'));
const ch = spawn(process.env.CHROME || '/usr/bin/chromium-browser', ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${prof}`, '--hide-scrollbars', '--allow-file-access-from-files', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wsu = await new Promise(r => { let b = ''; ch.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) r(m[0]); }); });
const port = new URL(wsu).port, tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page');
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
let id = 0; const wait = new Map(), errs = [];
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && wait.has(d.id)) { wait.get(d.id)(d); wait.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') errs.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text); };
const cmd = (method, params = {}) => new Promise(r => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); }).then(d => { if (d.error) throw new Error(method + ' ' + JSON.stringify(d.error)); return d.result; });
const ev = async x => { const r = await cmd('Runtime.evaluate', { expression: x, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
const jpeg = async q => Buffer.from((await cmd('Page.captureScreenshot', { format: 'jpeg', quality: q })).data, 'base64');
try {
  await cmd('Runtime.enable'); await cmd('Page.enable');
  await cmd('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await cmd('Page.navigate', { url: page }); await new Promise(r => setTimeout(r, 800));
  const total = await ev('window.FILM.ready');
  await ev('document.fonts.ready.then(() => 1)');
  if (mode === 'stills') {
    const all = (await ev('window.FILM.scenes()')).flatMap(([, t, d]) => (d > 6 ? [.1, .35, .6, .9] : [.25, .85]).map(f => (t + d * f).toFixed(2)));
    for (const t of arg ? arg.split(',') : all) { await ev(`window.FILM.show(${+t})`); fs.writeFileSync(`${out}-${t}.jpg`, await jpeg(88)); }
  } else {
    const fps = 25, n = Math.round(total * fps);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
      '-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p', '-c:v', 'libx264', '-profile:v', 'main', '-preset', 'slow', '-crf', fmt === 'tall' ? '23' : '26',
      '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', '-an', '-f', 'mp4', out + '.part'], { stdio: ['pipe', 'inherit', 'inherit'] });
    const push = b => new Promise(r => ff.stdin.write(b) ? r() : ff.stdin.once('drain', r));
    let sig = '', buf = null;
    for (let f = 0; f < n; f++) {
      const s = await ev(`window.FILM.show(${f / fps})`) + '|' + f;  // every frame moves (slow zooms), so every frame is photographed
      if (s !== sig) { buf = await jpeg(92); sig = s; }
      await push(buf);
    }
    ff.stdin.end(); const rc = await new Promise(r => ff.on('close', r)); if (rc) throw new Error('ffmpeg ' + rc);
    fs.renameSync(out + '.part', out);
    await ev('window.FILM.show(2.5)'); fs.writeFileSync(out.replace(/\.mp4$/, '.jpg'), await jpeg(86));
    console.log('done', out, n, 'frames', total.toFixed(1), 's');
  }
  if (errs.length) { console.log('PAGE ERRORS', errs); process.exitCode = 1; }
} finally { ws.close(); ch.kill(); await new Promise(r => ch.on('close', r)); fs.rmSync(prof, { recursive: true, force: true }); }
