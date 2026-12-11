// Test harness for the Drill page: starts a private Drill server (its own COACH_HOME, a free port,
// copies of a few replays) and drives a headless Chrome over the DevTools protocol. No dependencies:
// Node's built-in WebSocket, fetch and child_process. Used by ui.test.mjs; see README in drill/tests.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const env = process.env;

// ── what the tests need on this machine (each: a path, or a sentence saying what's missing) ──────
export function findChrome() {
  if (env.DRILL_TEST_CHROME) return fs.existsSync(env.DRILL_TEST_CHROME) ? env.DRILL_TEST_CHROME : null;
  const pw = path.join(os.homedir(), ".cache/ms-playwright");
  const shells = fs.existsSync(pw) ? fs.readdirSync(pw).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse() : [];
  for (const d of shells) {
    const p = path.join(pw, d, "chrome-headless-shell-linux64/chrome-headless-shell");
    if (fs.existsSync(p)) return p;
  }
  for (const name of ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]) {
    const r = spawnSync("which", [name], { encoding: "utf8" });
    if (r.status === 0 && r.stdout.trim()) return r.stdout.trim();
  }
  return null;
}

// replays to copy: DRILL_TEST_REPLAYS (a folder, or files separated by ":"), else the player's own
// folder. Mid-sized games (a full match, not a 5-minute one) keep the sim work short.
export function findReplays(max = 24) {
  let files = [];
  const walk = (d, depth = 0) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      if (e.isDirectory() && depth < 3) walk(p, depth + 1);
      else if (e.name.endsWith(".slp")) files.push(p);
    }
  };
  if (env.DRILL_TEST_REPLAYS) {
    for (const p of env.DRILL_TEST_REPLAYS.split(":").filter(Boolean)) {
      if (!fs.existsSync(p)) continue;
      if (fs.statSync(p).isDirectory()) walk(p); else files.push(p);
    }
    return files.slice(0, max);
  }
  const dir = path.join(os.homedir(), "Slippi");
  if (!fs.existsSync(dir)) return [];
  walk(dir);
  // newest first, by name (Game_YYYYMMDDTHHMMSS.slp); 1.2–3.2 MB is a game of 1–2.5 minutes. A few
  // from each folder (Slippi makes one a month), so one bad month (a Slippi version the simulator
  // here can't replay) doesn't leave the tests without a game.
  files.sort((a, b) => path.basename(b).localeCompare(path.basename(a)));
  const sized = files.map((f) => [f, fs.statSync(f).size]);
  const per = new Map(), mid = [];
  for (const [f, n] of sized) {
    const d = path.dirname(f), k = per.get(d) || 0;
    if (n < 1.2e6 || n > 3.2e6 || k >= 4 || mid.length >= max - 1) continue;
    per.set(d, k + 1); mid.push(f);
  }
  const tiny = sized.filter(([, n]) => n < 2e5).map(([f]) => f);     // (a game cut short: the library must cope)
  return [...mid, ...tiny.slice(0, 1)];
}

export function prerequisites() {
  const missing = [];
  if (!findChrome()) missing.push("no Chrome to drive (set DRILL_TEST_CHROME, or install Playwright's chromium headless shell)");
  if (!findReplays().length) missing.push("no Slippi replays (set DRILL_TEST_REPLAYS to a folder or files)");
  const sim = env.DRILL_SIM_EXE || path.join(ROOT, "sim/melee-unlocked/build-linux/port/linux/melee_linux");
  if (!fs.existsSync(sim) && !fs.existsSync(path.join(ROOT, "sim"))) missing.push("the native sim isn't built (tools/build_native_sim.sh)");
  return missing;
}

// ── the server ───────────────────────────────────────────────────────────────────────────────────
export async function startServer({ replays = findReplays(), config = {}, args = [], log = null } = {}) {
  const home = fs.mkdtempSync(path.join(env.DRILL_TEST_TMP || os.tmpdir(), "drill-ui-"));
  const dir = path.join(home, "replays");
  fs.mkdirSync(dir);
  for (const f of replays) fs.copyFileSync(f, path.join(dir, path.basename(f)));
  const cfg = { replay_dir: dir, ...config };
  for (const k of Object.keys(cfg)) if (cfg[k] === undefined) delete cfg[k];
  fs.mkdirSync(path.join(home, "home"));
  fs.writeFileSync(path.join(home, "home/config.json"), JSON.stringify(cfg));
  // the GPU when there is one (the server by itself stays off a GPU another program is using, and is
  // then 20 times slower); DRILL_TEST_DEVICE=cpu or cuda says otherwise
  const dev = env.DRILL_TEST_DEVICE || (spawnSync("nvidia-smi", ["-L"]).status === 0 ? "cuda" : "cpu");
  const device = ["--device", dev];
  const proc = spawn("python3", [path.join(ROOT, "drill/serve.py"), "--port", "0", "--scripted-player", ...device, ...args],
    { cwd: ROOT, env: { ...env, COACH_HOME: path.join(home, "home"), PYTHONUNBUFFERED: "1", HF_HUB_OFFLINE: env.HF_HUB_OFFLINE ?? "1",
             DRILL_GRADE: env.DRILL_GRADE ?? "0" }, stdio: ["ignore", "pipe", "pipe"] });
  let out = "";
  const logPath = log || path.join(home, "server.log");
  const logFd = fs.openSync(logPath, "w");
  const port = await new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error(`the server didn't start in 120 s:\n${out.slice(-2000)}`)), 120000);
    const on = (b) => {
      fs.writeSync(logFd, b); out += b;
      const m = out.match(/open http:\/\/localhost:(\d+)\s+\(models on (\w+)\)/);
      if (m) { clearTimeout(t); res(+m[1]); }
    };
    proc.stdout.on("data", on); proc.stderr.on("data", on);
    proc.on("exit", (code) => { clearTimeout(t); rej(new Error(`the server exited (${code}):\n${out.slice(-2000)}`)); });
  });
  const url = `http://localhost:${port}`;
  const api = async (p, body) => {
    const r = await fetch(url + p, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(j.error || `HTTP ${r.status}`), { status: r.status });
    return j;
  };
  const stop = async () => {
    if (proc.exitCode === null) {
      proc.kill("SIGTERM");
      await Promise.race([new Promise((r) => proc.on("exit", r)), sleep(5000)]);
      if (proc.exitCode === null) proc.kill("SIGKILL");
    }
    try { fs.closeSync(logFd); } catch {}
    if (!env.DRILL_TEST_KEEP) fs.rmSync(home, { recursive: true, force: true });
  };
  const device2 = (out.match(/models on (\w+)/) || [])[1];
  // wait for the first scan
  for (let i = 0; i < 300; i++) { const s = await api("/api/status"); if (!s.scanning && (s.games || i > 5)) break; await sleep(200); }
  return { url, port, proc, home, dir, api, stop, device: device2, logPath, log: () => out };
}

// wait for a job the test started itself through the API
export async function waitJob(srv, job, timeout = 600000) {
  const t0 = Date.now();
  let j = job;
  while (!["done", "error", "cancelled"].includes(j.state)) {
    if (Date.now() - t0 > timeout) throw new Error(`job ${job.id} still ${j.state} after ${timeout / 1000} s`);
    await sleep(300);
    j = await srv.api(`/api/job/${job.id}`);
  }
  return j;
}

// ── the browser ──────────────────────────────────────────────────────────────────────────────────
const KEYS = {
  Escape: ["Escape", 27], Enter: ["Enter", 13, "\r"], " ": ["Space", 32, " "], ArrowLeft: ["ArrowLeft", 37], ArrowRight: ["ArrowRight", 39],
  ArrowUp: ["ArrowUp", 38], ArrowDown: ["ArrowDown", 40], "[": ["BracketLeft", 219, "["], "]": ["BracketRight", 221, "]"], Tab: ["Tab", 9],
};

export async function launchBrowser({ gpu = env.DRILL_TEST_GL !== "software" } = {}) {
  const exe = findChrome();
  if (!exe) throw new Error("no Chrome to drive");
  const profile = fs.mkdtempSync(path.join(env.DRILL_TEST_TMP || os.tmpdir(), "drill-ui-chrome-"));
  // the 3D viewer needs WebGL: the machine's GPU through Vulkan when there is one, else software
  const gl = gpu ? ["--use-angle=vulkan", "--enable-features=Vulkan", "--enable-gpu", "--enable-unsafe-swiftshader"]
    : ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"];
  const proc = spawn(exe, ["--headless", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-sandbox", "--disable-dev-shm-usage",
    "--no-first-run", "--mute-audio", "--window-size=1500,950", "--autoplay-policy=no-user-gesture-required", ...gl, "about:blank"],
    { stdio: ["ignore", "ignore", "pipe"] });
  let err = "";
  const wsUrl = await new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error(`Chrome didn't start:\n${err.slice(-1500)}`)), 30000);
    proc.stderr.on("data", (b) => { err += b; const m = err.match(/DevTools listening on (ws:\/\/\S+)/); if (m) { clearTimeout(t); res(m[1]); } });
    proc.on("exit", (c) => { clearTimeout(t); rej(new Error(`Chrome exited (${c}):\n${err.slice(-1500)}`)); });
  });
  const ws = new WebSocket(wsUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error("can't connect to Chrome")); });
  let seq = 0;
  const pending = new Map(), sessions = new Map();
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id) { const p = pending.get(m.id); pending.delete(m.id); if (p) m.error ? p.rej(new Error(`${p.method}: ${m.error.message}`)) : p.res(m.result); }
    else sessions.get(m.sessionId)?.(m);
  };
  const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
    const id = ++seq; pending.set(id, { res, rej, method });
    ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
  });

  async function newPage(url) {
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    const cdp = (method, params) => send(method, params, sessionId);
    const page = { cdp, sessionId, messages: [], errors: [], requests: [], allowed: [] };
    const note = (kind, text, extra = {}) => {
      const m = { t: Date.now(), kind, text: String(text).slice(0, 2000), ...extra };
      page.messages.push(m);
      if ((kind === "exception" || kind === "error") && !page.allowed.some((re) => re.test(m.text))) page.errors.push(m);
    };
    const fmt = (args) => (args || []).map((a) => a.value !== undefined ? (typeof a.value === "string" ? a.value : JSON.stringify(a.value)) : a.description || a.type).join(" ");
    const handle = (m) => {
      const p = m.params || {};
      if (m.method === "Runtime.consoleAPICalled") note(p.type === "error" || p.type === "assert" ? "error" : p.type, fmt(p.args), { where: p.stackTrace?.callFrames?.[0]?.url });
      else if (m.method === "Runtime.exceptionThrown") { const d = p.exceptionDetails; note("exception", `${d.exception?.description || d.text}`, { where: `${d.url || ""}:${d.lineNumber}` }); }
      else if (m.method === "Log.entryAdded") note(p.entry.level === "error" ? "error" : p.entry.level, `${p.entry.text} ${p.entry.url || ""}`, { source: p.entry.source });
      else if (m.method === "Network.responseReceived") page.requests.push({ url: p.response.url, status: p.response.status });
      else if (m.method === "Network.loadingFailed" && !p.canceled) page.requests.push({ id: p.requestId, failed: p.errorText });
      else if (m.method === "Target.attachedToTarget") {       // a worker: its console and exceptions count too
        sessions.set(p.sessionId, handle);
        send("Runtime.enable", {}, p.sessionId).catch(() => {});
      }
      else if (m.method === "Fetch.requestPaused") paused(p);
      else if (m.method === "Page.javascriptDialogOpening") { note("dialog", p.message); cdp("Page.handleJavaScriptDialog", { accept: true }).catch(() => {}); }
    };
    // page.route(/regex on the URL/, async ({ url, method, body }) => answer): answer null lets the request
    // through; { status, json | text, type } answers it here (the server never sees it)
    const routes = [];
    const paused = async (p) => {
      try {
        for (const [re, fn] of routes) {
          if (!re.test(p.request.url)) continue;
          const a = await fn({ url: p.request.url, method: p.request.method, body: p.request.postData });
          if (!a) continue;
          const text = a.json !== undefined ? JSON.stringify(a.json) : a.text ?? "";
          await cdp("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: a.status || 200,
            responseHeaders: [{ name: "Content-Type", value: a.type || (a.json !== undefined ? "application/json" : "text/plain") }, { name: "Cache-Control", value: "no-store" }],
            body: Buffer.from(text).toString("base64") });
          return;
        }
        await cdp("Fetch.continueRequest", { requestId: p.requestId });
      } catch (e) { note("warning", `route: ${e.message}`); cdp("Fetch.continueRequest", { requestId: p.requestId }).catch(() => {}); }
    };
    page.route = async (re, fn) => { routes.push([re, fn]); if (routes.length === 1) await cdp("Fetch.enable", { patterns: [{ urlPattern: "*" }] }); };
    // a script that runs in every document of the page before its own (the viewer's iframe too)
    page.init = (source) => cdp("Page.addScriptToEvaluateOnNewDocument", { source });
    sessions.set(sessionId, handle);
    await cdp("Page.enable"); await cdp("Runtime.enable"); await cdp("Log.enable"); await cdp("Network.enable");
    await cdp("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
    await cdp("Emulation.setFocusEmulationEnabled", { enabled: true });
    await cdp("Emulation.setDeviceMetricsOverride", { width: 1500, height: 950, deviceScaleFactor: 1, mobile: false });

    // run an expression in the page (awaits promises); returns its JSON value
    page.eval = async (expr) => {
      const r = await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
      if (r.exceptionDetails) throw new Error(`page.eval: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}\n  in: ${expr.slice(0, 200)}`);
      return r.result.value;
    };
    page.goto = async (u) => { await cdp("Page.navigate", { url: u }); };
    page.hash = (h) => page.eval(`void (location.hash = ${JSON.stringify(h)})`);
    // wait until the expression is truthy; returns its value. `what` names it in the timeout error.
    page.waitFor = async (expr, { timeout = 15000, poll = 100, what = expr } = {}) => {
      const t0 = Date.now();
      for (;;) {
        const v = await page.eval(expr).catch((e) => { if (Date.now() - t0 > timeout) throw e; return null; });
        if (v) return v;
        if (Date.now() - t0 > timeout) throw new Error(`timed out after ${timeout / 1000} s waiting for: ${what}`);
        await sleep(poll);
      }
    };
    const SEL = (sel) => `document.querySelector(${JSON.stringify(sel)})`;
    page.exists = (sel) => page.eval(`!!${SEL(sel)}`);
    page.text = (sel) => page.eval(`${SEL(sel)}?.innerText ?? null`);
    page.waitText = (sel, re, opt = {}) => page.waitFor(`(() => { const e = ${SEL(sel)}; return e && ${re}.test(e.innerText) ? e.innerText : null; })()`, { what: `${sel} to say ${re}`, ...opt });
    page.count = (sel) => page.eval(`document.querySelectorAll(${JSON.stringify(sel)}).length`);
    // a real mouse click at the element's middle (so an element covered by another isn't clickable here either)
    page.mouse = async (type, x, y, extra = {}) => cdp("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1, ...extra });
    page.box = (sel, nth = 0) => page.eval(`(() => { const e = document.querySelectorAll(${JSON.stringify(sel)})[${nth}]; if (!e) return null; e.scrollIntoView({ block: "nearest" }); const r = e.getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height, disabled: !!e.disabled }; })()`);
    // steady: the element is where it was a moment ago (the page scrolls smoothly to a new result and
    // shifts as a replay loads: a click sent meanwhile lands beside it). steady: false for presses that
    // must follow each other without a pause.
    page.click = async (sel, { nth = 0, timeout = 10000, fx = 0.5, fy = 0.5, steady = true } = {}) => {
      const where = `(() => { const e = document.querySelectorAll(${JSON.stringify(sel)})[${nth}]; if (!e || e.disabled) return null; e.scrollIntoView({ block: "nearest" }); const r = e.getBoundingClientRect(); return r.width && r.height ? { x: r.left, y: r.top, w: r.width, h: r.height } : null; })()`;
      let b = await page.waitFor(where, { timeout, what: `${sel} to be clickable` });
      for (let k = 0; steady && k < 25; k++) {
        await sleep(40);
        const c = await page.eval(where).catch(() => null);
        if (c && c.x === b.x && c.y === b.y) break;
        b = c || await page.waitFor(where, { timeout, what: `${sel} to be clickable` });
      }
      const x = b.x + b.w * fx, y = b.y + b.h * fy;
      await page.mouse("mouseMoved", x, y, { buttons: 0 });
      await page.mouse("mousePressed", x, y);
      await page.mouse("mouseReleased", x, y);
    };
    // click the first element matching `sel` whose text matches `re`
    page.clickText = async (sel, re, opt = {}) => {
      const n = await page.waitFor(`(() => { const i = [...document.querySelectorAll(${JSON.stringify(sel)})].findIndex((e) => ${re}.test(e.innerText) && !e.disabled); return i < 0 ? null : { i }; })()`, { what: `${sel} with text ${re}`, ...opt });
      await page.click(sel, { nth: n.i, ...opt });
    };
    page.key = async (key, { shift = false } = {}) => {
      const [code, vk, text] = KEYS[key] || [`Key${key.toUpperCase()}`, key.toUpperCase().charCodeAt(0), key];
      const base = { key, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, modifiers: shift ? 8 : 0 };
      await cdp("Input.dispatchKeyEvent", { type: text ? "keyDown" : "rawKeyDown", ...base, ...(text ? { text } : {}) });
      await cdp("Input.dispatchKeyEvent", { type: "keyUp", ...base });
    };
    page.screenshot = async (file) => {
      const r = await cdp("Page.captureScreenshot", { format: "png" });
      fs.writeFileSync(file, Buffer.from(r.data, "base64"));
      return file;
    };
    // errors since the last call (console.error, uncaught exceptions, failed loads), minus the allowed ones
    page.takeErrors = () => page.errors.splice(0);
    page.allow = (...res) => { page.allowed.push(...res); };
    page.close = () => send("Target.closeTarget", { targetId }).catch(() => {});
    // the WebGL renderer the viewer gets here ("SwiftShader" = software: the 3D view is slow)
    page.renderer = () => page.eval(`(() => { try { const gl = document.createElement("canvas").getContext("webgl2"); const x = gl.getExtension("WEBGL_debug_renderer_info"); return gl.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : gl.RENDERER); } catch (e) { return "none: " + e.message; } })()`);
    // what the viewer tells the page, kept for the tests: window.__v = { frame, running, loaded (count) }
    await page.init(`if (window === window.top) { window.__v = { frame: null, running: false, loaded: 0 }; window.addEventListener("message", (e) => { const m = e.data || {}; if (m.type === "frame") { __v.frame = m.frame; __v.running = m.running; } else if (m.type === "loaded") __v.loaded++; }); }`);
    page.viewer = () => page.eval("window.__v");
    // the page's POSTs to the API and their answers: window.__api = [{ url, body, status, json }]
    await page.init(`if (window === window.top) { const of = window.fetch; window.__api = []; window.fetch = async (u, o) => { const r = await of(u, o); try { if (o && o.method === "POST" && String(u).startsWith("/api/")) { const rec = { url: String(u), body: o.body ? JSON.parse(o.body) : null, status: r.status, json: null }; __api.push(rec); r.clone().json().then((j) => (rec.json = j), () => {}); } } catch {} return r; }; }`);
    page.posts = (re) => page.eval(`window.__api.filter((r) => ${re}.test(r.url))`);
    if (url) await page.goto(url);
    return page;
  }

  const close = async () => {
    try { await send("Browser.close"); } catch {}
    await Promise.race([new Promise((r) => proc.on("exit", r)), sleep(3000)]);
    if (proc.exitCode === null) proc.kill("SIGKILL");
    fs.rmSync(profile, { recursive: true, force: true });
  };
  return { newPage, close, proc, send };
}
