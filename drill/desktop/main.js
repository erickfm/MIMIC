// Drill desktop shell: runs the Python server as a child, shows its web UI in a window, and walks a
// new player through setup (Python runtime, ISO, building the sim, models).
const fs = require("fs");
const path = require("path");
const { app, BrowserWindow, dialog, ipcMain, Menu, session, shell } = require("electron");

// App data: the runtime (~1.2 GB), models and the sim are machine-local, so on Windows they go in
// %LOCALAPPDATA%\Drill (Electron's default is the roaming %APPDATA%). The sim build script's default
// -DataDir is the same folder.
if (process.env.DRILL_USER_DATA) app.setPath("userData", path.resolve(process.env.DRILL_USER_DATA));
else if (process.platform === "win32" && process.env.LOCALAPPDATA) app.setPath("userData", path.join(process.env.LOCALAPPDATA, "Drill"));

const P = require("./src/paths");
const py = require("./src/python");
const slippi = require("./src/slippi");
const sim = require("./src/simbuild");
const procs = require("./src/procs");
const { Server } = require("./src/server");

const GC_ADAPTER = { vendorId: 0x057e, productId: 0x0337 };
const picked = new Set();      // USB devices the player chose in the picker (deviceId)
const SHELL = path.join(__dirname, "shell", "index.html");

let win = null;
const server = new Server();
let serverError = null;        // {message, tail} when the server failed or died
let task = null;               // the setup step running now (one at a time): {child}
let quitting = false;

// ── single instance ─────────────────────────────────────────────────────────────────────────────
if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (win) { if (win.isMinimized()) win.restore(); win.focus(); }
  });
  app.whenReady().then(start);
}

// ── persisted shell state (<userData>/state.json) ───────────────────────────────────────────────
const STATE = () => path.join(P.userData(), "state.json");
function loadState() {
  try { return JSON.parse(fs.readFileSync(STATE(), "utf8")); } catch { return {}; }
}
function saveState(patch) {
  const s = { ...loadState(), ...patch };
  fs.mkdirSync(P.userData(), { recursive: true });
  fs.writeFileSync(STATE(), JSON.stringify(s, null, 1));
  return s;
}

/** A line in <logs>/desktop.log (and stdout). */
function dlog(line) {
  const l = `${new Date().toISOString()} ${line}`;
  console.log(l);
  try { fs.mkdirSync(P.logsDir(), { recursive: true }); fs.appendFileSync(path.join(P.logsDir(), "desktop.log"), l + "\n"); } catch {}
}

function send(channel, payload) {
  if (win && !win.isDestroyed()) win.webContents.send(channel, payload);
}

function appOrigin(origin) {
  if (!server.port || !origin) return false;
  try {
    const u = new URL(origin);
    return u.protocol === "http:" && u.hostname === "127.0.0.1" && Number(u.port) === server.port;
  } catch { return false; }
}

// ── window ──────────────────────────────────────────────────────────────────────────────────────
function createWindow() {
  win = new BrowserWindow({
    width: 1440, height: 900, minWidth: 900, minHeight: 600,
    title: "Drill", backgroundColor: "#111318", show: false, autoHideMenuBar: true,
    icon: path.join(__dirname, "build-resources", "icon.png"),   // Linux window/taskbar (Windows uses the .exe's icon)
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true, nodeIntegration: false, sandbox: true,
      backgroundThrottling: false,          // live play keeps streaming when the window isn't focused
    },
  });
  win.once("ready-to-show", () => win.show());
  win.on("page-title-updated", (e) => { e.preventDefault(); win.setTitle("Drill"); });
  // links out of the app open in the player's browser
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url) && !appOrigin(new URL(url).origin)) shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e, url) => {
    const u = new URL(url);
    if (u.protocol === "file:" || appOrigin(u.origin)) return;
    e.preventDefault();
    if (/^https?:$/.test(u.protocol)) shell.openExternal(url);
  });
  win.loadFile(SHELL);
}

function menu() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: "Drill", submenu: [
      { label: "Open logs folder", click: () => shell.openPath(P.logsDir()) },
      { label: "Run setup again", click: () => { stopServer().then(() => { saveState({ setupDone: false }); win.loadFile(SHELL, { hash: "setup" }); }); } },
      { type: "separator" },
      { role: "quit" },
    ] },
    { label: "View", submenu: [{ role: "reload" }, { role: "toggleDevTools" }, { type: "separator" },
      { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { type: "separator" }, { role: "togglefullscreen" }] },
  ]));
}

// ── WebUSB (GameCube adapter) and other permissions, for the server's page only ─────────────────
function permissions() {
  const ses = session.defaultSession;
  const allowed = new Set(["usb", "fullscreen", "clipboard-sanitized-write", "clipboard-read"]);
  ses.setPermissionCheckHandler((wc, permission, origin) => appOrigin(origin) && allowed.has(permission));
  ses.setPermissionRequestHandler((wc, permission, cb, details) => {
    cb(appOrigin(details.requestingUrl ? new URL(details.requestingUrl).origin : "") && allowed.has(permission));
  });
  // The GameCube adapter (or a device the player picked this session) stays granted, so
  // navigator.usb.getDevices() finds it after a reload; no other USB device is exposed.
  ses.setDevicePermissionHandler((d) => d.deviceType === "usb" && appOrigin(d.origin) && !!d.device
    && ((d.device.vendorId === GC_ADAPTER.vendorId && d.device.productId === GC_ADAPTER.productId) || picked.has(d.device.deviceId)));
  // The adapter's interface is HID-class (measured: interfaceClass 3), which Chromium protects from
  // WebUSB ("implements a protected class"); unprotect HID only. The handler gets no origin, but only
  // the app's page can be granted a device (above).
  ses.setUSBProtectedClassesHandler((d) => d.protectedClasses.filter((c) => c !== "hid"));
  // navigator.usb.requestDevice(): Electron has no picker of its own. One adapter: take it; several: ask.
  ses.on("select-usb-device", async (event, details, callback) => {
    event.preventDefault();
    const list = details.deviceList || [];
    dlog(`usb: requestDevice, ${list.length} matching device(s)`);
    const gc = list.filter((d) => d.vendorId === GC_ADAPTER.vendorId && d.productId === GC_ADAPTER.productId);
    const cands = gc.length ? gc : list;
    const pick = (d) => {
      dlog(`usb: ${list.length} device(s) offered, picked ${d ? `${d.productName} ${d.vendorId.toString(16)}:${d.productId.toString(16)}` : "none"}`);
      if (d) picked.add(d.deviceId);
      callback(d ? d.deviceId : undefined);
    };
    if (cands.length === 0) {
      // the list can still be filling in: take an adapter that shows up within 2 s
      const isGc = (d) => d.vendorId === GC_ADAPTER.vendorId && d.productId === GC_ADAPTER.productId;
      const added = (_e, d) => { if (isGc(d)) { clearTimeout(t); ses.removeListener("usb-device-added", added); pick(d); } };
      const t = setTimeout(() => { ses.removeListener("usb-device-added", added); pick(null); }, 2000);
      ses.on("usb-device-added", added);
      return;
    }
    if (cands.length === 1) return pick(cands[0]);
    const names = cands.map((d, i) => `${d.productName || "USB device"} ${d.serialNumber ? `(${d.serialNumber})` : `#${i + 1}`}`);
    const r = await dialog.showMessageBox(win, { type: "question", title: "Drill", message: "Which USB device is your GameCube adapter?",
      buttons: [...names, "Cancel"], cancelId: names.length, noLink: true });
    pick(r.response < cands.length ? cands[r.response] : null);
  });
}

// ── server ──────────────────────────────────────────────────────────────────────────────────────
function serverEnv(st) {
  const env = {};
  const ex = sim.existing();
  if (ex) {
    // The sim's location. melee_sim.py hardcodes <repo>/sim/...; these are the names asked for.
    env.DRILL_SIM_EXE = ex.exe;
    env.MELEE_SIM_EXE = ex.exe;
  }
  if (st.iso) env.DRILL_ISO = st.iso;
  return env;
}

async function startServer() {
  serverError = null;
  const st = loadState();
  const rt = py.status();
  if (!rt.ready) throw new Error("Python isn't set up.");
  dlog(`starting the server: ${P.serverScript()} with ${rt.python}`);
  const status = await server.start({ python: rt.python, env: serverEnv(st), lastPort: st.port });
  dlog(`server ready on port ${server.port} (pid ${server.proc && server.proc.pid})`);
  // tell the server what setup chose, through its own API
  const cfg = {};
  if (st.iso && (!status.iso || status.iso.path !== st.iso)) cfg.iso = st.iso;
  if (st.replayDir && status.replay_dir !== st.replayDir) cfg.replay_dir = st.replayDir;
  if (Object.keys(cfg).length) {
    try { await server.config(cfg); } catch (e) { server._line(`[desktop] /api/config ${JSON.stringify(cfg)}: ${e.message}`); }
  }
  saveState({ port: server.port });
  server.onExit = (code) => {
    if (quitting) return;
    dlog(`the server exited on its own (code ${code})`);
    serverError = { message: `The server stopped (exit code ${code}).`, tail: server.logTail(), log: server.logFile };
    win && win.loadFile(SHELL, { hash: "error" });
  };
  return status;
}

async function stopServer() {
  await server.stop();
}

// ── IPC for the shell pages ─────────────────────────────────────────────────────────────────────
let cancelled = false;          // the player pressed Cancel on the running step
function track(child) { task = { child }; cancelled = false; }

function ipc() {
  ipcMain.handle("boot", async () => {
    const st = loadState();
    const ex = sim.existing();
    const rt = py.status(st.torchBackend);
    return {
      platform: process.platform,
      version: app.getVersion(),
      error: serverError,
      python: rt,
      nvidia: await py.hasNvidia(),
      slippi: slippi.detect(),
      iso: st.iso ? { path: st.iso, ...slippi.checkIso(st.iso) } : null,
      replayDir: st.replayDir || null,
      sim: ex ? { exe: ex.exe, source: ex.source } : null,
      simSkipped: !!st.simSkipped,
      simCommand: sim.command(rt.python),
      models: st.models || null,
      setupDone: !!st.setupDone,
      torchBackend: st.torchBackend || "cpu",
      logs: P.logsDir(),
    };
  });

  ipcMain.handle("python:install", async (e, { gpu }) => {
    const torchBackend = gpu ? "auto" : "cpu";
    saveState({ torchBackend });
    const log = logFile("python-install.log");
    try {
      const s = await py.install({
        torchBackend, track,
        onLine: (line) => { log.write(line + "\n"); send("log", { channel: "python", line }); },
        onStep: (name) => send("step", { channel: "python", name }),
      });
      return { ok: true, status: s };
    } catch (err) {
      return { ok: false, error: cancelled ? "Cancelled." : err.message };
    } finally { task = null; log.end(); }
  });

  ipcMain.handle("iso:use", (e, p) => {
    const c = slippi.checkIso(p);
    if (c.ok) saveState({ iso: p });
    return { path: p, ...c };
  });
  ipcMain.handle("iso:choose", async () => {
    const r = await dialog.showOpenDialog(win, { title: "Your Melee ISO (NTSC 1.02)", properties: ["openFile"],
      filters: [{ name: "GameCube disc", extensions: ["iso", "gcm"] }, { name: "All files", extensions: ["*"] }] });
    if (r.canceled || !r.filePaths.length) return null;
    const p = r.filePaths[0];
    const c = slippi.checkIso(p);
    if (c.ok) saveState({ iso: p });
    return { path: p, ...c };
  });
  ipcMain.handle("replay:choose", async () => {
    const r = await dialog.showOpenDialog(win, { title: "Your Slippi replay folder", properties: ["openDirectory"] });
    if (r.canceled || !r.filePaths.length) return null;
    saveState({ replayDir: r.filePaths[0] });
    return r.filePaths[0];
  });

  ipcMain.handle("sim:build", async () => {
    const st = loadState();
    const log = logFile("sim-build.log");
    try {
      const r = await sim.build({
        iso: st.iso, python: py.status().python, track,
        onLine: (line) => { log.write(line + "\n"); send("log", { channel: "sim", line }); },
        onProgress: (pct, text) => send("progress", { channel: "sim", pct, text }),
      });
      if (r.ok) saveState({ simSkipped: false, simIso: st.iso });
      if (!r.ok && cancelled) r.error = "Cancelled.";
      return r;
    } finally { task = null; log.end(); }
  });
  ipcMain.handle("sim:skip", () => { saveState({ simSkipped: true }); return true; });

  ipcMain.handle("models:list", async () => {
    let out = "";
    const r = procs.run(py.status().python, ["-I", path.join(P.pythonAssets(), "prefetch_models.py"), "--home", P.serverHome(), "--list"],
      { env: { HF_HOME: path.join(P.userData(), "hf"), HF_HUB_DISABLE_TELEMETRY: "1" }, onLine: (l, s) => { if (s === "stdout") out += l; else send("log", { channel: "models", line: l }); } });
    track(r.child);
    const code = await r.done;
    task = null;
    if (code !== 0) return { ok: false, error: "Couldn't list the models (offline?)." };
    return { ok: true, ...JSON.parse(out) };
  });
  ipcMain.handle("models:download", async (e, { chars }) => {
    const log = logFile("models.log");
    const r = procs.run(py.status().python, ["-I", path.join(P.pythonAssets(), "prefetch_models.py"), "--home", P.serverHome(),
      "--chars", chars && chars.length ? chars.join(",") : "all"],
    { env: { HF_HOME: path.join(P.userData(), "hf"), HF_HUB_DISABLE_TELEMETRY: "1" },
      onLine: (l, s) => {
        if (s === "stdout" && l.startsWith("{")) {
          try {
            const j = JSON.parse(l);
            if (j.progress) send("progress", { channel: "models", pct: (100 * j.progress[0]) / Math.max(1, j.progress[1]), done: j.progress[0], total: j.progress[1], text: j.file || "" });
            return;
          } catch {}
        }
        log.write(l + "\n");
        send("log", { channel: "models", line: l });
      } });
    track(r.child);
    const code = await r.done;
    task = null;
    log.end();
    if (code !== 0) return { ok: false, error: cancelled ? "Cancelled." : `The download stopped (exit code ${code}).` };
    saveState({ models: { chars: chars && chars.length ? chars : "all", at: new Date().toISOString() } });
    return { ok: true };
  });
  ipcMain.handle("models:skip", () => { saveState({ models: { skipped: true } }); return true; });

  ipcMain.handle("cancel", async () => { if (task) { cancelled = true; await procs.killTree(task.child); } task = null; return true; });

  ipcMain.handle("server:start", async () => {
    saveState({ setupDone: true });
    try {
      await startServer();
      win.loadURL(server.url("/"));
      return { ok: true };
    } catch (err) {
      serverError = { message: err.message, tail: server.logTail(), log: server.logFile };
      await stopServer();
      return { ok: false, ...serverError };
    }
  });
  ipcMain.handle("logs:open", () => shell.openPath(P.logsDir()));
  ipcMain.handle("app:quit", () => app.quit());
}

function logFile(name) {
  fs.mkdirSync(P.logsDir(), { recursive: true });
  return fs.createWriteStream(path.join(P.logsDir(), name), { flags: "a" });
}

// ── lifecycle ───────────────────────────────────────────────────────────────────────────────────
function start() {
  menu();
  permissions();
  ipc();
  createWindow();
}

app.on("window-all-closed", () => app.quit());

app.on("before-quit", (e) => {
  if (quitting) return;
  quitting = true;
  e.preventDefault();
  dlog("quitting: stopping the server and any setup step");
  Promise.all([stopServer(), procs.killAll()]).finally(() => { dlog("stopped"); app.exit(0); });
});

for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => app.quit());
