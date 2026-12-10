// Where everything lives, in development (run from the repo) and packaged (electron-builder).
//
// Settings come from, in order: environment variables, <userData>/desktop.json, defaults.
//   DRILL_SERVER_ROOT    folder the server's code is in (the repo root; packaged: resources/server)
//   DRILL_SERVER_SCRIPT  the server script, relative to the root or absolute (default drill/serve.py)
//   DRILL_PORT           preferred port (default 8765; a free one is picked when it's taken)
//   DRILL_PYTHON         use this Python instead of the app's own runtime (development)
//   DRILL_UV             the uv binary (default: bundled; development: build/uv, then uv on PATH)
//   DRILL_SIM_BUILD      the sim build command, a JSON array (see simbuild.js)
//   DRILL_USER_DATA      app data folder (tests; default: Electron's userData)
const fs = require("fs");
const path = require("path");
const { app } = require("electron");

const DESKTOP = path.resolve(__dirname, "..");
const pkg = require(path.join(DESKTOP, "package.json"));
const IS_WIN = process.platform === "win32";

function resources() {
  return app.isPackaged ? process.resourcesPath : null;
}

function userData() {
  return app.getPath("userData");
}

function readSettings() {
  try {
    return JSON.parse(fs.readFileSync(path.join(userData(), "desktop.json"), "utf8"));
  } catch {
    return {};
  }
}

function setting(envName, key, fallback) {
  if (process.env[envName]) return process.env[envName];
  const s = readSettings();
  return s[key] !== undefined && s[key] !== null ? s[key] : fallback;
}

function serverRoot() {
  const dev = path.resolve(DESKTOP, "..", "..");
  return path.resolve(setting("DRILL_SERVER_ROOT", "serverRoot", resources() ? path.join(resources(), "server") : dev));
}

/** The server script: drill/serve.py under the server root, unless set explicitly. */
function serverScript() {
  const root = serverRoot();
  const explicit = setting("DRILL_SERVER_SCRIPT", "serverScript", null);
  return explicit ? path.resolve(root, explicit) : path.join(root, "drill", "serve.py");
}

function preferredPort() {
  return Number(setting("DRILL_PORT", "port", pkg.drill.defaultPort));
}

/** The bundled uv binary, or one on PATH in development. */
function uvBinary() {
  const exe = IS_WIN ? "uv.exe" : "uv";
  const explicit = setting("DRILL_UV", "uv", null);
  if (explicit) return explicit;
  const bundled = resources() ? path.join(resources(), "uv", exe) : path.join(DESKTOP, "build", "uv", exe);
  if (fs.existsSync(bundled)) return bundled;
  return exe;
}

/** Lock files and helper scripts shipped with the app (python/ in the source tree). */
function pythonAssets() {
  return resources() ? path.join(resources(), "python") : path.join(DESKTOP, "python");
}

function runtimeDir() {
  return path.join(userData(), "runtime");
}

function serverHome() {
  return path.join(userData(), "server");
}

function logsDir() {
  return path.join(userData(), "logs");
}

module.exports = {
  DESKTOP, IS_WIN, pkg, userData, readSettings, setting, serverRoot, serverScript, preferredPort, uvBinary,
  pythonAssets, runtimeDir, serverHome, logsDir,
};
