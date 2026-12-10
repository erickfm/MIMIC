// The app's own Python: a python-build-standalone CPython fetched by uv (bundled with the app) into
// the app data folder on first run, with a venv holding the pinned packages (python/requirements-*.txt).
// Nothing is installed system-wide; deleting the app data folder removes it all.
//
//   <userData>/runtime/python/   managed CPython (UV_PYTHON_INSTALL_DIR)
//   <userData>/runtime/venv/     the server's packages
//   <userData>/runtime/cache/    uv's download cache (UV_CACHE_DIR)
//   <userData>/runtime/venv/drill-runtime.json   written last: what was installed (the "ready" marker)
//
// torch: the CPU build by default; "auto" lets uv pick a CUDA build when it sees an NVIDIA driver.
const crypto = require("crypto");
const fs = require("fs");
const path = require("path");
const { execFile } = require("child_process");
const P = require("./paths");
const { run } = require("./procs");

const LOCK = P.IS_WIN ? "requirements-windows.txt" : "requirements-linux.txt";

function dirs() {
  const r = P.runtimeDir();
  return { root: r, pythons: path.join(r, "python"), venv: path.join(r, "venv"), cache: path.join(r, "cache") };
}

function venvPython() {
  const v = dirs().venv;
  return P.IS_WIN ? path.join(v, "Scripts", "python.exe") : path.join(v, "bin", "python");
}

function lockHash() {
  return crypto.createHash("sha1").update(fs.readFileSync(path.join(P.pythonAssets(), LOCK))).digest("hex");
}

function marker() {
  return path.join(dirs().venv, "drill-runtime.json");
}

/** {ready, python, external, torchBackend, reason} */
function status(wantBackend) {
  const ext = P.setting("DRILL_PYTHON", "python", null);
  if (ext) return { ready: true, python: ext, external: true };
  let m = null;
  try { m = JSON.parse(fs.readFileSync(marker(), "utf8")); } catch {}
  if (!m) return { ready: false, reason: "not installed" };
  if (m.lock !== lockHash()) return { ready: false, reason: "the app was updated", torchBackend: m.torchBackend };
  if (m.python !== P.pkg.drill.pythonVersion) return { ready: false, reason: "new Python version", torchBackend: m.torchBackend };
  if (wantBackend && m.torchBackend !== wantBackend) return { ready: false, reason: "torch build changed", torchBackend: m.torchBackend };
  if (!fs.existsSync(venvPython())) return { ready: false, reason: "venv missing" };
  return { ready: true, python: venvPython(), torchBackend: m.torchBackend, external: false };
}

function uvEnv() {
  const d = dirs();
  return {
    UV_PYTHON_INSTALL_DIR: d.pythons,
    UV_CACHE_DIR: d.cache,
    UV_NO_CONFIG: "1",                 // ignore any uv.toml the player has
    UV_PYTHON_PREFERENCE: "only-managed",
    UV_PYTHON_DOWNLOADS: "automatic",
    PYUBJSON_NO_EXTENSION: "1",        // py-ubjson (libmelee) has no wheels; its pure-Python form needs no compiler
    VIRTUAL_ENV: "",
  };
}

/** True when an NVIDIA driver is present (nvidia-smi answers). */
function hasNvidia() {
  return new Promise((resolve) => {
    execFile("nvidia-smi", ["-L"], { timeout: 8000, windowsHide: true }, (err, out) => resolve(!err && /GPU/.test(out || "")));
  });
}

/** Install (or repair) the runtime. onLine(text) gets uv's output; onStep(name) each step. */
async function install({ torchBackend = "cpu", onLine, onStep, track }) {
  const d = dirs();
  fs.mkdirSync(d.root, { recursive: true });
  const uv = P.uvBinary();
  const env = uvEnv();
  const py = P.pkg.drill.pythonVersion;
  const step = async (name, args) => {
    onStep && onStep(name);
    onLine && onLine(`$ uv ${args.join(" ")}`);
    const r = run(uv, args, { env, onLine });
    track && track(r.child);
    const code = await r.done;
    if (code !== 0) throw new Error(`${name} failed (uv exit ${code})`);
  };
  try { fs.rmSync(marker(), { force: true }); } catch {}
  await step("Downloading Python", ["python", "install", py]);
  await step("Creating the environment", ["venv", "--clear", "--python", py, d.venv]);
  await step("Installing packages (torch, numpy, ...)", [
    "pip", "sync", path.join(P.pythonAssets(), LOCK), "--python", venvPython(), "--torch-backend", torchBackend,
  ]);
  onStep && onStep("Checking the install");
  let out = "";
  const chk = run(venvPython(), ["-I", "-c",
    "import sys, numpy, torch, melee, peppi_py, huggingface_hub; "
    + "print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'torch', torch.__version__, "
    + "'cuda', torch.cuda.is_available())"], { onLine: (l) => { out += l + "\n"; onLine && onLine(l); } });
  track && track(chk.child);
  if ((await chk.done) !== 0) throw new Error("the installed Python can't import the server's packages");
  fs.writeFileSync(marker(), JSON.stringify({
    lock: lockHash(), python: py, torchBackend, uv: P.pkg.drill.uvVersion, check: out.trim(), at: new Date().toISOString(),
  }, null, 1));
  return status();
}

module.exports = { status, install, hasNvidia, venvPython, dirs };
