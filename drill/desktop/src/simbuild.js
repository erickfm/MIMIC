// Building the native sim on the player's machine, against their own ISO. The app only runs a
// command; the build itself belongs to the sim port (nothing built from the game can ship).
//
// Contract with the build command:
//   command:      a JSON array; placeholders {iso} {out} {datadir} {python} {root} {resources}.
//                 Without an {iso} placeholder the app appends:  --iso <ISO path> --out <output dir>
//                 cwd = the server root; env adds DRILL_PYTHON (the app's Python), DRILL_SERVER_ROOT.
//   output:       stdout/stderr lines are shown in the window as they come. Progress, optional:
//                 "DRILL-PROGRESS <0-100> <text>" (not shown as a log line) or "[n/N] <text>" (shown).
//   exit code:    0 = built. Anything else = failed (the log tail is shown, the player can retry).
//   result:       on success <out>/drill-sim.json or <out>/sim.json with {"exe": "<sim executable,
//                 absolute or relative to out>"}, or a stdout line "SIM_EXE=<path>". The app passes
//                 the exe to the server (DRILL_SIM_EXE).
//   rerunnable:   the app may run it again over the same <out> (retry or a new ISO).
//   <out> is <userData>/sim, so {datadir} = <userData> for scripts that put their output in <datadir>/sim.
//
// From DRILL_SIM_BUILD or desktop.json "simBuild", else the platform default below.
const fs = require("fs");
const path = require("path");
const P = require("./paths");
const { run } = require("./procs");

const DEFAULTS = {
  // tools/build_native_sim_windows.ps1 (the Windows sim port): writes <DataDir>\sim\sim.json, prints
  // "[n/6]" progress and a last "SIM_EXE=..." line. -Python: the app's own Python, so it needn't winget one.
  win32: ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
    "{root}\\tools\\build_native_sim_windows.ps1", "-Iso", "{iso}", "-DataDir", "{datadir}", "-Python", "{python}"],
  // Linux: tools/build_native_sim.sh builds into the repo's sim/ and takes no arguments; development
  // machines that ran it are found by existing() below, so there's no default command.
  linux: null,
};

function outDir() {
  return path.join(P.userData(), "sim");
}

function command(python, iso) {
  const raw = P.setting("DRILL_SIM_BUILD", "simBuild", DEFAULTS[process.platform]);
  if (!raw) return null;
  const arr = typeof raw === "string" ? JSON.parse(raw) : raw;
  const sub = { root: P.serverRoot(), resources: process.resourcesPath || "", python: python || "",
    iso: iso || "", out: outDir(), datadir: P.userData() };
  const out = arr.map((a) => String(a).replace(/\{(root|resources|python|iso|out|datadir)\}/g, (_, k) => sub[k]));
  if (!arr.some((a) => String(a).includes("{iso}"))) out.push("--iso", sub.iso, "--out", sub.out);
  return out;
}

function readManifest() {
  for (const name of ["drill-sim.json", "sim.json"]) {
    try {
      const j = JSON.parse(fs.readFileSync(path.join(outDir(), name), "utf8"));
      if (j.exe) {
        const exe = path.resolve(outDir(), j.exe);
        if (fs.existsSync(exe)) return { exe, manifest: j };
      }
    } catch {}
  }
  return null;
}

/** A sim already on this machine: a previous build's manifest, else (Linux, development) the
 *  repo's own build. */
function existing() {
  const m = readManifest();
  if (m) return { exe: m.exe, source: "built by Drill", manifest: m.manifest };
  if (process.platform === "linux") {
    const repoExe = path.join(P.serverRoot(), "sim", "melee-unlocked", "build-linux", "port", "linux", "melee_linux");
    if (fs.existsSync(repoExe)) return { exe: repoExe, source: "this machine's sim/ build" };
  }
  return null;
}

/** Run the build. onLine(text), onProgress(pct, text). Resolves {ok, code, exe, error}. */
async function build({ iso, python, onLine, onProgress, track }) {
  const cmd = command(python, iso);
  if (!cmd) return { ok: false, code: null, error: "No sim build command is set for this platform (DRILL_SIM_BUILD)." };
  fs.mkdirSync(outDir(), { recursive: true });
  for (const n of ["drill-sim.json", "sim.json"]) { try { fs.rmSync(path.join(outDir(), n), { force: true }); } catch {} }
  onLine && onLine(`$ ${cmd.map((a) => (/\s/.test(a) ? `"${a}"` : a)).join(" ")}`);
  let simExe = null;
  const r = run(cmd[0], cmd.slice(1), {
    cwd: P.serverRoot(),
    env: { DRILL_PYTHON: python || "", DRILL_SERVER_ROOT: P.serverRoot(), PYTHONUNBUFFERED: "1" },
    onLine: (l) => {
      let m = /^DRILL-PROGRESS\s+(\d+(?:\.\d+)?)\s*(.*)$/.exec(l);
      if (m) { onProgress && onProgress(Number(m[1]), m[2]); return; }
      m = /^\s*\[(\d+)\/(\d+)\]\s*(.*)$/.exec(l);
      if (m) onProgress && onProgress((100 * (Number(m[1]) - 1)) / Number(m[2]), m[3]);
      m = /^SIM_EXE=(.+)$/.exec(l.trim());
      if (m) simExe = m[1].trim();
      onLine && onLine(l);
    },
  });
  track && track(r.child);
  const code = await r.done;
  if (code !== 0) return { ok: false, code, error: `The sim build failed (exit code ${code}).` };
  const m = readManifest();
  if (!m && simExe && fs.existsSync(simExe)) {
    fs.writeFileSync(path.join(outDir(), "drill-sim.json"), JSON.stringify({ exe: simExe }, null, 1));
  }
  const ex = readManifest();
  if (!ex) return { ok: false, code, error: "The build finished but didn't say where the sim is (sim.json / SIM_EXE=)." };
  onProgress && onProgress(100, "done");
  return { ok: true, code, exe: ex.exe };
}

module.exports = { build, existing, command, outDir };
