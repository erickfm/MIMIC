// Slippi Launcher's settings (its ISO and replay folder), and a check that a file is a Melee 1.02 ISO.
// Same places serve.py's slippi_launcher_settings() looks; on Windows the file is
// %APPDATA%\Slippi Launcher\Settings (JSON, the values under "settings").
const fs = require("fs");
const os = require("os");
const path = require("path");

function settingsFiles() {
  const home = os.homedir();
  const out = [];
  if (process.env.APPDATA) out.push(path.join(process.env.APPDATA, "Slippi Launcher", "Settings"));
  out.push(path.join(home, ".config", "Slippi Launcher", "Settings"));
  out.push(path.join(home, "Library", "Application Support", "Slippi Launcher", "Settings"));
  return out;
}

function launcherSettings() {
  for (const f of settingsFiles()) {
    try {
      const d = JSON.parse(fs.readFileSync(f, "utf8"));
      return { file: f, ...(d.settings || d) };
    } catch {}
  }
  return null;
}

/** {ok, reason} for a candidate ISO: NTSC Melee (GALE01), revision 2 (1.02). */
function checkIso(p) {
  if (!p) return { ok: false, reason: "no file" };
  let fd;
  try {
    fd = fs.openSync(p, "r");
    const b = Buffer.alloc(8);
    fs.readSync(fd, b, 0, 8, 0);
    if (b.toString("latin1", 0, 6) !== "GALE01") return { ok: false, reason: "not an NTSC Melee disc" };
    if (b[7] !== 2) return { ok: false, reason: `Melee version 1.0${b[7]}; Drill needs 1.02` };
    return { ok: true };
  } catch (e) {
    return { ok: false, reason: e.code === "ENOENT" ? "file not found" : e.message };
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
  }
}

function defaultReplayDir(s) {
  if (s && s.rootSlpPath && fs.existsSync(s.rootSlpPath)) return s.rootSlpPath;
  for (const p of [path.join(os.homedir(), "Slippi"), path.join(os.homedir(), "Documents", "Slippi")]) {
    if (fs.existsSync(p)) return p;
  }
  return null;
}

/** What the setup screen shows: the launcher's ISO (checked) and replay folder. */
function detect() {
  const s = launcherSettings();
  const iso = s && s.isoPath ? { path: s.isoPath, ...checkIso(s.isoPath) } : null;
  return { settingsFile: s ? s.file : null, iso, replayDir: defaultReplayDir(s) };
}

module.exports = { detect, checkIso, launcherSettings };
