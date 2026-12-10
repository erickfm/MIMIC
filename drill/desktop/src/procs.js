// Child processes: spawn with line-by-line output, and stop a whole process tree.
// Every child goes in one registry so quitting the app stops all of them.
const { spawn, execFile } = require("child_process");

const IS_WIN = process.platform === "win32";
const live = new Set();

/** Spawn `cmd args` and call onLine(text, stream) for each output line. Returns {child, done},
 *  where done resolves to the exit code (or a negative number for a signal / spawn failure). */
function run(cmd, args, { env, cwd, onLine, keepStdinOpen = false } = {}) {
  const child = spawn(cmd, args, {
    cwd,
    env: { ...process.env, ...(env || {}) },
    // POSIX: its own process group, so the group can be signalled as a tree
    detached: !IS_WIN,
    windowsHide: true,
    stdio: [keepStdinOpen ? "pipe" : "ignore", "pipe", "pipe"],
  });
  live.add(child);
  const split = (stream, name) => {
    let buf = "";
    stream.setEncoding("utf8");
    stream.on("data", (d) => {
      buf += d;
      let i;
      while ((i = buf.search(/\r?\n|\r/)) >= 0) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + (buf[i] === "\r" && buf[i + 1] === "\n" ? 2 : 1));
        onLine && onLine(line, name);
      }
    });
    stream.on("end", () => { if (buf && onLine) onLine(buf, name); buf = ""; });
  };
  split(child.stdout, "stdout");
  split(child.stderr, "stderr");
  const done = new Promise((resolve) => {
    child.on("error", (e) => { onLine && onLine(`could not start ${cmd}: ${e.message}`, "stderr"); live.delete(child); resolve(-1000); });
    child.on("exit", (code, signal) => { live.delete(child); resolve(code === null ? -1 : code); });
  });
  return { child, done };
}

/** Stop a process and everything it started. POSIX: SIGTERM to its group, SIGKILL after
 *  `graceMs`. Windows: taskkill /T /F (the tree, at once; there is no SIGTERM). */
async function killTree(child, graceMs = 4000) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const exited = new Promise((r) => child.once("exit", r));
  if (IS_WIN) {
    await new Promise((r) => execFile("taskkill", ["/PID", String(child.pid), "/T", "/F"], { windowsHide: true }, () => r()));
  } else {
    try { process.kill(-child.pid, "SIGTERM"); } catch { try { child.kill("SIGTERM"); } catch {} }
  }
  const timeout = new Promise((r) => setTimeout(() => r("timeout"), graceMs));
  if ((await Promise.race([exited, timeout])) === "timeout") {
    if (IS_WIN) {
      try { child.kill(); } catch {}
    } else {
      try { process.kill(-child.pid, "SIGKILL"); } catch { try { child.kill("SIGKILL"); } catch {} }
    }
    await Promise.race([exited, new Promise((r) => setTimeout(r, 2000))]);
  }
}

async function killAll() {
  await Promise.all([...live].map((c) => killTree(c)));
}

module.exports = { run, killTree, killAll, live };
