// The Python server: start it on a free port, wait until /api/status answers, stop it with its children.
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");
const P = require("./paths");
const { run, killTree } = require("./procs");

const TAIL = 300;

function portFree(port) {
  return new Promise((resolve) => {
    const s = net.createServer();
    s.once("error", () => resolve(false));
    s.listen({ port, host: "127.0.0.1", exclusive: true }, () => s.close(() => resolve(true)));
  });
}

function anyFreePort() {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.once("error", reject);
    s.listen({ port: 0, host: "127.0.0.1" }, () => {
      const { port } = s.address();
      s.close(() => resolve(port));
    });
  });
}

/** The first free port of `preferred`, else any free one. */
async function pickPort(...preferred) {
  for (const p of preferred) if (p && (await portFree(p))) return p;
  return anyFreePort();
}

function getJson(url, timeoutMs = 3000) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (d) => (body += d));
      res.on("end", () => {
        if (res.statusCode !== 200) return reject(new Error(`HTTP ${res.statusCode}`));
        try { resolve(JSON.parse(body)); } catch (e) { reject(e); }
      });
    });
    req.on("timeout", () => req.destroy(new Error("timeout")));
    req.on("error", reject);
  });
}

function postJson(url, obj) {
  return new Promise((resolve, reject) => {
    const data = Buffer.from(JSON.stringify(obj));
    const req = http.request(url, { method: "POST", headers: { "Content-Type": "application/json", "Content-Length": data.length } }, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (d) => (body += d));
      res.on("end", () => {
        let j = null;
        try { j = JSON.parse(body); } catch {}
        if (res.statusCode !== 200) return reject(new Error((j && j.error) || `HTTP ${res.statusCode}`));
        resolve(j);
      });
    });
    req.on("error", reject);
    req.end(data);
  });
}

class Server {
  constructor() {
    this.proc = null;
    this.port = null;
    this.tail = [];
    this.logFile = null;
    this.exitCode = null;
    this.stopping = false;
    this.onExit = null;
  }

  url(p = "/") { return `http://127.0.0.1:${this.port}${p}`; }

  logTail() { return this.tail.join("\n"); }

  _line(l) {
    this.tail.push(l);
    if (this.tail.length > TAIL) this.tail.shift();
    if (this.logStream) this.logStream.write(l + "\n");
  }

  /** Start and wait for /api/status. env: extra environment (sim path etc.). Throws with the reason. */
  async start({ python, env = {}, lastPort = null, timeoutMs = 240000, onLine }) {
    this.tail = [];
    this.exitCode = null;
    this.stopping = false;
    // a port set by the player wins; else the last run's (same origin, same stored page data); else 8765
    const set = process.env.DRILL_PORT || P.readSettings().port;
    this.port = set ? await pickPort(Number(set)) : await pickPort(lastPort, P.preferredPort());
    const script = P.serverScript((l) => this._line(l));
    fs.mkdirSync(P.logsDir(), { recursive: true });
    this.logFile = path.join(P.logsDir(), "server.log");
    this.logStream = fs.createWriteStream(this.logFile, { flags: "w" });
    if (!fs.existsSync(script)) throw new Error(`The server script isn't there: ${script}`);
    const launcher = path.join(P.pythonAssets(), "launch.py");
    // serve.py today takes --port and --host (and --device); everything else goes by environment
    const args = ["-u", launcher, script, "--port", String(this.port), "--host", "127.0.0.1"];
    this._line(`$ ${python} ${args.join(" ")}`);
    const home = P.serverHome();
    fs.mkdirSync(home, { recursive: true });
    const r = run(python, args, {
      cwd: P.serverRoot(),
      keepStdinOpen: true,           // launch.py ends the server when this pipe closes
      env: {
        COACH_HOME: home,            // serve.py's data folder (config, models, branches)
        DRILL_HOME: home,            // the same, under the new name
        HF_HOME: path.join(P.userData(), "hf"),
        HF_HUB_DISABLE_TELEMETRY: "1",
        PYTHONUNBUFFERED: "1",
        PYTHONDONTWRITEBYTECODE: "1", // the packaged code folder is read-only
        PYTHONUTF8: "1",
        PYTHONIOENCODING: "utf-8",
        PYTHONNOUSERSITE: "1",
        VIRTUAL_ENV: "",
        PYTHONPATH: "",
        ...env,
      },
      onLine: (l) => { this._line(l); onLine && onLine(l); },
    });
    this.proc = r.child;
    r.done.then((code) => {
      this.exitCode = code;
      this._line(`[server exited with code ${code}]`);
      if (this.logStream) { this.logStream.end(); this.logStream = null; }
      const was = this.proc;
      this.proc = null;
      if (!this.stopping && this.onExit && was === r.child) this.onExit(code);
    });
    const t0 = Date.now();
    while (Date.now() - t0 < timeoutMs) {
      if (this.exitCode !== null) throw new Error(`The server stopped while starting (exit code ${this.exitCode}).`);
      try {
        const st = await getJson(this.url("/api/status"));
        this.status = st;
        return st;
      } catch {}
      await new Promise((r) => setTimeout(r, 500));
    }
    throw new Error(`The server didn't answer within ${Math.round(timeoutMs / 1000)} s.`);
  }

  async stop() {
    this.stopping = true;
    const p = this.proc;
    if (!p) return;
    try { p.stdin && p.stdin.end(); } catch {}
    await killTree(p, 5000);
  }

  status() { return getJson(this.url("/api/status")); }
  config(obj) { return postJson(this.url("/api/config"), obj); }
}

module.exports = { Server, pickPort };
