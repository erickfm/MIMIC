// Download the pinned uv release for a platform into build/uv/ (bundled into the app as resources/uv).
//   node scripts/fetch-uv.js [linux|win]     (default: this machine's platform)
// Checks the archive's SHA-256 against package.json "drill.uvSha256".
const crypto = require("crypto");
const fs = require("fs");
const https = require("https");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");

const DESKTOP = path.resolve(__dirname, "..");
const pkg = require(path.join(DESKTOP, "package.json"));
const plat = process.argv[2] || (process.platform === "win32" ? "win" : "linux");
const ver = pkg.drill.uvVersion;
const asset = { linux: "uv-x86_64-unknown-linux-gnu.tar.gz", win: "uv-x86_64-pc-windows-msvc.zip" }[plat];
if (!asset) throw new Error(`unknown platform ${plat}`);
const out = path.join(DESKTOP, "build", "uv");
const exe = path.join(out, plat === "win" ? "uv.exe" : "uv");
const stamp = path.join(out, "VERSION");

function get(url, redirects = 5) {
  return new Promise((resolve, reject) => {
    https.get(url, { headers: { "User-Agent": "drill-build" } }, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location && redirects > 0) {
        res.resume();
        return resolve(get(res.headers.location, redirects - 1));
      }
      if (res.statusCode !== 200) return reject(new Error(`${url}: HTTP ${res.statusCode}`));
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("end", () => resolve(Buffer.concat(chunks)));
    }).on("error", reject);
  });
}

(async () => {
  if (fs.existsSync(exe) && fs.existsSync(stamp) && fs.readFileSync(stamp, "utf8") === `${ver} ${plat}`) {
    console.log(`uv ${ver} (${plat}) already in ${out}`);
    return;
  }
  const url = `https://github.com/astral-sh/uv/releases/download/${ver}/${asset}`;
  console.log(`downloading ${url}`);
  const buf = await get(url);
  const sha = crypto.createHash("sha256").update(buf).digest("hex");
  if (sha !== pkg.drill.uvSha256[plat]) throw new Error(`sha256 mismatch for ${asset}: ${sha}`);
  fs.rmSync(out, { recursive: true, force: true });
  fs.mkdirSync(out, { recursive: true });
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "drill-uv-"));
  const arc = path.join(tmp, asset);
  fs.writeFileSync(arc, buf);
  if (plat === "win") {
    // the zip holds uv.exe, uvx.exe, uvw.exe at its top level
    execFileSync("unzip", ["-o", "-j", arc, "uv.exe", "-d", out], { stdio: "inherit" });
  } else {
    execFileSync("tar", ["-xzf", arc, "-C", tmp], { stdio: "inherit" });
    fs.copyFileSync(path.join(tmp, "uv-x86_64-unknown-linux-gnu", "uv"), exe);
    fs.chmodSync(exe, 0o755);
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  fs.writeFileSync(stamp, `${ver} ${plat}`);
  console.log(`uv ${ver} (${plat}) -> ${exe}`);
})().catch((e) => { console.error(e.message); process.exit(1); });
