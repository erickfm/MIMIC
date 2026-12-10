// Copy the server's Python code out of the repo into build/server/ (bundled as resources/server),
// keeping the repo's layout so serve.py's ROOT-relative imports work unchanged:
//   drill/ (without desktop/)
//   mimic/  rlvr/ (no tests)  tools/*.py  tools/patches/  tools/build_*sim*  LICENSE
// Never copies models (*.pt), the built sim (sim/), caches, or anything else gitignored by size.
const fs = require("fs");
const path = require("path");

const DESKTOP = path.resolve(__dirname, "..");
const REPO = path.resolve(DESKTOP, "..", "..");
const OUT = path.join(DESKTOP, "build", "server");

const SKIP_DIR = new Set(["__pycache__", "desktop", "node_modules", "tests", ".pytest_cache"]);
const SKIP_EXT = new Set([".pyc", ".pt", ".slp", ".iso", ".log"]);
let files = 0, bytes = 0;

function copyTree(src, dst) {
  for (const e of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, e.name), d = path.join(dst, e.name);
    if (e.isDirectory()) {
      if (SKIP_DIR.has(e.name)) continue;
      copyTree(s, d);
    } else if (e.isFile() && !SKIP_EXT.has(path.extname(e.name))) {
      fs.mkdirSync(dst, { recursive: true });
      fs.copyFileSync(s, d);
      files++; bytes += fs.statSync(s).size;
    }
  }
}

function copyFile(rel) {
  const s = path.join(REPO, rel), d = path.join(OUT, rel);
  fs.mkdirSync(path.dirname(d), { recursive: true });
  fs.copyFileSync(s, d);
  files++; bytes += fs.statSync(s).size;
}

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });

const serverDir = "drill";
copyTree(path.join(REPO, serverDir), path.join(OUT, serverDir));
for (const d of ["mimic", "rlvr", "tools/patches"]) copyTree(path.join(REPO, d), path.join(OUT, d));
for (const f of fs.readdirSync(path.join(REPO, "tools"))) {
  if (f.endsWith(".py") || /^build_.*sim/.test(f)) copyFile(path.join("tools", f));
}
if (fs.existsSync(path.join(REPO, "LICENSE"))) copyFile("LICENSE");
fs.writeFileSync(path.join(OUT, "STAGED.json"), JSON.stringify({ server: `${serverDir}/serve.py`, at: new Date().toISOString() }, null, 1));
console.log(`staged ${files} files (${(bytes / 1e6).toFixed(1)} MB) from ${serverDir}/ and friends into ${OUT}`);
