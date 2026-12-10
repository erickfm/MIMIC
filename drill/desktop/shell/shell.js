// Loading, error and first-run setup screens. The work happens in the main process (window.drill).
const $ = (id) => document.getElementById(id);
const STEPS = [["python", "Python"], ["iso", "Game files"], ["sim", "Simulator"], ["models", "Models"]];
let boot = null;

function show(id) {
  for (const s of ["loading", "error", "setup"]) $(s).hidden = s !== id;
}

const MAX_LOG = 400;
function logLine(channel, line) {
  const el = $(`${channel}Log`);
  if (!el) return;
  el.hidden = false;
  const atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 4;
  const lines = (el.textContent ? el.textContent.split("\n") : []).concat(line).slice(-MAX_LOG);
  el.textContent = lines.join("\n");
  if (atEnd) el.scrollTop = el.scrollHeight;
}
drill.onLog(({ channel, line }) => logLine(channel, line));
drill.onStep(({ channel, name }) => { const el = $(`${channel}Step`); if (el) el.textContent = name + "…"; });
drill.onProgress(({ channel, pct, text, done, total }) => {
  const bar = $(`${channel}Bar`);
  if (!bar) return;
  bar.hidden = false;
  bar.querySelector("div").style.width = `${Math.max(0, Math.min(100, pct))}%`;
  const size = total ? ` · ${mb(done)} of ${mb(total)}` : "";
  bar.querySelector("span").textContent = `${Math.round(pct)}%${size}${text ? " · " + text : ""}`;
});

const mb = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${Math.round(b / 1e6)} MB`);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ── loading and error ───────────────────────────────────────────────────────────────────────────
async function launch() {
  show("loading");
  $("loadingText").textContent = "Starting…";
  const t0 = Date.now();
  const tick = setInterval(() => {
    const s = Math.round((Date.now() - t0) / 1000);
    $("loadingDetail").textContent = s >= 3 ? `${s} s (the first start can take a minute)` : "";
  }, 1000);
  const r = await drill.startServer();
  clearInterval(tick);
  if (!r.ok) showError(r);          // on success the main process loads the app's page
}

function showError(e) {
  show("error");
  $("errorText").textContent = e.message || "Something went wrong.";
  const tail = $("errorTail");
  tail.textContent = e.tail || "(no output)";
  tail.scrollTop = tail.scrollHeight;
}
$("errorRetry").onclick = () => launch();
$("errorLogs").onclick = () => drill.openLogs();
$("errorSetup").onclick = () => setup(true);
$("errorQuit").onclick = () => drill.quit();

// ── setup ───────────────────────────────────────────────────────────────────────────────────────
const isoDone = () => !!(boot.iso && boot.iso.ok);
const done = {
  python: () => boot.python.ready,
  iso: isoDone,
  sim: () => !!boot.sim || boot.simSkipped,
  models: () => !!boot.models,
};
let current = null;

function renderSteps() {
  $("steps").innerHTML = STEPS.map(([k, name]) =>
    `<li class="${k === current ? "current" : done[k]() ? "done" : ""}">${done[k]() && k !== current ? "✓ " : ""}${esc(name)}</li>`).join("");
}

function go(step) {
  current = step;
  for (const el of document.querySelectorAll(".step")) el.hidden = el.dataset.step !== step;
  renderSteps();
  enter[step]();
}

let walkAll = false;    // "Run setup again": show every step; otherwise skip the ones already done

async function next() {
  boot = await drill.boot();
  const i = STEPS.findIndex(([k]) => k === current);
  const rest = STEPS.slice(i + 1).find(([k]) => walkAll || !done[k]());
  if (rest) go(rest[0]);
  else launch();
}

async function setup(force) {
  boot = await drill.boot();
  walkAll = !!force;
  show("setup");
  const first = STEPS.find(([k]) => !done[k]());
  go(first && !force ? first[0] : "python");
}

const enter = {
  python() {
    const rt = boot.python;
    $("gpuRow").hidden = !boot.nvidia || rt.external;
    $("gpu").checked = boot.torchBackend === "auto";
    $("pythonStep").textContent = "";
    if (rt.external) {
      $("pythonState").textContent = `Using ${rt.python} (DRILL_PYTHON).`;
      $("pythonGo").textContent = "Continue";
    } else if (rt.ready) {
      $("pythonState").textContent = `Installed (torch: ${rt.torchBackend === "auto" ? "GPU if available" : "CPU"}).`;
      $("pythonGo").textContent = "Continue";
    } else {
      $("pythonState").textContent = rt.reason && rt.reason !== "not installed" ? `Needs an update: ${rt.reason}.` : "";
      $("pythonGo").textContent = "Install";
    }
    $("pythonGo").disabled = false;
    $("pythonGo").onclick = async () => {
      const gpu = $("gpu").checked;
      const want = gpu ? "auto" : "cpu";
      if (rt.ready && (rt.external || rt.torchBackend === want)) return next();
      $("pythonGo").disabled = true;
      $("pythonCancel").hidden = false;
      $("pythonState").textContent = "";
      const r = await drill.installPython(gpu);
      $("pythonCancel").hidden = true;
      $("pythonGo").disabled = false;
      if (r.ok) { $("pythonStep").textContent = "Done."; return next(); }
      $("pythonStep").innerHTML = `<span class="bad">${esc(r.error)}</span> Check your internet connection and try again.`;
      $("pythonGo").textContent = "Try again";
    };
    $("pythonCancel").onclick = () => drill.cancel();
  },

  async iso() {
    // the launcher's ISO, when it's a good one and nothing was chosen yet
    if (!isoDone() && boot.slippi.iso && boot.slippi.iso.ok) {
      boot.iso = await drill.useIso(boot.slippi.iso.path);
      boot.isoFrom = "Slippi Launcher";
    }
    const paint = () => {
      const iso = boot.iso;
      if (iso && iso.ok) {
        $("isoState").innerHTML = `<span class="good">✓</span> <code>${esc(iso.path)}</code>${boot.isoFrom ? ` <span class="muted">(from ${esc(boot.isoFrom)})</span>` : ""}`;
      } else if (iso) {
        $("isoState").innerHTML = `<span class="bad">${esc(iso.reason)}:</span> <code>${esc(iso.path)}</code>. Choose your NTSC 1.02 ISO.`;
      } else if (boot.slippi.iso && !boot.slippi.iso.ok) {
        $("isoState").innerHTML = `Slippi Launcher's ISO doesn't work here (${esc(boot.slippi.iso.reason)}). Choose your NTSC 1.02 ISO.`;
      } else {
        $("isoState").textContent = "Slippi Launcher's ISO wasn't found. Choose your NTSC 1.02 ISO.";
      }
      const rd = boot.replayDir || boot.slippi.replayDir;
      $("replayState").innerHTML = rd ? `<code>${esc(rd)}</code>${boot.replayDir ? "" : ' <span class="muted">(Slippi\'s)</span>'}` : '<span class="muted">not found yet (you can set it in the app)</span>';
      $("isoNext").disabled = !(iso && iso.ok);
    };
    paint();
    $("isoChoose").onclick = async () => {
      const r = await drill.chooseIso();
      if (r) { boot.iso = r; boot.isoFrom = null; paint(); }
    };
    $("replayChoose").onclick = async () => {
      const d = await drill.chooseReplayDir();
      if (d) { boot.replayDir = d; paint(); }
    };
    $("isoNext").onclick = () => next();
  },

  sim() {
    $("simCancel").hidden = true;
    $("simSkip").hidden = false;
    const s = boot.sim;
    if (s) {
      $("simState").innerHTML = `<span class="good">✓</span> Built (${esc(s.source)}): <code>${esc(s.exe)}</code>`;
      $("simGo").textContent = "Continue";
      $("simGo").disabled = false;
      $("simSkip").hidden = true;
      $("simGo").onclick = () => next();
      return;
    }
    if (!boot.simCommand) {
      $("simState").innerHTML = '<span class="bad">This version of Drill can\'t build the simulator on this computer yet.</span> You can use the rest of the app; trying moments out needs it.';
      $("simGo").disabled = true;
    } else {
      $("simState").textContent = "";
      $("simGo").disabled = false;
      $("simGo").textContent = "Build";
    }
    $("simGo").onclick = async () => {
      $("simGo").disabled = true;
      $("simSkip").hidden = true;
      $("simCancel").hidden = false;
      $("simLog").textContent = "";
      const r = await drill.buildSim();
      $("simCancel").hidden = true;
      if (r.ok) { $("simState").innerHTML = '<span class="good">✓ Built.</span>'; return next(); }
      $("simState").innerHTML = `<span class="bad">${esc(r.error)}</span>` + (r.error === "Cancelled." ? "" : " The log below says why; the full log is in the logs folder.");
      $("simGo").disabled = false;
      $("simGo").textContent = "Try again";
      $("simSkip").hidden = false;
    };
    $("simCancel").onclick = () => drill.cancel();
    $("simSkip").onclick = async () => { await drill.skipSim(); next(); };
  },

  async models() {
    $("modelsGo").disabled = true;
    $("modelsCancel").hidden = true;
    $("modelList").innerHTML = "";
    $("modelsState").textContent = "Checking what's available…";
    $("modelsCancel").onclick = () => drill.cancel();
    const had = boot.models && !boot.models.skipped;
    $("modelsSkip").textContent = had ? "Continue" : "Skip (download when needed)";
    $("modelsSkip").onclick = async () => { if (!had) await drill.skipModels(); next(); };
    const r = await drill.listModels();
    if (!r.ok) { $("modelsState").innerHTML = `<span class="bad">${esc(r.error)}</span>`; return; }
    const total = () => r.chars.filter((c) => $(`m_${c.name}`).checked).reduce((a, c) => a + c.bytes, 0);
    $("modelList").innerHTML = r.chars.map((c) =>
      `<label><input type="checkbox" id="m_${esc(c.name)}" checked> ${esc(nice(c.name))} <span class="muted">${mb(c.bytes)}</span></label>`).join("");
    const paint = () => {
      const t = total();
      $("modelsState").textContent = boot.models && !boot.models.skipped ? "Downloaded before; downloading again only fetches what changed." : `Selected: ${mb(t)}.`;
      $("modelsGo").disabled = t === 0;
    };
    for (const c of r.chars) $(`m_${c.name}`).onchange = paint;
    paint();
    $("modelsGo").onclick = async () => {
      const chars = r.chars.filter((c) => $(`m_${c.name}`).checked).map((c) => c.name);
      $("modelsGo").disabled = true;
      $("modelsSkip").hidden = true;
      $("modelsCancel").hidden = false;
      const d = await drill.downloadModels(chars.length === r.chars.length ? [] : chars);
      $("modelsCancel").hidden = true;
      $("modelsSkip").hidden = false;
      if (d.ok) return next();
      $("modelsState").innerHTML = `<span class="bad">${esc(d.error)}</span>`;
      $("modelsGo").disabled = false;
      $("modelsGo").textContent = "Try again";
    };
  },
};

const NAMES = { CPTFALCON: "Captain Falcon", DK: "Donkey Kong", DOC: "Dr. Mario", GAMEANDWATCH: "Mr. Game & Watch",
  JIGGLYPUFF: "Jigglypuff", YLINK: "Young Link", ICECLIMBERS: "Ice Climbers" };
const nice = (k) => NAMES[k] || k.charAt(0) + k.slice(1).toLowerCase();

// ── start ───────────────────────────────────────────────────────────────────────────────────────
(async () => {
  boot = await drill.boot();
  const hash = location.hash.slice(1);
  if (hash === "error" && boot.error) return showError(boot.error);
  if (hash !== "setup" && boot.setupDone && STEPS.every(([k]) => done[k]())) return launch();
  setup(hash === "setup");
})();
