import { readIso, keepFiles, keptFiles, forgetFiles } from "/iso.js";
import { PadReader, KEYS, samePad, canReadAdapter, NO_ADAPTER } from "/pad.js";
import { viewerSender, liveSpeeds, pickSpeed, tallyStats, seekEcho, punishText, punishRows, punishEnded, punishFree, findPunish, sideNote,
         DI_CHOICES, FLOOR_CHOICES, GETUP_CHOICES, SURPRISE, punishChoice, defendBody, surpriseOrder, punishOutcome, defendWords, triesLine } from "/logic.js";

const $ = (sel, el = document) => el.querySelector(sel);
const view = $("#view");
const api = async (path, body) => {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(j.error || `HTTP ${r.status}`), { status: r.status });
  return j;
};
// The simulator requests this page is waiting on. One the player has moved on from (asked about another
// moment, left the page) is cancelled on the server so it doesn't hold up the next one.
const waiting = new Set();
const cancelJob = (id) => { waiting.delete(id); fetch(`/api/job/${id}/cancel`, { method: "POST", keepalive: true }).catch(() => {}); };
const cancelJobs = () => { for (const id of [...waiting]) cancelJob(id); };
window.addEventListener("pagehide", cancelJobs);
// Wait for a request to finish, calling tick(job) on each poll. Null when it was cancelled.
async function waitJob(job, tick, ms = 300) {
  waiting.add(job.id);
  try {
    let j = job;
    while (j.state !== "done" && j.state !== "error" && j.state !== "cancelled") {
      await new Promise((r) => setTimeout(r, ms));
      j = await api(`/api/job/${job.id}`);
      tick?.(j);
    }
    if (j.state === "error") throw new Error(j.error);
    return j.state === "done" ? j : null;
  } finally { waiting.delete(job.id); }
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmtTime = (f) => { const s = Math.max(0, f) / 60; return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; };
const fmtTimeTenth = (f) => { const t = Math.max(0, f) / 60; return `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`; };
const fmtTimeFine = (f) => { const s = Math.max(0, f) / 60; return `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, "0")}`; };
const fmtDate = (iso) => { if (!iso) return ""; const d = new Date(iso); return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " · " + d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }); };
function toast(msg, ms = 2600) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), ms); }
// " · about 40 s left", from how fast the job has gone since it started moving (model loading and
// queueing don't count); nothing until there's enough to go on
function timer() {
  let t1 = null, p1 = 0, pLast = null, txt = "";
  return (p) => {
    if (!(p > 0) || p >= 1) return "";
    if (p === pLast) return txt;    // re-estimate only when progress moves (it comes in steps)
    pLast = p;
    const now = performance.now();
    if (t1 === null) { t1 = now; p1 = p; return (txt = ""); }
    const el = (now - t1) / 1000, dp = p - p1;
    if (el < 4 || dp < 0.05) return (txt = "");
    const r = el * (1 - p) / dp;
    return (txt = r < 10 ? " · a few seconds left" : r < 90 ? ` · about ${Math.round(r / 5) * 5} s left` : ` · about ${Math.round(r / 60)} min left`);
  };
}
// live play: before the moment the game replays as it was; the countdown says when the player takes over
const readyMsg = (frames) => `Get ready… ${(frames / 60).toFixed(1)} s`;
const crumbs = (html) => ($("#crumbs").innerHTML = html);

let gameFiles = null;   // File[] from an ISO picked in this browser (only when the server has none)
let serverIso = false; // the server reads the game files from Slippi Launcher's ISO
// the viewer: game files from the server when it has the ISO, else handed over from this browser
const viewerSrc = (you) => `/viewer/embed.html?mini=1&controllers=off&hudslots=game&you=${you}` + (serverIso ? "&files=/gamefiles/" : "&renderer=svg");
const GHOST_ALPHA = 0.45;   // ghost opacity in the 3D view (the viewer's default is 0.9)
const ME_COL = "#4cc9f0", OPP_COL = "#f25f5c";   // the timeline's "your percent" / "opponent's percent" colors
// A click on the 3D view gives it the keyboard, and the page's keys (Space, the arrows, M, T, Esc, the
// keyboard as a controller) stop doing anything: the page takes the keyboard back.
const keysBack = () => setTimeout(() => { const a = document.activeElement; if (a?.id === "player") { a.blur(); window.focus(); } }, 0);
window.addEventListener("blur", keysBack);
// (loads go to the viewer through viewerSender, logic.js: one at a time, never the replay already shown)
function feedViewer(iframe, viewer, url, name, frame) {
  try { const st = iframe.contentDocument.createElement("style"); st.textContent = "html,body,.bg-white{background:#05070b!important}"; iframe.contentDocument.head.appendChild(st); } catch {}
  try { iframe.contentWindow.addEventListener("focus", keysBack); } catch {}    // (also when this window wasn't the one with the keyboard before the click)
  const send = viewer.send;
  if (!serverIso && gameFiles) send({ type: "gameFiles", files: gameFiles });
  viewer.boot({ type: "load", url, name, frame });
  send({ type: "ghostAlpha", alpha: GHOST_ALPHA });
  if (!serverIso && gameFiles) setTimeout(() => send({ type: "renderer", renderer: "3d" }), 50);
}

// ── routing ──────────────────────────────────────────────────────────────────────────────
let routeGen = 0;
const routeStale = (mine) => mine !== routeGen;   // a newer navigation has started
async function route() {
  const mine = ++routeGen;
  cleanup?.(); cleanup = null;
  cancelJobs();
  const h = location.hash.slice(1) || "/";
  if (gameFiles === null) gameFiles = (await keptFiles().catch(() => null)) || false;
  const st = await api("/api/status").catch(() => null);
  if (routeStale(mine)) return;
  // what the player should know on every page: the models are on the processor (slow), the simulator is an older build
  const notes = st ? [st.device_note, st.sim?.note].filter(Boolean) : [];
  $("#notes").hidden = !notes.length; $("#notes").innerHTML = notes.map((n) => `<div>${esc(n)}</div>`).join("");
  if (!st) { view.innerHTML = `<div class="setup"><h1>Can't reach Drill</h1><p class="lead">The Drill program isn't running. Start it and reload this page.</p></div>`; return; }
  serverIso = !!st.iso?.ok;
  if (h.startsWith("/setup") || !(serverIso || gameFiles) || !st.me || !st.replay_dir_exists) return setup(st);
  try {
    const lm = h.match(/^\/lab\/(\w+)(?:\?f=(-?\d+))?/);
    if (lm) return await lab(lm[1], lm[2] != null ? +lm[2] : null, mine);
    if (h.startsWith("/patterns")) return await patterns(st, mine);
    // #/game/<id>, ?f=<frame> to open at a frame, ?punish=<script_start> to open one of the player's hits for practice
    const m = h.match(/^\/game\/(\w+)(?:\?(.*))?$/);
    if (m) { const qs = new URLSearchParams(m[2] || ""), num = (k) => (/^-?\d+$/.test(qs.get(k) || "") ? +qs.get(k) : null); return await game(m[1], st, num("f"), mine, num("punish")); }
    return await library(st, mine);
  } catch (e) {
    if (routeStale(mine)) return;
    view.innerHTML = `<div class="setup"><h1>Couldn't open this page</h1><p class="lead">${esc(e.message)}</p><a class="btn" href="#/">Back to your games</a></div>`;
  }
}
let cleanup = null;
window.addEventListener("hashchange", route);

// ── setup ────────────────────────────────────────────────────────────────────────────────
async function setup(st) {
  crumbs("<b>Setup</b>");
  view.innerHTML = `
  <div class="setup">
    <h1>Set up Drill</h1>
    <p class="lead">Checked once. Nothing leaves your computer.</p>
    <div class="step" id="s1"><h2><span class="n">1</span>Your Melee disc</h2>
      <p id="isoLead">The replay viewer draws the game with its own models, read from your copy of Melee (NTSC 1.02 ISO).</p>
      <div class="drop" id="drop"><div id="isoMsg">Drop your Melee ISO here, or</div>
        <div style="margin-top:10px"><label class="btn"><input type="file" id="isoInput" accept=".iso,.gcm" hidden>Choose ISO…</label></div>
        <div class="bar" id="isoBar" hidden style="margin-top:14px"><i></i></div></div>
      <div class="err" id="isoErr"></div>
    </div>
    <div class="step" id="s2"><h2><span class="n">2</span>Your replays</h2>
      <p>The folder where Slippi saves your games.</p>
      <div class="row"><input type="text" id="dir" value="${esc(st.replay_dir)}"><button class="btn" id="dirSave">Use this folder</button></div>
      <div class="dim" id="dirMsg" style="margin-top:8px"></div>
      <div class="err" id="dirErr"></div>
      <div id="who" style="margin-top:12px"></div>
    </div>
    <div class="row" style="justify-content:flex-end;margin-top:18px"><button class="btn primary" id="go" disabled>Open my games</button></div>
  </div>`;
  const s1 = $("#s1"), s2 = $("#s2");
  const refresh = async () => {
    const s = await api("/api/status");
    if (!s1.isConnected) return;     // left the setup page meanwhile
    serverIso = !!s.iso?.ok;
    s1.classList.toggle("ok", serverIso || !!gameFiles);
    if (serverIso) {
      $("#isoLead").textContent = `Using the Melee ISO ${s.iso.source === "Slippi Launcher" ? "Slippi Launcher plays" : "set up on this computer"}. Nothing to do here.`;
      $("#drop").hidden = true;
    } else if (gameFiles) $("#isoMsg").textContent = `Melee files ready (${gameFiles.length} files). Drop another ISO to replace them.`;
    s2.classList.toggle("ok", s.replay_dir_exists && s.games > 0 && !!s.me);
    $("#dirMsg").textContent = !s.replay_dir_exists ? "That folder doesn't exist."
      : s.scanning ? "Looking through your replays…"
      : s.games ? `Using ${s.replay_dir}: ${s.games} games found.`
      : "No Slippi replays in this folder. Slippi Launcher shows where it saves them under Settings → Replays.";
    if (!s.codes.length || s.scanning) $("#who").innerHTML = "";
    else {
      $("#who").innerHTML = `<div class="row"><span class="dim" style="flex:none">You are</span><select id="me">${s.codes.map(([c, n]) => `<option value="${esc(c)}" ${c === s.me ? "selected" : ""}>${esc(c)} — ${n} games</option>`).join("")}</select></div>`;
      $("#me").onchange = async (e) => { await api("/api/config", { me: e.target.value }); refresh(); };
    }
    $("#go").disabled = !((serverIso || gameFiles) && s.replay_dir_exists && s.games > 0 && s.me);
    if (s.scanning) setTimeout(refresh, 700);
  };
  const takeIso = async (file) => {
    $("#isoErr").textContent = "";
    try {
      const list = await readIso(file);
      $("#isoBar").hidden = false; $("#isoMsg").textContent = "Keeping the files the viewer needs…";
      await keepFiles(list, (f) => ($("#isoBar").firstChild.style.width = `${(f * 100).toFixed(0)}%`));
      gameFiles = await keptFiles();
      $("#isoBar").hidden = true;
      refresh();
    } catch (e) { $("#isoErr").textContent = e.message; $("#isoBar").hidden = true; }
  };
  $("#isoInput").onchange = (e) => e.target.files[0] && takeIso(e.target.files[0]);
  const drop = $("#drop");
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; f && takeIso(f); };
  $("#dirSave").onclick = async () => {
    $("#dirErr").textContent = "";
    try { await api("/api/config", { replay_dir: $("#dir").value }); } catch (e) { $("#dirErr").textContent = e.message; }
    refresh();
  };
  $("#go").onclick = () => { if ((location.hash || "#/") === "#/") route(); else location.hash = "#/"; };
  refresh();
}

// ── library ──────────────────────────────────────────────────────────────────────────────
async function library(st, gen) {
  crumbs(`<b>Your games</b>`);
  view.innerHTML = `<div class="lib"><div class="empty">Loading your games…</div></div>`;
  let d = await api("/api/games");
  if (routeStale(gen)) return;
  let games = d.games;
  let chars = [...new Set(games.map((g) => g.me?.char_name).filter(Boolean))];
  let filter = sessionStorage.getItem("libFilter") || "all", shown = 400;
  // opening the library looks for new replays; show them when that look is over
  (async () => {
    const n0 = games.length, id0 = games[0]?.id;
    for (let i = 0; d.scanning && i < 120; i++) {
      await new Promise((r) => setTimeout(r, 700));
      if ((location.hash.slice(1) || "/") !== "/") return;
      d = await api("/api/status").then((st) => (st.scanning ? d : api("/api/games?scan=0"))).catch(() => d);
    }
    if (d.games.length === n0 && d.games[0]?.id === id0) return;
    if ((location.hash.slice(1) || "/") !== "/") return;
    games = d.games; chars = [...new Set(games.map((g) => g.me?.char_name).filter(Boolean))];
    draw();
  })();
  const draw = () => {
    const list = games.filter((g) => filter === "all" || g.me?.char_name === filter);
    const ok = list.filter((g) => !g.unsupported).length;
    view.innerHTML = `<div class="lib">
      <div class="libhead"><div><h1>Your games</h1><div class="dim">${esc(d.me)} · ${list.length} games · ${ok} ready to review</div></div><div class="grow"></div><a class="btn" href="#/patterns">Your patterns</a></div>
      <div class="chips">${["all", ...chars].map((c) => `<button class="chip ${c === filter ? "on" : ""}" data-c="${esc(c)}">${c === "all" ? "All" : esc(c)}</button>`).join("")}</div>
      <div class="games">${list.slice(0, shown).map(row).join("") || `<div class="empty">No games here.</div>`}</div>
      ${list.length > shown ? `<div class="row" style="justify-content:center;margin:14px 0"><span class="dim">Showing the newest ${shown} of ${list.length}.</span><button class="btn" id="more">Show 400 more</button></div>` : ""}</div>`;
    view.querySelectorAll(".chip").forEach((b) => (b.onclick = () => { filter = b.dataset.c; shown = 400; sessionStorage.setItem("libFilter", filter); draw(); }));
    const more = $("#more"); if (more) more.onclick = () => { shown += 400; draw(); };
  };
  const row = (g) => `<a class="game ${g.unsupported ? "off" : ""}" ${g.unsupported ? `title="${esc(g.unsupported)}"` : `href="#/game/${g.id}"`}>
      <div class="when">${esc(fmtDate(g.start))}</div>
      <div class="who"><b>${esc(g.me?.char_name)}</b><span class="vs">vs</span><b>${esc(g.opp?.char_name)}</b> <span class="faint">· ${esc(g.opp?.code || g.opp?.name || "")}</span>${g.unsupported ? `<div class="faint" style="font-size:12px">${esc(g.unsupported)}</div>` : ""}</div>
      <div class="stage dim">${esc(g.stage)}</div>
      <div class="len dim mono">${g.frames ? fmtTime(g.frames) : ""}</div>
      <div>${g.result ? `<span class="pill ${g.result}">${g.result === "win" ? "Win" : "Loss"}</span>` : ""}</div></a>`;
  draw();
}

// ── game view ────────────────────────────────────────────────────────────────────────────
async function game(id, st, startAt = null, gen, punishAt = null) {
  view.innerHTML = `<div class="lib"><div class="empty">Loading the game…</div></div>`;
  const g = await api(`/api/game/${id}`);
  if (routeStale(gen)) return;
  const s = g.summary;
  crumbs(`<a href="#/">Your games</a> › <b>${esc(s.me?.char_name ?? "Game")}${s.opp ? ` vs ${esc(s.opp.char_name)}` : ""}</b> <span class="faint">· ${esc(s.stage)} · ${esc(fmtDate(s.start))}</span>`);
  if (s.unsupported) { view.innerHTML = `<div class="setup"><h1>Can't review this game</h1><p class="lead">${esc(s.unsupported)}</p><a class="btn" href="#/">Back to your games</a></div>`; return; }
  const youPort = s.me.port + 1;
  view.innerHTML = `
  <div class="gameview">
    <div class="stagecol">
      <div class="screen"><iframe id="player" src="${viewerSrc(youPort)}" allow="fullscreen"></iframe><div class="over" id="over">Loading the viewer…</div></div>
      <div class="controls">
        <button class="btn icon" id="back10" title="Back 10 frames (Shift+←)">«</button>
        <button class="btn icon" id="back1" title="Back 1 frame (←)">‹</button>
        <button class="btn icon" id="play" title="Play / pause (Space)">▶</button>
        <button class="btn icon" id="fwd1" title="Forward 1 frame (→)">›</button>
        <button class="btn icon" id="fwd10" title="Forward 10 frames (Shift+→)">»</button>
        <button class="btn" id="speed" title="Playback speed">1×</button>
        <div class="clock" id="clock"></div>
        <div class="grow"></div>
        <button class="btn" id="toLab" title="Set up this moment however you like and play it out">Open in Lab</button>
        <button class="btn" id="prevDp" title="Previous decision ([)">‹ Decision</button>
        <button class="btn" id="nextDp" title="Next decision (])">Decision ›</button>
      </div>
      <div class="timeline" id="tl"><canvas id="tlc"></canvas></div>
      <div class="legend" id="legend"><span><i style="background:var(--me)"></i>Your percent</span><span><i style="background:var(--opp)"></i>Opponent's percent</span><span><i style="background:#8b93a7;height:8px;width:2px"></i>Your decisions</span><span id="revState" class="faint"></span></div>
    </div>
    <aside class="side">
      ${s.sim_note ? `<div class="sec"><div class="warnline" id="simNote" style="margin:0">${esc(s.sim_note)}</div></div>` : ""}
      <div class="sec">
        <h3>This moment</h3>
        <div class="moment" id="moment"></div>
        <button class="btn primary ask" id="ask">What would a master do? <kbd style="color:#06222c;border-color:#0a5b73">M</kbd></button>
        <button class="btn tryit" id="tryIt" title="Play this moment yourself against the bot, from the exact game state">Try it yourself <kbd>T</kbd></button>
        <div class="progress" id="prog" hidden><div class="dim" id="progMsg"></div><div class="bar"><i></i></div></div>
        <div class="hint"><span><kbd>Space</kbd> play</span><span><kbd>←</kbd><kbd>→</kbd> frame</span><span><kbd>[</kbd><kbd>]</kbd> decisions</span></div>
      </div>
      <div class="opts" id="opts">${s.sim_note ? "" : `<div class="dim" style="padding:6px 4px">Pause on a moment, or pick one from Biggest swings below, then ask what a master would do. You'll see what the master most likely does from that exact spot, in slow motion over your game.</div>`}</div>
      <div class="sec" id="listSec">
        <div class="tabs"><button class="chip on" data-tab="pun">Punishes</button><button class="chip" data-tab="rev">Biggest swings</button></div>
        <div id="punSec"><div class="chips" id="punFilter"></div><div id="punList" class="punlist"><div class="dim">Finding your punishes…</div></div></div>
        <div id="revSec" hidden><h3 id="revHead"></h3><div id="revList" class="revlist"><div class="dim" id="revWait">Reviewing the game…</div></div></div>
      </div>
    </aside>
  </div>`;
  const frame0 = g.series.frame0, last = g.last;
  const simOff = !!s.sim_note;     // the simulator here can't replay this game: nothing that plays it out
  if (simOff) for (const b of ["#ask", "#tryIt", "#toLab"]) $(b).disabled = true;
  const pts = g.points.map((p) => p.frame);
  let cur = startAt ?? g.points[0]?.frame ?? 0, running = false, ready = false, branch = null, focus = null, hidden = new Set(), review = null, alive = true;
  let back = null, backRow = null, backEx = 0;   // "could you have avoided this spot?" result and the row being watched
  // the viewer's answers to seeks: one to an earlier seek isn't where the page is (logic.js seekEcho)
  const echo = seekEcho((m) => { if (!alive) return; cur = m.frame; running = m.running; tick(); live.frame(); });
  const iframe = $("#player");
  const viewer = viewerSender(iframe, () => { if (!alive) return; ready = true; $("#over").hidden = true; send({ type: "ghostAlpha", alpha: GHOST_ALPHA }); live.loaded(); },
    (why) => { if (alive && !live.failed(why)) toast(`The game view couldn't load that replay: ${why}`, 6000); });
  const send = viewer.send;
  const replayUrl = `/api/game/${id}/replay.slp`;

  const onMsg = (e) => {
    if (e.source !== iframe.contentWindow) return;
    const m = e.data || {};
    if (m.type === "frame") {
      if (!echo.takes(m)) { running = false; tick(); return; }
      cur = m.frame; running = m.running; tick();
      if (!live.on() && loop && running && cur >= loop[1]) { seek(loop[0]); send({ type: "play" }); }
      live.frame();
    }
    else if (m.type === "loaded") viewer.loaded(m.url);
    else if (m.type === "error") viewer.failed(m);
    else if (m.type === "renderer") {
      const bad = m.renderer === "3d" && m.reason;
      $("#over").hidden = !bad;
      if (bad) $("#over").textContent = `The 3D view can't run: ${m.reason}`;
    }
  };
  window.addEventListener("message", onMsg);
  iframe.addEventListener("load", () => feedViewer(iframe, viewer, replayUrl, s.file, cur));

  // timeline
  const tl = $("#tl"), cv = $("#tlc"), ctx = cv.getContext("2d");
  const maxPct = Math.max(120, ...g.series.me_pct, ...g.series.opp_pct);
  const fx = (f, w) => ((f - frame0) / (last - frame0)) * w;
  function drawTl() {
    const r = tl.getBoundingClientRect(), dpr = devicePixelRatio || 1;
    cv.width = r.width * dpr; cv.height = r.height * dpr;
    const w = cv.width, h = cv.height, pad = 6 * dpr, top = 8 * dpr, bot = h - 18 * dpr;
    ctx.clearRect(0, 0, w, h);
    // stock-loss bands
    const stockLine = (arr, col) => { for (let i = 1; i < arr.length; i++) if (arr[i] < arr[i - 1]) { ctx.fillStyle = col; ctx.fillRect(fx(frame0 + i, w) - dpr, top, 2 * dpr, bot - top); } };
    stockLine(g.series.me_stocks, "rgba(76,201,240,.35)"); stockLine(g.series.opp_stocks, "rgba(242,95,92,.35)");
    // branch window
    if (branch?.frame != null) { ctx.fillStyle = "rgba(76,201,240,.10)"; ctx.fillRect(fx(branch.frame, w), 0, fx(branch.frame + (branch.horizon || 300), w) - fx(branch.frame, w), h); }
    const line = (arr, col) => { ctx.strokeStyle = col; ctx.lineWidth = 1.6 * dpr; ctx.beginPath(); const step = Math.max(1, Math.floor(arr.length / (w / dpr))); for (let i = 0; i < arr.length; i += step) { const x = fx(frame0 + i, w), y = bot - (arr[i] / maxPct) * (bot - top); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.stroke(); };
    if (review?.eval) {
      // expected score over the next 5 s (the value model): above the middle = going your way
      const mid = (top + bot) / 2, span = (bot - top) / 2, cap = 40;
      const ev = review.eval;
      const y = (v) => mid - Math.max(-1, Math.min(1, v / cap)) * span;
      for (const [sign, col] of [[1, "rgba(87,214,141,.30)"], [-1, "rgba(242,95,92,.30)"]]) {
        ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(fx(ev[0][0], w), mid);
        for (const [f, v] of ev) ctx.lineTo(fx(f, w), sign > 0 ? Math.min(mid, y(v)) : Math.max(mid, y(v)));
        ctx.lineTo(fx(ev[ev.length - 1][0], w), mid); ctx.closePath(); ctx.fill();
      }
      ctx.fillStyle = "rgba(255,255,255,.12)"; ctx.fillRect(0, mid, w, dpr);
      ctx.globalAlpha = 0.45; line(g.series.opp_pct, "#f25f5c"); line(g.series.me_pct, "#4cc9f0"); ctx.globalAlpha = 1;
      for (const p of review.points) if (p.tag) {
        ctx.fillStyle = p.tag === "costly" ? "#f25f5c" : "#57d68d";
        ctx.beginPath(); ctx.arc(fx(p.frame, w), top + 4 * dpr, 3.6 * dpr, 0, 7); ctx.fill();
      }
    } else { line(g.series.opp_pct, "#f25f5c"); line(g.series.me_pct, "#4cc9f0"); }
    // decision ticks
    ctx.fillStyle = "rgba(139,147,167,.55)";
    for (const f of pts) ctx.fillRect(fx(f, w), bot + 4 * dpr, Math.max(1, dpr * .8), 9 * dpr);
    // playhead
    const x = fx(cur, w);
    ctx.fillStyle = "#fff"; ctx.fillRect(x - dpr, 0, 2 * dpr, h);
  }
  const seekFromX = (cx) => { const r = tl.getBoundingClientRect(); const f = Math.round(frame0 + ((cx - r.left) / r.width) * (last - frame0)); seek(Math.max(frame0, Math.min(last, f))); };
  let drag = false;
  tl.onpointerdown = (e) => { if (e.button) return; leave(); drag = true; tl.setPointerCapture(e.pointerId); send({ type: "pause" }); seekFromX(e.clientX); };
  tl.onpointermove = (e) => drag && seekFromX(e.clientX);
  tl.onpointerup = tl.onpointercancel = () => (drag = false);
  const ro = new ResizeObserver(drawTl); ro.observe(tl);

  function costOf(f) {
    const p = review?.points.find((x) => x.frame === f);
    if (!p) return "";
    const c = p.cost, cls = c <= -8 ? "neg" : c >= 8 ? "pos" : "zero";
    return ` <span class="net ${cls}" title="How this choice changed your expected score over the next 5 seconds">${c > 0 ? "+" : ""}${c.toFixed(0)}</span>`;
  }
  function nearestPoint(f) { let best = null; for (const p of g.points) { if (p.frame <= f) best = p; else break; } return best; }
  function tick() {
    $("#clock").innerHTML = `<b>${fmtTimeFine(cur)}</b> <span class="faint">frame ${cur}</span>`;
    $("#play").textContent = running ? "❚❚" : "▶";
    // while a try is on repeat, this panel stays on the moment you asked about
    const watching = loop && branch && backRow == null;
    const ref = watching ? branch.frame : cur;
    const p = nearestPoint(ref);
    const at = p && ref - p.frame < p.wait + 30 ? p : null;
    const head = watching ? `Watching the tries from ${fmtTimeFine(branch.frame)}: ${cur < branch.frame ? `starts in ${((branch.frame - cur) / 60).toFixed(2)} s` : `${((cur - branch.frame) / 60).toFixed(2)} s in`}.`
      : at ? (cur === at.frame ? "You could act here." : `${((cur - at.frame) / 60).toFixed(2)} s after you could act.`) : null;
    $("#moment").innerHTML = at
      ? `${head}<div style="margin-top:4px">You did: <span class="did">${esc(at.did)}</span>${watching ? "" : costOf(at.frame)}</div>`
      : `<span class="dim">${head || `${fmtTimeFine(cur)} into the game.`}</span>`;
    drawTl();
  }
  function seek(f) { cur = f; echo.sent(f); send({ type: "seek", frame: f }); tick(); }
  // stepping frames inside the try being watched keeps watching it; stepping out of it lets go
  const step = (d) => { const f = Math.max(frame0, Math.min(last, cur + d)); if (loop && (f < loop[0] || f > loop[1])) release(); send({ type: "pause" }); seek(f); };
  $("#play").onclick = () => send({ type: "toggle" });
  $("#back1").onclick = () => step(-1); $("#fwd1").onclick = () => step(1);
  $("#back10").onclick = () => step(-10); $("#fwd10").onclick = () => step(10);
  const jumpDp = (dir) => { leave(); send({ type: "pause" }); const f = dir > 0 ? pts.find((x) => x > cur) : [...pts].reverse().find((x) => x < cur); if (f != null) seek(f); };
  $("#prevDp").onclick = () => jumpDp(-1); $("#nextDp").onclick = () => jumpDp(1);
  $("#toLab").onclick = () => { leave(); send({ type: "pause" }); location.hash = `#/lab/${id}?f=${cur}`; };

  // ask the model
  // speed: the viewer runs at `fps` game frames per second (60 = normal)
  const SPEEDS = [[60, "1×"], [30, "½×"], [15, "¼×"]];
  let speed = 60;
  function setSpeed(fps) {
    speed = fps;
    // the viewer reads the speed when playback starts: restart it if it's playing
    if (running) { send({ type: "pause" }); send({ type: "speed", fps }); send({ type: "play" }); } else send({ type: "speed", fps }); const b = $("#speed"); if (b) b.textContent = SPEEDS.find((x) => x[0] === fps)[1]; }
  $("#speed").onclick = () => { const i = SPEEDS.findIndex((x) => x[0] === speed); setSpeed(SPEEDS[(i + 1) % SPEEDS.length][0]); };
  let loop = null;     // [start, end] while watching a try: play it on repeat
  let freeSpeed = 60, watchSpeed = 15;   // the speed outside / inside a watched try (each remembers the user's pick)
  // watch frames a..e on repeat. The viewer wraps every seek into its range, so the range must go
  // (release) before the playhead can leave.
  function enter(a, e) {
    if (!loop) { freeSpeed = speed; setSpeed(watchSpeed); }
    loop = [a, e];
    send({ type: "range", start: a, end: e });
    seek(a); send({ type: "play" });
  }
  // let go of the try being watched: back to the plain replay, paused, at its own speed. The options
  // stay listed; clicking one watches it again.
  function release() {
    if (!loop) return;
    watchSpeed = speed; loop = null; testRow = null; backRow = null;
    // `running` only changes when the viewer answers: without this, setSpeed would start a viewer
    // the caller has just paused
    send({ type: "pause" }); running = false;
    send({ type: "range", start: null });
    send({ type: "ghosts", ghosts: [] });
    setSpeed(freeSpeed);
    if (branch && !live.open()) showOptions();   // (Try it yourself's panel stays until it's closed)
    tick();
  }
  // leave whatever is on top of the plain replay: a watched try, and a finished live attempt (its
  // replay is still in the viewer, where a seek to a game frame would wrap around the attempt)
  function leave() { if (live.open() && !live.on()) live.end(false); release(); }
  let asking = 0;      // the newest ask; an older one's answer is dropped
  // pun: {args, defend}: the master's tries after one of the player's hits, against the opponent's
  // scripted option (punish practice), not from the frame shown. Its request is made before
  // anything changes, and a refusal is thrown: the practice panel is still up to show the sentence.
  async function ask(at, pun = null) {
    const f = typeof at === "number" ? at : cur, mine = ++asking;
    const stale = () => !alive || mine !== asking;   // left this page, or asked about another moment since
    cancelJobs();        // the previous moment's ask, tests and earlier decisions: nobody is waiting for them
    send({ type: "pause" });
    let job = null;
    if (pun) {
      job = await api("/api/branch", { game: id, k: 16, horizon: 0, defend: pun.defend });
      if (stale()) { cancelJob(job.id); return; }
      if (live.open()) live.end(true);
    }
    $("#ask").disabled = true; $("#prog").hidden = false; $("#progMsg").textContent = "Starting…";
    $("#prog .bar i").style.width = "0%";
    try {
      job ||= await api("/api/branch", { game: id, frame: f, k: 16 });
      if (stale()) { cancelJob(job.id); return; }
      const left = timer();
      const j = await waitJob(job, (j) => {
        if (stale()) return;
        $("#progMsg").textContent = j.state === "queued" ? "Waiting for the simulator…" : j.state === "loading" ? "Loading the models (first time only)…" : `Trying it ${j.k} ways ${pun ? "against that option" : "from this exact moment"}…${left(j.progress)}`;
        $("#prog .bar i").style.width = `${Math.round((j.progress || 0) * 100)}%`;
      });
      if (stale()) return;
      if (!j) throw new Error("That request was cancelled.");
      branch = pun ? { ...j, punish: pun.args } : j; back = null; backRow = null;
      groups = makeGroups(j); sel = 0; ex = 0; tests = []; testRow = null; testEx = 0;
      document.querySelector(".side")?.classList.add("has-branch");
      // while Try it yourself has the viewer and the panel, the answer waits: back() lists it
      if (!live.open()) { watch(); showOptions(); }
    } catch (e) { if (stale()) return; toast(e.message, 5000); }
    $("#ask").disabled = live.on() || simOff; $("#prog").hidden = true;
  }
  $("#ask").onclick = () => ask();

  const raw = (o) => o.dealt - o.taken + 40 * ((o.stocks_taken || 0) - (o.stocks_lost || 0));
  const valued = () => branch?.valued && branch?.you?.expected != null;
  const net = (o) => (o.expected != null && valued() ? o.expected : raw(o));
  const sgn = (v) => { const r = Math.round(v); return r > 0 ? `+${r}` : `${r === 0 ? 0 : r}`; };
  const GCOL = ["#4cc9f0", "#f72585", "#57d68d", "#ffb703", "#b388ff", "#ff7b54", "#2ec4b6", "#e0e0e0"];
  let groups = [], sel = 0, ex = 0;     // sel: chosen group (-1 = what you did); ex: which try of it
  let tests = [], testRow = null, testEx = 0, testing = false;   // "test this move" results; the one being watched
  // the tries grouped by the master's first move, best expected result first; inside a group the
  // best try comes first, so what plays first is what to do
  function makeGroups(b) {
    const by = new Map();
    for (const o of b.options) { const k = o.group || o.label; if (!by.has(k)) by.set(k, []); by.get(k).push(o); }
    for (const tries of by.values()) tries.sort((p, q) => net(q) - net(p));
    const top = (arr) => { const c = {}; for (const x of arr) { const k = x.split(" → ")[0]; c[k] = (c[k] || 0) + 1; } return Object.entries(c).sort((p, q) => q[1] - p[1])[0]; };
    function summarize(label, tries, b, other = false) {
      const v = tries.map(net), m = v.reduce((x, y) => x + y, 0) / v.length;
      const sd = v.length > 1 ? Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / (v.length - 1)) : null;
      const [oppTop, oppN] = other ? ["", 0] : top(tries.map((o) => o.opp_label || "")) || ["", 0];
      return { label, tries, other, share: tries.length / b.options.length, mean: m, se: sd != null ? sd / Math.sqrt(v.length) : null, oppTop, oppN };
    }
    const list = [...by.entries()].map(([label, tries]) => summarize(label, tries, b))
      .sort((p, q) => q.mean - p.mean || q.tries.length - p.tries.length);
    // moves the master picked only once go after the rest (one try is one outcome, not an average),
    // together when there are several, best first
    const many = list.filter((g) => g.tries.length > 1), once = list.filter((g) => g.tries.length === 1);
    const out = once.length > 1 ? [...many, summarize(`Other moves, once each`, once.flatMap((g) => g.tries).sort((p, q) => net(q) - net(p)), b, true)] : [...many, ...once];
    return out.map((g, n) => ({ ...g, color: GCOL[n % GCOL.length] }));
  }
  // which ghosts are drawn: the master playing your character, and the opponent (remembered)
  const ghostOn = { me: localStorage.getItem("ghostMe") !== "0", opp: localStorage.getItem("ghostOpp") !== "0" };
  function toggleGhost(who) {
    const all = who === "all", on = all ? !(ghostOn.me || ghostOn.opp) : !ghostOn[who];
    for (const k of all ? ["me", "opp"] : [who]) { ghostOn[k] = on; localStorage.setItem(k === "me" ? "ghostMe" : "ghostOpp", on ? "1" : "0"); }
    if (loop) setGhosts();
    drawGhostToggles();
  }
  function drawGhostToggles() {
    document.querySelectorAll("[data-ghost]").forEach((b) => b.classList.toggle("on", ghostOn[b.dataset.ghost]));
  }
  function setGhosts() {
    // the try as two ghosts so the players can be told apart: you (the master playing your
    // character) in your color, the opponent in theirs, each with a tag
    const o = backRow != null && back ? back.rows[backRow].tries[backEx % back.rows[backRow].tries.length]
      : testRow != null && tests[testRow] ? tests[testRow].tries[testEx % tests[testRow].tries.length]
      : branch && sel >= 0 ? groups[sel].tries[ex % groups[sel].tries.length] : null;
    send({ type: "ghosts", ghosts: !o ? [] : [
      ...(ghostOn.me ? [{ url: `${o.url}?only=${s.me.port}`, label: "@", color: ME_COL }] : []),
      ...(ghostOn.opp ? [{ url: `${o.url}?only=${s.opp.port}`, label: "@", color: OPP_COL }] : [])] });
  }
  // play the chosen line from just before the moment, on repeat
  function watch() {
    if (!branch) return;
    // (the master against a scripted option: from just before the player's hit)
    const a = Math.max(frame0, (branch.defend ? branch.defend.start : branch.frame) - 20), e = Math.min(last, branch.frame + (branch.horizon || 90));
    setGhosts();
    enter(a, e);
  }
  // the master's tries after one of the player's hits, against the opponent's scripted option
  function showPunishTries() {
    const b = branch, k = b.options.length, p = b.punish.punish;
    const row = (g, n) => {
      const on = !!loop && sel === n, o = g.tries[ex % g.tries.length], t = triesLine(g.tries);
      return `<div class="opt ${on ? "focus" : ""}" data-g="${n}">
        <div class="dot" style="background:${on ? ME_COL : "#3a4150"}"></div>
        <div><div class="lbl">${esc(g.label)}</div>
          <div class="res"><span class="share"><i style="width:${Math.round(g.share * 100)}%;background:#8b93a7"></i></span> ${g.tries.length} of ${k} tries${g.other ? `: ${esc(g.tries.map((o) => o.group || o.label).join(", "))}` : ""}</div>
          <div class="res hitline">${esc(t.text)}</div>
          ${on ? `<div class="res" style="margin-top:6px">${g.tries.length > 1 ? `<button class="btn tiny" data-step="-1">‹</button> try ${ex % g.tries.length + 1} of ${g.tries.length} <button class="btn tiny" data-step="1">›</button> · ` : ""}this try ${esc(triesLine([o]).text)}: ${esc(o.label)} · <a class="dl" href="${o.url}" download="punish_${b.defend.start}_${o.i}.slp" title="Save this try as a replay file">.slp</a></div>` : ""}
        </div>
        <div style="text-align:right"><span class="net ${t.hit ? "pos" : "zero"}">${t.dealt}%</span><div class="faint" style="font-size:11px">dealt</div></div></div>`;
    };
    $("#opts").innerHTML = `
      <div class="summary" id="punTries">What the master tried after your <b>${esc(p.name)}</b> at ${fmtTimeTenth(p.at)}, against: ${esc(defendWords(b.defend))}. ${k} tries: ${esc(triesLine(b.options).text)}. Frames count from when you could move. Best expected result first.</div>
      <div class="row2" style="display:flex;gap:6px;flex-wrap:wrap"><button class="btn tiny testbtn" id="punPractice" style="margin-top:0" title="Play from this hit yourself, against the same option">Practice it yourself</button>
        ${loop ? `<button class="btn tiny" id="stopWatch" title="Stop repeating this try and go back to the plain replay">Back to your game <kbd>Esc</kbd></button>` : ""}</div>
      ${loop ? "" : `<div class="faint" style="font-size:12.5px">Click a line to watch it over your game.</div>`}
      <div class="ghosttoggles"><span class="faint">Show</span>
        <button class="btn tiny gt me" data-ghost="me" title="Show or hide the master's ghost">Master ghost</button>
        <button class="btn tiny gt opp" data-ghost="opp" title="Show or hide the opponent's ghost">Opponent ghost</button>
        <span class="faint"><kbd>G</kbd> both</span></div>
      ${groups.map(row).join("")}`;
    $("#opts").querySelectorAll(".opt[data-g]").forEach((el) => (el.onclick = (e) => {
      if (e.target.closest("a")) return;
      const n = +el.dataset.g, st = e.target.closest("[data-step]");
      if (st) ex = (ex + +st.dataset.step + groups[n].tries.length) % groups[n].tries.length;
      else if (sel !== n) { sel = n; ex = 0; }
      watch(); showOptions();
    }));
    $("#punPractice").onclick = () => live.start(b.punish);
    const sw = $("#stopWatch"); if (sw) sw.onclick = () => { send({ type: "pause" }); release(); };
    $("#opts").querySelectorAll("[data-ghost]").forEach((bt) => (bt.onclick = () => toggleGhost(bt.dataset.ghost)));
    drawGhostToggles();
  }
  function showOptions() {
    if (branch.defend) return showPunishTries();
    const b = branch, you = b.you, k = b.options.length;
    const yv = net(you);
    // the headline: the best move the master tried more than once, if it beats what you did by more than luck
    const ranked = groups.filter((g) => !g.other && g.tries.length > 1), top = ranked[0];
    const youMove = (you.label || "").split(" → ")[0];
    const topClear = top && ranked[1] ? top.mean - ranked[1].mean > 2 * Math.hypot(top.se, ranked[1].se) : false;
    const verdict = !valued() || !top ? ""
      : top.label === youMove ? `<div class="verdict ok">You picked the master's best move here: <b>${esc(top.label)}</b>.</div>`
      : top.mean - yv >= 8 ? `<div class="verdict do">Best here: <b>${esc(top.label)}</b>, about <b>${sgn(top.mean - yv)}</b> over what you did${topClear ? "" : " (close to the next move)"}.</div>`
      : `<div class="verdict ok">Nothing the master tried clearly beats what you did (gaps under 8 are luck).</div>`;
    const row = (g, n) => {
      const gap = g.mean - yv, cls = !valued() ? (g.mean > 2 ? "pos" : g.mean < -2 ? "neg" : "zero") : gap >= 8 ? "pos" : gap <= -8 ? "neg" : "zero";
      const on = !!loop && sel === n && testRow == null && backRow == null, o = g.tries[ex % g.tries.length];
      return `<div class="opt ${on ? "focus" : ""}" data-g="${n}">
        <div class="dot" style="background:${on ? ME_COL : "#3a4150"}"></div>
        <div><div class="lbl">${esc(g.label)}${g === top && topClear && valued() ? ` <span class="best">best</span>` : ""}</div>
          <div class="res"><span class="share"><i style="width:${Math.round(g.share * 100)}%;background:#8b93a7"></i></span> ${g.tries.length} of ${k} tries${g.other ? `: ${esc(g.tries.map((o) => o.group || o.label).join(", "))}` : ""}${g.oppTop ? ` · opponent: ${esc(g.oppTop)}${g.tries.length > 1 ? ` (${g.oppN} of ${g.tries.length})` : ""}` : ""}</div>
          ${on ? `<div class="res" style="margin-top:6px">${g.tries.length > 1 ? `<button class="btn tiny" data-step="-1">‹</button> try ${ex % g.tries.length + 1} of ${g.tries.length} <button class="btn tiny" data-step="1">›</button> · ` : ""}this try <b>${sgn(net(o))}</b>: ${esc(o.label)}; opponent: ${esc(o.opp_label || "")} · <a class="dl" href="${o.url}" download="branch_${b.frame}_${o.i}.slp" title="Save as a Slippi replay">.slp</a></div>
          <button class="btn tiny testbtn" data-test="1" ${testing ? "disabled" : ""} title="Play this exact move 32 times against fresh opponents">Test this move ×32</button>
          <button class="btn tiny testbtn" data-try="1" title="Play this moment yourself, with this try as a ghost to follow">Try this yourself</button>
          <button class="btn tiny testbtn" data-practice="1" title="Play this moment over and over, with this try as a ghost to follow; each rep is checked for this move and scored">Practice this</button>` : ""}
        </div>
        <div style="text-align:right"><span class="net ${cls}">${sgn(g.mean)}</span>${g.se != null ? `<div class="faint" style="font-size:11px">±${g.se.toFixed(0)}</div>` : ""}</div></div>`;
    };
    $("#opts").innerHTML = `
      ${verdict}
      <div class="summary">What the master tried from ${fmtTimeFine(b.frame)}, best expected result first (${k} tries; the bar is how often it picked the move). ${valued()
        ? `Numbers: expected damage dealt − taken over the next 5 s after the choice (a stock = 40). Gaps under 8 are luck.`
        : `The number is damage dealt − taken over the try (a stock counts 40).`}${b.exact ? "" : " <span style='color:var(--warn)'>The simulator didn't match the replay exactly here, so treat these as approximate.</span>"}</div>
      ${loop ? `<button class="btn tiny" id="stopWatch" title="Stop repeating this try and go back to the plain replay">Back to your game <kbd>Esc</kbd></button>` : `<div class="faint" style="font-size:12.5px">Click a line to watch it over your game.</div>`}
      <div class="faint" style="font-size:12.5px;line-height:1.5"><b style="color:#4cc9f0">Blue ghost</b>: the master playing your ${esc(s.me.char_name)}. <b style="color:#f25f5c">Red ghost</b>: your opponent, ${s.opp_own_model ? "played by a model of their own play, so they react the way they do" : "played by a master model so they react"}. Solid: your real game.</div>
      <div class="ghosttoggles"><span class="faint">Show</span>
        <button class="btn tiny gt me" data-ghost="me" title="Show or hide the master's ghost">Master ghost</button>
        <button class="btn tiny gt opp" data-ghost="opp" title="Show or hide the opponent's ghost">Opponent ghost</button>
        <span class="faint"><kbd>G</kbd> both</span></div>
      <div id="tests"></div>
      <div class="opt you ${loop && sel === -1 && testRow == null && backRow == null ? "focus" : ""}" data-you="1"><div class="dot" style="background:transparent;border:2px solid #e8ebf2"></div>
        <div><div class="lbl">You: ${esc(you.label)}</div><div class="res">what you actually did · <button class="btn tiny testbtn" data-testyou="1" ${testing ? "disabled" : ""} title="Play what you did 32 times against fresh opponents">Test ×32</button></div></div><div>${`<span class="net zero">${sgn(yv)}</span>`}</div></div>
      ${groups.map(row).join("")}
      
      <div class="back" id="back"></div>`;
    $("#opts").querySelectorAll(".opt[data-g]").forEach((el) => (el.onclick = (e) => {
      if (e.target.closest("a")) return;
      const n = +el.dataset.g;
      if (e.target.closest("[data-test]")) { const gp = groups[n], o = gp.tries[ex % gp.tries.length]; runTest({ job: b.id, try: o.i }, o.group || gp.label, `${b.id}:${o.i}`); return; }
      if (e.target.closest("[data-try]")) { const gp = groups[n], o = gp.tries[ex % gp.tries.length]; tryIt({ frame: b.frame, ghost: o.url, follow: { job: b.id, try: o.i }, label: gp.label, master: gp.mean }); return; }
      if (e.target.closest("[data-practice]")) {
        // practice the move this try starts with; "other moves, once each" is one try, not an average to compare with
        const gp = groups[n], o = gp.tries[ex % gp.tries.length], target = o.group || gp.label;
        tryIt({ frame: b.frame, ghost: o.url, follow: { job: b.id, try: o.i }, label: gp.other ? o.label : gp.label, target,
                master: gp.other ? null : gp.mean, masterSe: gp.other ? null : gp.se, practice: true });
        return;
      }
      const st = e.target.closest("[data-step]");
      if (st) { ex = (ex + +st.dataset.step + groups[n].tries.length) % groups[n].tries.length; }
      else if (sel !== n) { sel = n; ex = 0; }
      backRow = null; testRow = null; watch(); showOptions();
    }));
    $("#opts .opt.you").onclick = (e) => {
      if (e.target.closest("[data-testyou]")) { runTest({ you: true }, `You: ${you.label.split(" → ")[0]}`, "you"); return; }
      sel = -1; backRow = null; testRow = null; watch(); showOptions();
    };
    const sw = $("#stopWatch"); if (sw) sw.onclick = () => { send({ type: "pause" }); release(); };
    $("#opts").querySelectorAll("[data-ghost]").forEach((b) => (b.onclick = () => toggleGhost(b.dataset.ghost)));
    drawGhostToggles();
    drawTests();
    drawBack();
  }

  // ── Try it yourself (makeLive, below) ──
  const live = makeLive({
    id, s, send, iframe, panel: () => $("#opts"), cur: () => cur,
    busy: (b) => { $("#tryIt").disabled = b || simOff; $("#ask").disabled = b || simOff; if (b) release(); },
    youScore: (a) => (branch?.frame === a.frame && !branch.defend && valued() ? net(branch.you) : null),
    master: (a, defend) => ask(null, { args: a, defend }),
    watch: (st) => enter(Math.max(frame0, st.moment - 20), Math.min(last, st.end)),
    back: (a) => {
      if (!alive) return;
      release();
      send({ type: "speed", fps: speed });   // live play ran the viewer at full speed
      // (the page is at that frame from now, not when the viewer has the game back: the side panel
      // doesn't shift a moment after it's drawn)
      cur = a?.frame ?? cur; running = false; echo.sent(cur);
      send({ type: "load", url: replayUrl, name: s.file, frame: cur });
      tick();
      if (branch) showOptions();
      else $("#opts").innerHTML = `<div class="dim" style="padding:6px 4px">Pause on a moment, or pick one from Biggest swings below, then ask what a master would do, or try it yourself.</div>`;
    },
  });
  const tryIt = (args) => {
    if (!args) { const p = nearestPoint(cur); args = { frame: p && cur - p.frame < p.wait + 30 ? p.frame : cur }; }
    live.start(args);
  };
  $("#tryIt").onclick = () => tryIt();

  // Test one move against many opponents: your side presses exactly that move, the opponent is
  // fresh each time. Ranked by expected return; "best" only when it beats the next by more than luck.
  async function runTest(body, label, key) {
    if (testing) return;
    testing = true; showOptions();
    const msg = $("#tests");
    try {
      const job = await api("/api/test", { game: id, frame: branch.frame, k: 32, label, ...body });
      if (!alive) { cancelJob(job.id); return; }
      const left = timer();
      const j = await waitJob(job, (j) => {
        if ($("#testProg")) $("#testProg").innerHTML = `<div class="testing">Testing <b>${esc(label)}</b> against 32 opponents… ${Math.round((j.progress || 0) * 100)}%${left(j.progress)}</div>`;
      });
      if (!alive) return;
      if (j && branch?.frame === j.frame) {   // (asked about another moment meanwhile: the result has no list to go in)
        // the same move from another try gets a number so the two can be told apart
        const same = tests.filter((t) => t.key !== key && t.base === label).length;
        j.tries.sort((p, q) => q.expected - p.expected);     // the best try plays first
      tests = tests.filter((t) => t.key !== key).concat([{ ...j, key, base: label, label: same ? `${label} (${same + 1})` : label }]);
        tests.sort((p, q) => q.mean - p.mean);
        testRow = tests.findIndex((t) => t.key === key); testEx = 0; backRow = null;
      }
    } catch (e) { if (!alive) return; toast(e.message, 5000); }
    testing = false;
    // let go of the moment meanwhile (or trying it yourself): list the result, don't pull the playhead back
    if (!loop || live.open()) testRow = null;
    if (live.open()) return;        // Try it yourself has the panel: back() lists the result
    if (testRow != null) watch();
    showOptions();
    if (testRow != null) $("#tests")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  function drawTests() {
    const el = $("#tests");
    if (!el) return;
    const prog = testing ? `<div id="testProg"><div class="testing">Testing against 32 opponents…</div></div>` : "";
    if (!tests.length) { el.innerHTML = prog; return; }
    const lo = Math.min(...tests.map((t) => t.p10)), hi = Math.max(...tests.map((t) => t.p90));
    const X = (v) => (hi > lo ? ((v - lo) / (hi - lo)) * 100 : 50);
    const [a, b2] = tests;
    const clear = b2 && a.mean - b2.mean > 2 * Math.hypot(a.se, b2.se);
    el.innerHTML = `${prog}<h3 style="margin:4px 0 6px">Tested moves</h3>
      <div class="faint" style="font-size:12px;margin-bottom:6px">Each move played 32 times against fresh opponents (different reactions and DI). Number: average expected return ± uncertainty. Bar: the middle 80% of outcomes.${tests.length > 1 ? (clear ? "" : " The top two are within luck of each other: too close to call.") : " Test another move to compare."}</div>
      ${tests.map((t, n) => `<div class="opt ${testRow === n ? "focus" : ""}" data-t="${n}"><div class="dot" style="background:${testRow === n ? ME_COL : "#3a4150"}"></div>
        <div><div class="lbl">${esc(t.label)}${n === 0 && clear ? ` <span class="best">best</span>` : ""}</div>
          <div class="range"><i style="left:${X(t.p10)}%;width:${Math.max(1, X(t.p90) - X(t.p10))}%"></i><b style="left:${X(t.mean)}%"></b></div>
          <div class="res">from ${sgn(t.p10)} to ${sgn(t.p90)} · if the opponent: ${t.responses.slice(0, 3).map((r) => `${esc(r[0])} (${r[1]}×) ${sgn(r[2])}`).join(", ")}${t.same != null && t.same < t.tries.length ? `<br><span style="color:var(--warn)">The move came out in ${t.same} of ${t.tries.length} tries; the opponent's actions changed the rest.</span>` : ""}</div>
          ${testRow === n ? (() => { const o = t.tries[testEx % t.tries.length]; return `<div class="res" style="margin-top:6px"><button class="btn tiny" data-tstep="-1">‹</button> try ${testEx % t.tries.length + 1} of ${t.tries.length} <button class="btn tiny" data-tstep="1">›</button> · ${sgn(o.expected)} · you: ${esc(o.label)}; opponent: ${esc(o.opp_label)} · <a class="dl" href="${o.url}" download="test_${t.frame}_${o.i}.slp">.slp</a></div>
          <button class="btn tiny testbtn" data-ttry="1" title="Play this moment yourself, with this try as a ghost to follow">Try this yourself</button>`; })() : ""}
        </div>
        <div style="text-align:right"><span class="net ${n === 0 && clear ? "pos" : "zero"}">${sgn(t.mean)}</span><div class="faint" style="font-size:11px">±${t.se < 1 ? t.se.toFixed(1) : t.se.toFixed(0)}</div></div></div>`).join("")}`;
    el.querySelectorAll(".opt[data-t]").forEach((row) => (row.onclick = (e) => {
      if (e.target.closest("a")) return;
      const n = +row.dataset.t, st = e.target.closest("[data-tstep]");
      if (e.target.closest("[data-ttry]")) { const t = tests[n], o = t.tries[testEx % t.tries.length]; tryIt({ frame: t.frame, ghost: o.url, label: t.label, master: t.mean }); return; }
      if (st) { const L = tests[n].tries.length; testEx = (testEx + +st.dataset.tstep + L) % L; }
      else { testRow = testRow === n ? null : n; testEx = 0; backRow = null; }
      watch(); showOptions();
    }));
  }

  // Could the spot have been avoided? The master from your earlier decisions, scored at the same end point.
  function drawBack() {
    const el = $("#back");
    if (!el) return;
    if (!branch?.valued) { el.innerHTML = ""; return; }
    if (!back) {
      el.innerHTML = `<button class="btn" id="goBack" style="width:100%" ${goingBack.has(branch.frame) ? "disabled" : ""}>${goingBack.has(branch.frame) ? "Playing out the earlier moments…" : "Could you have avoided this spot?"}</button>
        <div class="hint" style="margin-top:6px">Plays the master from your decisions in the 3 seconds before this, and scores every line at the same moment.</div>`;
      $("#goBack").onclick = goBack;
      return;
    }
    const sgn = (v) => { const r = Math.round(v); return r > 0 ? `+${r}` : `${r === 0 ? 0 : r}`; };
    el.innerHTML = `<h3 style="margin:14px 0 6px">Before this moment</h3>
      <div class="hint" style="margin:0 0 8px">Each line is scored at ${fmtTimeFine(back.end)}: damage dealt − taken from that decision on, plus the expected next 5 seconds. Gaps under 8 are within luck.</div>
      ${back.rows.map((r, n) => {
        const gap = r.master - r.you, cls = gap >= 8 ? "pos" : gap <= -8 ? "neg" : "zero";
        return `<div class="opt ${backRow === n ? "focus" : ""}" data-b="${n}"><div></div>
          <div><div class="lbl">${((back.frame - r.frame) / 60).toFixed(1)} s earlier · you: ${esc(r.did)}</div>
          <div class="res">Master's tries ${sgn(r.master)} (±${r.se.toFixed(0)}), yours ${sgn(r.you)}. ${r.same} of ${r.n} tries were in this same spot.${r.exact ? "" : " <span style='color:var(--warn)'>Approximate.</span>"}</div>
          ${backRow === n ? (() => { const o = r.tries[backEx % r.tries.length]; return `<div class="res" style="margin-top:6px"><button class="btn tiny" data-bstep="-1">‹</button> try ${backEx % r.tries.length + 1} of ${r.tries.length} <button class="btn tiny" data-bstep="1">›</button> · master: ${esc(o.label)}; opponent: ${esc(o.opp_label || "")} · <a class="dl" href="${o.url}" download="earlier_${r.frame}_${o.i}.slp">.slp</a></div>`; })() : ""}</div>
          <div style="text-align:right"><span class="net ${cls}">${sgn(gap)}</span></div></div>`;
      }).join("")}`;
    el.querySelectorAll(".opt[data-b]").forEach((row) => (row.onclick = (e) => {
      if (e.target.closest("a")) return;
      const n = +row.dataset.b, st = e.target.closest("[data-bstep]");
      if (st) { const L = back.rows[n].tries.length; backEx = (backEx + +st.dataset.bstep + L) % L; }
      else { backRow = backRow === n ? null : n; backEx = 0; testRow = null; }
      const r = back.rows[n];
      if (backRow != null) { setGhosts(); enter(Math.max(frame0, r.frame - 30), Math.min(last, back.end + 30)); }
      else watch();
      showOptions();
    }));
  }
  const goingBack = new Set();     // the moments whose earlier decisions are being played out
  async function goBack() {
    const at = branch.frame;
    if (goingBack.has(at)) return;
    goingBack.add(at);
    const here = () => alive && branch?.frame === at;     // still looking at the moment this was asked for
    const btn = $("#goBack"); btn.disabled = true; btn.textContent = "Starting…";
    try {
      const job = await api("/api/earlier", { game: id, frame: at, k: 8 });
      if (!alive) { cancelJob(job.id); goingBack.delete(at); return; }
      const left = timer();
      const j = await waitJob(job, (j) => {
        if (here() && $("#goBack")) $("#goBack").textContent = j.state === "queued" ? "Waiting for the simulator…" : `Playing out the earlier moments… ${Math.round((j.progress || 0) * 100)}%${left(j.progress)}`;
      }, 400);
      goingBack.delete(at);
      if (!j) { if (here()) drawBack(); return; }
      if (!here()) return;
      for (const r of j.rows) r.tries.sort((p, q) => q.expected - p.expected);   // the best try plays first
      back = j; backRow = null; drawBack();
    } catch (e) { goingBack.delete(at); if (alive) { toast(e.message, 5000); if (here()) drawBack(); } }
  }

  // ── Punishes: the player's conversions, and practice from one of their hits (makeLive, punish) ──
  let tab = localStorage.getItem("gameTab") === "rev" ? "rev" : "pun";
  function showTab(t) {
    tab = t; localStorage.setItem("gameTab", t);
    $("#punSec").hidden = t !== "pun"; $("#revSec").hidden = t !== "rev";
    document.querySelectorAll("#listSec [data-tab]").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
  }
  document.querySelectorAll("#listSec [data-tab]").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
  showTab(punishAt != null ? "pun" : tab);
  let pun = null, punShow = "all", punOpen = null, punMove = null;   // the conversions; the filter; the open row (its start_frame) and chosen move (its script_start)
  const lead = (f) => Math.max(frame0, f - 60);      // a row opens a second before its first hit
  function drawPun() {
    const el = $("#punList");
    if (!el || !pun) return;
    $("#punFilter").innerHTML = [["all", "All"], ["drops", "Not a kill"], ["opp", "Theirs"]].map(([k, n]) =>
      `<button class="chip ${k === punShow ? "on" : ""}" data-pf="${k}">${n} <span class="faint">${punishRows(pun, k).length}</span></button>`).join("");
    $("#punFilter").querySelectorAll("[data-pf]").forEach((b) => (b.onclick = () => { punShow = b.dataset.pf; drawPun(); }));
    const mine = punShow !== "opp";
    el.innerHTML = punishRows(pun, punShow).map((cv) => {
      const open = punOpen === cv.start_frame, free = punishFree(cv);
      const moves = !open ? "" : `<div class="punmoves">${cv.moves.map((m) => {
        const on = m.script_start === punMove;
        return `<div class="punmove ${on ? "on" : ""}" data-m="${m.script_start}">
          <div><b>${esc(m.name)}</b> <span class="faint">at ${Math.round(m.victim_pct)}% · +${Math.round(m.damage)}%${m.floor ? ` · then ${esc(m.floor)}${m.floor_dir ? ` ${esc(m.floor_dir)}` : ""}${m.getup ? `, ${esc(m.getup)}${m.getup_dir ? ` ${esc(m.getup_dir)}` : ""}` : ""}` : ""}</span></div>
          ${on && mine ? `<div class="row2"><button class="btn tiny testbtn" data-prac="1" ${simOff ? "disabled" : ""} title="Play from this hit again, with the opponent taking the DI and the floor option you choose">Practice from this hit</button><button class="btn tiny" data-link="1" title="Copy a link that opens this hit for practice">Copy link</button></div>` : ""}
          ${m.next_true === false ? `<div class="gap">${mine ? "they" : "you"} could act${m.next_gap > 0 ? ` ${m.next_gap} frame${m.next_gap === 1 ? "" : "s"}` : ""} before the next hit</div>` : ""}</div>`;
      }).join("") || `<div class="faint">No hit landed.</div>`}</div>`;
      return `<div class="pun ${cv.did_kill ? "killed" : "dropped"} ${open ? "open" : ""}" data-s="${cv.start_frame}">
        <button class="punrow"><span class="mono">${fmtTimeTenth(cv.start_frame)}</span><span class="lbl">${esc(punishText(cv))}</span><span class="dmg">${Math.round(cv.damage)}%</span>
          <span class="sub">${Math.round(cv.start_pct)}% → ${Math.round(cv.end_pct)}% · <b class="end">${esc(punishEnded(cv))}</b>${free ? ` · ${free}` : ""}</span></button>${moves}</div>`;
    }).join("") || `<div class="dim">${punShow === "drops" ? "Every punish in this game was a kill." : "None in this game."}</div>`;
    el.querySelectorAll(".pun").forEach((row) => {
      const cv = pun.find((x) => x.start_frame === +row.dataset.s && (x.by === "me") === mine);
      row.querySelector(".punrow").onclick = () => {
        if (punOpen === cv.start_frame) { punOpen = punMove = null; drawPun(); return; }
        punOpen = cv.start_frame; punMove = cv.moves.length ? cv.moves[cv.moves.length - 1].script_start : null;
        leave(); send({ type: "pause" }); seek(lead(cv.start_frame));
        drawPun();
        $("#punList .pun.open")?.scrollIntoView({ block: "nearest" });
      };
      row.querySelectorAll(".punmove").forEach((mr) => (mr.onclick = (e) => {
        const m = cv.moves.find((x) => x.script_start === +mr.dataset.m);
        if (e.target.closest("[data-prac]")) return practicePunish(cv, m);
        if (e.target.closest("[data-link]")) { const url = `${location.origin}${location.pathname}#/game/${id}?punish=${m.script_start}`; navigator.clipboard?.writeText(url).then(() => toast("Link copied"), () => toast(url, 8000)); return; }
        punMove = m.script_start;
        leave(); send({ type: "pause" }); seek(Math.max(frame0, m.frame - 30));
        drawPun();
      }));
    });
  }
  const practicePunish = (cv, m) => live.start({ punish: { start: m.script_start, name: m.name, dx: m.dx, at: m.frame, pct: m.victim_pct }, frame: lead(cv.start_frame), refused: {} });
  // a link's hit: its row opened, the viewer a second before it, and the practice panel up
  function openPunish(start) {
    const hit = findPunish(pun, start);
    if (!hit) return toast("That hit isn't in this game's punishes.", 5000);
    punShow = hit.conv.by === "me" ? "all" : "opp"; punOpen = hit.conv.start_frame; punMove = start;
    showTab("pun"); seek(lead(hit.conv.start_frame)); drawPun();
    $("#punList .pun.open")?.scrollIntoView({ block: "nearest" });
    if (hit.conv.by === "me" && !simOff) practicePunish(hit.conv, hit.move);
  }
  api(`/api/punishes/${id}`).then((r) => {
    if (!alive) return;
    pun = r.conversions; drawPun();
    if (punishAt != null) openPunish(punishAt);
  }, (e) => { if (alive) { $("#punFilter").innerHTML = ""; $("#punList").innerHTML = `<div class="dim">${esc(e.message)}</div>`; } });

  async function loadReview() {
    $("#revState").textContent = "Reviewing the game…";
    try {
      let j = await api("/api/review", { game: id }); const left = timer();
      while (j.state && j.state !== "done" && j.state !== "error") {
        await new Promise((r) => setTimeout(r, 500)); if (!alive) return; j = await api(`/api/job/${j.id}`);
        if (alive && j.progress > 0) $("#revState").textContent = `Reviewing the game… ${Math.round(j.progress * 100)}%${left(j.progress)}`;
      }
      if (j.state === "error") throw new Error(j.error);
      if (!alive) return;
      review = j;
      const ev = j.eval, half = Math.max(1, Math.round(15 / Math.max(1, (ev[1]?.[0] ?? 2) - ev[0][0])));
      review.eval = ev.map(([f], i) => { let sum = 0, n = 0; for (let k = Math.max(0, i - half); k <= Math.min(ev.length - 1, i + half); k++) { sum += ev[k][1]; n++; } return [f, sum / n]; });
      $("#legend").innerHTML = `<span><i style="background:rgba(87,214,141,.6);height:8px"></i>Going your way</span><span><i style="background:rgba(242,95,92,.6);height:8px"></i>Going their way</span><span><i style="background:#f25f5c;width:7px;height:7px;border-radius:50%"></i>Costly decision</span><span><i style="background:#57d68d;width:7px;height:7px;border-radius:50%"></i>Great decision</span>`;
      drawList();
      drawTl(); tick();
      // master tries run in the background at each flagged moment; show them as they land
      while (alive && review && Object.values(review.compare || {}).some((c) => c.state !== "done" && c.state !== "error")) {
        await new Promise((r) => setTimeout(r, 1500));
        const k = await api(`/api/job/${review.id}`).catch(() => null) || await api("/api/review", { game: id }).catch(() => null);
        if (!k || !review || !alive) break;
        review.compare = k.compare; drawList();
      }
    } catch (e) {
      if (!alive) return;
      const m = $("#revState"); if (m) m.textContent = "";
      const none = /No review model/.test(e.message), w = $("#revWait");
      if (w) w.textContent = none ? "This character has no review model yet." : "The review didn't finish.";
      if (!none) toast(e.message, 4000);
    }
  }
  loadReview();
  function drawList() {
    const tagged = review.points.filter((p) => p.tag).sort((a, b) => a.frame - b.frame);
    if (!tagged.length) { $("#revList").innerHTML = `<div class="dim">No big swings in this game.</div>`; return; }
    const pending = Object.values(review.compare || {}).filter((c) => c.state !== "done" && c.state !== "error").length;
    $("#revHead").innerHTML = `<span class="faint" style="text-transform:none;letter-spacing:0;font-weight:400">${pending ? `Comparing with the master… ${tagged.length - pending}/${tagged.length}` : "You vs the master (gaps under 8 are within luck)"}</span>`;
    $("#revList").innerHTML = tagged.map((p) => {
      const c = review.compare?.[String(p.frame)];
      const vs = c?.state === "done" && c.model != null && c.you != null ? c.you - c.model : null;
      const right = vs == null
        ? `<span class="c ${p.tag}" title="How much your expected score moved">${p.cost > 0 ? "+" : ""}${p.cost.toFixed(0)}</span>`
        : `<span class="c ${vs <= -8 ? "costly" : vs >= 8 ? "great" : ""}" title="Your choice minus the master's average, in expected score">${vs > 0 ? "+" : ""}${vs.toFixed(0)}</span>`;
      const sub = vs != null && vs <= -8 && c.best ? `<span class="faint sub">master: ${esc(c.best)}</span>` : "";
      return `<button class="rev ${p.tag}" data-f="${p.frame}"><span class="mono">${fmtTimeTenth(p.frame)}</span><span class="lbl">${esc(p.did)}${sub}</span>${right}</button>`;
    }).join("");
    $("#revList").querySelectorAll(".rev").forEach((b) => (b.onclick = () => { leave(); send({ type: "pause" }); seek(+b.dataset.f); if (!simOff) ask(+b.dataset.f); }));
  }

  const onKey = (e) => {
    if (e.target.closest("input,select,textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (live.on()) return;
    if (e.key === "Escape" && live.open()) { e.preventDefault(); live.end(false); return; }
    if ((e.key === "t" || e.key === "T") && !$("#tryIt").disabled) { e.preventDefault(); tryIt(); return; }
    if ((e.key === "r" || e.key === "R") && live.again()) { e.preventDefault(); return; }
    if (e.code === "Space") { e.preventDefault(); send({ type: "toggle" }); }
    else if (e.key === "Escape" && loop) { e.preventDefault(); send({ type: "pause" }); release(); }
    else if ((e.key === "g" || e.key === "G") && branch) { e.preventDefault(); toggleGhost("all"); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(e.shiftKey ? -10 : -1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(e.shiftKey ? 10 : 1); }
    else if (e.key === "]") jumpDp(1);
    else if (e.key === "[") jumpDp(-1);
    else if (e.key === "m" || e.key === "M") !$("#ask").disabled && ask();
  };
  window.addEventListener("keydown", onKey);
  cleanup = () => { alive = false; echo.stop(); live.end(true); window.removeEventListener("message", onMsg); window.removeEventListener("keydown", onKey); ro.disconnect(); };
  tick();
}

// ── Try it yourself / Practice: play a moment live against the bot (server: live.py, on the CPU) ──
// c: {id, s, send, iframe, panel(), cur(), busy(on), youScore(args), watch(status), back(args),
// master?(args, defend): the master's tries against a punish practice option (closes this panel)}.
// args: {frame, ghost?, follow?, label?, master?, masterSe?, practice?, target?} for a moment of the
// game, or {lab: {at, place, states}}. practice: reps on a loop (each rep resets to the moment by
// itself), each checked for the master's first move (`target`, as the tries are grouped) and scored.
// Or {punish: {start, name, dx, at, pct}, frame, refused: {}}: one of the player's hits again (start:
// its script_start), with the opponent taking the DI and floor option chosen in the panel.
const PAD = new PadReader();   // one for the page: a connected GameCube adapter stays connected across views
const REP_LEAD = 20;     // frames of the real game before the moment on practice reps after the first (the first: 60)
const REP_PAUSE = 2000;  // ms a rep's result stays up before the next rep starts
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// The attempts this page has on the server that haven't ended. One left there (ready to start, or being
// played) keeps the server's other work waiting, so they're stopped when the page is closed or reloaded.
const liveOpen = new Set();
window.addEventListener("pagehide", () => { for (const id of liveOpen) fetch(`/api/live/${id}/stop`, { method: "POST", keepalive: true }).catch(() => {}); });
const sgn0 = (v) => { const x = Math.round(v); return x > 0 ? `+${x}` : `${x === 0 ? 0 : x}`; };
// punish practice: what the opponent does, as last chosen (kept between visits)
const PUNISH = punishChoice((() => { try { return JSON.parse(localStorage.getItem("punishChoice")); } catch { return null; } })());
let liveMax = null;      // the last attempt's top speed (the server measures it as an attempt gets ready)
function makeLive(c) {
  let on = false, sess = null, src = null, onLoaded = null, again = null, args = null, speed = 1, want = 1, playing = null;   // want: the speed the player picked; speed: what this attempt runs at
  let reps = null, paused = false, skip = false, you = null;   // practice: the reps so far, the between-reps pause
  let onFailed = null;     // the viewer couldn't load what onLoaded waits for
  const pad = PAD;
  const panel = (html) => { c.panel().innerHTML = `<div class="live">${html}</div>`; };
  const q = (sel) => c.panel().querySelector(sel);
  const controllerLine = () => `<div class="ctl"><span class="dot2"></span>Controller: <b class="ctlName">${esc(pad.source())}</b>
      ${canReadAdapter() && !pad.adapter ? `<button class="btn tiny gcAdapter">Use a GameCube adapter</button>` : ""}</div>
      ${canReadAdapter() ? "" : `<div class="faint noAdapter">${NO_ADAPTER}</div>`}
      <div class="faint keys" ${pad.source() === "keyboard" ? "" : "hidden"}>${KEYS.map(([k, v]) => `<span><kbd>${k}</kbd> ${v}</span>`).join("")}</div>`;
  // the controller's name follows what's being read (a gamepad shows up at its first button press)
  const showController = () => {
    const nm = q(".ctlName"), name = pad.source();
    if (!nm || nm.textContent === name) return;
    nm.textContent = name;
    const k = q(".keys"); if (k) k.hidden = name !== "keyboard";
    if (pad.adapter) q(".gcAdapter")?.remove();
  };
  const wireController = () => {
    const b = q(".gcAdapter");
    if (b) b.onclick = async () => { try { await pad.connectAdapter(); toast("GameCube adapter connected"); b.remove(); } catch (e) { if (e?.name !== "NotFoundError") toast(e.message || String(e), 6000); } };
  };
  const ghosts = () => (args.ghost ? [{ url: `${args.ghost}?only=${c.s.me.port}`, label: "@", color: ME_COL }] : []);
  const title = () => (args.punish ? `Practice: ${esc(args.punish.name)} at ${fmtTimeTenth(args.punish.at)}` : args.practice ? `Practice: ${esc(args.target)}` : "Try it yourself");
  const stopSession = (id) => { liveOpen.delete(id); return fetch(`/api/live/${id}/stop`, { method: "POST" }).catch(() => {}); };
  const speedButtons = (j) => {
    const speeds = liveSpeeds(j.max_speed ?? 1, args.practice);
    speed = pickSpeed(speeds, want);
    return `<div class="speeds"><span class="faint">Speed</span>${speeds.map(([v, n]) => `<button class="btn tiny ${v === speed ? "on" : ""}" data-sp="${v}">${n}</button>`).join("")}</div>`;
  };
  const wireSpeeds = () => c.panel().querySelectorAll("[data-sp]").forEach((b) => (b.onclick = () => {
    speed = want = +b.dataset.sp; c.panel().querySelectorAll("[data-sp]").forEach((x) => x.classList.toggle("on", x === b));
  }));
  // keys while this has the page: Esc stops; between practice reps, Space pauses and Enter goes on
  const onKey = (e) => {
    if (!on || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); stop(); }
    else if (reps && !playing && e.type === "keydown" && (e.code === "Space" || e.key === "Enter") && q(".repPause")) {
      e.preventDefault(); e.stopImmediatePropagation();
      if (e.code === "Space") setPaused(!paused); else skip = true;
    }
  };

  // a session at this moment, ready to start (null: ended meanwhile)
  async function prepare(lead, stale, body = null) {
    const a = args;
    let j = await api("/api/live", body || (a.lab ? { game: c.id, lab: a.lab } : { game: c.id, frame: a.frame, lead, follow: a.follow }));
    liveOpen.add(j.id);
    while (j.state === "preparing" && !stale()) { await sleep(150); j = await api(`/api/live/${j.id}`); }
    if (stale()) { stopSession(j.id); return null; }    // ended meanwhile: end() didn't know this session
    if (j.state !== "ready") liveOpen.delete(j.id);
    if (j.state === "error") throw new Error(j.error);
    if (j.state !== "ready") throw new Error("That attempt was stopped (another one was started). Start it again.");
    liveMax = j.max_speed ?? liveMax;
    return j;
  }
  // Start: the button, Enter (even a quick tap), or Start on the controller
  const waitStart = (stale, wire = () => {}) => new Promise((res) => {
    const enter = (e) => { if (e.key === "Enter") { e.preventDefault(); done(); } };
    const done = () => { window.removeEventListener("keydown", enter, true); res(); };
    window.addEventListener("keydown", enter, true);
    wire(done);
    const wait = () => { if (!on || stale()) return done(); showController(); if (pad.read().buttons.includes("start")) done(); else requestAnimationFrame(wait); };
    requestAnimationFrame(wait);
  });

  let gen = 0;     // bumped by end()/stop(): a start() still waiting on the server sees it and stops
  async function start(a, go = false) {
    if (on) return;
    const mine = ++gen, stale = () => mine !== gen;
    args = a; again = null; reps = a.practice ? [] : null; paused = false;
    you = a.lab || a.punish ? null : c.youScore(a);
    c.send({ type: "pause" });
    on = true; pad.start(); pad.resumeAdapter(); c.busy(true);
    window.addEventListener("keydown", onKey, true);
    if (a.punish) return punish(a, stale, go);
    panel(`<h3>${title()}</h3><div class="dim">Getting the moment ready…</div>${controllerLine()}
      <div class="row2"><button class="btn liveCancel">Cancel <kbd>Esc</kbd></button></div>`);
    q(".liveCancel").onclick = () => end(true);
    wireController();
    try {
      const j = await prepare(60, stale);
      if (!j) return;
      sess = j;
      const follow = a.ghost ? ` The <b style="color:${ME_COL}">blue ghost</b> is the master's try (${esc(a.label)}) to follow.` : "";
      panel(`<h3>${title()}</h3>
        <div class="lead2">${a.lab ? "Your setup, played live: you control your character from the first frame."
          : a.practice ? `Play the moment again and again: each rep starts a moment before <b>${fmtTimeFine(j.moment)}</b> (1 second the first time, a third of a second after), and when it ends the next one starts by itself.${follow} Each rep is checked for the master's first move, <b>${esc(a.target)}</b>, and scored like the tries.`
          : `You take over at <b>${fmtTimeFine(j.moment)}</b>, after 1 second of what really happened, to get ready.${follow}`}</div>
        <div class="faint">Your opponent: a model of a master ${esc(c.s.opp.char_name)}${j.bot_kind === "S RL" ? "" : `, running on this computer's processor${j.max_speed < 1 ? `: the game runs at up to ${Math.round(j.max_speed * 100)}% speed until this character's faster model is trained` : ""}`}.</div>
        ${controllerLine()}
        ${speedButtons(j)}
        <button class="btn primary big liveGo">Start <kbd style="color:#06222c;border-color:#0a5b73">Enter</kbd></button>
        <button class="btn liveCancel">Cancel <kbd>Esc</kbd></button>`);
      wireController(); wireSpeeds();
      q(".liveCancel").onclick = () => end(true);
      await waitStart(stale, (done) => { q(".liveGo").onclick = done; });
      if (!on || stale()) return;
      if (a.practice) await practice(j, stale);
      else { const st = await play(j); if (st && !stale()) result(st); }
    } catch (e) { if (stale()) return; toast(e.message || String(e), 6000); end(true); }
  }

  // ── punish practice ──
  // the choices (what the opponent does), then Start; `go`: straight to a rep with the choices as they are (Again)
  async function punish(a, stale, go) {
    let note = "";
    try {
      for (;;) {
        if (!go) {
          await waitStart(stale, (done) => {
            const p = a.punish, away = ["left", "right"].find((v) => sideNote(v, p.dx) === "away from you");
            const group = (k, list) => `<div class="choice" data-k="${k}">${list.map(([v, n]) => `<button class="btn tiny ${PUNISH[k] === v ? "on" : ""}" data-v="${v}">${n}</button>`).join("")}</div>`;
            const draw = () => {
              panel(`<h3>${title()}</h3>
                <div class="lead2">Your <b>${esc(p.name)}</b> on them at ${Math.round(p.pct)}%, again. The hit plays as it happened, then it's your turn. Choose what they do.${away ? ` <span class="punSide">${away === "right" ? "Right" : "Left"} is away from you.</span>` : ""}</div>
                ${note ? `<div class="warnline punNote" style="margin:0">${esc(note)}</div>` : ""}
                <div class="chlabel">Their DI</div>${group("di", DI_CHOICES)}
                <div class="chlabel">On the floor</div>${group("floor", FLOOR_CHOICES)}
                ${PUNISH.floor === "miss" ? `<div class="chlabel">Then they get up</div>${group("getup", GETUP_CHOICES)}` : ""}
                ${PUNISH.floor === "surprise" ? `<div class="faint">One of the four floor options, picked at random each rep. You're told which when the rep ends.</div>` : ""}
                ${controllerLine()}
                ${liveMax != null ? speedButtons({ max_speed: liveMax }) : ""}
                <button class="btn primary big liveGo">Start <kbd style="color:#06222c;border-color:#0a5b73">Enter</kbd></button>
                <div class="row2"><button class="btn liveMaster" ${PUNISH.floor === "surprise" ? `disabled title="Choose one floor option to see the master against it"` : `title="The master plays from this hit 16 times against the option chosen above"`}>See what the master does</button>
                <button class="btn liveCancel">Cancel <kbd>Esc</kbd></button></div>`);
              wireController(); wireSpeeds();
              q(".liveCancel").onclick = () => end(true);
              q(".liveGo").onclick = done;
              q(".liveMaster").onclick = async (e) => {
                e.currentTarget.disabled = true;
                // (a refusal comes back here, with this panel still up; otherwise the tries take the panel)
                try { await c.master(a, defendBody(p.start, PUNISH)); }
                catch (err) { if (stale() || !on) return; if (err.status === 400) { note = err.message; draw(); } else { toast(err.message || String(err), 6000); draw(); } }
              };
              c.panel().querySelectorAll(".choice [data-v]").forEach((b) => (b.onclick = () => {
                PUNISH[b.parentElement.dataset.k] = b.dataset.v; note = "";
                localStorage.setItem("punishChoice", JSON.stringify(PUNISH));
                draw();
              }));
            };
            draw();
          });
          if (!on || stale()) return;
        }
        go = false; note = "";
        panel(`<h3>${title()}</h3><div class="dim">Getting the hit ready…</div>${controllerLine()}
          <div class="row2"><button class="btn liveCancel">Cancel <kbd>Esc</kbd></button></div>`);
        q(".liveCancel").onclick = () => end(true);
        wireController();
        // what this rep's opponent does. Surprise me: a floor option at random; one the server says
        // can't happen at this hit is not tried again, and with none left the bot decides
        const ch = { ...PUNISH }, bad = (a.refused[ch.di] ||= []);
        const ask = (pick) => prepare(60, stale, { game: c.id, frame: a.frame, defend: defendBody(a.punish.start, ch, pick) });
        let j = null, pick = null;
        try {
          if (ch.floor !== "surprise") j = await ask(null);
          else for (pick of [...surpriseOrder(bad), null]) {
            try { j = await ask(pick); break; } catch (e) { if (e.status !== 400 || pick == null || stale()) throw e; bad.push(pick); }
          }
        } catch (e) {
          if (stale()) return;
          if (e.status !== 400) throw e;
          if (SURPRISE.includes(ch.floor) && !bad.includes(ch.floor)) bad.push(ch.floor);
          note = e.message;       // the server's sentence: this can't happen at this hit. Back to the choices.
          continue;
        }
        if (!j || stale()) return;
        a.choice = ch; a.pick = pick;
        const st = await play(j);
        if (st && !stale()) punishResult(st);
        return;
      }
    } catch (e) { if (stale()) return; toast(e.message || String(e), 6000); end(true); }
  }
  function punishResult(st) {
    letGo();
    const a = args, o = punishOutcome(st.result, st.defend, a.choice, a.pick);
    panel(`<h3>${title()}</h3>
      <div class="repnow ${o.hit ? "hit" : ""} punHead">${esc(o.head)}</div>
      <div class="punDealt">${esc(o.dealt)}</div>
      <div class="faint punThey">${o.they.map(esc).join(" ")}</div>
      ${speedButtons(st)}
      <div class="row2"><button class="btn primary liveAgain">Again <kbd style="color:#06222c;border-color:#0a5b73">R</kbd></button>
      <button class="btn liveChange">Change what they do</button>
      <button class="btn liveMaster" title="The master plays from this hit 16 times against what they did this rep">See what the master does</button>
      <button class="btn liveWatch">Watch it</button>
      <a class="btn" href="/api/live/${st.id}/attempt.slp" download="punish_${a.punish.start}.slp">Save .slp</a>
      <button class="btn liveDone">Done <kbd>Esc</kbd></button></div>`);
    wireSpeeds();
    again = () => { again = null; start(a, true); };
    q(".liveAgain").onclick = again;
    q(".liveChange").onclick = () => { again = null; start(a); };
    // (against this rep's option: Surprise me's pick, now that it's been told)
    q(".liveMaster").onclick = (e) => { e.currentTarget.disabled = true; c.master(a, defendBody(a.punish.start, a.choice, a.pick)).catch((err) => { toast(err.message || String(err), 6000); if (q(".liveMaster")) q(".liveMaster").disabled = false; }); };
    q(".liveWatch").onclick = () => watchAttempt({ ...st, moment: Math.min(st.moment, a.punish.start) });
    q(".liveDone").onclick = () => end(false);
  }

  // one attempt, from its lead-in to its end; resolves with its final status (null: stopped)
  function play(j) {
    return new Promise((resolve, reject) => {
      sess = j; playing = j;
      speed = pickSpeed(liveSpeeds(j.max_speed ?? 1, args.practice), want);
      const n = reps ? reps.length + 1 : 0;
      panel(`${reps ? `<div class="rephead"><b>${title()}</b><span class="faint">rep ${n}${reps.length ? ` · ${reps.filter((r) => r.landed).length} of ${reps.length} landed it` : ""}</span></div>` : ""}
        <div class="bigmsg liveMsg">${j.start < j.moment ? readyMsg(j.moment - j.start) : "Your turn!"}</div><div class="bar thin"><i class="liveBar"></i></div>${controllerLine()}
        <div class="row2"><button class="btn liveStop">${reps ? "Stop practicing" : "Stop"} <kbd>Esc</kbd></button></div>`);
      q(".liveStop").onclick = () => stop();
      const finish = () => { src?.close(); src = null; playing = null; liveOpen.delete(j.id); c.iframe.style.pointerEvents = ""; };
      onFailed = (why) => { finish(); reject(new Error(`The game view couldn't load the attempt: ${why}`)); };
      // the replay up to the start, then the frames as they're played
      onLoaded = async () => {
        if (sess !== j || !on) return resolve(null);
        c.send({ type: "live", sizes: j.sizes });
        c.send({ type: "range", start: null });
        c.send({ type: "speed", fps: 60 });
        c.send({ type: "ghosts", ghosts: ghosts() });
        c.iframe.blur(); c.iframe.style.pointerEvents = "none"; window.focus();
        src = new EventSource(`/api/live/${j.id}/stream`);
        src.addEventListener("f", (e) => {
          const bin = atob(e.data), u = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
          c.iframe.contentWindow?.postMessage({ type: "append", bytes: u.buffer }, "*", [u.buffer]);
        });
        src.addEventListener("s", (e) => {
          const st = JSON.parse(e.data);
          if (st.state === "done") { finish(); resolve(st); }
          else if (st.state === "error") { finish(); reject(new Error(st.error || "Something went wrong")); }
          else if (st.state === "stopped") { finish(); resolve(null); }
        });
        try { await api(`/api/live/${j.id}/go`, { speed }); } catch (e) { finish(); return reject(e); }
        // the controller, sent whenever it changes (and every 100 ms anyway); a button pressed while a
        // send is under way goes with the next send, so a quick tap still counts
        let last = null, lastT = 0, inflight = false, held = new Set();
        const loop = () => {
          if (!on || playing !== j) return;
          const p = pad.read(), t = performance.now();
          p.buttons.forEach((b) => held.add(b));
          showController();
          if (!inflight && (!samePad(p, last) || held.size > p.buttons.length || t - lastT > 100)) {
            const out = { ...p, buttons: [...new Set([...p.buttons, ...held])] };
            held = new Set();
            inflight = true; last = out; lastT = t;
            fetch(`/api/live/${j.id}/pad`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(out) })
              .catch(() => {}).finally(() => { inflight = false; });
          }
          requestAnimationFrame(loop);
        };
        requestAnimationFrame(loop);
      };
      c.send({ type: "load", url: `/api/live/${j.id}/prefix.slp`, name: "attempt.slp", frame: j.start - 1 });
      // the game view normally answers within a second or two; say so if it doesn't
      const waiting = onLoaded;
      setTimeout(() => { if (onLoaded === waiting && sess === j && on) { const m = q(".liveMsg"); if (m) m.textContent = "The game view isn't responding. Stop, and reload the page if it stays like this."; } }, 20000);
    });
  }

  // practice: rep after rep until stopped; the next rep gets ready while a rep's result is up
  async function practice(j, stale) {
    for (;;) {
      const st = await play(j);
      if (!st || stale()) return;
      const r = st.result || {};
      reps.push({ id: st.id, moment: st.moment, end: st.end, move: r.move, label: r.label,
                  score: r.expected ?? r.realized, landed: r.move != null && r.move === args.target });
      const next = prepare(REP_LEAD, stale);
      // stopped before it was played: it's nobody's (left ready, it would keep the server's other work waiting)
      const drop = () => { next.then((nj) => { if (nj) stopSession(nj.id); }, () => {}); };
      skip = false;
      const t0 = performance.now();
      between(st);
      while (!stale() && !skip && (paused || performance.now() - t0 < REP_PAUSE)) {
        const m = q(".repNext");
        if (m) m.textContent = paused ? "Paused" : `Next rep in ${Math.max(0, (REP_PAUSE - (performance.now() - t0)) / 1000).toFixed(1)} s`;
        await sleep(100);
      }
      if (stale()) return drop();
      { const m = q(".repNext"); if (m) m.textContent = "Getting the next rep ready…"; }
      try { j = await next; } catch (e) { if (stale()) return; throw e; }
      if (!j || stale()) return drop();
    }
  }
  function setPaused(p) {
    paused = p;
    const b = q(".repPause");
    if (b) b.innerHTML = paused ? `Go on <kbd>Space</kbd>` : `Pause <kbd>Space</kbd>`;
  }

  // the running tally: how often the master's first move came out, and the reps' average score, with
  // the same discipline as the rest of the app (one outcome has ±8 of luck in it; nothing is called
  // better or worse inside that)
  function tally() {
    const t = tallyStats(reps, you, args.master, args.masterSe);
    if (t.mean == null) return "";
    const parts = [`average <b>${sgn0(t.mean)}</b>${t.se != null ? ` <span class="faint">±${t.se.toFixed(0)}</span>` : ""}`];
    if (t.vsYou != null) parts.push(`<b>${sgn0(t.vsYou)}</b> vs what you did in the game`);
    if (t.vsMaster != null) parts.push(`<b>${sgn0(t.vsMaster)}</b> vs the master's tries`);
    let verdict;
    if (t.se == null) verdict = "One rep has about ±8 of luck in it; the average means more after a few.";
    else {
      const calls = [];
      if (t.callYou) calls.push(t.callYou === "luck" ? "within luck of what you did in the game"
        : `about ${sgn0(t.vsYou)} ${t.callYou === "above" ? "better" : "worse"} than what you did in the game`);
      if (t.callMaster) calls.push(t.callMaster === "luck" ? "within luck of the master's tries"
        : `${t.callMaster === "above" ? "ahead of" : "behind"} the master's tries by about ${Math.abs(Math.round(t.vsMaster))}`);
      verdict = calls.length ? `So far: ${calls.join("; ")}. Gaps under 8, or under twice the ±, are luck.` : "";
    }
    const split = t.split
      ? `<div class="faint">When you landed it: ${sgn0(t.split.yes)} over ${t.split.nYes} reps · other moves: ${sgn0(t.split.no)} over ${t.split.nNo}.</div>` : "";
    return `<div class="tally"><div><b>${t.hit} of ${t.n}</b> landed it (${esc(args.target)})</div><div>${parts.join(" · ")}</div>
      ${verdict ? `<div class="faint">${verdict}</div>` : ""}${split}</div>`;
  }
  const repLine = (r, i) => `<div class="repline"><span class="faint">${i + 1}</span><span class="${r.landed ? "hit" : "miss"}">${r.landed ? "✓" : "✗"}</span><span class="lbl">${esc(r.label || "wait")}</span><b>${r.score == null ? "" : sgn0(r.score)}</b></div>`;

  // between reps: this rep's result and the tally, then the next rep
  function between(st) {
    const r = reps[reps.length - 1];
    panel(`<div class="rephead"><b>${title()}</b><span class="faint">rep ${reps.length} done</span></div>
      <div class="repnow ${r.landed ? "hit" : "miss"}">${r.landed ? "✓ Landed it" : "✗ Not the master's move"}: <b>${esc(r.label || "wait")}</b>${r.score == null ? "" : ` · <b>${sgn0(r.score)}</b>`}</div>
      ${tally()}
      <div class="reps">${reps.map(repLine).reverse().slice(0, 6).join("")}</div>
      ${speedButtons(st)}
      <div class="bigmsg small repNext">Next rep in ${(REP_PAUSE / 1000).toFixed(1)} s</div>
      <div class="row2"><button class="btn repPause">Pause <kbd>Space</kbd></button><button class="btn repGo">Next rep <kbd>Enter</kbd></button><button class="btn liveStop">Done <kbd>Esc</kbd></button></div>`);
    setPaused(paused);
    wireSpeeds();
    q(".repPause").onclick = () => setPaused(!paused);
    q(".repGo").onclick = () => { skip = true; };
    q(".liveStop").onclick = () => stop();
  }

  // Esc / Stop / Done: practice shows the tally of the reps so far; otherwise back to the game
  function stop() {
    if (!on) return;
    if (!reps || !reps.length) return end(true);
    gen++;
    if (playing) stopSession(playing.id);
    src?.close(); src = null; playing = null; onLoaded = onFailed = null;
    letGo();
    const a = args, lastRep = reps[reps.length - 1];
    panel(`<h3>${title()}</h3>
      ${tally()}
      <div class="reps">${reps.map(repLine).join("")}</div>
      <div class="faint">Numbers: expected damage dealt − taken over the next 5 s after the choice (a stock = 40); ✓ = the rep started with the master's first move.</div>
      <div class="row2"><button class="btn primary liveAgain">Practice again <kbd style="color:#06222c;border-color:#0a5b73">R</kbd></button>
      <button class="btn liveWatch">Watch the last rep</button>
      <a class="btn" href="/api/live/${lastRep.id}/attempt.slp" download="practice_${lastRep.moment}_${reps.length}.slp">Save last rep</a>
      <button class="btn liveDone">Done <kbd>Esc</kbd></button></div>`);
    again = () => { again = null; start(a); };
    q(".liveAgain").onclick = again;
    q(".liveWatch").onclick = () => watchAttempt(lastRep);
    q(".liveDone").onclick = () => end(false);
  }

  function watchAttempt(st) {
    onFailed = null;
    onLoaded = () => { c.send({ type: "ghosts", ghosts: ghosts() }); c.watch(st); };
    c.send({ type: "load", url: `/api/live/${st.id}/attempt.slp`, name: "attempt.slp", frame: st.moment - 20 });
  }

  // the controller and keys go back to the page (the panel stays until it's closed)
  function letGo() {
    pad.stop(); on = false;
    window.removeEventListener("keydown", onKey, true);
    c.iframe.style.pointerEvents = "";
    c.busy(false);
  }

  // one attempt's result (Try it yourself)
  function result(st) {
    letGo();
    const r = st.result || {}, a = args;
    const line = (name, v, cls = "") => v == null ? "" : `<div class="cmp ${cls}"><span>${name}</span><b>${sgn0(v)}</b></div>`;
    panel(`<h3>Your attempt</h3>
      ${line("You, just now", r.expected ?? r.realized, "me")}
      ${a.master != null ? line(`The master (${esc(a.label)})`, a.master) : ""}
      ${line("You, in the game", you)}
      ${r.label ? `<div class="faint">You did: ${esc(r.label)}</div>` : ""}
      ${st.unsettled?.length ? `<div class="warnline">${st.unsettled.map((q) => (q === c.s.me.port ? "You" : esc(c.s.opp.char_name))).join(" and ")} couldn't get into the position you picked, so this started from where the game put ${st.unsettled.length > 1 ? "them" : "it"}.</div>` : ""}
      <div class="faint" style="margin:6px 0 10px">${r.expected != null ? "Expected damage dealt − taken over the next 5 s after the choice (a stock = 40)." : "Damage dealt − taken over the decision (a stock = 40); this character has no review model yet."} This attempt: dealt ${r.dealt}%, took ${r.taken}%. One attempt has luck in it; try a few times.</div>
      <div class="row2"><button class="btn primary liveAgain">Again <kbd style="color:#06222c;border-color:#0a5b73">R</kbd></button>
      <button class="btn liveWatch">Watch it</button>
      <a class="btn" href="/api/live/${st.id}/attempt.slp" download="attempt_${st.moment}.slp">Save .slp</a>
      <button class="btn liveDone">Done <kbd>Esc</kbd></button></div>`);
    again = () => { again = null; start(a); };
    q(".liveAgain").onclick = again;
    q(".liveWatch").onclick = () => watchAttempt(st);
    q(".liveDone").onclick = () => end(false);
  }

  function end(stopServer) {
    gen++;
    if (stopServer && sess && on) stopSession(sess.id);
    src?.close(); src = null;
    const was = args;
    letGo();
    again = null; onLoaded = onFailed = null; sess = null; playing = null; reps = null;
    c.back(was);
  }


  return {
    start, end, frame: () => frame(),
    on: () => on,
    open: () => on || !!again,     // the panel is this one's: a session under way, or its result
    again: () => { if (!again) return false; again(); return true; },
    loaded: () => { onFailed = null; if (onLoaded) { const f = onLoaded; onLoaded = null; f(); } },
    // the viewer couldn't load a replay: true when it was this one's (the attempt ends with the reason)
    failed: (why) => { if (!onFailed) return false; const f = onFailed; onFailed = onLoaded = null; f(why); return true; },
  };

  function frame() {
    if (!on || !playing) return;
    const j = playing, m = q(".liveMsg"), b = q(".liveBar"), cur = c.cur();
    if (!m) return;
    m.textContent = cur < j.moment ? readyMsg(j.moment - cur) : "Your turn!";
    m.classList.toggle("go", cur >= j.moment);
    if (b) b.style.width = `${Math.max(0, Math.min(100, ((cur - j.start) / (j.end - j.start)) * 100))}%`;
  }
}

// ── patterns ─────────────────────────────────────────────────────────────────────────────
async function patterns(st, gen) {
  crumbs(`<a href="#/">Your games</a> › <b>Your patterns</b>`);
  const d = await api("/api/games?scan=0");
  if (routeStale(gen)) return;
  const chars = [...new Set(d.games.filter((g) => !g.unsupported && g.reviewable).map((g) => g.me?.char_name).filter(Boolean))];
  let char = chars.includes(sessionStorage.getItem("patChar")) ? sessionStorage.getItem("patChar") : chars[0];
  const draw = (body) => {
    view.innerHTML = `<div class="lib">
      <div class="libhead"><div><h1>Your patterns</h1><div class="dim">Situations that keep costing you, across your recent games, and what the master does there instead.</div></div></div>
      <div class="chips">${chars.map((c) => `<button class="chip ${c === char ? "on" : ""}" data-c="${esc(c)}">${esc(c)}</button>`).join("")}</div>
      ${body}</div>`;
    view.querySelectorAll(".chip").forEach((b) => (b.onclick = () => { char = b.dataset.c; sessionStorage.setItem("patChar", char); run(); }));
  };
  const bars = (list) => list.map(([k, v]) => `<div class="pbar"><span>${esc(k)}</span><i style="width:${Math.round(v * 100)}%"></i><b>${Math.round(v * 100)}%</b></div>`).join("") || `<div class="faint">—</div>`;
  let runs = 0;
  async function run() {
    const mine = ++runs, stale = () => mine !== runs || !location.hash.startsWith("#/patterns");
    draw(`<div class="labcard"><div id="pmsg" class="dim">Starting…</div><div class="bar" style="margin-top:8px"><i id="pbar"></i></div><div class="faint" style="margin-top:8px;font-size:12px">This looks through your 40 most recent games and asks the master about the situations that stand out. The first time, each game gets reviewed, which takes a while (it keeps going if you leave this page); reviewed games are instant after that.</div></div>`);
    let key = `pat:${char}`, j;
    try {
      j = await api("/api/patterns", { char, n: 40 }); const left = timer();
      if (stale()) return;
      while (j.state !== "done" && j.state !== "error") {
        await new Promise((r) => setTimeout(r, 1000));
        if (stale()) return;
        j = await api(`/api/job/${j.id}`);
        if (stale()) return;
        const m = $("#pmsg"); if (m) m.textContent = (j.message || "Working…") + left(j.progress);
        const b = $("#pbar"); if (b) b.style.width = `${Math.round((j.progress || 0) * 100)}%`;
      }
      if (j.state === "error") throw new Error(j.error);
    } catch (e) { if (!stale()) draw(`<div class="empty">${esc(e.message)}</div>`); return; }
    draw(`<div class="summary" style="padding:0 0 12px">${j.decisions} decisions in ${j.games} games. Each number is how much a situation costs you per time, in expected score over the next 5 seconds, compared with your average decision (± is the uncertainty). Many situations are checked, so treat one that's barely past its ± with care.</div>
      <div class="pats">${j.patterns.map((f) => `<div class="pat">
        <div class="pathead"><h2>${esc(f.situation[0].toUpperCase() + f.situation.slice(1))}</h2><span class="net ${f.mean <= -2 ? "neg" : "zero"}">${f.mean > 0 ? "+" : ""}${f.mean.toFixed(1)} <span class="faint" style="font-weight:400">± ${f.se.toFixed(1)}</span></span></div>
        <div class="dim" style="margin-bottom:10px">${f.n} times</div>
        <div class="cols"><div><h3>You usually</h3>${bars(f.you)}</div><div><h3>The master</h3>${bars(f.master)}</div></div>
        <h3 style="margin-top:12px">Examples</h3>
        <div class="exs">${f.examples.map((e) => `<a href="#/game/${e.game}?f=${e.frame}" class="ex"><span class="faint" style="min-width:64px">${e.start ? new Date(e.start).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : ""}</span><span class="mono">${fmtTime(e.frame)}</span> ${esc(e.did)} <span class="net ${e.cost <= -8 ? "neg" : "zero"}">${e.cost > 0 ? "+" : ""}${e.cost.toFixed(0)}</span></a>`).join("")}</div>
      </div>`).join("") || `<div class="empty">Nothing stands out yet: no situation costs you clearly more than your average.</div>`}</div>`);
  }
  if (!chars.length) { draw(`<div class="empty">No games to look at yet.</div>`); return; }
  run();
}

// ── lab ──────────────────────────────────────────────────────────────────────────────────
// Stage outlines for the editor (game units, y up). The main stage's top is y = 0.
const STAGE_GEO = {
  "Battlefield": { top: [-68.4, 68.4], under: [[68.4, 0], [65, -6], [36, -19], [39, -21], [30, -29], [29, -35], [10, -40], [-10, -40], [-29, -35], [-30, -29], [-39, -21], [-36, -19], [-65, -6], [-68.4, 0]], plats: [[-57.6, -20, 27.2], [20, 57.6, 27.2], [-18.8, 18.8, 54.4]], blast: [-224, -108.8, 224, 200] },
  "Dream Land": { top: [-77.25, 77.25], under: [[77.25, 0], [76.5, -11], [65.75, -36], [-65.75, -36], [-76.5, -11], [-77.25, 0]], plats: [[-61.4, -31.7, 30.1], [31.7, 63.1, 30.2], [-19, 19, 51.4]], blast: [-255, -123, 255, 250] },
  "Final Destination": { top: [-85.6, 85.6], under: [[85.6, 0], [85.6, -10], [65, -20], [65, -30], [60, -47], [50, -55], [-50, -55], [-60, -47], [-65, -30], [-65, -20], [-85.6, -10], [-85.6, 0]], plats: [], blast: [-246, -140, 246, 188] },
  "Yoshi's Story": { top: [-56, 56], under: [[56, 0], [56, -4], [40, -20], [-40, -20], [-56, -4], [-56, 0]], plats: [[-59.5, -28, 23.45], [28, 59.5, 23.45], [-15.75, 15.75, 42]], blast: [-175.7, -91, 173.6, 169] },
  "Fountain of Dreams": { top: [-63.35, 63.35], under: [[63.35, 0.6], [63.35, -4.5], [59.3, -15], [55, -27], [48, -38], [41, -42], [19, -49.5], [10, -62], [8.8, -90], [-8.8, -90], [-10, -62], [-19, -49.5], [-41, -42], [-48, -38], [-55, -27], [-59.3, -15], [-63.35, -4.5], [-63.35, 0.6]], plats: [[-49.5, -28, 16.1], [28, 49.5, 22.1], [-14.25, 14.25, 42.75]], blast: [-198.75, -146.25, 198.75, 202.5] },
  "Pokémon Stadium": { top: [-87.75, 87.75], under: [[87.75, 0], [87.75, -4], [70, -20], [-70, -20], [-87.75, -4], [-87.75, 0]], plats: [[-55, -25, 25], [25, 55, 25]], blast: [-230, -111, 230, 180] },
};

async function lab(id, f0, gen) {
  view.innerHTML = `<div class="lib"><div class="empty">Loading the lab…</div></div>`;
  const g = await api(`/api/game/${id}`);
  if (routeStale(gen)) return;
  const s = g.summary;
  if (s.unsupported || s.sim_note) { view.innerHTML = `<div class="setup"><h1>Can't use this game in the Lab</h1><p class="lead">${esc(s.unsupported || s.sim_note)}</p><a class="btn" href="#/">Back to your games</a></div>`; return; }
  const st = await api(`/api/game/${id}/state?f=${f0 ?? g.points[0]?.frame ?? 600}`);
  if (routeStale(gen)) return;
  const at = st.frame;
  crumbs(`<a href="#/">Your games</a> › <a href="#/game/${id}">${esc(s.me.char_name)} vs ${esc(s.opp.char_name)}</a> › <b>Lab</b> <span class="faint">· ${esc(st.stage)} · from ${fmtTime(at)}</span>`);
  const geo = STAGE_GEO[st.stage] || STAGE_GEO["Final Destination"];
  const floors = [[geo.top[0], geo.top[1], 0], ...geo.plats];
  const floorAt = (x, y, below = 3, above = 6) => floors.find(([a, b, fy]) => x >= a && x <= b && y >= fy - below && y <= fy + above);
  const players = st.players.map((p) => ({ ...p, x: +p.x.toFixed(1), y: +p.y.toFixed(1), percent: Math.round(p.percent),
                                           state: floorAt(p.x, p.y, 1, 3) ? "stand" : "air" }));
  const start = JSON.parse(JSON.stringify(players));
  view.innerHTML = `
  <div class="labview">
    <div class="labcol">
      <div class="labcard">
        <h3>Set up the moment</h3>
        <p class="dim" style="margin:0 0 10px">Drag the characters. Click one to turn it around. Pick what each one is doing. It starts from ${fmtTime(at)} of your game.</p>
        <svg id="ed" class="editor"></svg>
        <div class="pcts" id="pcts"></div>
        <div class="row" style="margin-top:12px"><button class="btn" id="reset">Back to the game</button><div class="grow"></div><button class="btn" id="tryLab" title="Play your setup yourself against the bot">Try it yourself</button><button class="btn primary" id="go">Play it out</button></div>
        <div class="progress" id="prog" hidden><div class="dim" id="progMsg"></div><div class="bar"><i></i></div></div>
      </div>
      <div class="opts" id="opts" style="padding:0"></div>
    </div>
    <div class="labright">
      <div class="screen"><iframe id="player" src="${viewerSrc(s.me.port + 1)}"></iframe><div class="over" id="over" hidden></div></div>
      <div class="controls">
        <button class="btn icon" id="back1" title="Back 1 frame">‹</button>
        <button class="btn icon" id="play" title="Play / pause (Space)">▶</button>
        <button class="btn icon" id="fwd1" title="Forward 1 frame">›</button>
        <div class="clock" id="clock"></div><div class="grow"></div>
        <button class="btn" id="cont" disabled title="Play it out again from the paused frame of the chosen try">Continue from here</button>
      </div>
    </div>
  </div>`;
  // editor
  const svg = $("#ed");
  const [bx0, , bx1] = geo.blast;
  const vx0 = Math.max(bx0, -130), vx1 = Math.min(bx1, 130), vy0 = -60, vy1 = 110;
  svg.setAttribute("viewBox", `${vx0} ${-vy1} ${vx1 - vx0} ${vy1 - vy0}`);
  const pathOf = (pts) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x} ${-y}`).join(" ") + " Z";
  const COL = (p) => (p.me ? "#4cc9f0" : "#f25f5c");
  function drawEd() {
    svg.innerHTML = `
      <rect x="${vx0}" y="${-vy1}" width="${vx1 - vx0}" height="${vy1 - vy0}" fill="#0b0e15"/>
      <path d="${pathOf(geo.under)}" fill="#1c2230" stroke="#39415a" stroke-width=".6"/>
      ${geo.plats.map(([a, b, y]) => `<line x1="${a}" x2="${b}" y1="${-y}" y2="${-y}" stroke="#8b93a7" stroke-width="1.6" stroke-linecap="round"/>`).join("")}
      ${players.map((p, i) => {
        const h = p.state === "crouch" ? 4.2 : 7, cy = -h;
        return `<g class="fighter" data-i="${i}" transform="translate(${p.x} ${-p.y})">
        <ellipse cx="0" cy="${cy}" rx="${p.state === "crouch" ? 5.4 : 4.6}" ry="${h}" fill="${COL(p)}" fill-opacity=".85" stroke="#fff" stroke-width=".5"/>
        ${p.state === "shield" ? `<circle cx="0" cy="${cy}" r="9" fill="${COL(p)}" fill-opacity=".18" stroke="${COL(p)}" stroke-width=".8"/>` : ""}
        <path d="M ${p.facing * 3} ${cy - 2} L ${p.facing * 9} ${cy} L ${p.facing * 3} ${cy + 2} Z" fill="#fff"/>
        <text x="0" y="${cy - h - 3}" text-anchor="middle" font-size="5.5" fill="#e8ebf2">${esc(p.me ? "You" : p.char_name)}</text></g>`;
      }).join("")}`;
    svg.querySelectorAll(".fighter").forEach((el) => {
      el.onpointerdown = (e) => {
        const i = +el.dataset.i, p = players[i];
        el.setPointerCapture(e.pointerId);
        const pt = svg.createSVGPoint();
        const toGame = (ev) => { pt.x = ev.clientX; pt.y = ev.clientY; const q = pt.matrixTransform(svg.getScreenCTM().inverse()); return [q.x, -q.y]; };
        const [sx, sy] = toGame(e), ox = p.x, oy = p.y;
        let moved = false;
        el.onpointermove = (ev) => {
          const [x, y] = toGame(ev);
          if (Math.hypot(x - sx, y - sy) > 1) moved = true;
          p.x = Math.max(geo.blast[0] + 5, Math.min(geo.blast[2] - 5, ox + x - sx));
          p.y = Math.max(geo.blast[1] + 5, Math.min(geo.blast[3] - 5, oy + y - sy));
          el.setAttribute("transform", `translate(${p.x} ${-p.y})`);
        };
        el.onpointerup = () => {
          el.onpointermove = null;
          if (!moved && p.state !== "ledge") p.facing = -p.facing;
          else if (moved) placeAfterDrag(p);
          drawEd(); drawPcts();
        };
      };
    });
  }
  function snap(p) {   // dropped just above a floor: stand on it
    const f = floorAt(p.x, p.y);
    if (f) { p.y = f[2] + 0.5; return true; }
    return false;
  }
  // hanging on a ledge: just past the nearer edge of the main stage and below it, facing in (the sim
  // falls past the ledge and catches it: measured to work 4-8 out and 8-12 below)
  function toLedge(p) {
    // one fighter per ledge: the other side's when this one is taken
    const taken = (sd) => players.some((o) => o !== p && o.state === "ledge" && Math.sign(o.x) === sd);
    let side = p.x >= 0 ? 1 : -1;
    if (taken(side)) side = -side;
    p.x = side * (Math.abs(geo.top[side > 0 ? 1 : 0]) + 6); p.y = -10; p.facing = -side;
  }
  const nearLedge = (p) => { const e = Math.abs(geo.top[p.x >= 0 ? 1 : 0]); return Math.abs(p.x) > e - 4 && Math.abs(p.x) < e + 18 && p.y > -30 && p.y < 6; };
  function placeAfterDrag(p) {
    if (p.state === "ledge" && nearLedge(p)) { toLedge(p); return; }
    if (snap(p)) { if (p.state === "air" || p.state === "ledge") p.state = "stand"; }
    else p.state = "air";
  }
  // a ground state while in the air drops the fighter to the floor under it
  function setState(p, state) {
    if (state === "ledge") { toLedge(p); p.state = state; return true; }
    if (state === "air") { if (floorAt(p.x, p.y, 1, 3)) p.y += 20; p.state = state; return true; }
    const under = floors.filter(([a, b, fy]) => p.x >= a && p.x <= b && fy <= p.y + 6).sort((u, v) => v[2] - u[2])[0];
    if (!under) { toast("Put it over the stage first."); return false; }
    p.y = under[2] + 0.5; p.state = state; return true;
  }
  const STATES = [["stand", "Standing"], ["crouch", "Crouching"], ["shield", "Shielding"], ["air", "In the air"], ["ledge", "On the ledge"]];
  function drawPcts() {
    const order = players.map((p, i) => [p, i]).sort((a, b) => b[0].me - a[0].me);   // you first
    $("#pcts").innerHTML = order.map(([p, i]) => `<label class="pct"><span style="color:${COL(p)}">${esc(p.me ? `You (${p.char_name})` : `Opponent (${p.char_name})`)}</span>
      <input type="range" min="0" max="200" value="${p.percent}" data-i="${i}"><b class="mono">${p.percent}%</b></label>
      <div class="states">${STATES.map(([k, n]) => `<button class="btn tiny ${p.state === k ? "on" : ""}" data-p="${i}" data-st="${k}">${n}</button>`).join("")}</div>`).join("");
    $("#pcts").querySelectorAll("[data-st]").forEach((b) => (b.onclick = () => { if (setState(players[+b.dataset.p], b.dataset.st)) { drawEd(); drawPcts(); } }));
    $("#pcts").querySelectorAll("input").forEach((inp) => (inp.oninput = () => { players[+inp.dataset.i].percent = +inp.value; inp.nextElementSibling.textContent = `${inp.value}%`; }));
  }
  drawEd(); drawPcts();
  $("#reset").onclick = () => { players.splice(0, players.length, ...JSON.parse(JSON.stringify(start))); drawEd(); drawPcts(); };
  const setup = () => ({ place: Object.fromEntries(players.map((p) => [p.port, [p.x, p.y, p.facing, p.percent]])),
                         states: Object.fromEntries(players.map((p) => [p.port, p.state])) });

  // viewer
  const iframe = $("#player");
  const viewer = viewerSender(iframe, () => { if (!labAlive) return; send({ type: "ghostAlpha", alpha: GHOST_ALPHA }); live.loaded(); if (afterLoad) { const f = afterLoad; afterLoad = null; f(); } },
    (why) => { afterLoad = null; if (labAlive && !live.failed(why)) toast(`The game view couldn't load that replay: ${why}`, 6000); });
  const send = viewer.send;
  let cur = at, running = false, result = null, focus = 0;
  // the viewer's answers to the frame buttons: one to an earlier press isn't where the page is (logic.js seekEcho)
  const echo = seekEcho((m) => { if (!labAlive) return; cur = m.frame; running = m.running; tickLab(); live.frame(); });
  let labAlive = true, job = false, afterLoad = null;   // job: a play-out is under way; afterLoad: run when the viewer has the try
  const onMsg = (e) => {
    if (e.source !== iframe.contentWindow) return;
    const m = e.data || {};
    if (m.type === "frame") { if (!echo.takes(m)) { running = false; tickLab(); return; } cur = m.frame; running = m.running; tickLab(); live.frame(); }
    else if (m.type === "loaded") viewer.loaded(m.url);
    else if (m.type === "error") viewer.failed(m);
  };
  window.addEventListener("message", onMsg);
  iframe.addEventListener("load", () => feedViewer(iframe, viewer, `/api/game/${id}/replay.slp`, s.file, at));
  function tickLab() {
    $("#clock").innerHTML = result ? `<b>${((cur - result.frame) / 60).toFixed(2)} s</b> <span class="faint">into try ${focus + 1}</span>` : `<span class="faint">your game at ${fmtTimeFine(cur)}</span>`;
    $("#play").textContent = running ? "❚❚" : "▶";
    $("#cont").disabled = job || live.open() || !result || cur <= result.frame || running;
  }
  $("#play").onclick = () => send({ type: "toggle" });
  // (the page counts each press itself: the viewer's word on where it is comes a moment later)
  const stepLab = (d) => { send({ type: "pause" }); cur += d; echo.sent(cur); send({ type: "seek", frame: cur }); tickLab(); };
  $("#back1").onclick = () => stepLab(-1);
  $("#fwd1").onclick = () => stepLab(1);

  async function playOut(from) {
    if (job) return;
    if (live.open()) live.end(true);      // a live attempt or its result gives way to the play-out
    job = true;
    $("#go").disabled = true; $("#cont").disabled = true; $("#tryLab").disabled = true; $("#prog").hidden = false; $("#progMsg").textContent = "Starting…";
    try {
      // continuing a try keeps the setup that try was made from, not the editor's current one
      const used = from ? result.setup : setup();
      const body = { game: id, at, k: 6, horizon: 300, ...used };
      if (from) Object.assign(body, from);
      const sent = await api("/api/lab", body); const left = timer();
      if (!labAlive) { cancelJob(sent.id); return; }
      const j = await waitJob(sent, (j) => {
        if (!labAlive) return;
        $("#progMsg").textContent = j.state === "loading" ? "Loading the models (first time only)…" : `Playing it out ${j.k} ways…${left(j.progress)}`;
        $("#prog .bar i").style.width = `${Math.round((j.progress || 0) * 100)}%`;
      });
      if (!labAlive) return;
      if (!j) throw new Error("That request was cancelled.");
      const rawOf = (x) => x.dealt - x.taken + 40 * (x.stocks_taken - x.stocks_lost);
      j.options.sort((p, q) => rawOf(q) - rawOf(p));      // best result first
      j.setup = used;
      result = j; focus = 0;
      send({ type: "speed", fps: 60 });   // (watching a live attempt leaves the viewer in slow motion)
      showTry();
    } catch (e) { if (labAlive) toast(e.message, 5000); }
    job = false;
    if (!labAlive) return;
    $("#go").disabled = false; $("#tryLab").disabled = false; $("#prog").hidden = true; tickLab();
  }
  function showTry() {
    const r = result, o = r.options[focus];
    // the range and play go out once the viewer has the try (a load clears the viewer's range)
    afterLoad = () => { send({ type: "ghosts", ghosts: [] }); send({ type: "range", start: r.frame - 1, end: r.frame + 300 }); send({ type: "play" }); };
    send({ type: "load", url: o.url, name: `try ${focus + 1}`, frame: r.frame - 1 });
    const raw = (x) => x.dealt - x.taken + 40 * (x.stocks_taken - x.stocks_lost);
    $("#opts").innerHTML = `${r.unsettled?.length ? `<div class="warnline">${r.unsettled.map((q) => (q === s.me.port ? "You" : esc(s.opp.char_name))).join(" and ")} couldn't get into the position you picked, so these start from where the game put ${r.unsettled.length > 1 ? "them" : "it"}.</div>` : ""}<div class="summary">${r.options.length} ways it plays out from your setup (5 seconds each), best result for you first. Models of master players play both sides. Click one to watch it up close; pause anywhere and "Continue from here" to play out that moment again.</div>` +
      r.options.map((x, n) => `<div class="opt ${n === focus ? "focus" : ""}" data-i="${n}"><div class="dot" style="background:${x.color}"></div>
        <div><div class="lbl">You: ${esc(x.label)}</div><div class="res">Opponent: ${esc(x.opp_label)}<br>dealt ${x.dealt.toFixed(0)}% · took ${x.taken.toFixed(0)}%${x.stocks_taken ? ` · took a stock` : ""}${x.stocks_lost ? ` · lost a stock` : ""}</div></div>
        <div style="text-align:right"><span class="net ${raw(x) > 2 ? "pos" : raw(x) < -2 ? "neg" : "zero"}">${raw(x) > 0 ? "+" : ""}${raw(x).toFixed(0)}</span><div><a class="dl" href="${x.url}" download="lab_${x.i}.slp">.slp</a></div></div></div>`).join("");
    $("#opts").querySelectorAll(".opt").forEach((el) => (el.onclick = (e) => { if (e.target.closest("a")) return; focus = +el.dataset.i; showTry(); }));
    tickLab();
  }
  $("#go").onclick = () => playOut(null);
  $("#cont").onclick = () => { send({ type: "pause" }); playOut({ from_job: result.id, from_try: result.options[focus].i, frame: cur }); };
  // Try it yourself: the setup, played live (makeLive)
  const live = makeLive({
    id, s, send, iframe, panel: () => $("#opts"), cur: () => cur,
    busy: (b) => { if (b) afterLoad = null; $("#go").disabled = b || job; $("#tryLab").disabled = b || job; },
    youScore: () => null,
    watch: (st) => { send({ type: "range", start: st.moment - 20, end: st.end }); send({ type: "speed", fps: 15 }); send({ type: "seek", frame: st.moment - 20 }); send({ type: "play" }); },
    back: () => {
      if (!labAlive) return;
      send({ type: "speed", fps: 60 });
      if (result) showTry(); else { send({ type: "range", start: null }); send({ type: "load", url: `/api/game/${id}/replay.slp`, name: s.file, frame: at }); $("#opts").innerHTML = ""; }
    },
  });
  $("#tryLab").onclick = () => live.start({ lab: { at, ...setup() } });
  const onKey = (e) => {
    if (e.target.closest("input") || live.on() || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape" && live.open()) { e.preventDefault(); live.end(false); return; }
    if ((e.key === "r" || e.key === "R") && live.again()) { e.preventDefault(); return; }
    if (e.code === "Space") { e.preventDefault(); send({ type: "toggle" }); }
  };
  window.addEventListener("keydown", onKey);
  cleanup = () => { labAlive = false; echo.stop(); live.end(true); window.removeEventListener("message", onMsg); window.removeEventListener("keydown", onKey); };
  tickLab();
}

route();
