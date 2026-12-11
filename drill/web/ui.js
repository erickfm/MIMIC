// What the page's views share (app.js: setup, your games, the game view, lab, patterns; train.js: the
// Train page and the drill screen): the API, small formatting, the viewer's iframe, the controller,
// and one live attempt's stream.
import { PadReader, samePad } from "/pad.js";

export const $ = (sel, el = document) => el.querySelector(sel);
export const view = $("#view");
export const api = async (path, body) => {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(j.error || `HTTP ${r.status}`), { status: r.status });
  return j;
};
// The simulator requests this page is waiting on. One the player has moved on from (asked about another
// moment, left the page) is cancelled on the server so it doesn't hold up the next one.
const waiting = new Set();
export const cancelJob = (id) => { waiting.delete(id); fetch(`/api/job/${id}/cancel`, { method: "POST", keepalive: true }).catch(() => {}); };
export const cancelJobs = () => { for (const id of [...waiting]) cancelJob(id); };
window.addEventListener("pagehide", cancelJobs);
// Wait for a request to finish, calling tick(job) on each poll. Null when it was cancelled.
export async function waitJob(job, tick, ms = 300) {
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
export const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
export const fmtTime = (f) => { const s = Math.max(0, f) / 60; return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; };
export const fmtTimeTenth = (f) => { const t = Math.max(0, f) / 60; return `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`; };
export const fmtTimeFine = (f) => { const s = Math.max(0, f) / 60; return `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, "0")}`; };
export const fmtDate = (iso) => { if (!iso) return ""; const d = new Date(iso); return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " · " + d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }); };
export function toast(msg, ms = 2600) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), ms); }
// " · about 40 s left", from how fast the job has gone since it started moving (model loading and
// queueing don't count); nothing until there's enough to go on
export function timer() {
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
// the top bar: which of Train / Your games the page is under ("": neither), and what comes after it
export function crumbs(html, nav = "games") {
  $("#crumbs").innerHTML = html;
  document.querySelectorAll(".top [data-nav]").forEach((a) => a.classList.toggle("on", a.dataset.nav === nav));
}

// the game files: `gameFiles` File[] from an ISO picked in this browser (only when the server has
// none; null: not looked for yet); `serverIso`: the server reads them from Slippi Launcher's ISO
export const env = { gameFiles: null, serverIso: false };
// the viewer: game files from the server when it has the ISO, else handed over from this browser
export const viewerSrc = (you) => `/viewer/embed.html?mini=1&controllers=off&hudslots=game&you=${you}` + (env.serverIso ? "&files=/gamefiles/" : "&renderer=svg");
export const GHOST_ALPHA = 0.45;   // ghost opacity in the 3D view (the viewer's default is 0.9)
export const ME_COL = "#4cc9f0", OPP_COL = "#f25f5c";   // the timeline's "your percent" / "opponent's percent" colors
// A click on the 3D view gives it the keyboard, and the page's keys (Space, the arrows, M, T, Esc, the
// keyboard as a controller) stop doing anything: the page takes the keyboard back.
const keysBack = () => setTimeout(() => { const a = document.activeElement; if (a?.id === "player") { a.blur(); window.focus(); } }, 0);
window.addEventListener("blur", keysBack);
// (loads go to the viewer through viewerSender, logic.js: one at a time, never the replay already shown)
// url: the replay to start with (null: none yet, the first load is asked for later)
export function feedViewer(iframe, viewer, url, name, frame) {
  try { const st = iframe.contentDocument.createElement("style"); st.textContent = "html,body,.bg-white{background:#05070b!important}"; iframe.contentDocument.head.appendChild(st); } catch {}
  try { iframe.contentWindow.addEventListener("focus", keysBack); } catch {}    // (also when this window wasn't the one with the keyboard before the click)
  const send = viewer.send;
  if (!env.serverIso && env.gameFiles) send({ type: "gameFiles", files: env.gameFiles });
  viewer.boot(url ? { type: "load", url, name, frame } : null);
  send({ type: "ghostAlpha", alpha: GHOST_ALPHA });
  if (!env.serverIso && env.gameFiles) setTimeout(() => send({ type: "renderer", renderer: "3d" }), 50);
}

// ── live play ──
export const PAD = new PadReader();   // one for the page: a connected GameCube adapter stays connected across views
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// The attempts this page has on the server that haven't ended. One left there (ready to start, or being
// played) keeps the server's other work waiting, so they're stopped when the page is closed or reloaded.
export const liveOpen = new Set();
window.addEventListener("pagehide", () => { for (const id of liveOpen) fetch(`/api/live/${id}/stop`, { method: "POST", keepalive: true }).catch(() => {}); });
export const stopSession = (id) => { liveOpen.delete(id); return fetch(`/api/live/${id}/stop`, { method: "POST" }).catch(() => {}); };

// One attempt, once the viewer has its lead-in (prefix.slp): the frames go to the viewer as they are
// played, and the controller to the server. j: the attempt's status when ready. alive(): false once
// the page has let go of it. tick(): each animation frame. strip: buttons not sent to the game.
// status(st): each status the server sends while it runs.
// -> {done: resolves with the final status (null: it was stopped), rejects on an error; close()}.
// After close() nothing more happens, and `done` stays as it is.
export function streamAttempt({ j, send, iframe, speed = 1, ghosts = [], alive = () => true, tick = () => {}, strip = null, status = () => {} }) {
  let src = null, closed = false;
  const close = () => { closed = true; src?.close(); src = null; };
  const done = new Promise((resolve, reject) => {
    send({ type: "live", sizes: j.sizes });
    send({ type: "range", start: null });
    send({ type: "speed", fps: 60 });
    send({ type: "ghosts", ghosts });
    iframe.blur(); iframe.style.pointerEvents = "none"; window.focus();
    src = new EventSource(`/api/live/${j.id}/stream`);
    src.addEventListener("f", (e) => {
      const bin = atob(e.data), u = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
      iframe.contentWindow?.postMessage({ type: "append", bytes: u.buffer }, "*", [u.buffer]);
    });
    src.addEventListener("s", (e) => {
      if (closed) return;
      const st = JSON.parse(e.data);
      status(st);
      if (st.state === "done") { close(); resolve(st); }
      else if (st.state === "error") { close(); reject(new Error(st.error || "Something went wrong")); }
      else if (st.state === "stopped") { close(); resolve(null); }
    });
    api(`/api/live/${j.id}/go`, { speed }).then(() => {
      // the controller, sent whenever it changes (and every 100 ms anyway); a button pressed while a
      // send is under way goes with the next send, so a quick tap still counts
      let last = null, lastT = 0, inflight = false, held = new Set();
      const loop = () => {
        if (closed || !alive()) return;
        let p = PAD.read();
        if (strip) p = { ...p, buttons: p.buttons.filter((b) => !strip.includes(b)) };
        const t = performance.now();
        p.buttons.forEach((b) => held.add(b));
        tick();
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
    }, (e) => { if (!closed) { close(); reject(e); } });
  });
  return { done, close };
}
