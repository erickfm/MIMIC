// The Drill page, driven in a headless Chrome against a private Drill server:
//   node --test drill/tests/ui/ui.test.mjs
// It starts its own server (a free port, its own data folder, copies of a few replays from ~/Slippi,
// `--scripted-player` so live play needs no controller), and stops what it started. Skipped, with the
// reason, when there is no Chrome, no replay or no sim. Environment:
//   DRILL_TEST_URL      use a server that's already running (started with --scripted-player) instead
//   DRILL_TEST_REPLAYS  a folder, or .slp files separated by ":" (default: ~/Slippi)
//   DRILL_TEST_DEVICE   cuda | cpu for the server (default: cuda when nvidia-smi works)
//   DRILL_TEST_GL       software: draw the 3D view without the GPU (slow)
//   DRILL_TEST_CHROME   the browser to drive (default: Playwright's chromium headless shell, or Chrome)
//   DRILL_TEST_SHOTS    where a failing test's screenshot goes (default: the temp folder)
//   DRILL_TEST_FULL=1   also wait for the pattern report to finish (minutes)
//   DRILL_TEST_TRACE=1  a failing test also prints the viewer's last messages and the keys pressed
//   DRILL_TEST_PAGE     a folder with another copy of the page's own files (index.html, app.js, ui.js, train.js,
//                       pad.js, logic.js, app.css), served instead of drill/web's: to see a test fail on an older page
// Every test also fails on any console error or uncaught exception in the page or the viewer.
import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { prerequisites, startServer, launchBrowser, sleep } from "./harness.mjs";
import { liveSpeeds, punishText, hitHash, originalLine, masterLine, count } from "../../web/logic.js";

const env = process.env;
const missing = env.DRILL_TEST_URL ? [] : prerequisites();
const SHOTS = env.DRILL_TEST_SHOTS || path.join(os.tmpdir(), "drill-ui-shots");
const T = { timeout: 900000 };
const tenth = (f) => { const t = Math.max(0, f) / 60; return `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`; };   // the page's fmtTimeTenth
const fine = (f) => { const s = Math.max(0, f) / 60; return `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, "0")}`; };   // the page's fmtTimeFine

describe("Drill page", { skip: missing.length ? `can't run here: ${missing.join("; ")}` : false }, () => {
  let srv, browser, A, B, tiny, slow = 1, softGL = null, pool = [];
  const pages = new Set();

  before(async () => {
    if (env.DRILL_TEST_URL) {
      const url = env.DRILL_TEST_URL.replace(/\/$/, "");
      srv = { url, dir: null, stop: async () => {}, api: async (p, body) => {
        const r = await fetch(url + p, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw Object.assign(new Error(j.error || `HTTP ${r.status}`), { status: r.status });
        return j;
      } };
    } else srv = await startServer();
    browser = await launchBrowser();
    { const p = await browser.newPage(); await p.goto(srv.url + "/"); const r = String(await p.renderer().catch(() => "")); await p.close();
      softGL = /swiftshader|llvmpipe|software/i.test(r) || !r ? (r || "no WebGL") : null; }
    const st = await srv.api("/api/status");
    if (st.device === "cpu" || st.gpu === false) slow = 20;      // the models on the processor: every request takes that much longer
    // two games the simulator here can replay, short ones first; and one the page must refuse
    const games = (await srv.api("/api/games?scan=0")).games;
    tiny = games.find((g) => g.unsupported) || null;
    pool = games.filter((g) => !g.unsupported && g.reviewable && g.frames > 3000).sort((a, b) => a.frames - b.frames);
    const ok = [];
    for (const g of games.filter((g) => !g.unsupported && g.reviewable && g.frames > 3000).sort((a, b) => a.frames - b.frames)) {
      const d = await srv.api(`/api/game/${g.id}`);
      if (d.summary.sim_note || d.points.length < 30) continue;
      ok.push({ id: g.id, frames: g.frames, frame0: d.series.frame0, last: d.last, points: d.points, me: d.summary.me, opp: d.summary.opp, file: d.summary.file });
      if (ok.length === 2) break;
    }
    assert.ok(ok.length, `none of the ${games.length} copied replays can be played out by the simulator here (status: ${JSON.stringify(st.sim)})`);
    [A, B] = [ok[0], ok[1] || ok[0]];
    console.log(`# server ${srv.url} (models on ${st.device ?? (st.gpu ? "cuda" : "cpu")}), games ${A.file} and ${B.file}${softGL ? `; no GPU for the 3D view (${softGL}): the tests that play the game are skipped` : ""}`);
  }, { timeout: 300000 });

  after(async () => {
    await browser?.close();
    await srv?.stop();
  });

  // the tests that need the 3D view to keep up with the game as it plays
  const REALTIME = /^(game view: frame steps|game view: quick presses|test this move|try it yourself|practice|try this yourself|lab:|drill)/;
  const leftover = [];    // attempts a test started that its page no longer knows (it reloaded)
  // a page on `hash`, and its end: no console errors, closed. A failing test leaves a screenshot.
  async function run(t, hash, fn, opt = {}) {
    if (softGL && REALTIME.test(t.name)) return t.skip(`the 3D view is drawn without a GPU here (${softGL}): too slow for the tests that play the game`);
    const p = await browser.newPage();
    pages.add(p);
    if (opt.before) await opt.before(p);
    if (env.DRILL_TEST_TRACE) await p.init(`if (window === window.top) { window.__trace = []; const t = () => Math.round(performance.now()); window.addEventListener("message", (e) => { const m = e.data || {}; if (!(m.type === "frame" && m.running)) window.__trace.push("v:" + m.type + " " + (m.type === "frame" ? m.frame : m.url || m.error || "") + " @" + t()); }); window.addEventListener("keydown", (e) => window.__trace.push("key " + e.key + " @" + t() + " page " + ((document.querySelector("#clock")?.innerText.match(/frame (-?\\d+)/) || [])[1])), true); }`);
    if (env.DRILL_TEST_PAGE) await p.route(/^https?:\/\/[^/]+\/(index\.html|app\.js|ui\.js|train\.js|pad\.js|iso\.js|logic\.js|app\.css)?(#.*)?$/, async ({ url }) => {
      const name = new URL(url).pathname.slice(1) || "index.html", file = path.join(env.DRILL_TEST_PAGE, name);
      if (!fs.existsSync(file)) return { status: 404, text: "not in DRILL_TEST_PAGE" };
      return { text: fs.readFileSync(file, "utf8"), type: name.endsWith(".js") ? "text/javascript" : name.endsWith(".css") ? "text/css" : "text/html; charset=utf-8" };
    });
    await p.goto(srv.url + "/" + (hash || ""));
    try {
      await fn(p);
      // no attempt is left on the server once its panel is closed (one left there keeps every later
      // request waiting); one whose panel is still open is stopped here
      const ids = await p.eval(`(window.__api || []).filter((r) => r.url === "/api/live" && r.json && r.json.id).map((r) => r.json.id)`).catch(() => []);
      const open = await p.exists(".live").catch(() => false);
      const active = async () => { const on = []; for (const id of ids) { const st = await srv.api(`/api/live/${id}`).then((x) => x.state, () => "gone"); if (["preparing", "ready", "live"].includes(st)) on.push(`${id} ${st}`); } return on; };
      let left = await active();
      for (let k = 0; k < 30 && left.length && !open; k++) { await sleep(100); left = await active(); }
      if (!open) assert.deepEqual(left, [], "attempts left on the server after their panel closed");
      const errs = p.takeErrors();
      assert.deepEqual(errs.map((e) => `${e.kind}: ${e.text}`), [], "console errors");
    } catch (e) {
      fs.mkdirSync(SHOTS, { recursive: true });
      const file = path.join(SHOTS, `${t.name.replace(/[^\w]+/g, "_").slice(0, 60)}.png`);
      await p.screenshot(file).catch(() => {});
      const where = await p.eval(`location.hash + " | viewer " + JSON.stringify(window.__v || null) + " | page " + (document.querySelector("#clock")?.innerText || "") + " | " + (window.__trace ? window.__trace.slice(-80).join("; ") + " | " : "") + (document.querySelector("#opts")?.innerText || document.querySelector("#view")?.innerText || "").slice(0, 600)`).catch(() => "");
      e.message += `\n  screenshot: ${file}\n  page: ${where}\n  console: ${JSON.stringify(p.messages.filter((m) => m.kind !== "log" && m.kind !== "info" && m.kind !== "debug").slice(-6).map((m) => `${m.kind}: ${m.text.slice(0, 300)}`))}`;
      throw e;
    } finally {
      // whatever happened, the next test doesn't find this one's attempts on the server
      const ids = await p.eval(`(window.__api || []).filter((r) => r.url === "/api/live" && r.json && r.json.id).map((r) => r.json.id)`).catch(() => []);
      for (const id of [...ids, ...leftover.splice(0)]) await srv.api(`/api/live/${id}/stop`, {}).catch(() => {});
      pages.delete(p); await p.close();
    }
  }
  const gameHash = (g, f) => `#/game/${g.id}${f != null ? `?f=${f}` : ""}`;
  const viewerUp = (p) => p.waitFor(`document.querySelector("#over")?.hidden === true && window.__v.loaded > 0`, { timeout: 300000, what: "the viewer to load the game" });
  const pageFrame = (p) => p.eval(`+(document.querySelector("#clock")?.innerText.match(/frame (-?\\d+)/) || [])[1]`);
  // the picture is on the frame the page says it is
  async function viewerFollows(p, what = "the viewer to be on the page's frame") {
    const f = await pageFrame(p);
    await p.waitFor(`window.__v.frame === ${f}`, { timeout: 8000, what: `${what} (${f})` });
    return f;
  }
  // a decision of the player's about a third into the game
  const moment = (g, k = 0) => g.points[Math.floor(g.points.length / 3) + k].frame;
  async function ask(p) {
    const f = await pageFrame(p);
    await p.key("m");
    await p.waitFor(`document.querySelectorAll("#opts .opt[data-g]").length > 0 && document.querySelector("#opts .summary").innerText.includes(${JSON.stringify(fine(f))})`, { timeout: 120000 * slow, what: `the master's options at frame ${f}` });
    await p.waitFor(`!document.querySelector("#ask").disabled && document.querySelector("#prog").hidden`, { what: "the ask button back" });
  }
  const toastText = (p) => p.eval(`document.querySelector("#toast").hidden ? "" : document.querySelector("#toast").innerText`);
  const liveText = (p) => p.eval(`document.querySelector("#opts .live")?.innerText || ""`);
  const RESULT = `/your attempt/i.test(document.querySelector("#opts .live h3")?.innerText || "")`;
  // Start a live attempt from its setup panel and wait for it to be the player's turn
  async function startLive(p) {
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow, what: "the live panel's Start button" });
    await p.click(".liveGo");
  }
  // the game view's two lists, each behind its tab (the one last looked at is the one shown)
  const swings = (p) => p.click(`#listSec [data-tab="rev"]`);
  const punishes = async (p) => { await p.click(`#listSec [data-tab="pun"]`); await p.waitFor(`document.querySelectorAll("#punList .pun").length > 0`, { timeout: 60000, what: "the punishes" }); };
  // a hit of the player's after which the opponent missed a tech (as a_knockdown() in
  // drill/tests/test_punish.py), with its game and that game's conversions; null: no game here has one
  let kd;
  async function knockdown() {
    if (kd !== undefined) return kd;
    kd = null;
    const found = [];
    for (const g of pool.slice(0, 12)) {
      const d = await srv.api(`/api/game/${g.id}`).catch(() => null);
      if (!d || d.summary.sim_note) continue;
      const convs = (await srv.api(`/api/punishes/${g.id}`).catch(() => ({ conversions: [] }))).conversions;
      for (const c of convs.filter((c) => c.by === "me" && !c.laser_only))
        for (const m of c.moves.filter((m) => m.floor === "missed tech" && m.script_start > 200 && m.attacker_free))
          found.push({ g: { id: g.id, frame0: d.series.frame0, last: d.last }, convs, conv: c, move: m });
      if (found.length >= 5) break;
    }
    // one where they can tech, if there is one (a tech is locked out when they pressed shield shortly before the hit)
    for (const k of found.slice(0, 5)) {
      try { const j = await srv.api("/api/live", { game: k.g.id, frame: 0, defend: { start: k.move.script_start, di: "none", tech: "in place", getup: "mix" } }); await srv.api(`/api/live/${j.id}/stop`, {}).catch(() => {}); return (kd = k); }
      catch (e) { if (e.status !== 400) throw e; }
    }
    return (kd = found[0] || null);
  }
  const lead = (g, c) => Math.max(g.frame0, c.start_frame - 60);      // where a punish row puts the viewer
  // a punish row and one of its moves (the list scrolls)
  const punRow = async (p, c) => { await p.eval(`document.querySelector('#punList .pun[data-s="${c.start_frame}"]').scrollIntoView({ block: "center" })`); await p.click(`#punList .pun[data-s="${c.start_frame}"] .punrow`); };
  const punMove = async (p, m, what = "") => { await p.eval(`document.querySelector('#punList .punmove[data-m="${m.script_start}"]').scrollIntoView({ block: "center" })`); await p.click(`#punList .punmove[data-m="${m.script_start}"] ${what}`, what ? {} : { fx: 0.9, fy: 0.2 }); };
  const noStuckViewer = (p) => p.eval(`!/isn't responding/.test(document.querySelector("#opts")?.innerText || "")`);

  // ── setup, library ─────────────────────────────────────────────────────────────────────────
  it("library: Your games in the top bar; filters; a game that can't be reviewed says why", T, (t) => run(t, "#/games", async (p) => {
    await p.waitFor(`document.querySelectorAll(".game").length > 0`, { timeout: 30000 });
    const head = await p.text(".libhead");
    assert.match(head, /\d+ games · \d+ ready to review/);
    assert.equal(await p.text(".mainnav a.on"), "Your games");
    const all = await p.count(".game");
    const chips = await p.eval(`[...document.querySelectorAll(".chip")].map((c) => c.innerText)`);
    assert.equal(chips[0], "All");
    if (chips.length > 1) {
      await p.clickText(".chip", new RegExp(`^${chips[1]}$`));
      const n = await p.count(".game");
      assert.ok(n > 0 && n <= all);
      assert.ok(await p.eval(`[...document.querySelectorAll(".game .who b:first-child")].every((b) => b.innerText === ${JSON.stringify(chips[1])})`), "only that character's games");
      await p.eval(`location.reload()`);          // the filter is remembered for this tab
      await p.waitFor(`document.querySelector(".chip.on")?.innerText === ${JSON.stringify(chips[1])}`);
      await p.clickText(".chip", /^All$/);
      assert.equal(await p.count(".game"), all);
    }
    if (tiny) {
      const off = await p.eval(`(() => { const a = document.querySelector(".game.off"); return a ? { href: a.getAttribute("href"), text: a.innerText, title: a.title } : null; })()`);
      assert.ok(off, "the unsupported game is listed");
      assert.equal(off.href, null);
      assert.ok(off.text.includes(tiny.unsupported), `the row says why: ${off.text}`);
      await p.hash(`#/game/${tiny.id}`);
      await p.waitText("#view h1", /Can't review this game/);
      assert.ok((await p.text("#view")).includes(tiny.unsupported));
    }
    await p.clickText(".mainnav a", /^Your games$/);          // back to the list by the top bar
    await p.click(`.game[href="#/game/${A.id}"]`);
    await viewerUp(p);
    assert.equal(await p.text(".mainnav a.on"), "Your games");
  }));

  it("library: 'Show 400 more' with many games", T, (t) => run(t, "#/games", async (p) => {
    await p.waitFor(`document.querySelectorAll(".game").length === 400`, { timeout: 30000 });
    assert.match(await p.text("#view"), /Showing the newest 400 of 950\./);
    await p.click("#more");
    assert.equal(await p.count(".game"), 800);
    await p.click("#more");
    assert.equal(await p.count(".game"), 950);
    assert.equal(await p.exists("#more"), false);
  }, { before: async (p) => {
    const real = await srv.api("/api/games?scan=0");
    const g0 = real.games.find((g) => !g.unsupported);
    const games = Array.from({ length: 950 }, (_, i) => ({ ...g0, id: `fake${i}`, start: new Date(Date.UTC(2026, 0, 1) - i * 3600e3).toISOString() }));
    await p.route(/\/api\/games/, async () => ({ json: { me: real.me, scanning: false, games } }));
  } }));

  it("library: a replay saved since the last look shows up", T, async (t) => {
    if (!srv.dir) return t.skip("needs its own server (DRILL_TEST_URL is set)");
    await run(t, "#/games", async (p) => {
      await p.waitFor(`document.querySelectorAll(".game").length > 0`, { timeout: 30000 });
      const n = await p.count(".game");
      const src = path.join(srv.dir, A.file), copy = path.join(srv.dir, "Game_20300101T000000.slp");
      fs.copyFileSync(src, copy);
      t.after(() => fs.rmSync(copy, { force: true }));
      await p.hash("#/setup"); await p.waitText("#view h1", /Set up Drill/);
      await p.clickText("#go", /Done/);                 // back at the front page
      await p.waitFor(`!!document.querySelector(".train")`, { what: "the Train page after setup" });
      await p.clickText(".mainnav a", /^Your games$/);  // opening the library looks for new replays
      await p.waitFor(`document.querySelectorAll(".game").length === ${n + 1}`, { timeout: 30000, what: "the new replay in the list" });
    });
    await srv.api("/api/rescan", {});
  });

  it("setup page: folder that doesn't exist, choosing who you are, back to the games", T, (t) => run(t, "#/setup", async (p) => {
    await p.waitText("#view h1", /Set up Drill/);
    await p.waitText("#dirMsg", /games found/);
    assert.match(await p.text("#isoLead"), /Using the Melee ISO/);
    const dir = await p.eval(`document.querySelector("#dir").value`);
    await p.eval(`void (document.querySelector("#dir").value = "/no/such/folder")`);
    p.allow(/400 \(Bad Request\).*\/api\/config/);
    await p.click("#dirSave");
    await p.waitText("#dirErr", /That folder doesn't exist\./);
    assert.match(await p.text("#dirMsg"), /games found/);       // still on the folder that works
    await p.eval(`void (document.querySelector("#dir").value = ${JSON.stringify(dir)})`);
    await p.click("#dirSave");
    await p.waitFor(`document.querySelector("#dirErr").innerText === ""`);
    // who you are: pick the second code, the library is theirs; then back
    const codes = await p.eval(`[...document.querySelectorAll("#me option")].map((o) => o.value)`);
    assert.ok(codes.length >= 1, "the players found in the replays are offered");
    const me = await p.eval(`document.querySelector("#me").value`);
    if (codes.length > 1) {
      const other = codes.find((c) => c !== me);
      await p.eval(`(() => { const s = document.querySelector("#me"); s.value = ${JSON.stringify(other)}; s.dispatchEvent(new Event("change")); })()`);
      await p.waitFor(`document.querySelector("#me")?.value === ${JSON.stringify(other)} && !document.querySelector("#go").disabled`);
      await p.click("#go");
      await p.waitFor(`!!document.querySelector(".train")`, { what: "the Train page after setup" });
      await p.hash("#/games");
      await p.waitFor(`document.querySelector(".libhead")?.innerText.includes(${JSON.stringify(other)})`, { timeout: 20000, what: "the other player's library" });
      await srv.api("/api/config", { me });
      await p.eval(`location.reload()`);
      await p.waitFor(`document.querySelector(".libhead")?.innerText.includes(${JSON.stringify(me)})`, { timeout: 20000 });
    } else { await p.click("#go"); await p.waitFor(`!!document.querySelector(".train")`); await p.hash("#/games"); await p.waitFor(`!!document.querySelector(".libhead")`); }
  }));

  it("setup is shown when the replay folder is gone, and 'Can't reach Drill' when the server is", T, (t) => run(t, "", async (p) => {
    await p.waitText("#view h1", /Set up Drill/);
    assert.match(await p.text("#dirMsg"), /That folder doesn't exist\./);
    assert.equal(await p.eval(`document.querySelector("#go").disabled`), true);
    await p.eval(`void (window.__down = true)`);
    down = true;
    p.allow(/Failed to load resource/, /ERR_FAILED/);
    await p.hash("#/x");
    await p.waitText("#view h1", /Can't reach Drill/);
  }, { before: async (p) => {
    down = false;
    await p.route(/\/api\/status/, async ({ url }) => {
      if (down) return { status: 503, json: { error: "down" } };
      const st = await (await fetch(url)).json();
      return { json: { ...st, replay_dir: "/gone", replay_dir_exists: false, games: 0, codes: [], me: null } };
    });
  } }));
  let down = false;

  // ── the game view ──────────────────────────────────────────────────────────────────────────
  it("game view: frame steps, decision jumps, play, speed, timeline click and drag", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    const f0 = moment(A);
    assert.equal(await viewerFollows(p), f0);
    assert.match(await p.text("#moment"), /You could act here\./);
    await p.key("ArrowRight"); assert.equal(await viewerFollows(p), f0 + 1);
    await p.key("ArrowRight", { shift: true }); assert.equal(await viewerFollows(p), f0 + 11);
    await p.key("ArrowLeft"); assert.equal(await viewerFollows(p), f0 + 10);
    await p.key("ArrowLeft", { shift: true }); assert.equal(await viewerFollows(p), f0);
    await p.click("#fwd10"); await p.click("#fwd1"); await p.click("#back1"); assert.equal(await viewerFollows(p), f0 + 10);
    await p.click("#back10"); assert.equal(await viewerFollows(p), f0);
    const i = A.points.findIndex((x) => x.frame === f0);
    await p.key("]"); assert.equal(await viewerFollows(p), A.points[i + 1].frame);
    await p.key("["); await p.key("["); assert.equal(await viewerFollows(p), A.points[i - 1].frame);
    await p.click("#nextDp"); assert.equal(await viewerFollows(p), f0);
    await p.click("#prevDp"); assert.equal(await viewerFollows(p), A.points[i - 1].frame);
    // play and pause
    const at = await pageFrame(p);
    await p.key(" ");
    await p.waitFor(`window.__v.running && window.__v.frame > ${at + 20}`, { timeout: 10000, what: "the replay to play" });
    assert.equal(await p.text("#play"), "❚❚");
    await p.key(" ");
    await p.waitFor(`!window.__v.running`);
    assert.equal(await p.text("#play"), "▶");
    await viewerFollows(p);
    // speed button: 1× → ½× → ¼× → 1×; at ¼ the replay moves about 15 frames a second
    assert.equal(await p.text("#speed"), "1×");
    await p.click("#speed"); assert.equal(await p.text("#speed"), "½×");
    await p.click("#speed"); assert.equal(await p.text("#speed"), "¼×");
    const a = await pageFrame(p);
    await p.click("#play"); await sleep(2000); await p.click("#play");
    await p.waitFor(`!window.__v.running`);
    const moved = (await pageFrame(p)) - a;
    assert.ok(moved >= 15 && moved <= 45, `¼ speed for 2 s moved ${moved} frames (about 30 expected)`);
    await p.click("#speed"); assert.equal(await p.text("#speed"), "1×");
    // timeline: a click, then a drag
    const span = A.last - A.frame0;
    await p.click("#tl", { fx: 0.5 });
    let f = await viewerFollows(p);
    assert.ok(Math.abs(f - (A.frame0 + span / 2)) < span * 0.02, `a click in the middle of the timeline went to frame ${f}`);
    const b = await p.box("#tl");
    await p.mouse("mousePressed", b.x + b.w * 0.2, b.y + b.h / 2);
    await p.mouse("mouseMoved", b.x + b.w * 0.4, b.y + b.h / 2);
    await p.mouse("mouseMoved", b.x + b.w * 0.8, b.y + b.h / 2);
    await p.mouse("mouseReleased", b.x + b.w * 0.8, b.y + b.h / 2);
    f = await viewerFollows(p);
    assert.ok(Math.abs(f - (A.frame0 + span * 0.8)) < span * 0.02, `a drag to 80% of the timeline went to frame ${f}`);
    await p.mouse("mouseMoved", b.x + b.w * 0.1, b.y + b.h / 2, { buttons: 0 });       // the button is up: moving doesn't seek
    assert.equal(await pageFrame(p), f);
    // the ends
    await p.click("#tl", { fx: 0.999 }); await viewerFollows(p);
    await p.key("ArrowRight", { shift: true }); assert.equal(await viewerFollows(p), A.last);
    await p.click("#tl", { fx: 0.001 }); await p.key("ArrowLeft", { shift: true }); assert.equal(await viewerFollows(p), A.frame0);
  }));

  // The viewer says which frame it shows a moment after each seek. Taken as where the page is, an answer
  // to an earlier seek put the page back, and the next press counted from there: presses were lost.
  it("game view: quick presses each count (decision jumps, frame steps)", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    const i = A.points.findIndex((x) => x.frame === moment(A));
    assert.equal(await viewerFollows(p), A.points[i].frame);
    for (let round = 0; round < 3; round++) {
      for (let k = 0; k < 8; k++) await p.key("]");
      assert.equal(await pageFrame(p), A.points[i + 8].frame, "eight presses of ] are eight decisions on");
      assert.equal(await viewerFollows(p), A.points[i + 8].frame);
      for (let k = 0; k < 8; k++) await p.key("[");
      assert.equal(await pageFrame(p), A.points[i].frame, "eight presses of [ are eight decisions back");
      for (let k = 0; k < 12; k++) await p.key("ArrowRight");
      assert.equal(await pageFrame(p), A.points[i].frame + 12, "twelve presses of → are twelve frames on");
      for (let k = 0; k < 12; k++) await p.key("ArrowLeft");
      assert.equal(await viewerFollows(p), A.points[i].frame);
    }
  }));

  // A click on the 3D view gave it the keyboard: Space, the arrows, [ ], M, T and Esc did nothing after it.
  it("game view: the keys still work after a click on the 3D view", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    const f0 = await viewerFollows(p);
    const back = () => p.waitFor(`document.activeElement?.id !== "player"`, { timeout: 3000, what: "the page to take the keyboard back from the 3D view" });
    await p.click("#player", { fx: 0.5, fy: 0.5 });
    await back();
    await p.key("ArrowRight");
    assert.equal(await viewerFollows(p), f0 + 1, "→ steps a frame");
    await p.click("#player", { fx: 0.3, fy: 0.6 });
    await back();
    await p.key("]");
    assert.ok(await viewerFollows(p) > f0 + 1, "] jumps to the next decision");
    await p.click("#player", { fx: 0.5, fy: 0.5 });
    await back();
    await p.key(" ");
    await p.waitFor(`window.__v.running`, { timeout: 5000, what: "Space to play" });
    await p.key(" ");
    await p.waitFor(`!window.__v.running`, { timeout: 5000, what: "Space to pause" });
  }));

  it("game view: a game that isn't there; the very first and last frames", T, (t) => run(t, "#/game/0123456789abcdef", async (p) => {
    p.allow(/404 \(Not Found\).*\/api\/game\/0123456789abcdef/);
    await p.waitText("#view h1", /Couldn't open this page/);
    assert.match(await p.text("#view"), /That game isn't in your replay folder/);
    await p.clickText("#view a.btn", /Back to your games/);
    await p.waitFor(`document.querySelectorAll(".game").length > 0`);
    // asking at the two ends of a game: an answer or a message, never a stuck button
    for (const f of [B.frame0, B.last]) {
      await p.hash(gameHash(B, f)); await viewerUp(p);
      await p.key("m");
      await p.waitFor(`!document.querySelector("#ask").disabled && document.querySelector("#prog").hidden && (document.querySelectorAll("#opts .opt[data-g]").length > 0 || !document.querySelector("#toast").hidden)`,
        { timeout: 120000 * slow, what: `an answer or a message when asking at frame ${f}` });
      p.takeErrors().forEach((e) => assert.match(e.text, /\/api\//, `only a refused request may be logged: ${e.text}`));
      await p.hash("#/games"); await p.waitFor(`document.querySelectorAll(".game").length > 0`);
    }
  }));

  // ── what would a master do ─────────────────────────────────────────────────────────────────
  it("ask: progress, options, tries, ghost toggles, .slp, Esc and back", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    const f = moment(A);
    await p.click("#ask");
    await p.waitFor(`document.querySelector("#ask").disabled && !document.querySelector("#prog").hidden`, { what: "the progress bar" });
    await p.waitFor(`document.querySelectorAll("#opts .opt[data-g]").length > 0`, { timeout: 120000 * slow, what: "the master's options" });
    assert.equal(await p.eval(`document.querySelector("#ask").disabled`), false);
    assert.equal(await p.eval(`document.querySelector("#prog").hidden`), true);
    const txt = await p.text("#opts");
    assert.ok(txt.includes(`What the master tried from ${fine(f)}`), txt.slice(0, 200));
    assert.match(txt, /16 tries/);
    assert.match(txt, /You: /);
    // the best option is being watched: on repeat, in slow motion, inside its stretch
    assert.equal(await p.eval(`document.querySelector('#opts .opt[data-g="0"]').classList.contains("focus")`), true);
    assert.equal(await p.text("#speed"), "¼×");
    await p.waitFor(`window.__v.running`, { what: "the try to play" });
    assert.match(await p.text("#moment"), /Watching the tries from/);
    const fr = (await p.viewer()).frame;
    assert.ok(fr >= f - 20 && fr <= f + 400, `watching frame ${fr}, the moment is ${f}`);
    // the tries of the option
    const n = await p.eval(`+(document.querySelector('#opts .opt.focus .res + .res')?.innerText.match(/try 1 of (\\d+)/) || [0, 1])[1]`);
    if (n > 1) {
      await p.click(`#opts .opt.focus [data-step="1"]`);
      await p.waitText("#opts .opt.focus", /try 2 of/);
      await p.click(`#opts .opt.focus [data-step="-1"]`); await p.click(`#opts .opt.focus [data-step="-1"]`);
      await p.waitText("#opts .opt.focus", new RegExp(`try ${n} of ${n}`));
    }
    // each try downloads as a replay
    const slp = await p.eval(`(async () => { const a = document.querySelector("#opts .opt.focus a.dl"); const r = await fetch(a.href); const b = new Uint8Array(await r.arrayBuffer()); return { status: r.status, size: b.length, head: String.fromCharCode(...b.slice(0, 11)), name: a.download }; })()`);
    assert.equal(slp.status, 200); assert.ok(slp.size > 10000); assert.equal(slp.head, "{U\x03raw[$U#l"); assert.match(slp.name, /^branch_-?\d+_\d+\.slp$/);
    // ghost toggles (remembered), and G for both
    const on = () => p.eval(`[...document.querySelectorAll("[data-ghost]")].map((b) => b.classList.contains("on"))`);
    assert.deepEqual(await on(), [true, true]);
    await p.click(`[data-ghost="me"]`); assert.deepEqual(await on(), [false, true]);
    assert.equal(await p.eval(`localStorage.getItem("ghostMe")`), "0");
    await p.key("g"); assert.deepEqual(await on(), [false, false]);
    await p.key("g"); assert.deepEqual(await on(), [true, true]);
    // what you did; another option; Esc back to the game, the options stay
    await p.click("#opts .opt.you .lbl");
    await p.waitFor(`document.querySelector("#opts .opt.you").classList.contains("focus")`);
    if (await p.count("#opts .opt[data-g]") > 1) { await p.click(`#opts .opt[data-g="1"] .lbl`); await p.waitFor(`document.querySelector('#opts .opt[data-g="1"]').classList.contains("focus")`); }
    await p.key("Escape");
    await p.waitFor(`!document.querySelector("#opts .opt.focus") && !document.querySelector("#stopWatch") && !window.__v.running`, { what: "the try let go" });
    assert.equal(await p.text("#speed"), "1×");
    assert.match(await p.text("#opts"), /Click a line to watch it over your game\./);
    await p.key("ArrowRight"); await viewerFollows(p);          // the plain replay steps again
    await p.click(`#opts .opt[data-g="0"] .lbl`);
    await p.waitFor(`document.querySelector('#opts .opt[data-g="0"]').classList.contains("focus") && window.__v.running`);
    await p.click("#stopWatch");
    await p.waitFor(`!document.querySelector("#opts .opt.focus")`);
    // stepping out of a watched try lets go of it; the timeline too
    await p.click(`#opts .opt[data-g="0"] .lbl`); await p.waitFor(`!!document.querySelector("#opts .opt.focus")`);
    await p.click("#tl", { fx: 0.9 });
    await p.waitFor(`!document.querySelector("#opts .opt.focus")`);
    await viewerFollows(p);
  }));

  it("ask: another moment while one is running cancels the first; leaving the page cancels too", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    await p.waitText("#legend", /Going your way/, { timeout: 180000 * slow, what: "the review" });
    await swings(p);
    const frames = await p.eval(`[...document.querySelectorAll("#revList .rev")].map((b) => +b.dataset.f)`);
    let asked = 0;
    if (frames.length >= 2) {      // (the only way to ask while an ask is running: a click on another swing)
      await p.click("#revList .rev", { nth: 0 });
      await p.waitFor(`window.__api.some((r) => r.url === "/api/branch" && r.json)`, { what: "the first request to start" });
      await p.click("#revList .rev", { nth: 1 });
      await p.waitFor(`document.querySelector("#opts .summary")?.innerText.includes(${JSON.stringify(fine(frames[1]))})`, { timeout: 120000 * slow, what: "the second moment's options" });
      const posts = await p.posts(/^\/api\/branch$/);
      assert.equal(posts.length, 2);
      assert.deepEqual(posts.map((r) => r.body.frame), [frames[0], frames[1]]);
      assert.equal((await srv.api(`/api/job/${posts[0].json.id}`)).state, "cancelled");
      assert.equal(await p.eval(`document.querySelector("#ask").disabled`), false);
      assert.equal(await pageFrame(p) >= frames[1] - 20, true);
      await p.key("Escape"); await p.key("]");
      asked = 2;
    } else t.diagnostic(`only ${frames.length} swing(s) in this game: asking twice not tested`);
    // leave mid-request
    await p.key("m");
    await p.waitFor(`window.__api.filter((r) => r.url === "/api/branch" && r.json).length === ${asked + 1}`);
    await p.hash("#/games");
    await p.waitFor(`document.querySelectorAll(".game").length > 0`);
    const third = (await p.posts(/^\/api\/branch$/))[asked].json.id;
    for (let i = 0; i < 50 && (await srv.api(`/api/job/${third}`)).state !== "cancelled"; i++) await sleep(100);
    assert.equal((await srv.api(`/api/job/${third}`)).state, "cancelled");
    await sleep(1500);       // nothing of the game view still runs (a late poll would throw)
  }));

  it("test this move ×32, test what you did, and 'could you have avoided this spot?'", T, (t) => run(t, gameHash(A, moment(A, 2)), async (p) => {
    await viewerUp(p);
    await ask(p);
    await p.click(`#opts .opt.focus [data-test]`);
    await p.waitText("#tests", /Testing .* against 32 opponents/);
    assert.equal(await p.eval(`document.querySelector("[data-testyou]").disabled`), true);       // one test at a time
    await p.waitFor(`document.querySelectorAll("#tests .opt[data-t]").length === 1`, { timeout: 180000 * slow, what: "the tested move" });
    assert.match(await p.text("#tests"), /Tested moves/i);
    assert.match(await p.text("#tests .opt.focus"), /try 1 of \d+/);
    await p.click(`#tests .opt.focus [data-tstep="1"]`);
    await p.waitText("#tests .opt.focus", /try 2 of/);
    await p.click("[data-testyou]");
    await p.waitFor(`document.querySelectorAll("#tests .opt[data-t]").length === 2`, { timeout: 180000 * slow, what: "what you did, tested" });
    assert.match(await p.text("#tests"), /You: /);
    // unwatch a tested move by clicking it again
    await p.click("#tests .opt.focus .lbl");
    await p.waitFor(`!document.querySelector("#tests .opt.focus")`);
    // earlier decisions
    if (await p.exists("#goBack")) {
      await p.click("#goBack");
      await p.waitFor(`!!document.querySelector("#back .opt[data-b]") || !document.querySelector("#toast").hidden || /Could you have avoided/.test(document.querySelector("#goBack")?.innerText || "")`,
        { timeout: 180000 * slow, what: "the earlier decisions, or a message" });
      if (await p.exists("#back .opt[data-b]")) {
        assert.match(await p.text("#back"), /Before this moment/i);
        await p.click("#back .opt[data-b] .lbl");
        await p.waitFor(`document.querySelector("#back .opt[data-b]").classList.contains("focus") && window.__v.running`);
        await p.key("Escape");
        await p.waitFor(`!document.querySelector("#back .opt.focus")`);
      }
    }
    await p.key("ArrowRight"); await viewerFollows(p);
  }));

  it("review: the graph's legend, biggest swings, and the comparisons with the master", T, (t) => run(t, gameHash(B), async (p) => {
    await viewerUp(p);
    await p.waitText("#legend", /Going your way/, { timeout: 180000 * slow });
    // the swings are behind their tab, next to the Punishes list
    await swings(p);
    assert.equal(await p.eval(`document.querySelector("#punSec").hidden && !document.querySelector("#revSec").hidden`), true);
    const n = await p.count("#revList .rev");
    if (!n) { assert.match(await p.text("#revList"), /No big swings in this game\./); return; }       // (a game with no swing worth listing)
    await p.waitText("#revHead", /you vs the master/i, { timeout: 600000 * slow });
    const f = await p.eval(`+document.querySelector("#revList .rev").dataset.f`);
    await p.click("#revList .rev");
    assert.equal(await pageFrame(p), f);
    await p.waitFor(`document.querySelector("#opts .summary")?.innerText.includes(${JSON.stringify(fine(f))})`, { timeout: 120000 * slow, what: "the options for the swing" });
  }));

  // ── try it yourself, practice ──────────────────────────────────────────────────────────────
  it("try it yourself: Cancel before Start leaves the game view working", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    for (const how of ["Escape", "button"]) {
      await p.key("t");
      await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow, what: "the live panel" });
      assert.equal(await p.eval(`document.querySelector("#ask").disabled && document.querySelector("#tryIt").disabled`), true);
      if (how === "Escape") await p.key("Escape"); else await p.click(".liveCancel");
      await p.waitFor(`!document.querySelector("#opts .live") && !document.querySelector("#ask").disabled && !document.querySelector("#tryIt").disabled`, { what: "the panel closed" });
      // the picture follows the page again (it didn't: the viewer ignored every seek after this)
      await p.key("]"); await viewerFollows(p, "the viewer to follow a decision jump after Cancel");
      await p.key("ArrowRight"); await viewerFollows(p);
      await p.click("#tl", { fx: 0.3 }); await viewerFollows(p, "the viewer to follow a timeline click after Cancel");
    }
    // cancelled while the moment was still getting ready
    await p.key("t"); await p.key("Escape");
    await p.waitFor(`!document.querySelector("#opts .live") && !document.querySelector("#ask").disabled`);
    await p.key("["); await viewerFollows(p);
    await sleep(1500);
  }));

  it("try it yourself: reloading the page at the Start panel doesn't leave the server waiting", T, (t) => run(t, gameHash(B, moment(B, 4)), async (p) => {
    await viewerUp(p);
    await p.key("t");
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    const id = (await p.posts(/^\/api\/live$/))[0].json.id;
    leftover.push(id);
    await p.eval(`void location.reload()`);
    await p.waitFor(`!document.querySelector(".liveGo") && window.__v && window.__v.loaded > 0 && document.querySelector("#over")?.hidden === true`, { timeout: 60000, what: "the page to come back" });
    let state = "ready";
    for (let i = 0; i < 30 && state === "ready"; i++) { state = await srv.api(`/api/live/${id}`).then((x) => x.state, () => "gone"); await sleep(100); }
    assert.notEqual(state, "ready", "the attempt was stopped when the page went away");
    await ask(p);
  }));

  it("try it yourself: countdown, result, Again, Watch it twice, Done", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    const f = moment(A);
    await ask(p);
    await p.click(`#opts .opt.focus [data-try]`);
    await startLive(p);
    await p.waitText(".liveMsg", /Get ready… \d\.\d s/, { timeout: 30000 });
    await p.waitText(".liveMsg", /Your turn!/, { timeout: 30000 });
    assert.ok((await p.viewer()).frame >= f, "the game is past the moment when it's your turn");
    await p.waitFor(RESULT, { timeout: 60000, what: "the attempt's result" });
    assert.ok(await noStuckViewer(p));
    let txt = await liveText(p);
    assert.match(txt, /You, just now\n[+-]?\d+/);
    assert.match(txt, /The master \(/);
    assert.match(txt, /This attempt: dealt [\d.]+%, took [\d.]+%/);
    const live1 = (await p.posts(/^\/api\/live$/))[0];
    assert.deepEqual(live1.body.follow, { job: (await p.posts(/^\/api\/branch$/))[0].json.id, try: live1.body.follow.try });
    const st = await srv.api(`/api/live/${live1.json.id}`).catch(() => null);
    if (st) assert.ok((await p.viewer()).frame >= st.end - 3, "the viewer got the attempt's frames to its end");
    // Again (it hung here: the second attempt's lead-in is the same replay as the first's)
    await p.key("r");
    await startLive(p);
    await p.waitFor(`${RESULT} || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 60000, what: "the second attempt's result" });
    assert.ok(await noStuckViewer(p), "the viewer loaded the second attempt");
    await p.click(".liveAgain");
    await startLive(p);
    await p.waitFor(`${RESULT} || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 60000, what: "the third attempt's result" });
    assert.ok(await noStuckViewer(p), "the viewer loaded the third attempt");
    // the attempt downloads
    const slp = await p.eval(`(async () => { const a = [...document.querySelectorAll("#opts a.btn")].find((a) => /Save/.test(a.innerText)); const r = await fetch(a.href); return { status: r.status, size: (await r.arrayBuffer()).byteLength }; })()`);
    assert.equal(slp.status, 200); assert.ok(slp.size > 10000);
    // Watch it, twice (the second is a load of the replay already shown)
    for (let i = 0; i < 2; i++) {
      await p.click(".liveWatch");
      await p.waitFor(`window.__v.running && window.__v.frame >= ${f - 20}`, { timeout: 15000, what: `the attempt to play (Watch it, time ${i + 1})` });
      await sleep(700);
    }
    const a = (await p.viewer()).frame; await sleep(1200);
    assert.notEqual((await p.viewer()).frame, a, "the attempt is still playing after the second Watch it");
    // Done: the game is back, with the options
    await p.key("Escape");
    await p.waitFor(`document.querySelectorAll("#opts .opt[data-g]").length > 0 && !document.querySelector("#ask").disabled`);
    await p.key("ArrowRight"); await viewerFollows(p, "the game replay to be back after Done");
    await p.click("#tl", { fx: 0.7 }); await viewerFollows(p);
  }));

  it("try it yourself: Esc while playing; T with no option; speeds offered are those the bot keeps up with", T, (t) => run(t, gameHash(B, moment(B)), async (p) => {
    await viewerUp(p);
    await p.click("#tryIt");
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    const id = (await p.posts(/^\/api\/live$/))[0].json.id;
    const st = await srv.api(`/api/live/${id}`);
    assert.deepEqual(await p.eval(`[...document.querySelectorAll("[data-sp]")].map((b) => b.innerText)`), liveSpeeds(st.max_speed, false).map(([, n]) => n));
    assert.equal(await p.eval(`document.querySelectorAll("[data-sp].on").length`), 1);
    assert.match(await liveText(p), /You take over at/);
    assert.match(await liveText(p), /Controller:/);
    await p.key("Enter");                                    // Start
    await p.waitText(".liveMsg", /Your turn!/, { timeout: 30000 });
    await p.key("Escape");
    await p.waitFor(`!document.querySelector("#opts .live") && !document.querySelector("#tryIt").disabled`, { what: "the attempt stopped" });
    let state = "live";
    for (let k = 0; k < 30 && state === "live"; k++) { state = await srv.api(`/api/live/${id}`).then((x) => x.state, () => "gone"); await sleep(100); }
    assert.notEqual(state, "live", "the server stopped the attempt");
    await p.key("]"); await viewerFollows(p, "the game replay to be back after Esc mid-attempt");
    // and the Stop button
    await p.key("t"); await startLive(p);
    await p.waitText(".liveMsg", /Get ready|Your turn/, { timeout: 30000 });
    await p.click(".liveStop");
    await p.waitFor(`!document.querySelector("#opts .live")`);
    await p.key("["); await viewerFollows(p);
  }));

  it("practice: reps follow each other, tally, pause, skip, stop mid-rep, practice again, Done", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    await ask(p);
    const target = await p.eval(`document.querySelector("#opts .opt.focus .lbl").innerText.replace(/\\s*best$/i, "").trim()`);
    await p.click(`#opts .opt.focus [data-practice]`);
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    assert.ok((await liveText(p)).toLowerCase().includes(`practice: ${target}`.toLowerCase()), await liveText(p));
    // practice isn't offered below half speed (unless the bot can't keep up with even that here: then its top speed only)
    { const top = (await srv.api(`/api/live/${(await p.posts(/^\/api\/live$/))[0].json.id}`)).max_speed;
      const offered = await p.eval(`[...document.querySelectorAll("[data-sp]")].map((b) => +b.dataset.sp)`);
      assert.deepEqual(offered, liveSpeeds(top, true).map(([v]) => v));
      assert.ok(top < 0.5 ? offered.length === 1 : offered.every((v) => v >= 0.5), `practice isn't offered below half speed: ${offered} (the bot's top speed here: ${top})`); }
    await p.click(".liveGo");
    const rep = (n) => p.waitFor(`/rep ${n}\\b/.test(document.querySelector(".rephead")?.innerText || "") && !!document.querySelector(".liveMsg") || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 30000, what: `rep ${n} to start` });
    const done = (n) => p.waitFor(`/rep ${n} done/.test(document.querySelector(".rephead")?.innerText || "")`, { timeout: 60000, what: `rep ${n} to end` });
    await rep(1); await done(1);
    assert.match(await p.text(".tally"), new RegExp(`^[01] of 1 landed it \\(`));
    assert.match(await p.text(".tally"), /One rep has about ±8 of luck in it/);
    assert.match(await p.text(".repNext"), /Next rep in \d\.\d s/);
    // rep 2 and rep 3 start by themselves (rep 3 hung: its lead-in is the same replay as rep 2's)
    await rep(2); assert.ok(await noStuckViewer(p), "rep 2 loaded");
    await p.waitText(".liveMsg", /Your turn!/, { timeout: 20000 });
    await done(2);
    await rep(3); await sleep(300); assert.ok(await noStuckViewer(p));
    await p.waitText(".liveMsg", /Your turn!/, { timeout: 20000, what: "rep 3 to be played (the viewer took its lead-in)" });
    await done(3);
    let tally = await p.text(".tally");
    assert.match(tally, /^[0-3] of 3 landed it/);
    assert.match(tally, /average [+-]?\d+ ±\d+/);                 // the ± shows from 3 reps on
    assert.match(tally, /So far: |One rep/);
    assert.equal(await p.count(".repline"), 3);
    // Space pauses the wait, Space goes on
    await p.key(" ");
    await p.waitText(".repNext", /Paused/);
    await sleep(3000);
    assert.match(await p.text(".repNext"), /Paused/);
    assert.match(await p.text(".repPause"), /Go on/);
    await p.key(" ");
    await rep(4); await done(4);
    // Enter skips the wait
    assert.match(await p.text(".repNext"), /Next rep in/);
    await p.key("Enter");
    await p.waitFor(`!/Next rep in/.test(document.querySelector(".repNext")?.innerText || "")`, { timeout: 400, poll: 30, what: "Enter to end the wait at once" });
    await rep(5);
    // Esc in the middle of a rep: the tally of the reps played
    await p.waitText(".liveMsg", /Your turn!/, { timeout: 20000 });
    await p.key("Escape");
    await p.waitFor(`!!document.querySelector(".liveAgain")`, { what: "the practice summary" });
    assert.equal(await p.count(".repline"), 4);
    assert.match(await p.text(".tally"), /^[0-4] of 4 landed it/);
    assert.equal(await p.eval(`document.querySelector("#ask").disabled`), false);
    // Watch the last rep; Practice again; Esc at its setup; the options are back
    await p.click(".liveWatch");
    await p.waitFor(`window.__v.running`, { timeout: 15000, what: "the last rep to play" });
    await p.key("r");
    await startLive(p);
    await rep(1); await done(1);
    await p.key(" "); await p.waitText(".repNext", /Paused/); await sleep(2500);      // (the next rep is ready on the server by now)
    await p.click(".liveStop");                                  // Done, between reps
    await p.waitFor(`!!document.querySelector(".liveAgain")`);
    assert.equal(await p.count(".repline"), 1);
    await p.click(".liveDone");
    await p.waitFor(`document.querySelectorAll("#opts .opt[data-g]").length > 0`);
    await p.key("ArrowRight"); await viewerFollows(p, "the game replay to be back after practice");
    // the rep that was ready and never played is stopped on the server: left there, it kept every
    // later request waiting (asking the master never answered)
    const last = (await p.posts(/^\/api\/live$/)).at(-1).json.id;
    let state = "ready";
    for (let i = 0; i < 30 && state === "ready"; i++) { state = await srv.api(`/api/live/${last}`).then((x) => x.state, () => "gone"); await sleep(100); }
    assert.notEqual(state, "ready", "the unplayed rep was stopped");
    await p.key("Escape"); await p.key("]"); await p.key("]");
    await ask(p);
  }));

  it("practice at ¾ speed: the pick is kept from rep to rep", T, (t) => run(t, gameHash(B, moment(B)), async (p) => {
    await viewerUp(p);
    await ask(p);
    await p.click(`#opts .opt.focus [data-practice]`);
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    assert.deepEqual(await p.eval(`[...document.querySelectorAll("[data-sp]")].map((b) => b.innerText)`), ["Full speed", "¾", "½"]);
    await p.clickText("[data-sp]", /¾/);
    assert.equal(await p.eval(`document.querySelector("[data-sp].on").innerText`), "¾");
    await p.click(".liveGo");
    for (const n of [1, 2, 3]) {
      await p.waitFor(`/rep ${n} done/.test(document.querySelector(".rephead")?.innerText || "") || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 90000, what: `rep ${n} to end` });
      assert.ok(await noStuckViewer(p));
      if (n < 3) await p.key("Enter");
    }
    await p.key("Escape"); await p.click(".liveDone");
    const go = await p.posts(/^\/api\/live\/\w+\/go$/);
    assert.deepEqual(go.map((r) => r.body.speed), [0.75, 0.75, 0.75]);
  }, { before: async (p) => {
    // a bot that keeps up with full speed on this machine, whatever its load (the server still plays at what it can)
    await p.route(/\/api\/live\/\w+$/, async ({ url, method }) => (method === "GET" ? { json: { ...(await (await fetch(url)).json()), max_speed: 1 } } : null));
  } }));

  it("try this yourself → Esc → another option → Practice this, three times over (the viewer hang)", T, (t) => run(t, gameHash(A, moment(A, 1)), async (p) => {
    await viewerUp(p);
    await ask(p);
    const groups = await p.count("#opts .opt[data-g]");
    // watch option g (a click on the one being watched lets go of it: the master may have one answer only)
    const pick = async (g) => {
      const on = `document.querySelector('#opts .opt[data-g="${g}"]').classList.contains("focus")`;
      if (!(await p.eval(on))) await p.click(`#opts .opt[data-g="${g}"] .lbl`);
      await p.waitFor(on, { what: `option ${g + 1} to be the one watched` });
    };
    for (let round = 0; round < 3; round++) {
      const g = round % groups;
      await pick(g);
      await p.click(`#opts .opt.focus [data-try]`);
      await startLive(p);
      if (round === 1) { await p.waitText(".liveMsg", /Your turn!/, { timeout: 30000 }); await p.key("Escape"); }      // Esc while playing
      else { await p.waitFor(`${RESULT} || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 60000, what: `round ${round + 1}: the attempt's result` }); assert.ok(await noStuckViewer(p)); await p.key("Escape"); }
      await p.waitFor(`document.querySelectorAll("#opts .opt[data-g]").length > 0 && !document.querySelector("#opts .live")`, { what: "the options back" });
      assert.equal(await pageFrame(p), moment(A, 1), "the page is back at the moment at once");
      await pick((g + 1) % groups);
      await p.click(`#opts .opt.focus [data-practice]`);
      await startLive(p);
      for (const n of [1, 2, 3]) {
        await p.waitFor(`/rep ${n}\\b/.test(document.querySelector(".rephead")?.innerText || "") && /Your turn!/.test(document.querySelector(".liveMsg")?.innerText || "") || /isn't responding/.test(document.querySelector("#opts").innerText)`,
          { timeout: 60000, what: `round ${round + 1}: rep ${n} to be played` });
        assert.ok(await noStuckViewer(p), `round ${round + 1}: the viewer took rep ${n}`);
        if (n < 3) { await p.waitFor(`/rep ${n} done/.test(document.querySelector(".rephead")?.innerText || "")`, { timeout: 60000 }); await p.key("Enter"); }
      }
      await p.key("Escape");                                     // mid-rep: the tally
      await p.waitFor(`!!document.querySelector(".liveDone")`);
      await p.key("Escape");                                     // and back to the options
      await p.waitFor(`document.querySelectorAll("#opts .opt[data-g]").length > 0 && !document.querySelector("#opts .live")`);
      await p.key("Escape");                                     // let go of the watched try
      await p.key("ArrowRight"); await viewerFollows(p, `round ${round + 1}: the game replay to be back`);
    }
  }));

  // ── lab, patterns ──────────────────────────────────────────────────────────────────────────
  it("lab: set up, play it out, the same try twice, continue from here, try it yourself", T, (t) => run(t, gameHash(B, moment(B)), async (p) => {
    await viewerUp(p);
    let n0 = (await p.viewer()).loaded;
    await p.click("#toLab");
    await p.waitFor(`document.querySelectorAll("#ed .fighter").length === 2 && window.__v.loaded > ${n0}`, { timeout: 60000, what: "the lab" });
    assert.match(await p.eval(`location.hash`), new RegExp(`^#/lab/${B.id}\\?f=${moment(B)}$`));
    // percent, a state, a drag (Reset puts back the game's own positions: a fighter in the air is back in the air)
    const orig = await p.eval(`document.querySelector("#ed .fighter").getAttribute("transform")`);
    await p.eval(`(() => { const i = document.querySelector("#pcts input"); i.value = 80; i.dispatchEvent(new Event("input")); })()`);
    assert.equal(await p.text("#pcts b"), "80%");
    await p.clickText("#pcts [data-st]", /Standing/);
    const box = await p.box("#ed .fighter ellipse");
    const tr0 = await p.eval(`document.querySelector("#ed .fighter").getAttribute("transform")`);
    await p.mouse("mousePressed", box.x + box.w / 2, box.y + box.h / 2);
    await p.mouse("mouseMoved", box.x + box.w / 2 + 30, box.y + box.h / 2);
    await p.mouse("mouseReleased", box.x + box.w / 2 + 30, box.y + box.h / 2);
    assert.notEqual(await p.eval(`document.querySelector("#ed .fighter").getAttribute("transform")`), tr0, "the fighter moved");
    await p.click("#reset");
    assert.equal(await p.eval(`document.querySelector("#ed .fighter").getAttribute("transform")`), orig);
    // play it out
    await p.click("#go");
    await p.waitFor(`document.querySelectorAll("#opts .opt[data-i]").length > 0 || !document.querySelector("#toast").hidden`, { timeout: 180000 * slow, what: "the play-outs" });
    assert.equal(await toastText(p), "");
    const n = await p.count("#opts .opt[data-i]");
    assert.equal(n, 6);
    await p.waitFor(`window.__v.running && /into try 1/.test(document.querySelector("#clock").innerText)`, { timeout: 15000, what: "try 1 to play" });
    await p.click("#opts .opt[data-i]", { nth: 1 });
    await p.waitFor(`window.__v.running && /into try 2/.test(document.querySelector("#clock").innerText)`, { timeout: 15000, what: "try 2 to play" });
    // the try already shown, clicked again: it plays from its start again, and the view still takes seeks
    await sleep(1500);
    const before = (await p.viewer()).frame;
    await p.click("#opts .opt[data-i]", { nth: 1 });
    await p.waitFor(`window.__v.frame < ${before}`, { timeout: 5000, what: "the try to start over when clicked again" });
    await p.waitFor(`window.__v.running`, { timeout: 5000 });
    await p.key(" "); await p.waitFor(`!window.__v.running`);
    const at = (await p.viewer()).frame;
    await p.click("#fwd1");
    await p.waitFor(`window.__v.frame === ${at + 1}`, { timeout: 5000, what: "a frame step after clicking the shown try again" });
    // continue from here
    await p.waitFor(`!document.querySelector("#cont").disabled`);
    await p.click("#cont");
    await p.waitFor(`document.querySelector("#prog").hidden === false`);
    await p.waitFor(`document.querySelector("#prog").hidden && document.querySelectorAll("#opts .opt[data-i]").length > 0 && !document.querySelector("#go").disabled`, { timeout: 180000 * slow, what: "the continued play-outs" });
    assert.equal(await toastText(p), "");
    // .slp of a try
    assert.equal(await p.eval(`fetch(document.querySelector("#opts a.dl").href).then((r) => r.status)`), 200);
    // try it yourself from the setup, twice, then Done: the play-outs are listed again
    await p.click("#tryLab");
    await startLive(p);
    await p.waitFor(`${RESULT} || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 90000, what: "the lab attempt's result" });
    assert.ok(await noStuckViewer(p));
    await p.key("r");
    await startLive(p);
    await p.waitFor(`${RESULT} || /isn't responding/.test(document.querySelector("#opts").innerText)`, { timeout: 90000, what: "the second lab attempt's result" });
    assert.ok(await noStuckViewer(p), "the viewer loaded the second lab attempt");
    await p.key("Escape");
    await p.waitFor(`document.querySelectorAll("#opts .opt[data-i]").length > 0 && !document.querySelector("#tryLab").disabled`);
    await p.waitFor(`window.__v.running`, { timeout: 15000, what: "the try to play again after the attempt" });
    // Esc at the live setup with no play-out yet: the game is back and steps
    n0 = (await p.viewer()).loaded;
    await p.hash(`#/lab/${B.id}?f=${moment(B, 3)}`);
    await p.waitFor(`document.querySelectorAll("#ed .fighter").length === 2 && window.__v.loaded > ${n0}`, { timeout: 60000, what: "the lab at another moment" });
    await p.click("#tryLab");
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    await p.key("Escape");
    await p.waitFor(`!document.querySelector("#opts .live")`);
    const f = (await p.viewer()).frame;
    await p.click("#fwd1");
    await p.waitFor(`window.__v.frame === ${f + 1}`, { timeout: 5000, what: "a frame step after cancelling the lab's Try it yourself" });
  }));

  // ── notices ────────────────────────────────────────────────────────────────────────────────
  // The Lab's frame buttons counted from the frame the viewer last reported, so quick presses were lost.
  it("lab: quick presses on the frame buttons each count", T, (t) => run(t, `#/lab/${B.id}?f=${moment(B)}`, async (p) => {
    await p.waitFor(`document.querySelectorAll("#ed .fighter").length === 2 && window.__v.loaded > 0`, { timeout: 60000, what: "the lab" });
    const f = moment(B);
    await p.waitFor(`window.__v.frame === ${f}`, { timeout: 20000, what: "the viewer at the moment" });
    for (let round = 0; round < 3; round++) {
      for (let k = 0; k < 12; k++) await p.click("#fwd1", { steady: false });
      assert.ok((await p.text("#clock")).includes(fine(f + 12)), `twelve presses of › are twelve frames on: ${await p.text("#clock")}`);
      await p.waitFor(`window.__v.frame === ${f + 12}`, { timeout: 8000, what: "the viewer twelve frames on" });
      for (let k = 0; k < 12; k++) await p.click("#back1", { steady: false });
      assert.ok((await p.text("#clock")).includes(fine(f)), `twelve presses of ‹ are twelve frames back: ${await p.text("#clock")}`);
      await p.waitFor(`window.__v.frame === ${f}`, { timeout: 8000, what: "the viewer back at the moment" });
    }
    await sleep(700);        // (no late answer puts the page somewhere else)
    assert.ok((await p.text("#clock")).includes(fine(f)));
  }));

  // ── punishes ───────────────────────────────────────────────────────────────────────────────
  it("punishes: the list, its filters, a row seeks and opens to its moves, a link opens a hit", T, async (t) => {
    const K = await knockdown(), g = K ? K.g : A;
    const convs = K ? K.convs : (await srv.api(`/api/punishes/${A.id}`)).conversions;
    const mine = convs.filter((c) => c.by === "me" && !c.laser_only), theirs = convs.filter((c) => c.by === "opp" && !c.laser_only);
    if (!mine.length) return t.skip("the player has no punish in this game");
    await run(t, `#/game/${g.id}`, async (p) => {
      await viewerUp(p);
      await punishes(p);
      assert.equal(await p.eval(`!document.querySelector("#punSec").hidden && document.querySelector("#revSec").hidden`), true);
      // the tab is kept from game to game
      await swings(p); await p.eval(`location.reload()`); await viewerUp(p);
      assert.equal(await p.eval(`document.querySelector("#punSec").hidden`), true);
      await punishes(p);
      // the player's conversions, in order, without the laser-only ones: time, moves, damage, percent, how it ended
      assert.deepEqual(await p.eval(`[...document.querySelectorAll("#punList .pun")].map((r) => +r.dataset.s)`), mine.map((c) => c.start_frame));
      const rows = await p.eval(`[...document.querySelectorAll("#punList .punrow")].map((r) => r.innerText)`);
      mine.forEach((c, i) => {
        for (const part of [tenth(c.start_frame), punishText(c), `${Math.round(c.damage)}%`, `${Math.round(c.start_pct)}% → ${Math.round(c.end_pct)}%`, c.did_kill ? "kill" : c.ended === "attacker died" ? "you died" : c.ended])
          assert.ok(rows[i].includes(part), `row ${i} says ${JSON.stringify(part)}: ${JSON.stringify(rows[i])}`);
        assert.equal(/free \d+ frames before them/.test(rows[i]), !c.did_kill && c.ending.advantage >= 10, `row ${i}: ${JSON.stringify(rows[i])}`);
        if (!c.did_kill && c.ending.advantage >= 10) assert.ok(rows[i].includes(`free ${c.ending.advantage} frames before them`));
      });
      const broken = mine.find((c) => c.moves.some((m) => m.next_true === false));
      if (broken) assert.match(punishText(broken), / \| > /);
      // kills and drops are told apart; "Not a kill" leaves the drops; "Theirs" lists the opponent's
      assert.equal(await p.count("#punList .pun.killed"), mine.filter((c) => c.did_kill).length);
      assert.equal(await p.count("#punList .pun.dropped"), mine.filter((c) => !c.did_kill).length);
      await p.click(`#punFilter [data-pf="drops"]`);
      assert.deepEqual(await p.eval(`[...document.querySelectorAll("#punList .pun")].map((r) => +r.dataset.s)`), mine.filter((c) => !c.did_kill).map((c) => c.start_frame));
      await p.click(`#punFilter [data-pf="opp"]`);
      assert.deepEqual(await p.eval(`[...document.querySelectorAll("#punList .pun")].map((r) => +r.dataset.s)`), theirs.map((c) => c.start_frame));
      if (theirs.find((c) => c.moves.length)) {     // an opponent's punish opens too, with nothing to practice
        await punRow(p, theirs.find((c) => c.moves.length));
        assert.ok(await p.count("#punList .pun.open .punmove") > 0);
        assert.equal(await p.exists("#punList [data-prac]"), false);
      }
      await p.click(`#punFilter [data-pf="all"]`);
      // a row: the viewer goes to a second before it, and it opens to its moves, the last one chosen
      const c = K ? K.conv : mine.find((c) => c.moves.length) || mine[0];
      await punRow(p, c);
      assert.equal(await pageFrame(p), lead(g, c));
      assert.equal(await viewerFollows(p), lead(g, c));
      assert.equal((await p.viewer()).running, false);
      assert.equal(await p.count("#punList .pun.open .punmove"), c.moves.length);
      if (c.moves.length) {
        const lastMove = c.moves[c.moves.length - 1];
        assert.equal(await p.eval(`+document.querySelector("#punList .punmove.on").dataset.m`), lastMove.script_start);
        assert.match(await p.text("#punList .punmove.on"), /Practice from this hit/);
        // another move: chosen, and the viewer goes to just before that hit
        const m = c.moves[0];
        await punMove(p, m);
        assert.equal(await p.eval(`+document.querySelector("#punList .punmove.on").dataset.m`), m.script_start);
        assert.equal(await viewerFollows(p), Math.max(g.frame0, m.frame - 30));
        assert.equal((await p.posts(/^\/api\/(live|branch)$/)).length, 0, "looking at a punish asks for nothing");
      }
      await punRow(p, c);       // (a second click closes it)
      assert.equal(await p.count("#punList .pun.open"), 0);
      // the keys still step from there
      const f = await pageFrame(p);
      await p.key("ArrowRight"); await p.key("ArrowRight");
      assert.equal(await viewerFollows(p), f + 2);
      // a link to a hit opens its row with that hit chosen, a second before the punish; it starts nothing
      if (c.moves.length) {
        const m = c.moves[0];
        await p.hash(`#/game/${g.id}?punish=${m.script_start}`);
        await p.waitFor(`+document.querySelector("#punList .punmove.on")?.dataset.m === ${m.script_start}`, { timeout: 60000, what: "the hit of the link, chosen" });
        await viewerUp(p);
        assert.equal(await p.eval(`+document.querySelector("#punList .pun.open").dataset.s`), c.start_frame);
        assert.match(await p.text("#punList .punmove.on"), /Practice from this hit/);
        assert.equal(await viewerFollows(p), lead(g, c));
        assert.equal(await p.exists(".live"), false);
        assert.equal((await p.posts(/^\/api\/(live|branch)$/)).length, 0, "nothing was started");
      }
      // a link to a frame that is no hit of the player's says so
      await p.hash(`#/game/${g.id}?punish=999999`);
      await p.waitFor(`/That hit isn't in this game's punishes\./.test(document.querySelector("#toast").innerText) && !document.querySelector("#toast").hidden`, { timeout: 60000, what: "the notice" });
      assert.equal(await p.exists(".live"), false);
    });
  });

  // ── Train: the front page ──────────────────────────────────────────────────────────────────
  // the front page's numbers, as /api/train gives them (stubbed: a library of 2,104 games)
  const opps = [["FALCO", "Falco", 5210, 0.18], ["FOX", "Fox", 3120, 0.27], ["MARTH", "Marth", 1502, 0.31], ["SHEIK", "Sheik", 990, 0.22], ["CPTFALCON", "Captain Falcon", 801, 0.29],
                ["PEACH", "Peach", 640, 0.2], ["PUFF", "Jigglypuff", 412, 0.33], ["DOC", "Dr. Mario", 300, 0.25]].map(([char, name, total, rate]) => ({ char, name, total, rate }));
  const TRAIN = {
    ready: true, indexed: 2104, games: 2104,
    kinds: [
      { kind: "techchase", name: "Tech chases", blurb: "Your hit puts them on the floor. Cover the tech or the getup.", total: 12975, punished: 3114, late: 2595, none: 7266, rate: 0.24,
        graded: 90, real: 41, grading: true, by_opp: opps, packs: [{ char: "SHEIK", name: "Sheik", total: 48 }, { char: "YOSHI", name: "Yoshi", total: 51 }],
        by_move: [{ move: "down throw", total: 4000, rate: 0.31 }, { move: "down air", total: 2500, rate: 0.2 }],
        by_their: [{ their: "tech in place", total: 3000, rate: 0.4 }, { their: "tech away", total: 2800, rate: 0.12 }] },
      { kind: "followup", name: "Follow-ups", blurb: "Your hit lands and you are free in time. Hit them again before they get out.", total: 20110, punished: 9050, late: 4022, none: 7038, rate: 0.45,
        graded: 0, real: 0, grading: false, by_opp: opps.slice(0, 2), by_move: [{ move: "shine", total: 6000, rate: 0.65 }] },
      { kind: "missed", name: "Openings", blurb: "They roll, spot dodge, miss a grab or whiff a smash next to you. Punish it.", total: 0, punished: 0, late: 0, none: 0, rate: 0, by_opp: [], by_move: [] },
    ],
    practice: { reps: 40, by_kind: { techchase: { reps: 40, punished: 22, rate: 0.55 } }, recent: [] },
  };
  // a page whose drill and Train choices are as on a first visit
  const fresh = (p) => p.init(`if (window === window.top && !sessionStorage.getItem("__fresh")) { sessionStorage.setItem("__fresh", "1"); for (const k of ["drillOpts", "drillStay", "trainSel"]) localStorage.removeItem(k); }`);
  const cardText = (p, n) => p.eval(`document.querySelectorAll(".kind")[${n}].innerText`);
  const startText = (p, n) => p.eval(`document.querySelectorAll(".kind .start")[${n}].innerText.replace(/\\s+/g, " ")`);

  it("train home: opens to the cards with the player's numbers; pick an opponent and a move; Start", T, (t) => {
    const decks = [];
    return run(t, "", async (p) => {
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`, { timeout: 30000, what: "the three cards" });
      assert.equal(await p.text(".mainnav a.on"), "Train");
      assert.equal(await p.text("#indexing"), "2,104 games read");
      // a card: the name, the real numbers, the split by opponent, by move and by what they did, what was practiced
      let c = await cardText(p, 0);
      for (const part of ["Tech chases", "Cover the tech or the getup", "24%", "You punished 24% of 12,975", "punished 3,114", "late 2,595", "nothing 7,266",
                          "Falco", "18%", "5,210", "down throw", "31%", "tech away", "12%", "41 real drops found so far", "still checking", "Practiced: 40 reps, 55% punished"])
        assert.ok(c.includes(part), `the card says ${JSON.stringify(part)}: ${JSON.stringify(c)}`);
      c = await cardText(p, 1);
      for (const part of ["Follow-ups", "You punished 45% of 20,110", "shine"]) assert.ok(c.includes(part), `${part}: ${c}`);
      assert.ok(!/real drop|Practiced/.test(c), "nothing graded, nothing practiced: no line for it");
      // a kind with nothing in the games can't be started
      assert.match(await cardText(p, 2), /None in your games yet/);
      assert.equal(await p.eval(`document.querySelectorAll(".kind .start")[2].disabled`), true);
      // the opponents: the six most common, the rest behind "Show all"
      const rows = (what) => p.eval(`[...document.querySelectorAll('.kind')[0].querySelectorAll('.split[data-what="${what}"] .srow')].map((r) => r.querySelector(".nm").innerText)`);
      assert.deepEqual(await rows("opp"), opps.slice(0, 6).map((o) => o.name));
      await p.clickText(".kind .more", /Show all 8/);
      assert.deepEqual(await rows("opp"), opps.map((o) => o.name));
      // pick an opponent, a move, and everything instead of the drops: the Start button says what it starts
      assert.equal(await startText(p, 0), "Start Dropped tech chases");
      await p.clickText(`.kind .split[data-what="opp"] .srow`, /Dr\. Mario/);
      await p.clickText(`.kind .split[data-what="move"] .srow`, /down air/);
      assert.equal(await startText(p, 0), "Start Dropped tech chases vs Dr. Mario · down air");
      await p.clickText(".kind .chip", /^Everything$/);
      assert.equal(await startText(p, 0), "Start All tech chases vs Dr. Mario · down air");
      assert.deepEqual(await p.eval(`[...document.querySelectorAll(".kind")[0].querySelectorAll(".srow.on .nm")].map((e) => e.innerText)`), ["Dr. Mario", "down air"]);
      // what they did is only shown, not picked
      assert.equal(await p.eval(`[...document.querySelectorAll('.kind .split[data-what="their"] .srow')].every((r) => r.disabled)`), true);
      // the pick is kept; a second click on a row takes it back
      await p.eval(`location.reload()`);
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`);
      assert.equal(await startText(p, 0), "Start All tech chases vs Dr. Mario · down air");
      await p.clickText(`.kind .split[data-what="move"] .srow`, /down air/);
      assert.equal(await startText(p, 0), "Start All tech chases vs Dr. Mario");
      // Start: the drill on that kind and opponent, and its deck is asked for with them
      await p.click(".kind .start");
      await p.waitFor(`location.hash === "#/train/techchase?opp=DOC&only=all"`, { what: "the drill's route" });
      await p.waitText("#view h1", /Nothing to practice here/);
      const q = new URL(decks[0]).searchParams;
      assert.deepEqual([q.get("kind"), q.get("opp"), q.get("move"), q.get("only"), q.get("n")], ["techchase", "DOC", null, "all", "30"]);
      assert.equal((await p.posts(/^\/api\/live$/)).length, 0);
      await p.clickText("#view a.btn", /Back to Train/);
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`);
      // opponents from the bot games (practice packs), marked as such: one of them instead of one's own games
      assert.match(await cardText(p, 0), /FROM BOT GAMES\s+Sheik 48\s+Yoshi 51/i);
      assert.equal(await p.count(`.kind .split[data-what="pack"]`), 1, "only the kind that has packs shows them");
      await p.clickText(`.kind .split[data-what="pack"] .chip`, /Sheik/);
      assert.equal(await startText(p, 0), "Start Tech chases vs Sheik · bot games");
      assert.deepEqual(await p.eval(`[...document.querySelectorAll(".kind")[0].querySelectorAll(".split .on")].map((e) => e.innerText.replace(/\\s+/g, " "))`), ["Sheik 48"], "the Sheik of the bot games, not the one of the player's games");
      await p.click(".kind .start");
      await p.waitFor(`location.hash === "#/train/techchase?opp=SHEIK&src=pack"`, { what: "the drill on the pack" });
      await p.waitText("#view h1", /Nothing to practice here/);
      assert.match(await p.text("#crumbs"), /Tech chases\s+vs Sheik\s+· bot games/);
      const pq = new URL(decks[1]).searchParams;
      assert.deepEqual([pq.get("kind"), pq.get("opp"), pq.get("src"), pq.get("only")], ["techchase", "SHEIK", "pack", null]);
      // back; picking an opponent of one's own games lets go of the pack
      await p.clickText("#view a.btn", /Back to Train/);
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`);
      assert.equal(await startText(p, 0), "Start Tech chases vs Sheik · bot games");
      await p.clickText(`.kind .split[data-what="opp"] .srow`, /Falco/);
      assert.equal(await startText(p, 0), "Start All tech chases vs Falco");
      // the keyboard: the arrows go from card to card, Enter starts the one in focus
      await p.eval(`location.reload()`);
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`);
      assert.equal(await p.eval(`[...document.querySelectorAll(".kind")].findIndex((k) => k.classList.contains("focus"))`), 0);
      await p.key("ArrowRight");
      assert.equal(await p.eval(`[...document.querySelectorAll(".kind")].findIndex((k) => k.classList.contains("focus"))`), 1);
      await p.key("Enter");
      await p.waitFor(`location.hash === "#/train/followup"`, { what: "the second card's drill" });
      await p.waitText("#view h1", /Nothing to practice here/);
      assert.equal(new URL(decks[2]).searchParams.get("only"), "dropped");
      // the games are one click away, and nothing of them is gone
      await p.clickText(".mainnav a", /^Your games$/);
      await p.waitFor(`document.querySelectorAll(".game").length > 0`, { timeout: 30000 });
      assert.equal(await p.text(".mainnav a.on"), "Your games");
      await p.clickText(".mainnav a", /^Train$/);
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`);
    }, { before: async (p) => {
      await fresh(p);
      await p.route(/\/api\/train$/, async () => ({ json: TRAIN }));
      await p.route(/\/api\/train\/deck/, async ({ url }) => { decks.push(url); return { json: { total: 0, real: 0, items: [] } }; });
    } });
  });

  it("train home: the numbers grow while the games are being read; a server without practice says so", T, (t) => {
    let mode = "reading";
    const part = (f) => ({ ...TRAIN, ready: false, indexed: Math.round(2104 * f), kinds: TRAIN.kinds.map((k) => ({ ...k, total: Math.round(k.total * f), punished: Math.round(k.punished * f), late: Math.round(k.late * f), none: Math.round(k.none * f) })) });
    return run(t, "", async (p) => {
      await p.waitFor(`document.querySelectorAll(".kind").length === 3`, { timeout: 30000 });
      assert.match(await p.text("#indexing"), /^Reading your games: 526 of 2,104\./);
      assert.ok((await cardText(p, 0)).includes(`You punished 24% of ${count(Math.round(12975 * 0.25))}`), await cardText(p, 0));
      assert.equal(await p.eval(`document.querySelectorAll(".kind .start")[0].disabled`), false, "a kind can be started before the reading is done");
      // further on, then done: the page follows by itself
      mode = "more";
      await p.waitText("#indexing", /^Reading your games: 1,578 of 2,104\./, { timeout: 15000 });
      mode = "done";
      await p.waitText("#indexing", /^2,104 games read$/, { timeout: 15000 });
      assert.ok((await cardText(p, 0)).includes("You punished 24% of 12,975"));
      // a server from before punish practice
      mode = "gone";
      p.allow(/404/);
      await p.eval(`location.reload()`);
      await p.waitText("#view", /older version without punish practice/, { timeout: 30000 });
      await p.clickText("#view a.btn", /Your games/);
      await p.waitFor(`document.querySelectorAll(".game").length > 0`, { timeout: 30000 });
    }, { before: async (p) => {
      await fresh(p);
      await p.route(/\/api\/train$/, async () => (mode === "gone" ? { status: 404, json: { error: "Not found" } } : { json: mode === "reading" ? part(0.25) : mode === "more" ? part(0.75) : TRAIN }));
    } });
  });

  // ── the drill screen ───────────────────────────────────────────────────────────────────────
  // the real server's index of the test library, once it is read; a kind with at least 3 situations
  // in it and those situations (everything, not only the drops: the grader is off here)
  let dk;
  async function drillKind() {
    if (dk !== undefined) return dk;
    dk = null;
    let tr;
    for (let i = 0; i < 600; i++) { tr = await srv.api("/api/train"); if (tr.ready && tr.games) break; await sleep(500); }
    assert.ok(tr.ready && tr.games, `the server never finished reading the games: ${JSON.stringify(tr).slice(0, 300)}`);
    for (const k of ["techchase", "followup", "missed"]) {
      const d = await srv.api(`/api/train/deck?kind=${k}&only=all&n=500&seed=1`);
      if (d.items.length >= 3) return (dk = { kind: k, name: tr.kinds.find((x) => x.kind === k)?.name, total: d.total, items: d.items, hash: `#/train/${k}?only=all` });
    }
    return dk;
  }
  const NO_DK = "the games here have fewer than 3 situations of any kind";
  const VERDICTS = ["punished", "late", "missed", "got hit"];
  // the attempts the page started playing, in order: what was asked of the server for each
  const played = (p) => p.eval(`(() => { const live = window.__api.filter((r) => r.url === "/api/live" && r.json && r.json.id);
    return window.__api.filter((r) => /^\\/api\\/live\\/\\w+\\/go$/.test(r.url)).map((r) => { const id = r.url.split("/")[3], a = live.find((x) => x.json.id === id);
      return a ? { id, game: a.body.game, keep: a.body.keep || null, ...a.body.defend } : { id }; }); })()`);
  const repsDone = (p) => p.eval(`+(document.querySelector("#dTally")?.dataset.reps || 0)`);
  const waitReps = (p, n, timeout = 90000) => p.waitFor(`+(document.querySelector("#dTally")?.dataset.reps || 0) >= ${n}`, { timeout: timeout * slow, what: `rep ${n} to reach its verdict` });
  const waitPlayed = (p, n, timeout = 60000) => p.waitFor(`window.__api.filter((r) => /^\\/api\\/live\\/\\w+\\/go$/.test(r.url)).length >= ${n}`, { timeout: timeout * slow, what: `attempt ${n} to start` });
  const hud = (p) => p.eval(`(() => { const h = document.querySelector("#hud"); return h && !h.hidden ? { cls: h.className, text: h.innerText } : null; })()`);
  // the drill stopped, and nothing of it is left running on the server
  async function stopDrill(p) {
    await p.key("Escape");
    await p.waitFor(`document.querySelector("#hud").classList.contains("paused")`, { what: "the drill to stop" });
  }
  const noStuckDrill = async (p) => assert.ok(!/isn't responding/.test((await hud(p))?.text || ""), "the viewer took the rep");

  it("drill: three reps follow each other by themselves, each to a verdict; the tally; Esc stops", T, async (t) => {
    const K = await drillKind();
    if (!K) return t.skip(NO_DK);
    await run(t, K.hash, async (p) => {
      await p.waitFor(`!!document.querySelector("#dBar")`, { timeout: 60000, what: "the drill screen" });
      assert.equal(await p.text(".mainnav a.on"), "Train");
      assert.ok((await p.text("#crumbs")).includes(K.name));
      // the first rep: the lead-in says what is coming, then it is the player's
      const leadIn = await p.waitFor(`(() => { const h = document.querySelector("#hud"); return h.classList.contains("lead") ? h.innerText : null; })()`, { timeout: 120000 * slow, what: "the first rep's lead-in" });
      const first = (await played(p))[0], item = K.items.find((x) => x.start === first.start && x.game === first.game);
      assert.ok(item, `the first rep is one of the deck's situations: ${JSON.stringify(first)}`);
      assert.match(leadIn, /get ready/i);
      assert.ok(leadIn.includes(`${item.opp_name} at ${Math.round(item.pct)}%`), leadIn);
      // the side says the situation, and what the player did there in the real game
      const sit = await p.text("#dSit");
      for (const part of [`${item.opp_name} at ${Math.round(item.pct)}%`, item.move, item.stage, "In your game", originalLine(item.original), "Open the game"]) assert.ok(sit.includes(part), `${JSON.stringify(part)} in ${JSON.stringify(sit)}`);
      assert.equal(await p.exists("#dMaster"), false, "a situation the master hasn't been through says nothing of it");
      assert.match(await p.text("#dPos"), new RegExp(`^1 of ${Math.min(30, K.items.length)}${K.total > 30 ? ` · ${K.total} in all` : ""}$`));
      assert.match(await p.text("#dTally"), /No rep yet/);
      // three reps, nothing pressed: each ends in a verdict, shown big, and the next starts by itself
      const seen = [];
      for (let n = 1; n <= 3; n++) {
        await waitReps(p, n);
        await noStuckDrill(p);
        const v = await p.waitFor(`(() => { const e = document.querySelector("#dVerdict"); return e ? { verdict: e.dataset.verdict, title: e.innerText, size: parseFloat(getComputedStyle(e).fontSize), hud: document.querySelector("#hud").innerText } : null; })()`, { timeout: 5000, what: `the verdict of rep ${n}` });
        assert.ok(VERDICTS.includes(v.verdict), `rep ${n} has a verdict: ${JSON.stringify(v)}`);
        assert.ok(v.size >= 40, `the verdict is big (${v.size}px)`);
        seen.push(v.verdict);
        if (n < 3) await waitPlayed(p, n + 1);
      }
      const pl = (await played(p)).slice(0, 3);
      assert.equal(new Set(pl.map((r) => `${r.game}:${r.start}`)).size, 3, `three different situations: ${JSON.stringify(pl)}`);
      for (const r of pl) {
        const it = K.items.find((x) => x.start === r.start && x.game === r.game);
        assert.deepEqual([r.di, r.tech, r.getup, r.air], ["recorded", "mix", "mix", it.air], "the defaults: DI as recorded, tech mix, getup mix, the air from the situation");
      }
      // each next rep was got ready while the one before it played
      assert.deepEqual(pl.slice(1).map((r) => r.keep), pl.slice(0, 2).map((r) => r.id));
      assert.ok((await p.viewer()).loaded >= 3);
      // the tally: the reps, how many punished, and a row for what they did
      const tally = await p.text("#dTally"), punished = seen.filter((v) => v === "punished").length;
      assert.ok(tally.replace(/\s+/g, " ").includes(`${punished} of 3 punished`), tally);
      assert.ok(tally.includes(`late ${seen.filter((v) => v === "late").length} · missed ${seen.filter((v) => v === "missed").length} · got hit ${seen.filter((v) => v === "got hit").length}`), tally);
      assert.ok(await p.count("#dTally .trow") >= 1, "a row for what they did");
      // Esc stops: the session in a line; nothing is left running on the server
      await stopDrill(p);
      const n = await repsDone(p);
      assert.match((await hud(p)).text, new RegExp(`Paused\\s+\\d+ of ${n} punished`));
      const before = (await played(p)).length;
      await sleep(2500);
      assert.equal((await played(p)).length, before, "no rep starts while it is stopped");
      // Enter goes on; Esc twice leaves to the front page, where the practice is counted
      await p.key("Enter");
      await waitPlayed(p, before + 1);
      await stopDrill(p);
      await p.key("Escape");
      await p.waitFor(`document.querySelectorAll(".kind").length > 0`, { timeout: 30000, what: "the Train page" });
      assert.match(await p.text("#view"), /Practiced: \d+ reps?, \d+% punished/);
      assert.ok((await srv.api("/api/train")).practice.reps >= 3, "the server kept the reps");
    }, { before: fresh });
  });

  it("drill: a change of what they do applies from the next rep; stay on this situation; Same again and Next", T, async (t) => {
    const K = await drillKind();
    if (!K) return t.skip(NO_DK);
    await run(t, K.hash, async (p) => {
      await p.waitFor(`document.querySelector("#hud")?.classList.contains("lead")`, { timeout: 120000 * slow, what: "the first rep's lead-in" });
      const chosen = () => p.eval(`Object.fromEntries([...document.querySelectorAll("#dOpts .choice[data-k]")].map((g) => [g.dataset.k, g.querySelector(".on")?.dataset.v]))`);
      assert.deepEqual(await chosen(), { di: "recorded", tech: "mix", getup: "mix" });
      // no left / right anywhere: in and away
      const words = await p.eval(`[...document.querySelectorAll("#dOpts .choice[data-k] button")].map((b) => b.innerText)`);
      assert.ok(words.includes("In") && words.includes("Away") && words.includes("Roll in") && !words.some((w) => /left|right|surprise/i.test(w)), JSON.stringify(words));
      // change the options while rep 1 plays: rep 1 goes on as it was, rep 2 has them
      await p.click(`#dOpts .choice[data-k="di"] [data-v="away"]`);
      await p.click(`#dOpts .choice[data-k="tech"] [data-v="miss"]`);
      await p.click(`#dOpts .choice[data-k="getup"] [data-v="attack"]`);
      assert.deepEqual(await chosen(), { di: "away", tech: "miss", getup: "attack" });
      await waitReps(p, 1); await waitPlayed(p, 2);
      let pl = await played(p);
      assert.deepEqual([pl[0].di, pl[0].tech, pl[0].getup], ["recorded", "mix", "mix"], "the rep under way kept its options");
      assert.deepEqual([pl[1].di, pl[1].tech, pl[1].getup], ["away", "miss", "attack"], "the next rep has the new ones");
      assert.notEqual(`${pl[1].game}:${pl[1].start}`, `${pl[0].game}:${pl[0].start}`, "and it is the next situation");
      // the rep's verdict says what they did: no tech (and the getup attack when it came to it)
      await waitReps(p, 2);
      const v2 = await p.waitFor(`document.querySelector("#dVerdict") ? document.querySelector("#hud").innerText : null`, { timeout: 5000 });
      if (/They: /.test(v2) && /tech/.test(v2)) assert.match(v2, /no tech/);
      // a tech that always comes out leaves the getup without a say
      await p.click(`#dOpts .choice[data-k="tech"] [data-v="in place"]`);
      assert.equal(await p.eval(`document.querySelector('#dOpts .choice[data-k="getup"]').classList.contains("off")`), true);
      // stay on this situation (T): the same one again and again, with the options as they are now
      await waitPlayed(p, 3);
      await p.key("t");
      assert.equal(await p.eval(`document.querySelector("#dStay").classList.contains("on")`), true);
      await waitReps(p, 3); await waitPlayed(p, 4); await waitReps(p, 4); await waitPlayed(p, 5);
      pl = await played(p);
      assert.deepEqual([pl[3], pl[4]].map((r) => `${r.game}:${r.start}:${r.tech}`), [pl[2], pl[2]].map((r) => `${r.game}:${r.start}:in place`), `the same situation, with the tech picked: ${JSON.stringify(pl.slice(2))}`);
      const pos = await p.text("#dPos");
      // Next (N) while a rep plays: on to the next situation at once, and staying there
      let done = await repsDone(p);
      await p.key("n");
      await waitPlayed(p, 6);
      pl = await played(p);
      assert.notEqual(`${pl[5].game}:${pl[5].start}`, `${pl[4].game}:${pl[4].start}`);
      assert.notEqual(await p.text("#dPos"), pos);
      assert.equal(await repsDone(p), done, "a rep let go of is not counted");
      // Same again (R) while a rep plays: that situation from the top, at once
      await p.waitFor(`document.querySelector("#hud")?.classList.contains("lead") || document.querySelector("#hud")?.classList.contains("go")`, { timeout: 60000 * slow, what: "the rep under way" });
      await p.key("r");
      await waitPlayed(p, 7);
      pl = await played(p);
      assert.equal(`${pl[6].game}:${pl[6].start}`, `${pl[5].game}:${pl[5].start}`);
      assert.equal(await repsDone(p), done);
      await waitReps(p, done + 1); await waitPlayed(p, 8);
      assert.equal((await played(p))[7].start, pl[6].start, "still staying on it");
      // the button too; staying off: the deck goes on
      await p.click("#dStay");
      assert.equal(await p.eval(`document.querySelector("#dStay").classList.contains("on")`), false);
      await waitReps(p, done + 2); await waitPlayed(p, 9);
      pl = await played(p);
      assert.notEqual(`${pl[8].game}:${pl[8].start}`, `${pl[7].game}:${pl[7].start}`);
      await noStuckDrill(p);
      // stopped: Same again there starts it again
      await stopDrill(p);
      const n = (await played(p)).length;
      await p.click("#dAgain");
      await waitPlayed(p, n + 1);
      await stopDrill(p);
      // the options are kept for the next visit
      await p.eval(`location.reload()`);
      await p.waitFor(`!!document.querySelector("#dOpts .choice")`, { timeout: 60000 });
      assert.deepEqual(await chosen(), { di: "away", tech: "in place", getup: "attack" });
      await p.waitFor(`window.__api.some((r) => r.url === "/api/live" && r.json && r.json.id)`, { timeout: 60000 * slow, what: "the first rep after the reload" });
      assert.equal((await p.posts(/^\/api\/live$/))[0].body.defend.tech, "in place");
      await stopDrill(p);
    }, { before: fresh });
  });

  it("drill: Show me plays the master's tries against the same options, and goes back to the drill", T, async (t) => {
    const K = await drillKind();
    if (!K) return t.skip(NO_DK);
    await run(t, K.hash, async (p) => {
      await p.waitFor(`document.querySelector("#hud")?.classList.contains("lead")`, { timeout: 120000 * slow, what: "the first rep's lead-in" });
      await p.click(`#dOpts .choice[data-k="tech"] [data-v="away"]`);
      const cur = (await played(p))[0], loads = (await p.viewer()).loaded;
      // M: the rep is let go of, the master's tries are asked for at this situation with the options as they are
      await p.key("m");
      await p.waitFor(`!document.querySelector("#dShow").hidden && document.querySelector("#dPanel").hidden`, { what: "the Show me panel" });
      await p.waitFor(`document.querySelectorAll("#showList .opt").length > 0`, { timeout: 240000 * slow, what: "the master's tries" });
      const asked = (await p.posts(/^\/api\/branch$/));
      assert.equal(asked.length, 1);
      assert.deepEqual(asked[0].body, { game: cur.game, k: 16, horizon: 0, defend: { start: cur.start, di: "recorded", tech: "away", getup: "mix", air: cur.air } });
      for (let i = 0; i < 30 && (await srv.api(`/api/live/${cur.id}`).then((x) => x.state, () => "gone")) === "live"; i++) await sleep(100);
      assert.notEqual(await srv.api(`/api/live/${cur.id}`).then((x) => x.state, () => "gone"), "live", "the rep was stopped");
      // the tries summed up, by what they did and by the master's first move
      const job = await srv.api(`/api/job/${asked[0].json.id}`);
      assert.equal(job.options.length, 16);
      assert.ok(job.options.every((o) => VERDICTS.includes(o.punish?.verdict)), "every try has a verdict");
      const np = job.options.filter((o) => o.punish.verdict === "punished").length;
      assert.match(await p.text("#showSum"), new RegExp(`^16 tries: ${np} of 16 punished`));
      assert.ok((await p.text("#dShow")).includes("Against: DI as in your game · tech away"), await p.text("#dShow"));
      assert.equal(await p.eval(`[...document.querySelectorAll("#showList .opt .hitline")].reduce((n, e) => n + +e.innerText.match(/^(\\d+) of 16 tries/)[1], 0)`), 16, "every try is in a line");
      // the first line's best try plays over the game, on repeat, slowed down
      assert.equal(await p.count("#showList .opt.focus"), 1);
      assert.match(await p.text("#showList .opt.focus .thistry"), /^(Punished|Late|Missed|Got hit)/);
      await p.waitFor(`window.__v.loaded > ${loads} && window.__v.running`, { timeout: 60000, what: "the try playing over the game" });
      const f0 = (await p.viewer()).frame;
      assert.ok(f0 >= cur.start - 25, `the viewer is at the situation (${f0}, it starts at ${cur.start})`);
      await p.waitFor(`window.__v.frame < ${f0} || window.__v.frame > ${f0}`, { timeout: 10000, what: "the try to move" });
      assert.ok((await p.viewer()).frame < cur.start + 600, "and stays around it");
      assert.equal(await p.text("#showSpeed"), "¼×");
      // another line: that one plays
      if (await p.count("#showList .opt") > 1) {
        await p.click("#showList .opt", { nth: 1 });
        await p.waitFor(`document.querySelectorAll("#showList .opt")[1].classList.contains("focus")`);
      }
      // the keys of the drill do nothing here
      await p.key("n"); await p.key("r"); await sleep(400);
      assert.equal((await played(p)).length, 1);
      // back (Esc): the drill again, at the same situation, with the same options
      await p.key("Escape");
      await p.waitFor(`document.querySelector("#dShow").hidden && !document.querySelector("#dPanel").hidden`, { what: "the drill's side back" });
      await waitPlayed(p, 2);
      const pl = await played(p);
      assert.deepEqual([pl[1].game, pl[1].start, pl[1].tech], [cur.game, cur.start, "away"]);
      await waitReps(p, 1);
      await noStuckDrill(p);
      // the button, and back out by the button; leaving while the master is still at it cancels the request
      await p.click("#dShowMe");
      await p.waitFor(`window.__api.filter((r) => r.url === "/api/branch" && r.json).length === 2`, { timeout: 30000 });
      await p.click("#showBack");
      const second = (await p.posts(/^\/api\/branch$/))[1].json.id;
      for (let i = 0; i < 80 && !["cancelled", "done"].includes((await srv.api(`/api/job/${second}`)).state); i++) await sleep(100);
      assert.ok(["cancelled", "done"].includes((await srv.api(`/api/job/${second}`)).state), "the second request was let go of");
      await waitPlayed(p, (await played(p)).length + 1);
      await stopDrill(p);
    }, { before: fresh });
  });

  it("drill: a situation the server won't start is skipped without a word; the master's target; nothing playable says why", T, async (t) => {
    const K = await drillKind();
    if (!K) return t.skip(NO_DK);
    const [a, b] = K.items, bogus = (n) => ({ ...a, id: `${a.game}:${900000 + n}`, start: 900000 + n });
    const M = { p: 7, n: 8, hit: 8, dmg: 25.4, hits: 2.1, kills: 0, first: 14, label: "up tilt" };
    let items = [bogus(1), { ...a, master: M }, bogus(2), { ...b, pack: true, master: null }];
    await run(t, K.hash, async (p) => {
      p.allow(/400 \(Bad Request\)/);
      await p.waitFor(`document.querySelector("#hud")?.classList.contains("lead")`, { timeout: 120000 * slow, what: "the first rep that can be played" });
      // the first situation was refused: the page went on to the second without a word
      const posts = await p.posts(/^\/api\/live$/);
      assert.deepEqual([posts[0].status, posts[0].body.defend.start], [400, 900001]);
      assert.equal((await played(p))[0].start, a.start);
      assert.equal(await toastText(p), "");
      assert.match(await p.text("#dPos"), /^1 of 3/);
      // the master's target for it, in few words
      assert.equal(await p.text("#dMaster"), masterLine(M));
      assert.equal(masterLine(M), "Master: punishes 7 of 8, usually up tilt, 25% on average");
      // the one after it is refused too (as it is got ready): the deck goes on to the one after that
      await waitReps(p, 1); await waitPlayed(p, 2);
      assert.equal((await played(p))[1].start, b.start);
      assert.equal(await p.exists("#dMaster"), false);
      assert.match(await p.text("#dPos"), /^2 of 2/);
      // that one is from a bot game: the line says what the master bot did there, and there is no game of the player's to open
      assert.ok((await p.text("#dOrig")).includes(originalLine(b.original, true)) && /The master bot/.test(originalLine(b.original, true)), await p.text("#dOrig"));
      assert.match(await p.text("#dSit"), /from a bot game/);
      assert.equal(await p.exists("#dGame"), false);
      assert.equal(await toastText(p), "");
      await stopDrill(p);
      // none of them can be played: the drill stops and says the server's sentence
      items = [bogus(3), bogus(4)];
      await p.eval(`location.reload()`);
      await p.waitFor(`document.querySelector("#hud")?.classList.contains("paused")`, { timeout: 60000 * slow, what: "the drill to give up" });
      assert.match((await hud(p)).text, /Stopped\s+That isn't one of your hits in this game\./);
      assert.equal((await played(p)).length, 0);
      // a kind with nothing to it
      items = [];
      await p.eval(`location.reload()`);
      await p.waitText("#view h1", /Nothing to practice here/, { timeout: 30000 });
    }, { before: async (p) => {
      await fresh(p);
      await p.route(/\/api\/train\/deck/, async () => ({ json: { total: items.length, real: 0, items } }));
    } });
  });

  it("drill: 'Practice from this hit' in a game opens the drill on that one hit, staying on it; back to the game", T, async (t) => {
    // a hit of the player's that is a practice situation (so it can be played), in its game's punish list
    const K = await drillKind();
    let G = null, c = null, m = null;
    for (const it of K ? K.items.slice(0, 40) : []) {
      const convs = (await srv.api(`/api/punishes/${it.game}`).catch(() => ({ conversions: [] }))).conversions;
      c = convs.find((cv) => cv.by === "me" && !cv.laser_only && cv.moves.some((x) => x.script_start === it.start && x.name !== "laser"));
      if (c) { G = it.game; m = c.moves.find((x) => x.script_start === it.start); break; }
    }
    if (!c) return t.skip("no practice situation here is a hit in its game's punish list");
    await run(t, `#/game/${G}`, async (p) => {
      await viewerUp(p);
      await punishes(p);
      await punRow(p, c);
      if (m !== c.moves[c.moves.length - 1]) await punMove(p, m);
      assert.equal(await p.eval(`+document.querySelector("#punList .punmove.on").dataset.m`), m.script_start);
      await p.eval(`document.querySelector("#punList .punmove.on [data-prac]").scrollIntoView({ block: "center" })`);
      await p.click("#punList .punmove.on [data-prac]");
      // the drill screen, on this hit: no old panel, no deck
      await p.waitFor(`location.hash === ${JSON.stringify(hitHash(G, m.script_start))} && !!document.querySelector("#dBar")`, { timeout: 60000, what: "the drill screen on the hit" });
      assert.equal(await p.exists(".live"), false);
      assert.equal(await p.text(".mainnav a.on"), "Your games");
      assert.match(await p.text("#crumbs"), /Practice/);
      assert.deepEqual(await p.eval(`[document.querySelector("#dStay").classList.contains("on"), document.querySelector("#dStay").disabled, document.querySelector("#dNext").disabled]`), [true, true, true]);
      const sit = await p.text("#dSit");
      for (const part of [`at ${Math.round(m.victim_pct)}%`, m.name, "In your game"]) assert.ok(sit.includes(part), `${JSON.stringify(part)} in ${JSON.stringify(sit)}`);
      // reps of that hit, one after another by themselves
      await waitReps(p, 1); await waitPlayed(p, 2); await waitReps(p, 2);
      await noStuckDrill(p);
      const pl = await played(p);
      assert.deepEqual(pl.slice(0, 2).map((r) => [r.game, r.start, r.di, r.tech, r.getup]), [[G, m.script_start, "recorded", "mix", "mix"], [G, m.script_start, "recorded", "mix", "mix"]]);
      await p.key("n"); await sleep(300);          // Next has nothing to go to
      assert.ok((await played(p)).every((r) => r.start === m.script_start));
      // Esc, Esc: back in the game, at this punish
      await stopDrill(p);
      await p.key("Escape");
      await p.waitFor(`location.hash === "#/game/${G}?punish=${m.script_start}" && +document.querySelector("#punList .punmove.on")?.dataset.m === ${m.script_start}`, { timeout: 60000, what: "the game, with the hit chosen" });
      await viewerUp(p);
      assert.equal(await p.eval(`+document.querySelector("#punList .pun.open").dataset.s`), c.start_frame);
      // a link to a hit that isn't one says so
      await p.hash(hitHash(G, 999999));
      await p.waitText("#view h1", /Can't practice this hit/, { timeout: 30000 });
      await p.clickText("#view a.btn", /Back to the game/);
      await viewerUp(p);
    }, { before: fresh });
  });

  it("notices: models on the processor (every page); a game the simulator here can't replay", T, (t) => run(t, "#/games", async (p) => {
    await p.waitFor(`document.querySelectorAll(".game").length > 0`, { timeout: 30000 });
    assert.equal(await p.eval(`document.querySelector("#notes").hidden`), false);
    assert.equal(await p.text("#notes"), `${NOTE}\n${SIM}`);
    await p.click(`.game[href="#/game/${A.id}"]`);
    await viewerUp(p);
    assert.equal(await p.text("#notes"), `${NOTE}\n${SIM}`);
    // the game's own note, at the top of the side panel; what needs the simulator is off
    assert.equal(await p.text("#simNote"), GAME);
    assert.equal(await p.eval(`document.querySelector(".side").firstElementChild.contains(document.querySelector("#simNote"))`), true);
    for (const b of ["#ask", "#tryIt", "#toLab"]) assert.equal(await p.eval(`document.querySelector("${b}").disabled`), true, `${b} is off`);
    await p.key("m"); await p.key("t"); await sleep(500);
    assert.equal((await p.posts(/^\/api\/(branch|live)$/)).length, 0, "M and T ask for nothing");
    assert.equal(await p.exists("#opts .live"), false);
    // the replay itself still plays and steps, and the review still lists the swings (a click goes there, without asking)
    await p.key("]"); await viewerFollows(p);
    await p.waitText("#legend", /Going your way/, { timeout: 180000 * slow });
    await swings(p);
    if (await p.count("#revList .rev")) {
      const f = await p.eval(`+document.querySelector("#revList .rev").dataset.f`);
      await p.click("#revList .rev");
      assert.equal(await viewerFollows(p), f);
      assert.equal((await p.posts(/^\/api\/branch$/)).length, 0);
    }
    await p.hash(`#/lab/${A.id}`);
    await p.waitText("#view h1", /Can't use this game in the Lab/);
    assert.ok((await p.text("#view")).includes(GAME));
  }, { before: async (p) => {
    await p.route(/\/api\/status/, async ({ url }) => ({ json: { ...(await (await fetch(url)).json()), device: "cpu", gpu: false, device_note: NOTE, sim: { ok: false, note: SIM } } }));
    await p.route(/\/api\/game\/\w+$/, async ({ url }) => { const g = await (await fetch(url)).json(); if (g.summary) g.summary.sim_note = GAME; return { json: g }; });
  } }));
  const NOTE = "The models are running on the processor because the graphics card is in use: asking the master takes about a minute.";
  const SIM = "The simulator on this machine is an older build.";
  const GAME = "The simulator on this machine can't replay this game. Rebuild it to play this game out.";

  it("notices: none when the server has nothing to say", T, (t) => run(t, gameHash(A), async (p) => {
    await viewerUp(p);
    const st = await srv.api("/api/status");
    assert.equal(await p.eval(`document.querySelector("#notes").hidden`), !(st.device_note || st.sim?.note));
    assert.equal(await p.exists("#simNote"), false);
    assert.equal(await p.eval(`document.querySelector("#ask").disabled || document.querySelector("#tryIt").disabled`), false);
  }));

  it("controller: a browser without WebUSB says it can't read a GameCube adapter", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    await p.key("t");
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    assert.equal(await p.text(".noAdapter"), "This browser can't read a GameCube adapter. Use Chrome or Edge, or the Drill app.");
    assert.equal(await p.exists(".gcAdapter"), false);
    assert.match(await p.text(".ctl"), /Controller:/);
    await p.key("Escape");
  }, { before: (p) => p.init(`Object.defineProperty(Navigator.prototype, "usb", { get: () => undefined, configurable: true });`) }));

  it("controller: with WebUSB the adapter button is offered, and the keyboard's keys are listed", T, (t) => run(t, gameHash(A, moment(A)), async (p) => {
    await viewerUp(p);
    await p.key("t");
    await p.waitFor(`!!document.querySelector(".liveGo")`, { timeout: 60000 * slow });
    assert.equal(await p.exists(".noAdapter"), false);
    assert.equal(await p.text(".gcAdapter"), "Use a GameCube adapter");
    assert.equal(await p.text(".ctlName"), "keyboard");
    assert.equal(await p.eval(`document.querySelector(".live .keys").hidden`), false);
    // a gamepad's first button press: the name follows, the keyboard's keys go
    await p.eval(`void (window.__pads = [{ id: "Test Pad (STANDARD GAMEPAD)", connected: true, axes: [0, 0, 0, 0], buttons: Array.from({ length: 17 }, (_, i) => ({ pressed: i === 0, value: i === 0 ? 1 : 0 })) }])`);
    await p.waitFor(`document.querySelector(".ctlName").innerText === "Test Pad"`, { what: "the gamepad's name" });
    assert.equal(await p.eval(`document.querySelector(".live .keys").hidden`), true);
    await p.key("Escape");
  }, { before: (p) => p.init(`window.__pads = []; navigator.getGamepads = () => window.__pads;`) }));

  // (last: its report goes on in the server after the page has left)
  it("patterns: starts, shows progress; leaving and coming back picks the same report up", T, (t) => run(t, "#/patterns", async (p) => {
    await p.waitFor(`document.querySelectorAll(".chip").length > 0 || !!document.querySelector(".empty")`, { timeout: 30000 });
    if (!(await p.count(".chip"))) return;
    await p.waitFor(`!!document.querySelector("#pmsg") || !!document.querySelector(".pats")`, { what: "the report to start" });
    await p.waitFor(`(document.querySelector("#pmsg") && document.querySelector("#pmsg").innerText !== "Starting…") || !!document.querySelector(".pats") || !!document.querySelector(".empty")`, { timeout: 120000 * slow, what: "the report to say what it's doing" });
    const id = (await p.posts(/^\/api\/patterns$/))[0].json.id;
    await p.hash("#/games"); await p.waitFor(`document.querySelectorAll(".game").length > 0`);
    await p.hash("#/patterns");
    await p.waitFor(`window.__api.filter((r) => r.url === "/api/patterns" && r.json).length === 2`);
    assert.equal((await p.posts(/^\/api\/patterns$/))[1].json.id, id, "the same report, not a second one");
    if (env.DRILL_TEST_FULL) {
      await p.waitFor(`!!document.querySelector(".pats")`, { timeout: 1800000, what: "the pattern report" });
      assert.match(await p.text("#view"), /\d+ decisions in \d+ games/);
      if (await p.count(".pat .ex")) { await p.click(".pat .ex"); await viewerUp(p); }
    }
  }));
});
