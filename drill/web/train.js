// Train: punish practice on situations from the player's own games.
//   trainHome  the front page: one card per kind of situation with the player's real numbers; pick an
//              opponent and a move, Start
//   drill      the drill screen: one situation after another from a deck (or one hit of one game),
//              each played live against the opponent's DI / tech / getup options (server: live.py with
//              `defend`), a verdict, the next one by itself; "Show me" = the master's tries
import { $, view, api, cancelJob, waitJob, esc, toast, timer, crumbs, viewerSrc, GHOST_ALPHA, ME_COL, OPP_COL, feedViewer, PAD, sleep,
         liveOpen, stopSession, streamAttempt } from "/ui.js";
import { KEYS, canReadAdapter, NO_ADAPTER } from "/pad.js";
import { viewerSender, liveSpeeds, pickSpeed, findPunish, DI_OPTS, TECH_OPTS, GETUP_OPTS, OPT_HELP, drillOptions, getupMatters, defendOf, repKey,
         trainHash, deckUrl, makeDeck, itemFromHit, count, KIND_NAMES, kindHead, practiceLine, originalLine, realLine, masterLine, theirWords, drillTally, verdictOf,
         triesLine, groupTries, tryEnd } from "/logic.js";

const pc = (v) => `${Math.round((v || 0) * 100)}%`;
const stored = (k) => { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } };
const day = (iso) => { if (!iso) return ""; const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }); };
const sorry = (title, msg, href, label) => { view.innerHTML = `<div class="setup"><h1>${esc(title)}</h1><p class="lead">${esc(msg)}</p><a class="btn" href="${href}">${esc(label)}</a></div>`; };

// ── the front page ───────────────────────────────────────────────────────────────────────
const ROWS = 6, PACKS = 8;      // rows of a split, and opponents from bot games, shown before "Show all"
export async function trainHome(ctx) {
  crumbs("", "train");
  view.innerHTML = `<div class="train"><div class="empty">Loading…</div></div>`;
  let alive = true, d = null, err = null, last = "", focus = 0;
  const sel = stored("trainSel") || {};       // per kind: {opp, move, only}
  const open = new Set();                       // splits shown in full ("techchase:opp")
  const load = async () => { try { d = await api("/api/train"); err = null; } catch (e) { err = e; } };
  const pick = (k) => {
    const s = sel[k.kind] || {}, pack = s.src === "pack" && (k.packs || []).some((r) => r.char === s.opp);
    return { kind: k.kind, opp: pack || (k.by_opp || []).some((r) => r.char === s.opp) ? s.opp : null, src: pack ? "pack" : null,
             move: !pack && (k.by_move || []).some((r) => r.move === s.move) ? s.move : null, only: s.only === "all" ? "all" : "dropped" };
  };
  const start = (k) => { location.hash = trainHash(pick(k)); };
  // a split of a kind: how often the player punished, by opponent / by move; a row picks it (again: any)
  const split = (k, what, title, rows, key, name, s) => {
    if (!rows?.length) return "";
    const all = open.has(`${k.kind}:${what}`), on = s && !(what === "opp" && s.src) ? s[what] ?? null : null;
    const list = all ? rows : rows.filter((r, n) => n < ROWS || (s && r[key] === on));        // (the one picked is always shown)
    return `<div class="split" data-what="${what}"><h3>${title}</h3>
      ${list.map((r) => `<button class="srow ${s && on === r[key] ? "on" : ""}" ${s ? `data-v="${esc(r[key])}"` : "disabled"} title="${count(r.total)} situations in your games; you punished ${pc(r.rate)}">
        <span class="nm">${esc(r[name] ?? r[key])}</span><span class="sbar"><i style="width:${Math.round(r.rate * 100)}%"></i></span><b>${pc(r.rate)}</b><span class="tot">${count(r.total)}</span></button>`).join("")}
      ${rows.length > ROWS ? `<button class="more" data-more="${what}">${all ? "Show fewer" : `Show all ${rows.length}`}</button>` : ""}</div>`;
  };
  const card = (k, n) => {
    const h = kindHead(k), s = pick(k), prac = practiceLine(d.practice?.by_kind?.[k.kind]), real = realLine(k);
    const opp = (s.src ? k.packs : k.by_opp || []).find((r) => r.char === s.opp), nm = k.name || KIND_NAMES[k.kind] || k.kind;
    const what = s.src ? `${esc(nm)} vs ${esc(opp.name)} · bot games`
      : `${s.only === "all" ? "All" : "Dropped"} ${esc(nm.toLowerCase())}${opp ? ` vs ${esc(opp.name)}` : ""}${s.move ? ` · ${esc(s.move)}` : ""}`;
    // practice packs: games the master bots played, for opponents the player has few games against
    const allPacks = open.has(`${k.kind}:pack`), shown = (k.packs || []).filter((r, n) => allPacks || n < PACKS || (s.src && s.opp === r.char));
    const packs = !k.packs?.length ? "" : `<div class="split" data-what="pack"><h3 title="Games the master bots played, with a bot as your character. For opponents you have few games against.">From bot games</h3>
      <div class="packs">${shown.map((r) => `<button class="chip ${s.src && s.opp === r.char ? "on" : ""}" data-v="${esc(r.char)}" title="${count(r.total)} situations from bot games against ${esc(r.name)}">${esc(r.name)} <span>${count(r.total)}</span></button>`).join("")}
      ${k.packs.length > PACKS ? `<button class="more" data-more="pack">${allPacks ? "Show fewer" : `Show all ${k.packs.length}`}</button>` : ""}</div></div>`;
    return `<section class="kind ${n === focus ? "focus" : ""}" data-kind="${esc(k.kind)}">
      <h2>${esc(k.name || KIND_NAMES[k.kind] || k.kind)}</h2>
      <p class="blurb">${esc(k.blurb || "")}</p>
      <div class="rate"><b>${h.total ? pc(h.rate) : "–"}</b><span>${esc(h.text)}</span></div>
      ${h.total ? `<div class="outs">${h.split.map(([nm, , part]) => `<i class="${nm}" style="width:${(part * 100).toFixed(1)}%"></i>`).join("")}</div>
      <div class="outkey">${h.split.map(([nm, num]) => `<span><i class="${nm}"></i>${nm} ${count(num)}</span>`).join("")}</div>` : ""}
      <div class="splits">
        ${split(k, "opp", "Against", k.by_opp, "char", "name", s)}
        ${packs}
        ${split(k, "move", k.kind === "missed" ? "When they" : "After your", k.by_move, "move", "move", s)}
        ${split(k, "their", "What they did", k.by_their, "their", "their", null)}
      </div>
      <div class="grow"></div>
      ${real ? `<div class="real" title="Drops the master usually punishes. They are found in the background${k.grading ? "; more are being checked" : ""}.">${esc(real)}${k.grading && k.graded ? ` <span class="faint">· still checking</span>` : ""}</div>` : ""}
      <div class="which ${s.src ? "off" : ""}"><button class="chip ${s.only === "dropped" ? "on" : ""}" data-only="dropped" title="The ones you didn't punish and the master usually does, then the ones not checked yet">Real drops</button><button class="chip ${s.only === "all" ? "on" : ""}" data-only="all" title="Every situation of this kind, punished or not">Everything</button></div>
      ${prac ? `<div class="prac dim">${esc(prac)}</div>` : ""}
      <button class="btn primary start" ${h.total || s.src ? "" : "disabled"}><span>Start</span><small>${what}</small></button>
    </section>`;
  };
  const draw = () => {
    if (!alive) return;
    const key = JSON.stringify([d, err?.message, sel, [...open], focus]);
    if (key === last) return;
    last = key;
    if (!d) {
      view.innerHTML = `<div class="train"><div class="trainhead"><div><h1>Train</h1></div></div>
        <div class="empty">${err?.status === 404 ? "This Drill is an older version without punish practice. Update it to train here." : `Couldn't read your practice numbers: ${esc(err?.message || "no answer")}`}
        <div style="margin-top:14px"><a class="btn" href="#/games">Your games</a></div></div></div>`;
      return;
    }
    const kinds = d.kinds || [];
    focus = Math.max(0, Math.min(focus, kinds.length - 1));
    view.innerHTML = `<div class="train">
      <div class="trainhead"><div><h1>Train</h1><div class="dim">Situations from your own games, played again until the punish is yours.</div></div><div class="grow"></div>
        ${d.ready ? `<div class="indexing dim" id="indexing">${d.games ? `${count(d.games)} games read` : ""}</div>` : `<div class="indexing busy" id="indexing">Reading your games: ${count(d.indexed || 0)} of ${count(d.games || 0)}. The numbers grow as it goes.</div>`}</div>
      ${kinds.length ? `<div class="kinds">${kinds.map(card).join("")}</div>`
        : `<div class="empty">${d.ready && d.games ? "No punish situations found in your games yet. Play some games and come back." : "Reading your games. The first numbers show up in a moment."}</div>`}
      </div>`;
    view.querySelectorAll(".kind").forEach((el, n) => {
      const k = kinds[n];
      const put = (more) => { sel[k.kind] = { ...pick(k), ...more }; localStorage.setItem("trainSel", JSON.stringify(sel)); focus = n; draw(); };
      const set = (what, v) => put({ [what]: v });
      // an opponent from the player's games, or one from the bot games (not both); a move is of the player's games
      el.querySelectorAll(".split [data-v]").forEach((b) => (b.onclick = () => {
        const what = b.closest(".split").dataset.what, cur = pick(k), v = b.dataset.v;
        if (what === "pack") put(cur.src && cur.opp === v ? { opp: null, src: null } : { opp: v, src: "pack", move: null });
        else if (what === "opp") put(!cur.src && cur.opp === v ? { opp: null } : { opp: v, src: null });
        else put(cur.move === v ? { move: null } : { move: v, ...(cur.src ? { opp: null, src: null } : {}) });
      }));
      el.querySelectorAll("[data-more]").forEach((b) => (b.onclick = () => { const id = `${k.kind}:${b.dataset.more}`; open.has(id) ? open.delete(id) : open.add(id); draw(); }));
      el.querySelectorAll("[data-only]").forEach((b) => (b.onclick = () => set("only", b.dataset.only)));
      el.querySelector(".start").onclick = () => start(k);
    });
  };
  // Enter starts the card in focus; the arrows (and a controller's stick or D-pad) move between cards
  const move = (dn) => { const n = (d?.kinds || []).length; if (n) { focus = (focus + dn + n) % n; draw(); } };
  const go = () => { const k = (d?.kinds || [])[focus]; if (k && (kindHead(k).total || pick(k).src)) start(k); };
  const onKey = (e) => {
    if (e.target.closest?.("input,select,textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "ArrowRight") move(1); else if (e.key === "ArrowLeft") move(-1); else if (e.key === "Enter" && !e.target.closest?.("button,a")) go(); else return;
    e.preventDefault();
  };
  window.addEventListener("keydown", onKey);
  let was = null;
  const padLoop = () => {
    if (!alive) return;
    const p = PAD.read(), now = { l: p.stick[0] < -0.6 || p.buttons.includes("dleft"), r: p.stick[0] > 0.6 || p.buttons.includes("dright"), go: p.buttons.includes("a") || p.buttons.includes("start") };
    if (was) { if (now.l && !was.l) move(-1); if (now.r && !was.r) move(1); if (now.go && !was.go) go(); }
    was = now;
    requestAnimationFrame(padLoop);
  };
  ctx.onLeave(() => { alive = false; window.removeEventListener("keydown", onKey); });
  await load();
  if (ctx.stale()) return;
  draw();
  PAD.resumeAdapter();
  requestAnimationFrame(padLoop);
  // while the games are still being read the numbers grow (a server that has only just started says
  // it has read all of no games: that isn't the end of it either)
  while (alive && (!d || !d.ready || !d.games) && err?.status !== 404) {
    await sleep(d && d.games ? 2500 : 4000);
    if (!alive) return;
    await load();
    draw();
  }
}

// ── the drill screen ─────────────────────────────────────────────────────────────────────
const VERDICT_MS = 1600;       // a rep's verdict is up this long before the next rep is loaded (it stays up while that loads)
const OWN = ["dleft", "dright", "ddown", "dup", "start"];     // the controller buttons that are the drill's, not the game's
const STOPPED = { stopped: true };                           // a rep the server stopped (not this page)
const WATCH = [[15, "¼×"], [30, "½×"], [60, "1×"]];          // Show me: the speeds a try is watched at
const OPTS = drillOptions(stored("drillOpts"));              // what the opponent does (kept between visits)
let wantSpeed = 1, maxSpeed = null;                          // the speed picked; the last rep's top speed
const sitText = (it) => `${it.opp_name || "Them"} at ${Math.round(it.pct ?? 0)}% · ${it.kind === "missed" ? `their ${it.move}` : `after your ${it.move}`}`;
const optWords = (o) => { const nm = (list, v) => (list.find(([k]) => k === v) || [0, v])[1].toLowerCase(); return `DI ${nm(DI_OPTS, o.di)} · tech ${nm(TECH_OPTS, o.tech)}${getupMatters(o) ? ` · getup ${nm(GETUP_OPTS, o.getup)}` : ""}`; };

// spec: {kind, opp, move, only, src} (a deck from the player's games; src "pack": from the bot games
// against opp) or {hit: {game, start}} (one hit of one game)
export async function drill(ctx, spec) {
  const single = !!spec.hit;
  crumbs("", single ? "games" : "train");
  view.innerHTML = `<div class="train"><div class="empty" id="dWait">Getting the situations…</div></div>`;
  let deck, total = 1, more = !single, seed = Math.floor(Math.random() * 1e9), title = "This hit", backHash = "#/", backLabel = "Back to Train";
  if (single) {
    backHash = `#/game/${spec.hit.game}?punish=${spec.hit.start}`; backLabel = "Back to the game";
    const [g, pu] = await Promise.all([api(`/api/game/${spec.hit.game}`), api(`/api/punishes/${spec.hit.game}`)]);
    if (ctx.stale()) return;
    const hit = findPunish(pu.conversions, spec.hit.start), s = g.summary;
    crumbs(`<a href="${backHash}">${esc(s.me?.char_name ?? "Game")}${s.opp ? ` vs ${esc(s.opp.char_name)}` : ""}</a> › <b>Practice</b>`, "games");
    if (!hit || hit.conv.by !== "me") return sorry("Can't practice this hit", "That hit isn't in this game's punishes.", `#/game/${spec.hit.game}`, backLabel);
    if (s.unsupported || s.sim_note) return sorry("Can't practice this hit", s.unsupported || s.sim_note, backHash, backLabel);
    deck = makeDeck([itemFromHit(spec.hit.game, s, hit.conv, hit.move)]);
  } else {
    // the deck is drawn from the index of the player's games: once that is read
    // (a server that has only just started hasn't looked at the games yet: give it a few seconds)
    let t = await api("/api/train");
    for (let n = 0; !t.ready || (!t.games && n < 6); n++) {
      if (ctx.stale()) return;
      const w = $("#dWait"); if (w) w.textContent = t.games ? `Reading your games: ${count(t.indexed || 0)} of ${count(t.games)}…` : "Reading your games…";
      await sleep(1500);
      t = await api("/api/train");
    }
    const d = await api(deckUrl(spec, 30, seed));
    if (ctx.stale()) return;
    const k = (t.kinds || []).find((x) => x.kind === spec.kind);
    title = k?.name || KIND_NAMES[spec.kind] || spec.kind;
    const oppName = spec.opp ? (spec.src ? k?.packs : k?.by_opp || []).find((r) => r.char === spec.opp)?.name || d.items[0]?.opp_name || spec.opp : null;
    crumbs(`<b>${esc(title)}</b>${oppName ? ` <span class="faint">vs ${esc(oppName)}</span>` : ""}${spec.move ? ` <span class="faint">· ${esc(spec.move)}</span>` : ""}${spec.src ? ` <span class="faint">· bot games</span>` : ""}`, "train");
    if (!d.items.length) return sorry("Nothing to practice here", spec.src ? "There are no bot games like that here." : spec.only === "all" || !d.total ? "There are no situations like that in your games." : "There are no situations like that in the games this computer can play back.", "#/", backLabel);
    deck = makeDeck(d.items); total = d.total;
  }

  view.innerHTML = `
  <div class="drill">
    <div class="drillmain">
      <div class="screen"><iframe id="player" src="${viewerSrc(1)}" allow="fullscreen"></iframe><div class="over" id="over">Loading the viewer…</div>
        <div class="hud" id="hud" hidden></div></div>
      <div class="drillbar" id="dBar"></div>
    </div>
    <aside class="drillside">
      <div id="dPanel">
        <div class="sec" id="dSit"></div>
        <div class="sec" id="dTally"></div>
        <div class="sec" id="dOpts"></div>
        <div class="sec" id="dCtl"></div>
      </div>
      <div id="dShow" hidden></div>
    </aside>
  </div>`;

  let alive = true, mode = "run";      // run: reps follow each other | paused | show: the master's tries
  let gen = 0;                         // bumped to let go of the rep loop (pause, Show me, leaving)
  let rep = null;                      // the rep under way: {item, opts, j, att, phase: load | lead | go, letGo()}
  let ahead = null;                    // the next rep, getting ready while this one plays: {key, off, p}
  let useAhead = true;                 // (off once getting one ready stopped the rep being played: an older server)
  let wish = null;                     // "again" | "next": asked for by the player, taken when the rep lets go
  let stay = single || localStorage.getItem("drillStay") === "1";
  let show = null;                     // Show me: {item, opts, job, j, g, sections, at: [section, group, try], loop}
  let note = "";                       // why the drill stopped by itself, shown while paused
  const reps = [];                     // this session's finished reps: {verdict, their}
  let hudKind = "", vframe = 0, vrunning = false, onLoaded = null, onFailed = null, watchFps = +localStorage.getItem("watchFps") || 15;

  // ── the viewer ──
  const iframe = $("#player"), hudEl = $("#hud");
  const viewer = viewerSender(iframe, () => {
    if (!alive) return;
    $("#over").hidden = true; send({ type: "ghostAlpha", alpha: GHOST_ALPHA });
    const f = onLoaded; onLoaded = onFailed = null; f?.();
  }, (why) => { if (!alive) return; const f = onFailed; onLoaded = onFailed = null; if (f) f(why); else toast(`The game view couldn't load that replay: ${why}`, 6000); });
  const send = viewer.send;
  const onMsg = (e) => {
    if (e.source !== iframe.contentWindow) return;
    const m = e.data || {};
    if (m.type === "frame") { vframe = m.frame; vrunning = m.running; onFrame(); }
    else if (m.type === "loaded") viewer.loaded(m.url);
    else if (m.type === "error") viewer.failed(m);
    else if (m.type === "renderer" && m.renderer === "3d" && m.reason) { $("#over").hidden = false; $("#over").textContent = `The 3D view can't run: ${m.reason}`; }
  };
  window.addEventListener("message", onMsg);
  iframe.addEventListener("load", () => { feedViewer(iframe, viewer, null); if ($("#over").textContent === "Loading the viewer…") $("#over").textContent = "Getting the first situation ready…"; });
  function hud(kind, html = "") { hudKind = kind; hudEl.className = `hud ${kind}`; hudEl.innerHTML = html; hudEl.hidden = !html; }
  function onFrame() {
    if (mode === "show") {
      if (show?.loop && vrunning && vframe >= show.loop[1]) { send({ type: "seek", frame: show.loop[0] }); send({ type: "play" }); }
      return;
    }
    const r = rep;
    if (!r || r.phase === "load") return;
    const j = r.j;
    if (vframe < j.moment) {
      if (hudKind !== "lead") hud("lead", `<div class="hsmall">Get ready</div><div class="hsit">${esc(sitText(r.item))}</div><div class="bar thin"><i></i></div>`);
      const b = hudEl.querySelector(".bar i"); if (b) b.style.width = `${Math.max(0, Math.min(100, ((vframe - j.start) / Math.max(1, j.moment - j.start)) * 100))}%`;
    } else if (vframe < j.moment + 45) { if (hudKind !== "go") hud("go", `<div class="hbig">Go!</div>`); }
    else if (hudKind === "go" || hudKind === "lead") hud("");
  }

  // ── the side: the situation, the tally, what they do, the controller ──
  const posText = () => (single ? "" : `${deck.at() + 1} of ${deck.size()}${total > deck.size() ? ` · ${count(total)} in all` : ""}`);
  function drawSit() {
    const it = deck.cur();
    if (!it) { $("#dSit").innerHTML = ""; return; }
    const orig = originalLine(it.original, !!it.pack), target = masterLine(it.master);
    $("#dSit").innerHTML = `<h3>${esc(single ? KIND_NAMES[it.kind]?.replace(/s$/, "") || "This hit" : title)} <span class="pos" id="dPos">${esc(posText())}</span></h3>
      <div class="sit"><b>${esc(it.opp_name || "Them")} at ${Math.round(it.pct ?? 0)}%</b> ${it.kind === "missed" ? "their" : "after your"} <b>${esc(it.move)}</b></div>
      <div class="dim where">${it.pack ? `${esc(it.stage || "")} · from a bot game` : `${esc([it.stage, day(it.date)].filter(Boolean).join(" · "))} · <a href="#/game/${it.game}?punish=${it.start}" id="dGame">Open the game</a>`}</div>
      ${orig ? `<div class="orig" id="dOrig"><span class="faint">${it.pack ? "In that game" : "In your game"}</span> ${esc(orig)}</div>` : ""}
      ${target ? `<div class="orig target" id="dMaster">${esc(target)}</div>` : ""}`;
  }
  function drawTally() {
    const t = drillTally(reps);
    $("#dTally").dataset.reps = t.n;
    $("#dTally").innerHTML = `<h3>This session</h3>
      ${t.n ? `<div class="tbig"><b>${t.punished}</b> of ${t.n} punished <span class="rate">${pc(t.rate)}</span></div>
        <div class="dim tsub">late ${t.late} · missed ${t.missed} · got hit ${t.gotHit}</div>
        ${t.rows.length ? `<div class="trows">${t.rows.map((r) => `<div class="trow"><span>${esc(r.key)}</span><span class="sbar"><i style="width:${Math.round((r.punished / r.n) * 100)}%"></i></span><b>${r.punished}/${r.n}</b></div>`).join("")}</div>` : ""}`
        : `<div class="dim">No rep yet.</div>`}`;
  }
  function drawOpts() {
    const row = (k, label, list, dim = false) => `<div class="chlabel">${label}</div><div class="choice ${dim ? "off" : ""}" data-k="${k}">${list.map(([v, n]) =>
      `<button class="btn tiny ${OPTS[k] === v ? "on" : ""}" data-v="${esc(v)}" ${OPT_HELP[k][v] ? `title="${esc(OPT_HELP[k][v])}"` : ""}>${esc(n)}</button>`).join("")}</div>`;
    const speeds = maxSpeed != null ? liveSpeeds(maxSpeed, true) : [];
    const sp = speeds.length ? pickSpeed(speeds, wantSpeed) : null;
    $("#dOpts").innerHTML = `<h3>What they do <span class="pos">from the next rep</span></h3>
      ${row("di", "DI", DI_OPTS)}${row("tech", "Tech", TECH_OPTS)}${row("getup", "Getup, after no tech", GETUP_OPTS, !getupMatters(OPTS))}
      ${speeds.length > 1 ? `<div class="chlabel">Speed</div><div class="choice">${speeds.map(([v, n]) => `<button class="btn tiny ${v === sp ? "on" : ""}" data-sp="${v}">${n}</button>`).join("")}</div>` : ""}`;
    $("#dOpts").querySelectorAll(".choice [data-v]").forEach((b) => (b.onclick = () => {
      OPTS[b.parentElement.dataset.k] = b.dataset.v;
      localStorage.setItem("drillOpts", JSON.stringify(OPTS));
      drawOpts(); replan();
    }));
    $("#dOpts").querySelectorAll("[data-sp]").forEach((b) => (b.onclick = () => { wantSpeed = +b.dataset.sp; drawOpts(); }));
  }
  function drawCtl() {
    $("#dCtl").innerHTML = `<div class="ctl"><span class="dot2"></span>Controller: <b class="ctlName">${esc(PAD.source())}</b>
        ${canReadAdapter() && !PAD.adapter ? `<button class="btn tiny gcAdapter">Use a GameCube adapter</button>` : ""}</div>
      ${canReadAdapter() ? "" : `<div class="faint noAdapter">${NO_ADAPTER}</div>`}
      <div class="faint keys padKeys">D-pad <kbd>←</kbd> same again · <kbd>→</kbd> next · <kbd>↓</kbd> stay · <kbd>Start</kbd> pause</div>
      <div class="faint keys kbKeys" ${PAD.source() === "keyboard" ? "" : "hidden"}>${KEYS.map(([k, v]) => `<span><kbd>${k}</kbd> ${v}</span>`).join("")}</div>`;
    const b = $("#dCtl .gcAdapter");
    if (b) b.onclick = async () => { try { await PAD.connectAdapter(); toast("GameCube adapter connected"); b.remove(); } catch (e) { if (e?.name !== "NotFoundError") toast(e.message || String(e), 6000); } };
  }
  // the controller's name follows what's being read (a gamepad shows up at its first button press)
  function showController() {
    const nm = $("#dCtl .ctlName"), name = PAD.source();
    if (!nm || nm.textContent === name) return;
    nm.textContent = name;
    const k = $("#dCtl .kbKeys"); if (k) k.hidden = name !== "keyboard";
    if (PAD.adapter) $("#dCtl .gcAdapter")?.remove();
  }
  function drawBar() {
    const bar = $("#dBar");
    if (mode === "show") {
      bar.innerHTML = `<button class="btn primary" id="showBack">Back to the drill <kbd style="color:#06222c;border-color:#0a5b73">Esc</kbd></button>
        <button class="btn icon" id="showPlay" title="Play / pause (Space)">❚❚</button>
        <button class="btn" id="showSpeed" title="How fast the try plays">${WATCH.find(([v]) => v === watchFps)?.[1] ?? "¼×"}</button><div class="grow"></div>
        <span class="dim">The master's tries play over your game: <b style="color:${ME_COL}">blue</b> the master, <b style="color:${OPP_COL}">red</b> the opponent.</span>`;
      $("#showBack").onclick = () => backToDrill();
      $("#showPlay").onclick = () => send({ type: "toggle" });
      $("#showSpeed").onclick = () => { const i = WATCH.findIndex(([v]) => v === watchFps); setWatchFps(WATCH[(i + 1) % WATCH.length][0]); };
      return;
    }
    const paused = mode === "paused";
    bar.innerHTML = `<button class="btn" id="dAgain" title="Play this situation again (D-pad left)">Same again <kbd>R</kbd></button>
      <button class="btn" id="dNext" ${single ? "disabled" : ""} title="Go to the next situation (D-pad right)">Next <kbd>N</kbd></button>
      <button class="btn toggle ${stay ? "on" : ""}" id="dStay" aria-pressed="${stay}" ${single ? "disabled" : ""} title="Keep playing this one situation (D-pad down)"><i></i>Stay on this situation <kbd>T</kbd></button>
      <div class="grow"></div>
      <button class="btn" id="dShowMe" title="The master plays this situation 16 times against the same options">Show me <kbd>M</kbd></button>
      ${paused ? `<button class="btn primary" id="dResume">Go on <kbd style="color:#06222c;border-color:#0a5b73">Enter</kbd></button><a class="btn" id="dDone" href="${backHash}">Done <kbd>Esc</kbd></a>`
        : `<button class="btn" id="dStop">Stop <kbd>Esc</kbd></button>`}`;
    const press = (id, fn) => { const b = $(id); if (b) b.onclick = () => { b.blur(); fn(); }; };
    press("#dAgain", () => cmd("again")); press("#dNext", () => cmd("next")); press("#dStay", toggleStay);
    press("#dShowMe", showMe); press("#dStop", () => pause()); press("#dResume", () => resume());
  }

  // ── one rep ──
  // an attempt at `item` on the server, ready to start (null: let go of, or stopped, before it was);
  // throws when the server won't start it. keep: the attempt being played, which goes on meanwhile.
  async function prepare(item, opts, lead, keep, off) {
    const body = { game: item.game, frame: item.start, lead, defend: defendOf(item, opts) };
    if (keep) body.keep = keep;
    let j = await api("/api/live", body);
    liveOpen.add(j.id);
    try { while (j.state === "preparing" && !off()) { await sleep(120); if (off()) break; j = await api(`/api/live/${j.id}`); } }
    catch { liveOpen.delete(j.id); return null; }       // (it is gone: another attempt took its place)
    if (off()) { await stopSession(j.id); return null; }
    if (j.state === "ready") return j;
    liveOpen.delete(j.id);
    if (j.state === "error") throw new Error(j.error || "The simulator couldn't set this up.");
    return null;
  }
  // let go of the rep getting ready ahead. Resolves once the server has been told, of this one and
  // of any let go of before it: the next attempt is asked for only then (asking for one drops the
  // others on the server, and one still being asked about would be gone).
  let settled = Promise.resolve();
  function dropAhead() {
    const a = ahead; ahead = null;
    if (a) {
      a.off = true;
      settled = settled.then(() => a.p).then((got) => (got.j && liveOpen.has(got.j.id) ? stopSession(got.j.id) : null)).catch(() => {});
    }
    return settled;
  }
  const more1 = async () => {       // more situations when the deck is at its end (none left: it goes around)
    if (!more || !deck.atEnd()) return;
    try { const d = await api(deckUrl(spec, 30, ++seed)); if (!deck.add(d.items)) more = false; } catch { more = false; }
  };
  // get the rep after this one ready while this one plays
  let planning = 0;
  async function planAhead() {
    const mine = ++planning, r = rep;
    if (!useAhead || !r || r.phase === "load" || mode !== "run") return;
    let item = r.item;
    if (wish !== "again" && (wish === "next" || !stay)) { await more1(); item = deck.next(); }
    if (rep !== r || mine !== planning || !item) return;
    const opts = { ...OPTS }, key = repKey(item, opts);
    if (ahead?.key === key) return;
    await dropAhead();
    if (rep !== r || mine !== planning || ahead) return;
    const a = { key, off: false };
    a.p = prepare(item, opts, item === r.item ? 10 : 30, r.j.id, () => a.off || !alive).then((j) => ({ j }), (e) => ({ e }));
    ahead = a; r.asked = true;
  }
  let replanT = 0;
  const replan = () => { clearTimeout(replanT); replanT = setTimeout(planAhead, 350); };

  // one rep, from its lead-in to its end: its final status; null: the player let go of it; STOPPED:
  // the server stopped it; {error}
  function play(item, opts, j, stale) {
    return new Promise((resolve) => {
      const r = rep = { item, opts, j, att: null, phase: "load", asked: false };
      if (maxSpeed !== (j.max_speed ?? 1)) { maxSpeed = j.max_speed ?? 1; drawOpts(); }      // the speeds offered: those the bot keeps up with
      const speed = pickSpeed(liveSpeeds(maxSpeed, true), wantSpeed);
      const slow = setTimeout(() => { if (rep === r && r.phase === "load") hud("note", `<div class="hsit">The game view isn't responding. Reload the page if it stays like this.</div>`); }, 20000);
      const end = (v) => {
        clearTimeout(slow);
        r.att?.close(); liveOpen.delete(j.id);
        if (rep === r) { rep = null; onLoaded = onFailed = null; iframe.style.pointerEvents = ""; }
        resolve(v);
      };
      r.letGo = () => { stopSession(j.id); end(null); };
      onFailed = (why) => end({ error: `The game view couldn't load the rep: ${why}` });
      onLoaded = () => {
        if (stale() || rep !== r) return;
        r.phase = "lead";
        r.att = streamAttempt({ j, send, iframe, speed, alive: () => rep === r, strip: OWN });
        r.att.done.then((st) => end(st === null ? STOPPED : st), (e) => end({ error: e.message || String(e) }));
        planAhead();
      };
      send({ type: "load", url: `/api/live/${j.id}/prefix.slp`, name: "attempt.slp", frame: j.start - 1 });
    });
  }
  function hudVerdict(p) {
    const v = verdictOf(p);
    hud(`verdict ${v.cls}`, `<div class="hbig" id="dVerdict" data-verdict="${esc(v.verdict ?? "")}">${esc(v.title)}</div>
      ${v.detail ? `<div class="hdetail">${esc(v.detail)}</div>` : ""}${v.their ? `<div class="hthey">They: ${esc(v.their)}</div>` : ""}`);
  }

  // ── the reps, one after another ──
  async function run() {
    const mine = ++gen, stale = () => !alive || mine !== gen;
    mode = "run"; note = ""; PAD.stop(); PAD.start(); PAD.resumeAdapter(); drawBar();
    let fails = 0, stops = 0, again = false;
    for (;;) {
      const item = deck.cur();
      if (!item) return halt("None of these situations can be played here.");
      drawSit();
      const opts = { ...OPTS }, key = repKey(item, opts);
      // its attempt: the one got ready ahead when that is this rep, else a new one
      let got;
      if (hudKind !== "verdict") hud("wait", `<div class="hsit">Getting it ready…</div>`);
      if (ahead && ahead.key === key) { const a = ahead; ahead = null; got = await a.p; }
      else { await dropAhead(); if (stale()) return; got = await prepare(item, opts, again ? 10 : 30, null, stale).then((j) => ({ j }), (e) => ({ e })); }
      if (stale()) { if (got.j && liveOpen.has(got.j.id)) stopSession(got.j.id); return; }
      if (got.e) {
        // a situation the server won't start is skipped; with nothing else to play, its sentence is shown
        if ((got.e.status === 400 || got.e.status === 404) && deck.size() > 1 && ++fails <= 12) { deck.drop(item.id); await more1(); if (stale()) return; again = false; continue; }
        return halt(got.e.message || String(got.e));
      }
      if (!got.j) { if (++stops > 2) return halt("The rep was stopped: something else started an attempt (another Drill tab?)."); continue; }
      fails = 0;
      if (wish === "next" && !single) { wish = null; stopSession(got.j.id); await step(); if (stale()) return; again = false; continue; }
      wish = null;
      const st = await play(item, opts, got.j, stale);
      if (stale()) return;
      if (st === STOPPED) {
        // getting the next rep ready stopped this one: a server that can't do both. From here on, one at a time.
        if (++stops > 2) return halt("The rep was stopped: something else started an attempt (another Drill tab?).");
        useAhead = false; await dropAhead(); if (stale()) return;
        again = true; continue;
      }
      if (st?.error) return halt(st.error);
      if (st) {
        stops = 0;
        const p = st.result?.punish || null;
        reps.push({ verdict: p?.verdict ?? null, their: p?.their || st.defend?.events || [] });
        drawTally(); hudVerdict(p);
        const t0 = performance.now();
        while (!stale() && !wish && performance.now() - t0 < VERDICT_MS) await sleep(40);
        if (stale()) return;
      }
      const w = wish; wish = null;
      if (w === "again" || (w !== "next" && stay) || single) again = true;
      else { await step(); if (stale()) return; again = false; }
    }
  }
  const step = async () => { await more1(); deck.step(); };
  // the drill stops: by the player (Stop), or by itself with the reason
  async function pause(why = "") {
    if (mode !== "run") return;
    ++gen; mode = "paused"; note = why; wish = null;
    rep?.letGo(); PAD.stop(); drawBar();
    const t = drillTally(reps);
    hud("paused", `<div class="hbig">${why ? "Stopped" : "Paused"}</div>${why ? `<div class="hdetail" id="dNote">${esc(why)}</div>` : ""}
      ${t.n ? `<div class="hdetail">${t.punished} of ${t.n} punished (${pc(t.rate)})</div>` : ""}
      <div class="hthey"><kbd>Enter</kbd> go on · <kbd>Esc</kbd> done</div>`);
    await dropAhead();
  }
  const halt = (why) => pause(why);
  function resume() { if (mode === "paused") { hud(""); run(); } }
  // Same again / Next: now, whatever is on screen
  function cmd(w) {
    if (mode === "show" || (w === "next" && single)) return;
    if (mode === "paused") { if (w === "next") deck.step(); hud(""); run(); return; }
    wish = w;
    if (rep) rep.letGo();
  }
  function toggleStay() {
    if (single || mode === "show") return;
    stay = !stay; localStorage.setItem("drillStay", stay ? "1" : "0");
    drawBar(); replan();
  }

  // ── Show me: the master's tries at this situation, against the same options ──
  async function showMe() {
    const item = deck.cur();
    if (!item || mode === "show") return;
    const mine = ++gen, stale = () => !alive || mine !== gen || mode !== "show";
    mode = "show"; wish = null;
    rep?.letGo(); PAD.stop(); hud(""); drawBar();
    const opts = { ...OPTS };
    show = { item, opts, job: null, j: null, g: null, sections: [], at: [0, 0, 0], loop: null };
    $("#dPanel").hidden = true; $("#dShow").hidden = false;
    $("#dShow").innerHTML = `<div class="sec"><h3>What the master does</h3><div class="sit">${esc(sitText(item))}</div><div class="dim">Against: ${esc(optWords(opts))}</div>
      <div class="progress"><div class="dim" id="showMsg">Starting…</div><div class="bar"><i id="showBar"></i></div></div></div>`;
    try {
      await dropAhead();
      const g = await api(`/api/game/${item.game}`);
      if (stale()) return;
      const job = await api("/api/branch", { game: item.game, k: 16, horizon: 0, defend: defendOf(item, opts) });
      if (stale()) { cancelJob(job.id); return; }
      show.job = job.id;
      const left = timer();
      const j = await waitJob(job, (j) => {
        if (stale()) return;
        const m = $("#showMsg"); if (m) m.textContent = j.state === "queued" ? "Waiting for the simulator…" : j.state === "loading" ? "Loading the models (first time only)…" : `The master plays it ${j.k} times…${left(j.progress)}`;
        const b = $("#showBar"); if (b) b.style.width = `${Math.round((j.progress || 0) * 100)}%`;
      });
      if (stale()) return;
      if (!j) throw new Error("That request was cancelled.");
      Object.assign(show, { job: null, j, g, sections: groupTries(j.options) });
      drawShow(); watchTry();
    } catch (e) { if (stale()) return; toast(e.message || String(e), 6000); backToDrill(); }
  }
  const tryAt = () => { const s = show.sections[show.at[0]], gp = s?.groups[show.at[1]]; return gp ? gp.tries[show.at[2] % gp.tries.length] : null; };
  const tryWords = (o) => { const v = verdictOf(o.punish); return [v.title, v.detail].filter(Boolean).join(": "); };
  function drawShow() {
    const { item, opts, j, sections } = show, k = j.options.length;
    const group = (gp, sn, gn) => {
      const focus = show.at[0] === sn && show.at[1] === gn, o = gp.tries[show.at[2] % gp.tries.length];
      return `<div class="opt ${focus ? "focus" : ""}" data-s="${sn}" data-g="${gn}">
        <div class="dot" style="background:${focus ? ME_COL : "#3a4150"}"></div>
        <div><div class="lbl">${esc(gp.label || "nothing")}</div>
          <div class="res hitline">${gp.tries.length} of ${k} tries · ${esc(gp.line.text)}</div>
          ${focus ? `<div class="res" style="margin-top:6px">${gp.tries.length > 1 ? `<button class="btn tiny" data-step="-1">‹</button> try ${show.at[2] % gp.tries.length + 1} of ${gp.tries.length} <button class="btn tiny" data-step="1">›</button> · ` : ""}<span class="thistry">${esc(tryWords(o))}</span>
            <div>${esc(o.label || "")}${o.punish?.their?.length ? ` · they: ${esc(theirWords(o.punish.their))}` : ""} · <a class="dl" href="${o.url}" download="master_${item.start}_${o.i}.slp" title="Save this try as a replay file">.slp</a></div></div>` : ""}
        </div>
        <div style="text-align:right"><span class="net ${gp.line.punished ? "pos" : "zero"}">${gp.line.punished}/${gp.tries.length}</span><div class="faint" style="font-size:11px">punished</div></div></div>`;
    };
    $("#dShow").innerHTML = `<div class="sec"><h3>What the master does</h3><div class="sit">${esc(sitText(item))}</div>
        <div class="dim">Against: ${esc(optWords(opts))}</div>
        <div class="summary" id="showSum">${k} tries: ${esc(triesLine(j.options).text)}.</div>
        <div class="faint" style="font-size:12.5px">Grouped by what they did, then by the master's first move. Click a line to watch it.</div></div>
      <div class="opts" id="showList">${sections.map((s, sn) => `${sections.length > 1 || s.their ? `<div class="sechead"><b>${esc(s.their ? `They: ${s.their}` : "They did nothing on the floor")}</b><span>${s.tries.length} tries · ${s.line.punished} punished</span></div>` : ""}
        ${s.groups.map((gp, gn) => group(gp, sn, gn)).join("")}`).join("")}</div>`;
    $("#dShow").querySelectorAll(".opt").forEach((el) => (el.onclick = (e) => {
      if (e.target.closest("a")) return;
      const sn = +el.dataset.s, gn = +el.dataset.g, st = e.target.closest("[data-step]"), L = show.sections[sn].groups[gn].tries.length;
      if (st) show.at = [sn, gn, (show.at[2] + +st.dataset.step + L) % L];
      else show.at = [sn, gn, 0];
      drawShow(); watchTry();
    }));
  }
  // the chosen try over the real game, from just before the situation, on repeat
  function watchTry() {
    const { item, j, g } = show, o = tryAt();
    if (!o) return;
    const me = g.summary.me.port, opp = g.summary.opp.port;
    const a = Math.max(g.series.frame0, Math.min(j.defend?.start ?? item.start, j.frame) - 20);
    const e = Math.min(g.last, tryEnd(j, o));
    onFailed = null;
    onLoaded = () => {
      if (mode !== "show" || show?.j !== j) return;
      send({ type: "ghosts", ghosts: [{ url: `${o.url}?only=${me}`, label: "@", color: ME_COL }, { url: `${o.url}?only=${opp}`, label: "@", color: OPP_COL }] });
      send({ type: "range", start: a, end: e });
      send({ type: "speed", fps: watchFps });
      send({ type: "seek", frame: a }); send({ type: "play" });
      show.loop = [a, e];
    };
    show.loop = null;
    send({ type: "pause" });
    send({ type: "load", url: `/api/game/${item.game}/replay.slp`, name: g.summary.file, frame: a });
  }
  function setWatchFps(fps) {
    watchFps = fps; localStorage.setItem("watchFps", fps);
    // (the viewer reads the speed when playback starts: restart it if it's playing)
    if (vrunning) { send({ type: "pause" }); send({ type: "speed", fps }); send({ type: "play" }); } else send({ type: "speed", fps });
    const b = $("#showSpeed"); if (b) b.textContent = WATCH.find(([v]) => v === fps)[1];
  }
  function backToDrill() {
    if (mode !== "show") return;
    if (show?.job) cancelJob(show.job);
    show = null; onLoaded = onFailed = null;
    send({ type: "pause" }); send({ type: "range", start: null }); send({ type: "ghosts", ghosts: [] }); send({ type: "speed", fps: 60 });
    $("#dShow").hidden = true; $("#dShow").innerHTML = ""; $("#dPanel").hidden = false;
    run();
  }

  // ── keys and the controller's own buttons ──
  const onKey = (e) => {
    if (e.target.closest?.("input,select,textarea") || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    const k = e.key.toLowerCase();
    if (mode === "show") {
      if (k === "escape" || k === "m") backToDrill();
      else if (e.code === "Space") send({ type: "toggle" });
      else return;
    }
    else if (k === "escape") { if (mode === "paused") location.hash = backHash; else pause(); }
    else if (k === "r") cmd("again");
    else if (k === "n") cmd("next");
    else if (k === "t") toggleStay();
    else if (k === "m") showMe();
    else if (k === "enter" && mode === "paused") resume();
    else return;
    e.preventDefault();
  };
  window.addEventListener("keydown", onKey);
  let held = null;       // (a button already down on arrival, e.g. the Start that got here, is not a press)
  const padLoop = () => {
    if (!alive) return;
    const now = new Set(PAD.read().buttons.filter((b) => OWN.includes(b))), hit = (b) => !!held && now.has(b) && !held.has(b);
    if (mode === "show") { if (hit("start")) backToDrill(); }
    else {
      if (hit("dleft")) cmd("again");
      if (hit("dright")) cmd("next");
      if (hit("ddown")) toggleStay();
      if (hit("start")) { if (mode === "paused") resume(); else pause(); }
    }
    held = now;
    showController();
    requestAnimationFrame(padLoop);
  };

  ctx.onLeave(() => {
    alive = false; ++gen; clearTimeout(replanT);
    rep?.letGo(); dropAhead(); PAD.stop();
    if (show?.job) cancelJob(show.job);
    window.removeEventListener("message", onMsg); window.removeEventListener("keydown", onKey);
  });
  drawSit(); drawTally(); drawOpts(); drawCtl(); drawBar();
  requestAnimationFrame(padLoop);
  run();
}
