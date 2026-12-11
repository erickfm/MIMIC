// The page's logic that needs no page: imported by app.js, and by the tests in drill/tests/js
// (node --test), so nothing here may touch the document.

// The viewer can't take a new replay while it's still loading one (the two overlap and either may
// win), and it doesn't answer a load of the replay it's already showing: it then also stops taking
// seeks until some other replay loads. So loads go one at a time: one asked for meanwhile waits, and
// replaces any other waiting; a load of the replay already shown isn't sent (what a load resets is
// reset here instead); a load the viewer never answers is given up on after `giveUp` ms.
// onLoaded() runs when the newest load asked for is in (not for one that was overtaken);
// onError(why) when the viewer says it couldn't load it.
export function viewerSender(iframe, onLoaded, onError = () => {}, giveUp = 30000) {
  let asked = null, next = null, shown = null, up = false, timer = 0;
  const raw = (m) => iframe.contentWindow?.postMessage(m, "*");
  // the load asked for is in (ok), failed (why) or was given up on: the waiting one goes, else the page hears
  const done = (ok, why) => {
    clearTimeout(timer);
    if (asked) { shown = ok ? asked.url : null; asked = null; }
    if (next) { const m = next; next = null; send(m); } else if (ok) onLoaded(); else if (why) onError(why);
  };
  const send = (m) => {
    // a seek while a load waits its turn is for that replay (sent now, the viewer would take it for
    // the one it is still loading, and the waiting one would open where it was first asked for)
    if (m.type === "seek" && next) { next = { ...next, frame: m.frame }; return; }
    if (m.type !== "load") return raw(m);
    if (asked || !up) { next = m; return; }
    asked = m;
    if (m.url === shown) {
      raw({ type: "range", start: null }); raw({ type: "ghosts", ghosts: [] });
      if (m.frame != null) raw({ type: "seek", frame: m.frame });
      timer = setTimeout(() => done(true), 0);
      return;
    }
    timer = setTimeout(() => done(false), giveUp);
    raw(m);
  };
  return {
    send,
    // the viewer's document is up (the iframe's load event): it takes messages from here on. `first`
    // is the load to start with, unless one was asked for while it was starting.
    boot: (first) => { up = true; const m = next || first; next = null; if (m) send(m); },
    // call on the viewer's "loaded" (with its url, when it says which load it answers: one for
    // another replay than the one asked for is an overtaken load's)
    loaded: (url) => { if (url == null || !asked || url === asked.url) done(true); },
    // call on the viewer's "error" message: it couldn't load the replay ("replaced": a newer load
    // took its place, and answers for itself)
    failed: (m) => { if (asked && !m?.replaced && (m?.url == null || m.url === asked.url)) done(false, m?.error || "the replay couldn't be read"); },
    waiting: () => !!asked,
  };
}

// ── live play: speeds ──
export const LIVE_SPEEDS = [[1, "Full speed"], [0.75, "¾"], [0.5, "½"], [0.25, "¼"]];
// the speeds offered: those the bot keeps up with (practice: not below ½); never none
export function liveSpeeds(maxSpeed, practice) {
  const speeds = LIVE_SPEEDS.filter(([v]) => v <= maxSpeed + 1e-6 && (!practice || v >= 0.5));
  if (!speeds.length) speeds.push([maxSpeed, `${Math.round(maxSpeed * 100)}%`]);
  return speeds;
}
// the speed to play at: the one the player picked if it's offered, else the fastest offered below it
// (else the slowest offered). The pick itself is kept, so the speed comes back when the bot is fast again.
export function pickSpeed(speeds, want) {
  const vs = speeds.map(([v]) => v);
  if (vs.includes(want)) return want;
  const below = vs.filter((v) => v < want);
  return below.length ? Math.max(...below) : Math.min(...vs);
}

// ── practice: the running tally ──
// reps: [{landed, score (null = unscored)}]; you: what you did in the game scored the same way (or
// null); master, masterSe: the master's tries for this move (or null).
// One rep has about ±8 of luck in it, so nothing is called before 3 scored reps, and a gap is only
// called when it's at least 8 and at least twice its ± (vs the master: the two ± combined).
export function tallyStats(reps, you = null, master = null, masterSe = null) {
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const v = reps.map((r) => r.score).filter((x) => x != null);
  const out = { n: reps.length, hit: reps.filter((r) => r.landed).length, scored: v.length, mean: null, se: null,
                vsYou: null, vsMaster: null, callYou: null, callMaster: null, split: null };
  if (!v.length) return out;
  const m = mean(v), sd = v.length > 1 ? Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / (v.length - 1)) : null;
  out.mean = m;
  out.se = sd != null && v.length >= 3 ? sd / Math.sqrt(v.length) : null;     // shown, and used, from 3 reps on
  if (you != null) out.vsYou = m - you;
  if (master != null) out.vsMaster = m - master;
  if (out.se != null) {
    const call = (g, pm) => (Math.abs(g) >= Math.max(8, 2 * pm) ? (g > 0 ? "above" : "below") : "luck");
    if (you != null) out.callYou = call(out.vsYou, out.se);
    if (master != null && masterSe != null) out.callMaster = call(out.vsMaster, Math.hypot(out.se, masterSe));
  }
  const yes = reps.filter((r) => r.landed && r.score != null), no = reps.filter((r) => !r.landed && r.score != null);
  if (yes.length >= 2 && no.length >= 2) out.split = { yes: mean(yes.map((r) => r.score)), nYes: yes.length, no: mean(no.map((r) => r.score)), nNo: no.length };
  return out;
}

// ── seeks and the viewer's answers ──
// The viewer says which frame it shows a moment after each seek (up to half a second after a burst,
// more when it draws slowly), in order. Taken as where the page is, an answer to an earlier seek put
// the page back and the next press counted from there: quick presses were lost.
// sent(f): the page sought f. takes(m): a "frame" message from the viewer; false when it answers an
// earlier seek (the page keeps its own frame). A viewer that answers none of the seeks it was sent
// (it clamps or wraps a seek out of its range) is believed after `patience` ms: adopt(m) is then
// called with its last word.
export function seekEcho(adopt = () => {}, patience = 3000) {
  const sought = []; let at = 0, last = null, timer = 0;
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
  const give = () => { timer = 0; if (!sought.length || !last) return; const m = last; sought.length = 0; last = null; adopt(m); };
  return {
    sent: (f) => { sought.push(f); at = now(); last = null; },
    takes: (m) => {
      if (sought.length && !m.running) {
        const k = sought.indexOf(m.frame);
        if (k >= 0) { sought.splice(0, k + 1); at = now(); }
        if (sought.length && now() - at < patience) {
          last = m; clearTimeout(timer); timer = setTimeout(give, patience);
          return false;
        }
      }
      sought.length = 0; last = null; clearTimeout(timer); timer = 0;
      return true;
    },
    waiting: () => sought.length,
    stop: () => { clearTimeout(timer); timer = 0; sought.length = 0; last = null; },
  };
}

// ── punishes: the list, and practice against a scripted opponent ──
// a conversion's moves by name; "|" after a move the opponent could act after before the next hit
// ("shine | > down air"). A conversion with no hit of its own (a grab that was shielded) is its opener.
export const punishText = (c) => (c.moves || []).map((m) => m.name + (m.next_true === false ? " |" : "")).join(" > ") || c.opener || "";
// the rows shown: "all" yours, "drops" yours that didn't kill, "opp" theirs; never the laser-only ones
export const punishRows = (convs, show = "all") => (convs || []).filter((c) => !c.laser_only
  && (show === "opp" ? c.by === "opp" : c.by === "me" && (show !== "drops" || !c.did_kill)));
// how it ended, in the list's words
export const punishEnded = (c) => (c.did_kill ? "kill" : c.ended === "attacker died" ? (c.by === "opp" ? "they died" : "you died") : c.ended || "");
// "free N frames before them": only said from 10 frames on, and not of a kill
export const punishFree = (c) => (!c.did_kill && c.ending && c.ending.advantage >= 10 ? `free ${c.ending.advantage} frames before them` : "");
// the conversion and move with this script_start (a link to a punish names it)
export function findPunish(convs, start) {
  for (const c of convs || []) for (const m of c.moves || []) if (m.script_start === start) return { conv: c, move: m };
  return null;
}

// ── training: punish practice on situations from the player's games ──
// What the opponent does in a rep, as the server takes it (defend.di / tech / getup). in / away are
// relative to the player.
export const DI_OPTS = [["recorded", "As in your game"], ["none", "None"], ["in", "In"], ["away", "Away"], ["up", "Up"], ["down", "Down"], ["mix", "Mix"], ["bot", "Bot"]];
export const TECH_OPTS = [["mix", "Mix"], ["real", "Like your games"], ["in place", "In place"], ["in", "In"], ["away", "Away"], ["miss", "No tech"], ["bot", "Bot"]];
export const GETUP_OPTS = [["mix", "Mix"], ["stand", "Stand"], ["in", "Roll in"], ["away", "Roll away"], ["attack", "Attack"], ["bot", "Bot"]];
export const OPT_HELP = {
  di: { recorded: "The first hit as your opponent really held it, then mixed", mix: "A random direction on every hit", bot: "The bot's own DI" },
  tech: { mix: "A random tech option each time they land", real: "Random, as often as your opponents picked each option in your games", bot: "The bot's own choice" },
  getup: { mix: "A random getup after a missed tech", bot: "The bot's own choice" },
};
export const DRILL_DEFAULTS = { di: "recorded", tech: "mix", getup: "mix" };
// stored options, made whole: {di, tech, getup}
export function drillOptions(c) {
  const ok = (list, v, d) => (list.some(([k]) => k === v) ? v : d);
  return { di: ok(DI_OPTS, c?.di, DRILL_DEFAULTS.di), tech: ok(TECH_OPTS, c?.tech, DRILL_DEFAULTS.tech), getup: ok(GETUP_OPTS, c?.getup, DRILL_DEFAULTS.getup) };
}
// a getup only happens after a missed tech: with a tech that always comes out, the getup row has no say
export const getupMatters = (o) => !["in place", "in", "away"].includes(o.tech);
// the server's `defend` for a rep (and for the master's tries) at a deck item. air: what the item
// says (they fall until they land, or act as soon as they can); without it the server decides.
export function defendOf(item, o) {
  const d = { start: item.start, di: o.di, tech: o.tech, getup: o.getup };
  if (item.air) d.air = item.air;
  return d;
}
// the same rep again: same situation, same options (a rep prepared ahead is this one)
export const repKey = (item, o) => `${item.id}|${o.di}|${o.tech}|${o.getup}`;

// "#/train/techchase?opp=FALCO&move=up+throw&only=all" -> {kind, opp, move, only, src}; "#/train/hit/<game>/<start>"
// (one hit of one game) -> {hit: {game, start}}; null: not a drill route. `h` is the hash without "#".
// src "pack": the situations of the bot games against `opp` (a practice pack), not the player's own.
export function parseTrain(h) {
  let m = h.match(/^\/train\/hit\/(\w+)\/(-?\d+)$/);
  if (m) return { hit: { game: m[1], start: +m[2] } };
  m = h.match(/^\/train\/([\w-]+)(?:\?(.*))?$/);
  if (!m || m[1] === "hit") return null;
  const q = new URLSearchParams(m[2] || "");
  const pack = q.get("src") === "pack" && !!q.get("opp");
  return { kind: m[1], opp: q.get("opp") || null, move: q.get("move") || null, only: q.get("only") === "all" ? "all" : "dropped", src: pack ? "pack" : null };
}
const trainQuery = (s) => {
  const q = new URLSearchParams(), pack = s.src === "pack" && s.opp;
  if (s.opp) q.set("opp", s.opp);
  if (s.move) q.set("move", s.move);
  if (pack) q.set("src", "pack"); else if (s.only === "all") q.set("only", "all");
  return q;
};
export const trainHash = (s) => { const q = trainQuery(s).toString(); return `#/train/${s.kind}${q ? `?${q}` : ""}`; };
export const hitHash = (game, start) => `#/train/hit/${game}/${start}`;
export function deckUrl(s, n = 30, seed = 0) {
  const q = new URLSearchParams({ kind: s.kind }), pack = s.src === "pack" && s.opp;
  if (s.opp) q.set("opp", s.opp);
  if (s.move) q.set("move", s.move);
  if (pack) q.set("src", "pack"); else q.set("only", s.only === "all" ? "all" : "dropped");     // (a pack has no drops: all of it)
  q.set("n", n); q.set("seed", seed);
  return `/api/train/deck?${q}`;
}

// The situations of a drill, one after another, around again at the end. drop(id): one that can't
// be played is taken out for good (the one after it takes its place); add(items): more from the
// server, returns how many were new.
export function makeDeck(items = []) {
  const list = [...items], gone = new Set(); let at = 0;
  return {
    size: () => list.length,
    at: () => at,
    cur: () => list[at] ?? null,
    next: () => (list.length ? list[(at + 1) % list.length] : null),
    atEnd: () => at >= list.length - 1,
    step: () => { if (list.length) at = (at + 1) % list.length; return list[at] ?? null; },
    drop: (id) => { const k = list.findIndex((x) => x.id === id); if (k < 0) return; gone.add(id); list.splice(k, 1); if (k < at) at--; if (at >= list.length) at = 0; },
    add: (more) => { const have = new Set(list.map((x) => x.id)), fresh = (more || []).filter((x) => !have.has(x.id) && !gone.has(x.id)); list.push(...fresh); return fresh.length; },
  };
}

// what they did on the floor after a hit of the punish list, as the deck words it ("tech away",
  // "no tech, roll in", "no tech, getup attack"); null: they never landed in tumble
export function floorWords(m) {
  if (m.floor === "tech roll") return `tech ${m.floor_dir || "roll"}`;
  if (m.floor === "missed tech") return m.getup === "getup roll" ? `no tech, roll ${m.getup_dir || "?"}` : m.getup ? `no tech, ${m.getup}` : "no tech";
  return m.floor || null;
}
// one hit from a game's punish list as a deck item (the game view's "Practice from this hit"). s: the
// game's summary; conv, move: from /api/punishes. A tech chase when they landed in tumble after it.
// (No `air`: the server decides it from the hit.)
export function itemFromHit(game, s, conv, move) {
  const k = conv.moves.indexOf(move), later = conv.moves.slice(k + 1), their = floorWords(move);
  return {
    id: `${game}:${move.script_start}`, game, start: move.script_start, kind: their ? "techchase" : "followup",
    move: move.name, pct: move.victim_pct, opp: s?.opp?.char ?? null, opp_name: s?.opp?.char_name ?? "them", me: s?.me?.char_name ?? null,
    stage: s?.stage ?? null, date: s?.start ?? null,
    original: { outcome: later.length ? (move.next_true === false ? "late" : "punished") : "none", their,
                damage_after: later.reduce((x, m) => x + (m.damage || 0), 0) },
  };
}

const pc = (v) => `${Math.round(v * 100)}%`;
export const count = (n) => Math.round(n).toLocaleString("en-US");
export const KIND_NAMES = { techchase: "Tech chases", followup: "Follow-ups", missed: "Openings" };
// a kind's card on the Train page: the player's real numbers
export function kindHead(k) {
  const total = k.total || 0, part = (n) => (total ? (n || 0) / total : 0);
  const rate = k.rate ?? part(k.punished);
  return { total, rate, text: total ? `You punished ${pc(rate)} of ${count(total)}` : "None in your games yet",
           split: [["punished", k.punished || 0, part(k.punished)], ["late", k.late || 0, part(k.late)], ["nothing", k.none || 0, part(k.none)]] };
}
// what the player has practiced of a kind, in a line ("" before the first rep)
export function practiceLine(p) {
  if (!p || !p.reps) return "";
  const rate = p.rate ?? (p.punished || 0) / p.reps;
  return `Practiced: ${count(p.reps)} rep${p.reps === 1 ? "" : "s"}, ${pc(rate)} punished`;
}
// the drops of a kind the master usually punishes ("real drops"), found by the server in the background:
// {real, graded, grading}. "" when nothing has been checked (and nothing is being)
export function realLine(k) {
  if (k?.real == null) return "";
  if (!k.graded && !k.real) return k.grading ? "Checking which of your drops the master punishes…" : "";
  return `${count(k.real)} real drop${k.real === 1 ? "" : "s"} found${k.grading ? " so far" : ""}`;
}
// what the master does in a situation (a deck item's `master`: it punished p of n tries), as the
// target for it. "" for one not checked yet
export function masterLine(m) {
  if (!m || !m.n) return "";
  const parts = [`punishes ${m.p} of ${m.n}`];
  if (m.p && m.label) parts.push(`usually ${m.label}`);
  if (m.p && m.dmg > 0) parts.push(`${Math.round(m.dmg)}% on average`);
  return `Master: ${parts.join(", ")}`;
}
// what happened in the real game in a deck item's situation. pack: the game is a bot game (the
// master bot played the player's side there)
export function originalLine(o, pack = false) {
  if (!o) return "";
  const dmg = o.damage_after > 0 ? ` (+${Math.round(o.damage_after)}%)` : "", who = pack ? "The master bot" : "You";
  const you = o.outcome === "punished" ? `${who} punished it${dmg}.` : o.outcome === "late" ? `${who} hit them, but late${dmg}.` : `${who} got nothing.`;
  return o.their ? `${you} They: ${o.their}.` : you;
}

const TECH_SAID = { miss: "no tech", "in place": "tech in place", in: "tech in", away: "tech away", roll: "tech roll" };
const GETUP_SAID = { stand: "stood up", in: "rolled in", away: "rolled away", roll: "rolled", attack: "getup attack" };
// one thing the opponent did ({what: "di"|"tech"|"getup", choice}), in words. The server's choices:
// di "as it happened" | "none" | "in" | ...; tech "tech in place" | "tech away" | ... | "miss";
// getup "stand" | "getup attack" | "in" | "away" | "roll"
export function eventWords(e) {
  const c = String(e.choice ?? "");
  if (e.what === "tech") return TECH_SAID[c] ?? (c.startsWith("tech") ? c : `tech ${c}`);
  if (e.what === "getup") return GETUP_SAID[c] ?? c;
  return `DI ${c}`;
}
// what they did over a rep, in a line: their DI (each different one once, in order), then the floor
export function theirWords(events) {
  const ev = events || [], di = [...new Set(ev.filter((e) => e.what === "di").map((e) => e.choice))];
  const out = di.length ? [`DI ${di.slice(0, 3).join(", ")}${di.length > 3 ? "…" : ""}`] : [];
  for (const e of ev) if (e.what !== "di") out.push(eventWords(e));
  return out.join(" · ");
}
// what a rep counts under in the tally: what they did on the floor; with no floor in it, their DI
export function theirKeys(events) {
  const ev = events || [], floor = [...new Set(ev.filter((e) => e.what === "tech" || e.what === "getup").map(eventWords))];
  if (floor.length) return floor;
  const di = ev.find((e) => e.what === "di");
  return di ? [eventWords(di)] : [];
}
// the session so far. reps: [{verdict, their}] -> counts, the punished share, and a row for each
// thing they did: how often it was punished
export function drillTally(reps) {
  const n = reps.length, of = (v) => reps.filter((r) => r.verdict === v).length, rows = new Map();
  for (const r of reps) for (const key of theirKeys(r.their)) {
    const row = rows.get(key) || { key, n: 0, punished: 0 };
    row.n++; if (r.verdict === "punished") row.punished++;
    rows.set(key, row);
  }
  return { n, punished: of("punished"), late: of("late"), missed: of("missed"), gotHit: of("got hit"), rate: n ? of("punished") / n : null,
           rows: [...rows.values()].sort((a, b) => b.n - a.n || a.key.localeCompare(b.key)) };
}
const VERDICTS = { punished: ["Punished", "good"], late: ["Late", "warn"], missed: ["Missed", "bad"], "got hit": ["Got hit", "bad"] };
const fr = (v) => `${v} frame${v === 1 ? "" : "s"}`;
// a rep's result (result.punish) for the big line: {verdict, title, cls, detail, their}
export function verdictOf(p) {
  if (!p) return { verdict: null, title: "Done", cls: "", detail: "", their: "" };
  const [title, cls] = VERDICTS[p.verdict] || [String(p.verdict ?? "Done"), ""];
  const parts = [];
  if (p.kill) parts.push("Kill");
  if (p.damage > 0) parts.push(`${Math.round(p.damage)}%`);
  if (p.hits > 1) parts.push(`${p.hits} hits${p.true_hits != null && p.true_hits < p.hits ? `, ${p.true_hits} true` : ""}`);
  if (p.verdict === "late" && p.hit_after != null) parts.push(`first hit ${fr(p.hit_after)} after you could move`);
  if (p.verdict === "missed") parts.push(p.ended === "time" ? "Time ran out" : "They got away");
  if (p.verdict === "got hit") parts.push("They hit you first");
  return { verdict: p.verdict ?? null, title, cls, detail: parts.join(" · "), their: theirWords(p.their) };
}

// the master's tries against the opponent's options, summed up: how many punished, how soon (the
// middle one of those that hit), the damage on average. tries: [{punish}]
export function triesLine(tries) {
  const ps = tries.map((o) => o.punish || {}), n = ps.length, of = (v) => ps.filter((p) => p.verdict === v).length;
  const hits = ps.map((p) => p.hit_after).filter((v) => v != null).sort((a, b) => a - b);
  const after = hits.length ? Math.round((hits[(hits.length - 1) >> 1] + hits[hits.length >> 1]) / 2) : null;
  const dealt = n ? Math.round(ps.reduce((x, p) => x + (p.damage || 0), 0) / n) : 0, kills = ps.filter((p) => p.kill).length;
  const punished = of("punished"), late = of("late");
  const one = ps[0] || {};
  const text = n === 1
    ? `${(VERDICTS[one.verdict]?.[0] ?? "Missed").toLowerCase()}${one.hit_after != null ? `, first hit after ${fr(one.hit_after)}` : ""}, ${dealt}%${one.kill ? ", kill" : ""}`
    : `${punished} of ${n} punished${late ? `, ${late} late` : ""}${after != null ? `; first hit typically after ${fr(after)}` : ""}; ${dealt}% on average${kills ? `; ${kills} kill${kills === 1 ? "" : "s"}` : ""}`;
  return { n, punished, late, after, dealt, kills, text };
}
// The last frame worth watching of one of the master's tries (they end by themselves, each at its
// own time, and the server doesn't say when): a moment after the last thing that happened in it.
// j: the job ({frame: the takeover, horizon: the longest a try can be}); o: the try
export function tryEnd(j, o) {
  const p = o.punish || {}, last = Math.max(j.frame + (p.hit_after ?? o.first_hit ?? 0), ...(p.their || []).map((e) => e.frame));
  return Math.min(j.frame + (j.horizon || 480), Math.max(j.frame + 120, last + 75));
}
// The master's tries for the list: by what the opponent did (most often first), and inside that by
// the master's first move, the move that punished most often first; a move's best try comes first.
// options: [{i, label, group, punish: {verdict, damage, kill, their}}]
export function groupTries(options) {
  const rank = (o) => { const p = o.punish || {}; return (p.verdict === "punished" ? 2000 : p.verdict === "late" ? 1000 : 0) + (p.kill ? 500 : 0) + (p.damage || 0); };
  const by = (list, key) => { const m = new Map(); for (const o of list) { const k = key(o); if (!m.has(k)) m.set(k, []); m.get(k).push(o); } return [...m.entries()]; };
  const share = (t) => t.filter((o) => o.punish?.verdict === "punished").length / t.length;
  return by(options || [], (o) => theirKeys(o.punish?.their).join(", "))
    .map(([their, tries]) => ({
      their, tries, line: triesLine(tries),
      groups: by(tries, (o) => o.group || o.label || "")
        .map(([label, t]) => ({ label, tries: [...t].sort((a, b) => rank(b) - rank(a)), line: triesLine(t) }))
        .sort((a, b) => share(b.tries) - share(a.tries) || b.line.dealt - a.line.dealt || b.tries.length - a.tries.length),
    }))
    .sort((a, b) => b.tries.length - a.tries.length || a.their.localeCompare(b.their));
}
