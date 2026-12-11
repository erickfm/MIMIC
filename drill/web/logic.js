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
// left / right as seen from the player at the hit: dx = their x − yours
export const sideNote = (side, dx) => (!dx || (side !== "left" && side !== "right") ? "" : (side === "right") === (dx > 0) ? "away from you" : "toward you");
export const DI_CHOICES = [["recorded", "As it happened"], ["none", "None"], ["left", "Left"], ["right", "Right"]];
export const FLOOR_CHOICES = [["bot", "Bot decides"], ["in place", "Tech in place"], ["left", "Tech left"], ["right", "Tech right"], ["miss", "No tech"], ["surprise", "Surprise me"]];
export const GETUP_CHOICES = [["bot", "Bot decides"], ["stand", "Stand"], ["left", "Roll left"], ["right", "Roll right"], ["attack", "Getup attack"]];
export const SURPRISE = ["in place", "left", "right", "miss"];   // what Surprise me picks from
// a stored choice, made whole: {di, floor, getup}
export function punishChoice(c) {
  const ok = (list, v, d) => (list.some(([k]) => k === v) ? v : d);
  return { di: ok(DI_CHOICES, c?.di, "recorded"), floor: ok(FLOOR_CHOICES, c?.floor, "bot"), getup: ok(GETUP_CHOICES, c?.getup, "bot") };
}
// the server's `defend` for one rep. pick: Surprise me's floor option for this rep (null: none of
// them can happen at this hit, so the bot decides)
export function defendBody(start, choice, pick = null) {
  const surprise = choice.floor === "surprise", tech = surprise ? pick || "bot" : choice.floor;
  return { start, di: choice.di, tech, getup: tech === "miss" && !surprise && choice.getup !== "bot" ? choice.getup : null };
}
// Surprise me: the floor options to try for a rep, in a random order, without those the server has
// refused at this hit
export function surpriseOrder(refused = [], rnd = Math.random) {
  const a = SURPRISE.filter((t) => !refused.includes(t));
  for (let i = a.length - 1; i > 0; i--) { const k = Math.floor(rnd() * (i + 1)); [a[i], a[k]] = [a[k], a[i]]; }
  return a;
}
const DI_WORDS = { recorded: "as it happened", none: "none", left: "left", right: "right", up: "up", down: "down", in: "toward you", away: "away from you" };
const TECH_WORDS = { bot: "the bot decided", "in place": "tech in place", left: "tech left", right: "tech right", in: "tech toward you", away: "tech away", miss: "no tech" };
const GETUP_WORDS = { stand: "stood up", left: "rolled left", right: "rolled right", in: "rolled toward you", away: "rolled away", attack: "getup attack" };
const OVER_WORDS = {
  up: "Once they were up the bot played their side.",
  "hit again": "You hit them again before they reached the floor.",
  launched: "After the DI the bot played their side.",
  "no floor": "They didn't land on the floor in tumble, so there was no tech.",
  died: "They died.",
  "lying: the getup is not scripted": "They stayed down; the bot chose the getup.",
};
// what the opponent was told to do, in a line: "DI none; no tech, then getup attack"
export function defendWords(d) {
  const tech = d?.tech_name ?? "bot", di = d?.di_name ?? "recorded";
  const getup = tech === "miss" && d.getup_name && d.getup_name !== "bot" ? `, then ${GETUP_WORDS[d.getup_name] ?? d.getup_name}` : "";
  return `DI ${DI_WORDS[di] ?? di}; ${tech === "bot" ? "on the floor the bot decides" : (TECH_WORDS[tech] ?? tech) + getup}`;
}
// the master's tries against a scripted option, summed up: how many hit, how soon (the middle one
// of those that hit), and the damage dealt on average. tries: [{first_hit (null: never), dealt}]
export function triesLine(tries) {
  const n = tries.length, hits = tries.map((o) => o.first_hit).filter((v) => v != null).sort((a, b) => a - b);
  const after = hits.length ? Math.round((hits[(hits.length - 1) >> 1] + hits[hits.length >> 1]) / 2) : null;
  const dealt = n ? Math.round(tries.reduce((x, o) => x + (o.dealt || 0), 0) / n) : 0;
  const fr = (v) => `${v} frame${v === 1 ? "" : "s"}`;
  const text = n === 1 ? `${after != null ? `hit them after ${fr(after)}` : "never hit them"}, ${dealt}% dealt`
    : `${hits.length} of ${n} hit them${after != null ? `, typically after ${fr(after)}` : ""}; ${dealt}% dealt on average`;
  return { n, hit: hits.length, after, dealt, text };
}
// a rep's result in words. result: the live result (first_hit, dealt, took_stock); defend: the final
// status's defend; choice: what was chosen; pick: Surprise me's pick (null with none possible).
// {hit, head, dealt, they: [sentences]}
export function punishOutcome(result, defend, choice, pick = null) {
  const r = result || {}, d = defend || {}, n = r.first_hit;
  const hit = n != null;
  const head = hit ? `You hit them ${n} frame${n === 1 ? "" : "s"} after you could move.` : "You never hit them.";
  const dealt = `${r.dealt != null ? `Dealt ${Math.round(r.dealt)}%` : "Dealt nothing"}${r.took_stock ? ", and took the stock" : ""}.`;
  const tech = d.tech_name ?? "bot", floor = TECH_WORDS[tech] ?? tech;
  const getup = tech === "miss" && d.getup_name && d.getup_name !== "bot" ? `, then ${GETUP_WORDS[d.getup_name] ?? d.getup_name}` : "";
  const they = [];
  if (choice?.floor === "surprise") they.push(pick ? `The surprise was: ${floor}.` : "None of the floor options can happen at this hit, so the bot decided.");
  else they.push(`On the floor: ${floor}${getup}.`);
  they.push(`Their DI: ${DI_WORDS[d.di_name] ?? d.di_name ?? "as it happened"}.`);
  if (d.over && OVER_WORDS[d.over]) they.push(OVER_WORDS[d.over]);
  return { hit, head, dealt, they };
}
