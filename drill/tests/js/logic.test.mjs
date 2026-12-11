// The page's logic that needs no page (drill/web/logic.js): how replay loads go to the viewer, the
// live speeds offered, the practice tally, seeks and the viewer's answers, and the punish list and
// practice. node --test "drill/tests/js/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";
import { viewerSender, liveSpeeds, pickSpeed, tallyStats, seekEcho, punishText, punishRows, punishEnded, punishFree, findPunish, sideNote,
         punishChoice, defendBody, surpriseOrder, SURPRISE, punishOutcome, defendWords, triesLine } from "../../web/logic.js";

const tick = (ms = 5) => new Promise((r) => setTimeout(r, ms));
// a viewer that records what it's sent; answer() is its "loaded"
function fakeViewer(giveUp = 500) {
  const got = [], errors = [], loads = () => got.filter((m) => m.type === "load").map((m) => m.url);
  let n = 0;
  const v = viewerSender({ contentWindow: { postMessage: (m) => got.push(m) } }, () => n++, (why) => errors.push(why), giveUp);
  return { v, got, loads, errors, loaded: () => n, types: () => got.map((m) => m.type) };
}
const load = (url, frame) => ({ type: "load", url, name: url, frame });

test("viewer: nothing is sent before the viewer is up; the first load goes when it is", () => {
  const f = fakeViewer();
  f.v.boot(load("game", 18));
  assert.deepEqual(f.loads(), ["game"]);
  assert.equal(f.loaded(), 0);
  f.v.loaded();
  assert.equal(f.loaded(), 1);
});

test("viewer: a load asked for while the viewer is starting replaces the first one", () => {
  const f = fakeViewer();
  f.v.send(load("attempt"));
  assert.deepEqual(f.loads(), []);
  f.v.boot(load("game"));
  assert.deepEqual(f.loads(), ["attempt"]);
});

test("viewer: other messages go straight through", () => {
  const f = fakeViewer();
  f.v.boot(load("game"));
  f.v.send({ type: "seek", frame: 5 }); f.v.send({ type: "play" });
  assert.deepEqual(f.types(), ["load", "seek", "play"]);
});

test("viewer: loads go one at a time; the newest waiting one wins; an overtaken load isn't reported", () => {
  const f = fakeViewer();
  f.v.boot(load("game"));
  f.v.send(load("a")); f.v.send(load("b"));
  assert.deepEqual(f.loads(), ["game"]);            // still loading the game
  f.v.loaded();                                     // the game is in: nobody wants it any more
  assert.equal(f.loaded(), 0);
  assert.deepEqual(f.loads(), ["game", "b"]);       // "a" was never sent
  f.v.loaded();
  assert.equal(f.loaded(), 1);
  assert.equal(f.v.waiting(), false);
});

test("viewer: a load of the replay already shown isn't sent (the viewer wouldn't answer it); what a load resets is reset", async () => {
  const f = fakeViewer();
  f.v.boot(load("game", 18)); f.v.loaded();
  f.got.length = 0;
  f.v.send(load("game", 99));
  assert.deepEqual(f.loads(), []);
  assert.deepEqual(f.got, [{ type: "range", start: null }, { type: "ghosts", ghosts: [] }, { type: "seek", frame: 99 }]);
  assert.equal(f.loaded(), 1);
  await tick();
  assert.equal(f.loaded(), 2);                      // reported as loaded, a moment later
});

test("viewer: a load asked for right after one of the shown replay overtakes it", async () => {
  const f = fakeViewer();
  f.v.boot(load("game")); f.v.loaded();
  f.v.send(load("game"));                           // (back to the game…)
  f.v.send(load("attempt"));                        // (…and straight into the next attempt)
  await tick();
  assert.deepEqual(f.loads(), ["game", "attempt"]);
  assert.equal(f.loaded(), 1);                      // the game's "loaded" wasn't passed off as the attempt's
  f.v.loaded();
  assert.equal(f.loaded(), 2);
});

test("viewer: a different replay, then the first again, is a real load", () => {
  const f = fakeViewer();
  f.v.boot(load("game")); f.v.loaded();
  f.v.send(load("try")); f.v.loaded();
  f.v.send(load("game")); f.v.loaded();
  assert.deepEqual(f.loads(), ["game", "try", "game"]);
  assert.equal(f.loaded(), 3);
});

test("viewer: a load that's never answered is given up on, and the waiting one goes by itself", async () => {
  const f = fakeViewer(20);
  f.v.boot(load("broken"));
  f.v.send(load("game"));
  assert.deepEqual(f.loads(), ["broken"]);
  await tick(40);
  assert.deepEqual(f.loads(), ["broken", "game"]);  // (before: it waited until some other load was asked for)
  assert.equal(f.loaded(), 0);
  f.v.loaded();
  assert.equal(f.loaded(), 1);
});

test("viewer: after a load was given up on, the same replay is loaded for real", async () => {
  const f = fakeViewer(20);
  f.v.boot(load("game")); f.v.loaded();
  f.v.send(load("broken"));
  await tick(40);
  assert.equal(f.v.waiting(), false);
  f.v.send(load("broken"));                         // what the viewer shows now isn't known: ask it
  f.v.send(load("game"));
  f.v.loaded();
  assert.deepEqual(f.loads(), ["game", "broken", "broken", "game"]);
});

test("viewer: a seek while a load waits its turn goes with that load", () => {
  const f = fakeViewer();
  f.v.boot(load("game")); f.v.loaded("game");
  f.v.send(load("try"));                            // (the viewer is loading the attempt)
  f.v.send({ type: "load", url: "game", frame: 1101 });   // Stop: back to the game, waits for "try"
  f.v.send({ type: "seek", frame: 1073 });          // a decision jump meanwhile
  assert.deepEqual(f.got.filter((m) => m.type === "seek"), []);
  f.v.loaded("try");
  assert.deepEqual(f.got.at(-1), { type: "load", url: "game", frame: 1073 });
  // with one load only in flight the viewer keeps the seek for it itself
  f.v.send({ type: "seek", frame: 1200 });
  assert.deepEqual(f.got.at(-1), { type: "seek", frame: 1200 });
});

test("viewer: an answer that names another replay is an overtaken load's, not this one's", () => {
  const f = fakeViewer();
  f.v.boot(load("game")); f.v.loaded("game");
  f.v.send(load("try"));
  f.v.loaded("game");                               // (late, or a second answer)
  assert.equal(f.loaded(), 1);
  assert.equal(f.v.waiting(), true);
  f.v.loaded("try");
  assert.equal(f.loaded(), 2);
});

test("viewer: a load the viewer couldn't do is reported with its reason, and the next load goes", () => {
  const f = fakeViewer();
  f.v.boot(load("game")); f.v.loaded("game");
  f.v.send(load("gone"));
  f.v.failed({ type: "error", url: "game", error: "not this one" });                 // another load's error
  f.v.failed({ type: "error", url: "gone", error: "replaced by a newer load", replaced: true });
  assert.deepEqual(f.errors, []);
  assert.equal(f.v.waiting(), true);
  f.v.failed({ type: "error", url: "gone", error: "the replay could not be fetched (HTTP 404)" });
  assert.deepEqual(f.errors, ["the replay could not be fetched (HTTP 404)"]);
  assert.equal(f.v.waiting(), false);
  assert.equal(f.loaded(), 1);
  // the replay shown is not known after a failure: the game is asked for again, for real
  f.v.send(load("game"));
  assert.deepEqual(f.loads(), ["game", "gone", "game"]);
  // a failed load that was already overtaken isn't reported: the waiting one goes
  f.v.send(load("try"));
  f.v.failed({ type: "error", url: "game", error: "x" });
  assert.deepEqual(f.errors.length, 1);
  assert.deepEqual(f.loads(), ["game", "gone", "game", "try"]);
});

test("viewer: a viewer that's gone doesn't throw", () => {
  const v = viewerSender({ contentWindow: null }, () => {});
  v.boot(load("game")); v.send({ type: "play" }); v.loaded();
});

test("speeds: only those the bot keeps up with; practice not below ½; never none", () => {
  const names = (max, practice) => liveSpeeds(max, practice).map(([, n]) => n);
  assert.deepEqual(names(1, false), ["Full speed", "¾", "½", "¼"]);
  assert.deepEqual(names(1, true), ["Full speed", "¾", "½"]);
  assert.deepEqual(names(0.83, true), ["¾", "½"]);
  assert.deepEqual(names(0.75, true), ["¾", "½"]);
  assert.deepEqual(names(0.69, true), ["½"]);
  assert.deepEqual(names(0.69, false), ["½", "¼"]);
  assert.deepEqual(liveSpeeds(0.4, true), [[0.4, "40%"]]);
  assert.deepEqual(names(0.25, false), ["¼"]);
});

test("speeds: the player's pick is kept; a slower bot lowers the speed only while it lasts", () => {
  const at = (max, want, practice = true) => pickSpeed(liveSpeeds(max, practice), want);
  assert.equal(at(1, 1), 1);
  assert.equal(at(1, 0.75), 0.75);
  assert.equal(at(0.69, 0.75), 0.5);      // ¾ isn't offered this rep
  assert.equal(at(0.83, 0.75), 0.75);     // and is again the next
  assert.equal(at(0.83, 1), 0.75);
  assert.equal(at(1, 0.5), 0.5);
  assert.equal(at(0.4, 1), 0.4);
  assert.equal(at(1, 0.25), 0.5);         // ¼ was picked in Try it yourself; practice doesn't go below ½
  assert.equal(at(1, 0.25, false), 0.25);
});

const reps = (...xs) => xs.map(([landed, score]) => ({ landed: !!landed, score }));

test("tally: N of M landed it, the average, and ± only from 3 reps on", () => {
  let t = tallyStats(reps([1, 10]));
  assert.deepEqual([t.hit, t.n, t.mean, t.se], [1, 1, 10, null]);
  t = tallyStats(reps([1, 10], [0, 20]));
  assert.deepEqual([t.hit, t.n, t.mean, t.se], [1, 2, 15, null]);
  t = tallyStats(reps([1, 10], [0, 20], [1, 30]));
  assert.deepEqual([t.hit, t.n, t.mean], [2, 3, 20]);
  assert.ok(Math.abs(t.se - 10 / Math.sqrt(3)) < 1e-9);      // sd 10 over √3
});

test("tally: no scored rep, no numbers; unscored reps count as reps but not in the average", () => {
  let t = tallyStats([]);
  assert.deepEqual([t.n, t.hit, t.mean], [0, 0, null]);
  t = tallyStats(reps([1, null], [0, null]));
  assert.deepEqual([t.n, t.hit, t.mean], [2, 1, null]);
  t = tallyStats(reps([1, null], [1, 4], [0, 6]), 0);
  assert.deepEqual([t.n, t.hit, t.scored, t.mean, t.vsYou, t.callYou], [3, 2, 2, 5, 5, null]);
});

test("tally: a gap is not called before 3 reps", () => {
  const t = tallyStats(reps([1, 50], [1, 50]), 0, 0, 1);
  assert.equal(t.vsYou, 50); assert.equal(t.vsMaster, 50);
  assert.equal(t.callYou, null); assert.equal(t.callMaster, null);
});

test("tally: vs what you did: called only at 8 or more and at twice the ± or more", () => {
  // three reps at 20, 21, 22: mean 21, ± 0.58
  const r = reps([1, 20], [1, 21], [1, 22]);
  assert.equal(tallyStats(r, 12).callYou, "above");          // +9
  assert.equal(tallyStats(r, 13).callYou, "above");          // +8: on the line counts
  assert.equal(tallyStats(r, 14).callYou, "luck");           // +7: under 8, however small the ±
  assert.equal(tallyStats(r, 30).callYou, "below");          // −9
  assert.equal(tallyStats(r, 28.5).callYou, "luck");
  // a wide spread: 0, 20, 40: mean 20, ± 11.5 → twice that is 23
  const wide = reps([1, 0], [0, 20], [1, 40]);
  assert.equal(tallyStats(wide, 0).callYou, "luck");         // +20 is over 8 but under twice the ±
  assert.equal(tallyStats(wide, -4).callYou, "above");       // +24
  assert.equal(tallyStats(wide, 44).callYou, "below");
});

test("tally: vs the master's tries: the two ± combined, and the same floor of 8", () => {
  const r = reps([1, 20], [1, 21], [1, 22]);                 // mean 21, ± 0.58
  assert.equal(tallyStats(r, null, 10, 1).callMaster, "above");
  assert.equal(tallyStats(r, null, 16, 1).callMaster, "luck");     // +5: more than twice the ±, but under 8
  assert.equal(tallyStats(r, null, 10, 6).callMaster, "luck");     // +11, combined ± 6.03 → needs 12.06
  assert.equal(tallyStats(r, null, 34, 6).callMaster, "below");    // −13
  assert.equal(tallyStats(r, null, 10, null).callMaster, null);    // "other moves, once each": no ± to compare with
  assert.equal(tallyStats(r, null, null, null).vsMaster, null);
});

test("tally: when you landed it vs other moves, from 2 scored reps of each", () => {
  assert.equal(tallyStats(reps([1, 10], [1, 20], [0, 0])).split, null);
  assert.deepEqual(tallyStats(reps([1, 10], [1, 20], [0, 0], [0, -10], [0, null])).split, { yes: 15, nYes: 2, no: -5, nNo: 2 });
});

// ── seeks and the viewer's answers ──
const fr = (frame, running = false) => ({ type: "frame", frame, running });

test("seeks: an answer to an earlier seek isn't where the page is", () => {
  const e = seekEcho(() => {}, 200);
  assert.equal(e.takes(fr(10)), true);                 // nothing sought: the viewer is believed
  e.sent(20); e.sent(30); e.sent(40);
  assert.equal(e.takes(fr(20)), false);
  assert.equal(e.takes(fr(30)), false);
  assert.equal(e.takes(fr(40)), true);
  assert.equal(e.waiting(), 0);
  assert.equal(e.takes(fr(41)), true);                 // (the viewer's own step, later)
});

test("seeks: answers the viewer skipped are not waited for; a playing viewer is always believed", () => {
  const e = seekEcho(() => {}, 200);
  e.sent(20); e.sent(30); e.sent(40);
  assert.equal(e.takes(fr(40)), true);                 // it went straight to the last one
  e.sent(50); e.sent(60);
  assert.equal(e.takes(fr(55, true)), true);           // playing
  assert.equal(e.waiting(), 0);
  e.sent(20); e.sent(30); e.sent(20);                  // there and back: the first answer is the first seek's
  assert.equal(e.takes(fr(20)), false);
  assert.equal(e.takes(fr(30)), false);
  assert.equal(e.takes(fr(20)), true);
});

test("seeks: a frame from before the seek (the pause's) is not taken; a viewer that never gets there is believed in the end", async () => {
  const got = [];
  const e = seekEcho((m) => got.push(m.frame), 40);
  e.sent(500);
  assert.equal(e.takes(fr(120)), false);               // where it was paused
  assert.equal(e.takes(fr(500)), true);
  await tick(60);
  assert.deepEqual(got, []);
  e.sent(9999);                                        // past the end: the viewer stops at 800
  assert.equal(e.takes(fr(800)), false);
  await tick(70);
  assert.deepEqual(got, [800]);
  assert.equal(e.waiting(), 0);
  e.sent(9999); assert.equal(e.takes(fr(800)), false); e.stop();
  await tick(70);
  assert.deepEqual(got, [800]);                        // stopped: nothing more
});

// ── punishes ──
const mv = (name, start, extra = {}) => ({ name, frame: start, script_start: start, ...extra });
const CONVS = [
  { by: "me", start_frame: 100, damage: 36.5, did_kill: false, laser_only: false, ended: "tech chase missed", opener: "down air", ending: { advantage: 41 },
    moves: [mv("down air", 100, { next_true: true }), mv("shine", 130, { next_true: false, next_gap: 4 }), mv("down air", 170, { next_true: true }), mv("shine", 200)] },
  { by: "me", start_frame: 300, damage: 3, did_kill: false, laser_only: true, ended: "whiff", opener: "laser", ending: { advantage: 0 }, moves: [mv("laser", 300)] },
  { by: "opp", start_frame: 400, damage: 20, did_kill: false, laser_only: false, ended: "attacker died", opener: "grab", ending: { advantage: null }, moves: [mv("up throw", 410)] },
  { by: "me", start_frame: 500, damage: 19, did_kill: true, laser_only: false, ended: "kill", opener: "back air", ending: { advantage: 24 }, moves: [mv("back air", 500, { next_true: false }), mv("shine", 540)] },
  { by: "me", start_frame: 600, damage: 0, did_kill: false, laser_only: false, ended: "shielded", opener: "grab", ending: { advantage: 100 }, moves: [] },
  { by: "me", start_frame: 700, damage: 12, did_kill: false, laser_only: false, ended: "attacker died", opener: "down air", ending: { advantage: 9 }, moves: [mv("down air", 700)] },
];

test("punishes: the moves by name, with a break where they could act", () => {
  assert.equal(punishText(CONVS[0]), "down air > shine | > down air > shine");
  assert.equal(punishText(CONVS[3]), "back air | > shine");
  assert.equal(punishText(CONVS[4]), "grab");          // no hit of its own: the opener
});

test("punishes: the rows shown; how each ended; when the player was free first", () => {
  assert.deepEqual(punishRows(CONVS, "all").map((c) => c.start_frame), [100, 500, 600, 700]);
  assert.deepEqual(punishRows(CONVS, "drops").map((c) => c.start_frame), [100, 600, 700]);
  assert.deepEqual(punishRows(CONVS, "opp").map((c) => c.start_frame), [400]);
  assert.deepEqual(punishRows(null), []);
  assert.deepEqual(CONVS.map(punishEnded), ["tech chase missed", "whiff", "they died", "kill", "shielded", "you died"]);
  assert.deepEqual(CONVS.map(punishFree), ["free 41 frames before them", "", "", "", "free 100 frames before them", ""]);
});

test("punishes: a link's hit is found by its script_start", () => {
  const hit = findPunish(CONVS, 170);
  assert.equal(hit.conv.start_frame, 100);
  assert.equal(hit.move.name, "down air");
  assert.equal(findPunish(CONVS, 171), null);
  assert.equal(findPunish(null, 1), null);
});

test("punish practice: which of left and right is away from the player", () => {
  assert.equal(sideNote("right", 12.5), "away from you");
  assert.equal(sideNote("left", 12.5), "toward you");
  assert.equal(sideNote("right", -3), "toward you");
  assert.equal(sideNote("left", -3), "away from you");
  assert.equal(sideNote("left", 0), "");
  assert.equal(sideNote("none", 5), "");
});

test("punish practice: what is sent to the server for a rep", () => {
  assert.deepEqual(defendBody(200, { di: "recorded", floor: "bot", getup: "bot" }), { start: 200, di: "recorded", tech: "bot", getup: null });
  assert.deepEqual(defendBody(200, { di: "left", floor: "in place", getup: "stand" }), { start: 200, di: "left", tech: "in place", getup: null });
  assert.deepEqual(defendBody(200, { di: "none", floor: "miss", getup: "attack" }), { start: 200, di: "none", tech: "miss", getup: "attack" });
  assert.deepEqual(defendBody(200, { di: "none", floor: "miss", getup: "bot" }), { start: 200, di: "none", tech: "miss", getup: null });
  // Surprise me: the pick, with the getup left to the bot; no pick possible: the bot decides
  assert.deepEqual(defendBody(200, { di: "right", floor: "surprise", getup: "stand" }, "miss"), { start: 200, di: "right", tech: "miss", getup: null });
  assert.deepEqual(defendBody(200, { di: "right", floor: "surprise", getup: "stand" }, null), { start: 200, di: "right", tech: "bot", getup: null });
});

test("punish practice: a stored choice is made whole", () => {
  assert.deepEqual(punishChoice(null), { di: "recorded", floor: "bot", getup: "bot" });
  assert.deepEqual(punishChoice({ di: "left", floor: "surprise", getup: "nope" }), { di: "left", floor: "surprise", getup: "bot" });
  assert.deepEqual(punishChoice({ di: "sideways", floor: 3 }), { di: "recorded", floor: "bot", getup: "bot" });
});

test("punish practice: Surprise me tries every floor option once, in a random order, without the refused ones", () => {
  const seen = new Set();
  for (let i = 0; i < 200; i++) {
    const o = surpriseOrder();
    assert.deepEqual([...o].sort(), [...SURPRISE].sort());
    seen.add(o[0]);
  }
  assert.equal(seen.size, SURPRISE.length);            // each can come first
  assert.deepEqual(surpriseOrder(["in place", "left", "right"]), ["miss"]);
  assert.deepEqual(surpriseOrder(SURPRISE), []);
  assert.deepEqual(surpriseOrder([], () => 0), ["left", "right", "miss", "in place"]);     // (a fixed order for a fixed draw)
});

test("punish practice: a rep's result in words", () => {
  const d = { di_name: "left", tech_name: "miss", getup_name: "attack", over: "up" };
  let o = punishOutcome({ first_hit: 23, dealt: 14.4, took_stock: false }, d, { di: "left", floor: "miss", getup: "attack" });
  assert.equal(o.hit, true);
  assert.equal(o.head, "You hit them 23 frames after you could move.");
  assert.equal(o.dealt, "Dealt 14%.");
  assert.deepEqual(o.they, ["On the floor: no tech, then getup attack.", "Their DI: left.", "Once they were up the bot played their side."]);
  o = punishOutcome({ first_hit: null, dealt: 0, took_stock: false }, { di_name: "recorded", tech_name: "in place", getup_name: null, over: null }, { di: "recorded", floor: "in place", getup: "bot" });
  assert.equal(o.hit, false);
  assert.equal(o.head, "You never hit them.");
  assert.deepEqual(o.they, ["On the floor: tech in place.", "Their DI: as it happened."]);
  o = punishOutcome({ first_hit: 1, dealt: 30, took_stock: true }, { di_name: "none", tech_name: "right", over: "died" }, { di: "none", floor: "surprise", getup: "bot" }, "right");
  assert.equal(o.head, "You hit them 1 frame after you could move.");
  assert.equal(o.dealt, "Dealt 30%, and took the stock.");
  assert.deepEqual(o.they, ["The surprise was: tech right.", "Their DI: none.", "They died."]);
  o = punishOutcome({ first_hit: null, dealt: 0 }, { di_name: "none", tech_name: "bot", over: "launched" }, { di: "none", floor: "surprise", getup: "bot" }, null);
  assert.deepEqual(o.they, ["None of the floor options can happen at this hit, so the bot decided.", "Their DI: none.", "After the DI the bot played their side."]);
  o = punishOutcome({ first_hit: 40, dealt: 9 }, { di_name: "recorded", tech_name: "bot", over: "launched" }, { di: "recorded", floor: "bot", getup: "bot" });
  assert.deepEqual(o.they, ["On the floor: the bot decided.", "Their DI: as it happened.", "After the DI the bot played their side."]);
});

test("punish practice: the opponent's option in a line", () => {
  assert.equal(defendWords({ di_name: "none", tech_name: "miss", getup_name: "attack" }), "DI none; no tech, then getup attack");
  assert.equal(defendWords({ di_name: "recorded", tech_name: "in place", getup_name: null }), "DI as it happened; tech in place");
  assert.equal(defendWords({ di_name: "away", tech_name: "bot" }), "DI away from you; on the floor the bot decides");
  assert.equal(defendWords({ di_name: "left", tech_name: "miss", getup_name: null }), "DI left; no tech");
});

test("punish practice: the master's tries summed up", () => {
  const t = (first_hit, dealt) => ({ first_hit, dealt });
  let l = triesLine([t(17, 27.3), t(18, 43.2), t(215, 9), t(null, 0)]);
  assert.deepEqual([l.n, l.hit, l.after, l.dealt], [4, 3, 18, 20]);            // the middle hit, not the average (one late hit doesn't move it)
  assert.equal(l.text, "3 of 4 hit them, typically after 18 frames; 20% dealt on average");
  assert.equal(triesLine([t(16, 22.3), t(20, 10)]).after, 18);
  assert.equal(triesLine([t(null, 0), t(null, 0)]).text, "0 of 2 hit them; 0% dealt on average");
  assert.equal(triesLine([t(1, 12)]).text, "hit them after 1 frame, 12% dealt");
  assert.equal(triesLine([t(null, 0)]).text, "never hit them, 0% dealt");
});
