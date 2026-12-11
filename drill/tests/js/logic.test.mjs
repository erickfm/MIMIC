// The page's logic that needs no page (drill/web/logic.js): how replay loads go to the viewer, the
// live speeds offered, the practice tally, seeks and the viewer's answers, the punish list, and
// training (the options, the routes, the deck, the numbers and verdicts in words). node --test "drill/tests/js/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";
import { viewerSender, liveSpeeds, pickSpeed, tallyStats, seekEcho, punishText, punishRows, punishEnded, punishFree, findPunish,
         DI_OPTS, TECH_OPTS, GETUP_OPTS, drillOptions, getupMatters, defendOf, repKey, parseTrain, trainHash, hitHash, deckUrl, makeDeck,
         itemFromHit, floorWords, count, kindHead, practiceLine, originalLine, realLine, masterLine, eventWords, theirWords, theirKeys, drillTally, verdictOf, triesLine,
         groupTries, tryEnd } from "../../web/logic.js";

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

// ── training ──
const ITEM = { id: "g1:200", game: "g1", start: 200, kind: "techchase", move: "down air", pct: 46.2, opp: "FALCO", opp_name: "Falco", air: "fall",
               original: { outcome: "none", their: "tech away", damage_after: 0 } };

test("training: stored options are made whole; the defaults are DI as recorded, tech mix, getup mix", () => {
  assert.deepEqual(drillOptions(null), { di: "recorded", tech: "mix", getup: "mix" });
  assert.deepEqual(drillOptions({ di: "away", tech: "in place", getup: "attack" }), { di: "away", tech: "in place", getup: "attack" });
  assert.deepEqual(drillOptions({ di: "left", tech: "surprise", getup: 3 }), { di: "recorded", tech: "mix", getup: "mix" });      // the old panel's words are gone
  for (const list of [DI_OPTS, TECH_OPTS, GETUP_OPTS]) assert.ok(!list.some(([k]) => k === "left" || k === "right"));
});

test("training: what is sent to the server for a rep; the air comes from the situation", () => {
  assert.deepEqual(defendOf(ITEM, { di: "recorded", tech: "mix", getup: "mix" }), { start: 200, di: "recorded", tech: "mix", getup: "mix", air: "fall" });
  assert.deepEqual(defendOf({ ...ITEM, air: "bot" }, { di: "in", tech: "miss", getup: "attack" }), { start: 200, di: "in", tech: "miss", getup: "attack", air: "bot" });
  assert.deepEqual(defendOf({ start: 5 }, drillOptions()), { start: 5, di: "recorded", tech: "mix", getup: "mix" });      // no air given: the server decides
});

test("training: the getup has a say only when a tech can be missed; the same rep is the same situation and options", () => {
  assert.deepEqual(["mix", "real", "miss", "bot", "in place", "in", "away"].map((tech) => getupMatters({ tech })), [true, true, true, true, false, false, false]);
  const o = drillOptions();
  assert.equal(repKey(ITEM, o), repKey({ ...ITEM }, { ...o }));
  assert.notEqual(repKey(ITEM, o), repKey(ITEM, { ...o, tech: "away" }));
  assert.notEqual(repKey(ITEM, o), repKey({ ...ITEM, id: "g1:300" }, o));
});

test("training: the routes", () => {
  assert.deepEqual(parseTrain("/train/techchase"), { kind: "techchase", opp: null, move: null, only: "dropped", src: null });
  assert.deepEqual(parseTrain("/train/followup?opp=FALCO&move=up+throw&only=all"), { kind: "followup", opp: "FALCO", move: "up throw", only: "all", src: null });
  assert.deepEqual(parseTrain("/train/hit/0053b0e5ec9c0733/727"), { hit: { game: "0053b0e5ec9c0733", start: 727 } });
  assert.deepEqual(parseTrain("/train/hit/abc/-12"), { hit: { game: "abc", start: -12 } });
  for (const h of ["", "/", "/games", "/game/abc", "/train", "/train/", "/train/hit", "/train/hit/abc"]) assert.equal(parseTrain(h), null, h);
  assert.equal(trainHash({ kind: "techchase", opp: null, move: null, only: "dropped" }), "#/train/techchase");
  assert.equal(trainHash({ kind: "missed", opp: "FOX", move: "roll in", only: "all" }), "#/train/missed?opp=FOX&move=roll+in&only=all");
  const s = { kind: "followup", opp: "DOC", move: "up throw", only: "all", src: null };
  assert.deepEqual(parseTrain(trainHash(s).slice(1)), s);            // there and back
  // a practice pack: the bot games against a character (all of them: a pack has no drops)
  const pk = { kind: "techchase", opp: "SHEIK", move: null, only: "dropped", src: "pack" };
  assert.equal(trainHash(pk), "#/train/techchase?opp=SHEIK&src=pack");
  assert.equal(trainHash({ ...pk, only: "all" }), "#/train/techchase?opp=SHEIK&src=pack");
  assert.deepEqual(parseTrain(trainHash(pk).slice(1)), pk);
  assert.equal(parseTrain("/train/techchase?src=pack").src, null);                    // no opponent, no pack
  assert.equal(deckUrl(pk, 30, 3), "/api/train/deck?kind=techchase&opp=SHEIK&src=pack&n=30&seed=3");
  assert.equal(hitHash("abc", 727), "#/train/hit/abc/727");
  assert.deepEqual(parseTrain(hitHash("abc", 727).slice(1)), { hit: { game: "abc", start: 727 } });
  assert.equal(deckUrl({ kind: "techchase", only: "dropped" }, 30, 7), "/api/train/deck?kind=techchase&only=dropped&n=30&seed=7");
  assert.equal(deckUrl({ kind: "missed", opp: "FOX", move: "roll in", only: "all" }, 5, 1), "/api/train/deck?kind=missed&opp=FOX&move=roll+in&only=all&n=5&seed=1");
});

test("training: the deck goes one by one and around; one that can't be played is taken out; more can be added", () => {
  const it = (n) => ({ id: `g:${n}` });
  const d = makeDeck([it(1), it(2), it(3)]);
  assert.deepEqual([d.size(), d.at(), d.cur().id, d.next().id, d.atEnd()], [3, 0, "g:1", "g:2", false]);
  d.step(); d.step();
  assert.deepEqual([d.cur().id, d.next().id, d.atEnd()], ["g:3", "g:1", true]);
  assert.equal(d.add([it(3), it(4)]), 1);                             // only the new one
  assert.deepEqual([d.size(), d.next().id, d.atEnd()], [4, "g:4", false]);
  d.drop("g:3");                                                      // the one after it takes its place
  assert.deepEqual([d.size(), d.cur().id], [3, "g:4"]);
  d.drop("g:1");                                                      // one before: the place moves with it
  assert.deepEqual([d.at(), d.cur().id], [1, "g:4"]);
  d.drop("g:4");                                                      // the last one: around to the first
  assert.deepEqual([d.size(), d.cur().id], [1, "g:2"]);
  assert.equal(d.add([it(1), it(4), it(2)]), 0);                      // one taken out doesn't come back with more
  assert.equal(d.size(), 1);
  assert.equal(d.step().id, "g:2");                                   // one situation: it is its own next
  d.drop("nope"); d.drop("g:2");
  assert.deepEqual([d.size(), d.cur(), d.next(), d.step()], [0, null, null, null]);
});

test("training: a hit from a game's punish list as a situation", () => {
  const s = { me: { char: "FALCO", char_name: "Falco" }, opp: { char: "FOX", char_name: "Fox" }, stage: "Battlefield", start: "2026-12-09T10:00:00" };
  const mv = (name, script_start, more = {}) => ({ name, script_start, victim_pct: 40, damage: 10, ...more });
  const conv = { moves: [mv("down air", 170, { floor: "tech roll", floor_dir: "away", next_true: false }), mv("shine", 200, { next_true: true }), mv("back air", 230)] };
  let it = itemFromHit("g1", s, conv, conv.moves[0]);
  assert.deepEqual([it.id, it.game, it.start, it.kind, it.air, it.move, it.pct, it.opp, it.opp_name, it.stage], ["g1:170", "g1", 170, "techchase", undefined, "down air", 40, "FOX", "Fox", "Battlefield"]);
  assert.deepEqual(it.original, { outcome: "late", their: "tech away", damage_after: 20 });
  it = itemFromHit("g1", s, conv, conv.moves[1]);
  assert.deepEqual([it.kind, it.original.outcome, it.original.their, it.original.damage_after], ["followup", "punished", null, 10]);
  // what they did on the floor, in the deck's words
  assert.deepEqual([{ floor: "tech in place" }, { floor: "tech roll", floor_dir: "in" }, { floor: "tech roll" }, { floor: "missed tech" }, { floor: "missed tech", getup: "getup roll", getup_dir: "away" },
                    { floor: "missed tech", getup: "getup attack" }, { floor: "missed tech", getup: "get up" }, {}].map(floorWords),
                   ["tech in place", "tech in", "tech roll", "no tech", "no tech, roll away", "no tech, getup attack", "no tech, get up", null]);
  it = itemFromHit("g1", s, conv, conv.moves[2]);                     // the last hit: nothing came after it
  assert.deepEqual(it.original, { outcome: "none", their: null, damage_after: 0 });
});

test("training: a kind's numbers in words", () => {
  assert.equal(count(12975), "12,975");
  const h = kindHead({ kind: "techchase", total: 12975, punished: 3114, late: 2595, none: 7266, rate: 0.24 });
  assert.equal(h.text, "You punished 24% of 12,975");
  assert.deepEqual(h.split.map(([name, n]) => [name, n]), [["punished", 3114], ["late", 2595], ["nothing", 7266]]);
  assert.ok(Math.abs(h.split.reduce((x, r) => x + r[2], 0) - 1) < 1e-9);
  assert.equal(kindHead({ total: 4, punished: 1 }).text, "You punished 25% of 4");       // no rate given: from the counts
  assert.deepEqual([kindHead({ total: 0 }).text, kindHead({}).rate], ["None in your games yet", 0]);
  assert.equal(practiceLine({ reps: 40, punished: 22, rate: 0.55 }), "Practiced: 40 reps, 55% punished");
  assert.equal(practiceLine({ reps: 1, punished: 1 }), "Practiced: 1 rep, 100% punished");
  assert.deepEqual([practiceLine(null), practiceLine({ reps: 0 })], ["", ""]);
});

test("training: what happened in the real game, in a line", () => {
  assert.equal(originalLine({ outcome: "punished", their: "tech away", damage_after: 34.4 }), "You punished it (+34%). They: tech away.");
  assert.equal(originalLine({ outcome: "late", their: "no tech, roll in", damage_after: 12 }), "You hit them, but late (+12%). They: no tech, roll in.");
  assert.equal(originalLine({ outcome: "none", their: null, damage_after: 0 }), "You got nothing.");
  assert.equal(originalLine(null), "");
  // a bot game: what the master bot did there
  assert.equal(originalLine({ outcome: "punished", their: "tech in", damage_after: 21 }, true), "The master bot punished it (+21%). They: tech in.");
  assert.equal(originalLine({ outcome: "late", their: null, damage_after: 9 }, true), "The master bot hit them, but late (+9%).");
  assert.equal(originalLine({ outcome: "none", their: null, damage_after: 0 }, true), "The master bot got nothing.");
});

test("training: real drops, and the master's target for a situation", () => {
  assert.equal(realLine({ real: 41, graded: 90, grading: true }), "41 real drops found so far");
  assert.equal(realLine({ real: 1, graded: 3, grading: false }), "1 real drop found");
  assert.equal(realLine({ real: 0, graded: 12, grading: false }), "0 real drops found");
  assert.equal(realLine({ real: 0, graded: 0, grading: true }), "Checking which of your drops the master punishes…");
  assert.deepEqual([realLine({ real: 0, graded: 0, grading: false }), realLine({ total: 5 }), realLine(null)], ["", "", ""]);      // no grading here
  assert.equal(masterLine({ p: 7, n: 8, hit: 8, dmg: 25.4, hits: 2.1, kills: 0, first: 14, label: "up tilt" }), "Master: punishes 7 of 8, usually up tilt, 25% on average");
  assert.equal(masterLine({ p: 0, n: 8, hit: 2, dmg: 3, hits: 0.2, kills: 0, first: null, label: null }), "Master: punishes 0 of 8");
  assert.equal(masterLine({ p: 4, n: 8, dmg: 0, label: null }), "Master: punishes 4 of 8");
  assert.deepEqual([masterLine(null), masterLine(undefined), masterLine({ p: 0, n: 0 })], ["", "", ""]);       // not checked yet: nothing
});

const ev = (what, choice, frame = 0) => ({ frame, what, choice });
test("training: what they did in a rep, in words (the server's choices)", () => {
  assert.deepEqual(["tech in place", "tech in", "tech away", "tech roll", "miss"].map((c) => eventWords(ev("tech", c))), ["tech in place", "tech in", "tech away", "tech roll", "no tech"]);
  assert.deepEqual(["stand", "getup attack", "in", "away", "roll"].map((c) => eventWords(ev("getup", c))), ["stood up", "getup attack", "rolled in", "rolled away", "rolled"]);
  assert.equal(eventWords(ev("di", "as it happened")), "DI as it happened");
  assert.equal(theirWords([ev("di", "as it happened"), ev("tech", "miss"), ev("getup", "getup attack")]), "DI as it happened · no tech · getup attack");
  assert.equal(theirWords([ev("di", "as it happened"), ev("di", "in"), ev("di", "in"), ev("tech", "tech in")]), "DI as it happened, in · tech in");      // each DI once
  assert.equal(theirWords([ev("di", "a"), ev("di", "b"), ev("di", "c"), ev("di", "d")]), "DI a, b, c…");
  assert.deepEqual([theirWords([]), theirWords(null)], ["", ""]);
  // what a rep counts under: the floor; with no floor in it, the first DI
  assert.deepEqual(theirKeys([ev("di", "in"), ev("tech", "miss"), ev("getup", "in")]), ["no tech", "rolled in"]);
  assert.deepEqual(theirKeys([ev("di", "away"), ev("di", "in")]), ["DI away"]);
  assert.deepEqual(theirKeys(null), []);
});

test("training: the session's tally, with a row for each thing they did", () => {
  const rep = (verdict, ...their) => ({ verdict, their });
  const t = drillTally([rep("punished", ev("tech", "tech in place")), rep("missed", ev("tech", "tech away")), rep("punished", ev("tech", "tech in place")),
                        rep("late", ev("tech", "miss"), ev("getup", "stand")), rep("got hit", ev("tech", "tech away")), rep("punished", ev("tech", "miss"), ev("getup", "stand")),
                        rep(null)]);
  assert.deepEqual([t.n, t.punished, t.late, t.missed, t.gotHit], [7, 3, 1, 1, 1]);
  assert.ok(Math.abs(t.rate - 3 / 7) < 1e-9);
  assert.deepEqual(t.rows, [{ key: "no tech", n: 2, punished: 1 }, { key: "stood up", n: 2, punished: 1 }, { key: "tech away", n: 2, punished: 0 }, { key: "tech in place", n: 2, punished: 2 }]);
  assert.deepEqual(drillTally([]), { n: 0, punished: 0, late: 0, missed: 0, gotHit: 0, rate: null, rows: [] });
});

test("training: a rep's verdict for the big line", () => {
  let v = verdictOf({ verdict: "punished", hit_after: 12, hits: 3, true_hits: 2, damage: 34.4, kill: true, ended: "kill", their: [ev("tech", "tech away")] });
  assert.deepEqual(v, { verdict: "punished", title: "Punished", cls: "good", detail: "Kill · 34% · 3 hits, 2 true", their: "tech away" });
  v = verdictOf({ verdict: "punished", hit_after: 9, hits: 1, true_hits: 1, damage: 6, kill: false, ended: "escaped", their: [] });
  assert.deepEqual([v.detail, v.their], ["6%", ""]);
  v = verdictOf({ verdict: "late", hit_after: 61, hits: 1, true_hits: 0, damage: 14, kill: false, ended: "escaped" });
  assert.deepEqual([v.title, v.cls, v.detail], ["Late", "warn", "14% · first hit 61 frames after you could move"]);
  assert.equal(verdictOf({ verdict: "late", hit_after: 1, hits: 1, damage: 3 }).detail, "3% · first hit 1 frame after you could move");
  assert.deepEqual([verdictOf({ verdict: "missed", hits: 0, damage: 0, ended: "escaped" }).detail, verdictOf({ verdict: "missed", hits: 0, damage: 0, ended: "time" }).detail], ["They got away", "Time ran out"]);
  v = verdictOf({ verdict: "got hit", hits: 0, damage: 0, ended: "you were hit" });
  assert.deepEqual([v.title, v.cls, v.detail], ["Got hit", "bad", "They hit you first"]);
  assert.deepEqual(verdictOf(null), { verdict: null, title: "Done", cls: "", detail: "", their: "" });       // an attempt without a verdict
});

const tr = (i, group, verdict, more = {}) => ({ i, label: `${group} → x`, group, punish: { verdict, hit_after: null, damage: 0, kill: false, their: [], ...more } });
test("training: the master's tries summed up", () => {
  let l = triesLine([tr(0, "shine", "punished", { hit_after: 17, damage: 27.3 }), tr(1, "shine", "punished", { hit_after: 18, damage: 43.2, kill: true }),
                     tr(2, "grab", "late", { hit_after: 215, damage: 9 }), tr(3, "dash", "missed")]);
  assert.deepEqual([l.n, l.punished, l.late, l.after, l.dealt, l.kills], [4, 2, 1, 18, 20, 1]);          // the middle hit, not the average (one late hit doesn't move it)
  assert.equal(l.text, "2 of 4 punished, 1 late; first hit typically after 18 frames; 20% on average; 1 kill");
  assert.equal(triesLine([tr(0, "a", "missed"), tr(1, "a", "got hit")]).text, "0 of 2 punished; 0% on average");
  assert.equal(triesLine([tr(0, "a", "punished", { hit_after: 1, damage: 12, kill: true })]).text, "punished, first hit after 1 frame, 12%, kill");
  assert.equal(triesLine([tr(0, "a", "missed")]).text, "missed, 0%");
  assert.equal(triesLine([{ i: 0 }]).text, "missed, 0%");            // (a try without a verdict: an older server)
});

test("training: how far one of the master's tries is watched", () => {
  const j = { frame: 744, horizon: 480 };
  assert.equal(tryEnd(j, { punish: { hit_after: 47, their: [{ frame: 727 }, { frame: 756 }, { frame: 791 }] } }), 744 + 47 + 75);     // a moment after the last thing in it
  assert.equal(tryEnd(j, { punish: { hit_after: 51, their: [{ frame: 934 }] } }), 934 + 75);
  assert.equal(tryEnd(j, { punish: { hit_after: null, their: [] } }), 744 + 120);                  // nothing happened: two seconds
  assert.equal(tryEnd(j, { first_hit: 300 }), 744 + 375);
  assert.equal(tryEnd(j, { punish: { hit_after: 470, their: [] } }), 744 + 480);                   // never past the longest a try can be
});

test("training: the master's tries by what they did, then by the master's first move, best first", () => {
  const away = [ev("di", "in"), ev("tech", "tech away")], place = [ev("tech", "tech in place")];
  const g = groupTries([tr(0, "dash", "missed", { their: away }), tr(1, "shine", "punished", { their: away, damage: 10, hit_after: 9 }),
                        tr(2, "shine", "punished", { their: away, damage: 30, hit_after: 8, kill: true }), tr(3, "grab", "late", { their: away, damage: 12, hit_after: 40 }),
                        tr(4, "shine", "punished", { their: place, damage: 8, hit_after: 5 })]);
  assert.deepEqual(g.map((s) => [s.their, s.tries.length, s.line.punished]), [["tech away", 4, 2], ["tech in place", 1, 1]]);       // what they did most often first
  assert.deepEqual(g[0].groups.map((x) => [x.label, x.tries.map((o) => o.i), x.line.punished]), [["shine", [2, 1], 2], ["grab", [3], 0], ["dash", [0], 0]]);
  assert.deepEqual(groupTries([]), []);
  assert.equal(groupTries([{ i: 0, label: "wait" }])[0].groups[0].label, "wait");        // no group, no verdict: still listed
});
