// The controller code of the page (drill/web/pad.js), without a browser or a controller:
// node --test drill/tests/js
import { test } from "node:test";
import assert from "node:assert/strict";
import { PadReader, fromGamepad, fromKeys, padActive, parseAdapter, samePad, canReadAdapter, NO_ADAPTER } from "../../web/pad.js";

const near = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

// a Gamepad API pad in the standard layout: buttons {index: value}, axes [lx, ly, rx, ry] (y down)
function gamepad(buttons = {}, axes = [0, 0, 0, 0], id = "Xbox Controller (STANDARD GAMEPAD Vendor: 045e Product: 0b12)") {
  const b = Array.from({ length: 17 }, (_, i) => ({ pressed: (buttons[i] ?? 0) > 0.5, value: buttons[i] ?? 0 }));
  return { id, connected: true, buttons: b, axes };
}

test("gamepad: buttons map to the GameCube ones", () => {
  const one = (i) => fromGamepad(gamepad({ [i]: 1 })).buttons;
  assert.deepEqual(one(0), ["a"]);
  assert.deepEqual(one(2), ["b"]);          // X on an Xbox pad = B
  assert.deepEqual(one(1), ["x"]);          // B and Y = jump
  assert.deepEqual(one(3), ["y"]);
  assert.deepEqual(one(5), ["z"]);          // RB
  assert.deepEqual(one(9), ["start"]);
  assert.deepEqual(one(12), ["dup"]);
  assert.deepEqual(one(13), ["ddown"]);
  assert.deepEqual(one(14), ["dleft"]);
  assert.deepEqual(one(15), ["dright"]);
  assert.deepEqual(fromGamepad(gamepad()).buttons, []);
});

test("gamepad: sticks, y up, with a small dead zone", () => {
  const p = fromGamepad(gamepad({}, [0.5, -1, -0.25, 0.75]));
  assert.deepEqual(p.stick, [0.5, 1]);
  assert.deepEqual(p.c, [-0.25, -0.75]);
  const rest = fromGamepad(gamepad({}, [0.05, -0.07, 0.079, -0.01]));
  assert.deepEqual(rest.stick.map(Math.abs), [0, 0]);
  assert.deepEqual(rest.c.map(Math.abs), [0, 0]);
  assert.equal(fromGamepad(gamepad({}, [0.08, 0, 0, 0])).stick[0], 0.08);
});

test("gamepad: triggers are analog; fully in is the click; LB is a full L", () => {
  let p = fromGamepad(gamepad({ 6: 0.4, 7: 0.6 }));
  assert.equal(p.l, 0.4); assert.equal(p.r, 0.6);
  assert.deepEqual(p.buttons, []);          // a light press shields without the digital press
  p = fromGamepad(gamepad({ 6: 1, 7: 1 }));
  assert.deepEqual(p.buttons, ["l", "r"]);
  assert.equal(p.l, 1); assert.equal(p.r, 1);
  p = fromGamepad(gamepad({ 4: 1 }));
  assert.deepEqual(p.buttons, ["l"]); assert.equal(p.l, 1);
});

test("gamepad: a pad with fewer buttons and axes reads as neutral, not an error", () => {
  const p = fromGamepad({ id: "odd", connected: true, buttons: [{ pressed: true, value: 1 }], axes: [0.5] });
  assert.deepEqual(p, { stick: [0.5, -0], c: [0, -0], l: 0, r: 0, buttons: ["a"] });
});

test("keyboard: keys to pad", () => {
  const k = (...codes) => fromKeys(new Set(codes));
  assert.deepEqual(k(), { stick: [0, 0], c: [0, 0], l: 0, r: 0, buttons: [] });
  assert.deepEqual(k("KeyD").stick, [1, 0]);
  assert.deepEqual(k("KeyA").stick, [-1, 0]);
  assert.deepEqual(k("KeyW").stick, [0, 1]);
  assert.deepEqual(k("KeyS").stick, [0, -1]);
  assert.deepEqual(k("KeyA", "KeyD").stick, [0, 0]);                  // both = neither
  const d = k("KeyD", "KeyW").stick;                                   // a diagonal stays inside the gate
  near(d[0], Math.SQRT1_2); near(d[1], Math.SQRT1_2);
  assert.deepEqual(k("KeyD", "ShiftLeft").stick, [0.5, 0]);            // Shift tilts
  assert.deepEqual(k("KeyS", "ShiftRight").stick, [0, -0.5]);
  assert.deepEqual(k("ArrowLeft", "ArrowUp").c, [-1, 1]);
  assert.deepEqual(k("KeyJ", "KeyK", "KeyI", "Space", "KeyU", "Enter").buttons, ["a", "b", "x", "y", "z", "start"]);
  const sh = k("KeyL");                                                // shield: the digital press and the full analog
  assert.deepEqual(sh.buttons, ["r"]); assert.equal(sh.r, 1); assert.equal(sh.l, 0);
});

test("samePad", () => {
  const a = { stick: [0.5, 0], c: [0, 0], l: 0, r: 0, buttons: ["a"] };
  assert.equal(samePad(a, { ...a, stick: [0.5, 0], buttons: ["a"] }), true);
  assert.equal(samePad(a, { ...a, stick: [0.5, 0.01] }), false);
  assert.equal(samePad(a, { ...a, c: [0, 1] }), false);
  assert.equal(samePad(a, { ...a, l: 0.1 }), false);
  assert.equal(samePad(a, { ...a, r: 0.1 }), false);
  assert.equal(samePad(a, { ...a, buttons: [] }), false);
  assert.equal(samePad(a, { ...a, buttons: ["a", "b"] }), false);
  assert.equal(samePad(a, null), false);
  assert.equal(samePad(null, null), false);       // nothing sent yet: send
});

// one adapter report: 0x21, then per port [status, buttons1, buttons2, stickX, stickY, cX, cY, L, R]
function report(ports) {
  const b = new Uint8Array(37);
  b[0] = 0x21;
  for (let p = 0; p < 4; p++) {
    const v = ports[p];
    b.set(v ? [v.status ?? 0x10, v.b1 ?? 0, v.b2 ?? 0, v.sx ?? 128, v.sy ?? 128, v.cx ?? 128, v.cy ?? 128, v.l ?? 0, v.r ?? 0] : [0, 0, 0, 0, 0, 0, 0, 0, 0], 1 + 9 * p);
  }
  return new DataView(b.buffer);
}

test("adapter: not a report", () => {
  assert.equal(parseAdapter(null), null);
  assert.equal(parseAdapter(new DataView(new ArrayBuffer(10))), null);
  const wrong = new Uint8Array(37); wrong[0] = 0x22;
  assert.equal(parseAdapter(new DataView(wrong.buffer)), null);
});

test("adapter: no controller plugged in", () => {
  assert.deepEqual(parseAdapter(report([])), { port: -1, state: null, origin: null });
});

test("adapter: the first port with a controller; wired or wireless", () => {
  assert.equal(parseAdapter(report([null, null, { status: 0x10 }])).port, 2);
  assert.equal(parseAdapter(report([null, { status: 0x20 }, { status: 0x10 }])).port, 1);
  assert.equal(parseAdapter(report([{ status: 0x04 }, null, null, { status: 0x14 }])).port, 3);   // (the low bits aren't a controller)
});

test("adapter: buttons", () => {
  const names = (b1, b2) => parseAdapter(report([{ b1, b2 }])).state.buttons;
  assert.deepEqual(names(0x01, 0), ["a"]);
  assert.deepEqual(names(0x02, 0), ["b"]);
  assert.deepEqual(names(0x04, 0), ["x"]);
  assert.deepEqual(names(0x08, 0), ["y"]);
  assert.deepEqual(names(0x10, 0), ["dleft"]);
  assert.deepEqual(names(0x20, 0), ["dright"]);
  assert.deepEqual(names(0x40, 0), ["ddown"]);
  assert.deepEqual(names(0x80, 0), ["dup"]);
  assert.deepEqual(names(0, 0x01), ["start"]);
  assert.deepEqual(names(0, 0x02), ["z"]);
  assert.deepEqual(names(0, 0x04), ["r"]);
  assert.deepEqual(names(0, 0x08), ["l"]);
  assert.deepEqual(names(0x03, 0x0c), ["a", "b", "r", "l"]);
});

test("adapter: sticks and triggers count from the controller's resting position", () => {
  // plugged in at rest: stick a little off 128, triggers resting at 31 and 35 (not 0)
  const rest = { sx: 131, sy: 126, cx: 128, cy: 129, l: 31, r: 35 };
  const first = parseAdapter(report([rest]));
  assert.deepEqual(first.origin, [131, 126, 128, 129, 31, 35]);
  assert.deepEqual(first.state, { stick: [0, 0], c: [0, 0], l: 0, r: 0, buttons: [] });
  // full right, half up, C down, R pressed 140 steps in, L below its rest
  const next = parseAdapter(report([{ sx: 131 + 80, sy: 126 + 40, cx: 128, cy: 129 - 80, l: 20, r: 35 + 140 }]), first.origin, first.port);
  assert.deepEqual(next.state.stick, [1, 0.5]);
  assert.deepEqual(next.state.c, [0, -1]);
  assert.equal(next.state.l, 0);
  assert.equal(next.state.r, 1);
  assert.equal(next.origin, first.origin);
});

test("adapter: a stick held while plugging in doesn't become the resting position", () => {
  const first = parseAdapter(report([{ sx: 230, sy: 128, l: 200, r: 30 }]));
  assert.deepEqual(first.origin, [128, 128, 128, 128, 0, 30]);
  near(first.state.stick[0], (230 - 128) / 80);
  near(first.state.l, 200 / 140);
});

test("adapter: another port, or a controller plugged in again, gets its own resting position", () => {
  const a = parseAdapter(report([{ sx: 131 }]));
  const gone = parseAdapter(report([]), a.origin, a.port);
  assert.equal(gone.origin, null);
  const b = parseAdapter(report([{ sx: 125 }]), gone.origin, a.port);
  assert.equal(b.origin[0], 125);
  const other = parseAdapter(report([null, { sx: 120 }]), a.origin, a.port);
  assert.equal(other.port, 1); assert.equal(other.origin[0], 120);
});

test("PadReader: adapter first, then whichever of keyboard and gamepad was touched last", (t) => {
  let pads = [];
  const nav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { value: { getGamepads: () => pads }, configurable: true });
  t.after(() => (nav ? Object.defineProperty(globalThis, "navigator", nav) : delete globalThis.navigator));
  const pad = new PadReader();
  assert.equal(pad.source(), "keyboard");
  assert.deepEqual(pad.read().buttons, []);
  // a gamepad that's plugged in is read, and named without the browser's "(Vendor…)" tail
  pads = [null, gamepad()];
  assert.equal(pad.source(), "Xbox Controller");
  pads = [gamepad({ 0: 1 })];
  assert.deepEqual(pad.read().buttons, ["a"]);
  // a key down: the keyboard takes over, and keeps it after the key is let go
  pads = [gamepad()];
  pad.keys.add("KeyJ");
  assert.deepEqual(pad.read().buttons, ["a"]);
  assert.equal(pad.source(), "keyboard");
  pad.keys.clear();
  assert.equal(pad.source(), "keyboard");
  assert.deepEqual(pad.read().buttons, []);
  // the gamepad is touched: it's read again
  pads = [gamepad({ 2: 1 })];
  assert.deepEqual(pad.read().buttons, ["b"]);
  assert.equal(pad.source(), "Xbox Controller");
  // an adapter with a controller in it wins; with none in it, it doesn't
  pad.adapter = { port: 1, state: { stick: [0, 0], c: [0, 0], l: 0, r: 0, buttons: ["z"] } };
  assert.equal(pad.source(), "GameCube adapter (port 2)");
  assert.deepEqual(pad.read().buttons, ["z"]);
  pad.adapter.state = null;
  assert.equal(pad.source(), "Xbox Controller");
});

test("padActive: a button or a stick well off rest, not drift", () => {
  assert.equal(padActive(gamepad()), false);
  assert.equal(padActive(gamepad({}, [0.2, -0.3, 0, 0])), false);
  assert.equal(padActive(gamepad({}, [0, -0.9, 0, 0])), true);
  assert.equal(padActive(gamepad({ 7: 0.8 })), true);
  assert.equal(padActive(gamepad({ 3: 1 })), true);
});

test("a browser without WebUSB can't read the adapter, and says what to use", async (t) => {
  const nav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => (nav ? Object.defineProperty(globalThis, "navigator", nav) : delete globalThis.navigator));
  Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });          // Firefox, Safari
  assert.equal(canReadAdapter(), false);
  await assert.rejects(new PadReader().connectAdapter(), { message: NO_ADAPTER });
  assert.equal(await new PadReader().resumeAdapter(), null);
  assert.match(NO_ADAPTER, /Chrome or Edge/);
  assert.match(NO_ADAPTER, /Drill app/);
  Object.defineProperty(globalThis, "navigator", { value: { usb: {} }, configurable: true });
  assert.equal(canReadAdapter(), true);
});

// a WebUSB device that answers like the adapter: feed(report) is its next report, unplug() its end
function fakeAdapter() {
  const log = [], queue = [];
  let waiting = null;
  const put = (x) => { if (waiting) { const w = waiting; waiting = null; x.err ? w.rej(x.err) : w.res(x); } else queue.push(x); };
  return {
    log, vendorId: 0x057e, productId: 0x0337, configuration: null,
    open: async () => log.push("open"),
    selectConfiguration: async (n) => log.push(`config ${n}`),
    claimInterface: async (n) => log.push(`claim ${n}`),
    transferOut: async (ep, data) => log.push(`out ${ep} ${[...data]}`),
    transferIn: (ep, len) => new Promise((res, rej) => { const x = queue.shift(); if (!x) waiting = { res, rej }; else x.err ? rej(x.err) : res(x); }),
    feed: async (data) => { put({ data }); await new Promise((r) => setTimeout(r, 2)); },
    unplug: async () => { put({ err: new Error("unplugged") }); await new Promise((r) => setTimeout(r, 2)); },
  };
}

test("adapter: connect, read reports, unplug; taken up again without asking", async (t) => {
  const nav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => (nav ? Object.defineProperty(globalThis, "navigator", nav) : delete globalThis.navigator));
  const dev = fakeAdapter();
  let asked = null;
  Object.defineProperty(globalThis, "navigator", { value: { getGamepads: () => [], usb: { requestDevice: async (o) => { asked = o; return dev; }, getDevices: async () => [dev] } }, configurable: true });
  const pad = new PadReader();
  await pad.connectAdapter();
  assert.deepEqual(asked, { filters: [{ vendorId: 0x057e, productId: 0x0337 }] });
  assert.deepEqual(dev.log, ["open", "config 1", "claim 0", "out 2 19"]);       // 0x13: start reporting
  assert.equal(pad.source(), "keyboard");         // connected, but no report yet
  await dev.feed(report([]));
  assert.equal(pad.source(), "keyboard");         // no controller in the adapter
  await dev.feed(report([null, { sx: 130, l: 30 }]));
  assert.equal(pad.source(), "GameCube adapter (port 2)");
  assert.deepEqual(pad.read(), { stick: [0, 0], c: [0, 0], l: 0, r: 0, buttons: [] });
  await dev.feed(report([null, { sx: 130 + 40, l: 30, b1: 0x01 }]));
  assert.deepEqual(pad.read(), { stick: [0.5, 0], c: [0, 0], l: 0, r: 0, buttons: ["a"] });
  await dev.unplug();
  assert.equal(pad.adapter, null);                // unplugged: back to the keyboard
  assert.equal(pad.source(), "keyboard");
  // an adapter allowed on an earlier visit is taken up again without asking
  const dev2 = fakeAdapter();
  navigator.usb.getDevices = async () => [{ vendorId: 1, productId: 2 }, dev2];
  navigator.usb.requestDevice = async () => { throw new Error("must not ask"); };
  assert.equal(await pad.resumeAdapter(), dev2);
  assert.equal(dev2.log[0], "open");
  assert.equal(await pad.resumeAdapter(), null);  // already connected
  await dev2.unplug();
  // in use by another program (Dolphin): no error, no adapter
  const busy = fakeAdapter(); busy.claimInterface = async () => { throw new Error("busy"); };
  navigator.usb.getDevices = async () => [busy];
  assert.equal(await pad.resumeAdapter(), null);
  assert.equal(pad.adapter, null);
});
