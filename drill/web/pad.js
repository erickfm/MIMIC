// The player's controller for "Try it yourself": a GameCube controller adapter (read directly over
// WebUSB, the official adapter's protocol, the same one Dolphin uses), any gamepad the browser
// sees (Gamepad API, standard layout), or the keyboard. read() gives the server's pad format:
// {stick: [x, y], c: [x, y] (-1..1, 1 = the game's full tilt), l, r (0..1), buttons: [names]}.

export const KEYS = [
  ["W A S D", "move (hold Shift to tilt)"], ["J", "A"], ["K", "B"], ["I or Space", "jump"],
  ["U", "Z"], ["L", "shield / air dodge"], ["arrow keys", "C-stick"],
];

const GC_VENDOR = 0x057e, GC_PRODUCT = 0x0337;

export class PadReader {
  constructor() {
    this.keys = new Set();
    this.adapter = null;      // {device, port, state, origin} once a GameCube adapter is connected
    this.byKeys = false;      // the keyboard was touched after any gamepad
    this.onKey = (e) => {
      if (e.target.closest?.("input,select,textarea")) return;
      const k = e.code;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "KeyJ", "KeyK", "KeyI", "KeyU", "KeyL", "Space", "ShiftLeft", "ShiftRight",
           "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Enter"].includes(k)) {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === "keydown") this.keys.add(k); else this.keys.delete(k);
      }
    };
  }

  start() {
    window.addEventListener("keydown", this.onKey, true);
    window.addEventListener("keyup", this.onKey, true);
    this.blur = () => this.keys.clear();
    window.addEventListener("blur", this.blur);
  }

  stop() {
    window.removeEventListener("keydown", this.onKey, true);
    window.removeEventListener("keyup", this.onKey, true);
    window.removeEventListener("blur", this.blur);
    this.keys.clear();
  }

  /** What the player is using: "GameCube adapter (port 1)", a gamepad's name, or "keyboard". */
  source() {
    if (this.adapter?.state) return `GameCube adapter (port ${this.adapter.port + 1})`;
    const gp = this.pick();
    return gp ? gp.id.replace(/\s*\(.*$/, "") : "keyboard";
  }

  gamepad() {
    const pads = navigator.getGamepads ? [...navigator.getGamepads()].filter(Boolean) : [];
    return pads.find((p) => p.connected) || null;
  }

  // the gamepad to read, or null for the keyboard: whichever was touched last (a gamepad that's only
  // plugged in doesn't take the keyboard away); before either is touched, a gamepad if there is one
  pick() {
    const gp = this.gamepad();
    if (this.keys.size) this.byKeys = true;
    else if (gp && padActive(gp)) this.byKeys = false;
    return this.byKeys ? null : gp;
  }

  read() {
    if (this.adapter?.state) return this.adapter.state;
    const gp = this.pick();
    return gp ? fromGamepad(gp) : fromKeys(this.keys);
  }

  fromKeys() { return fromKeys(this.keys); }

  /** Ask for the GameCube adapter (the browser shows its device picker). */
  async connectAdapter() {
    if (!canReadAdapter()) throw new Error(NO_ADAPTER);
    const device = await navigator.usb.requestDevice({ filters: [{ vendorId: GC_VENDOR, productId: GC_PRODUCT }] });
    await this.openAdapter(device);
    return device;
  }

  /** The adapter the player allowed on an earlier visit, without asking again (null: none, or it's
   *  in use by another program). */
  async resumeAdapter() {
    if (!canReadAdapter() || this.adapter || !navigator.usb.getDevices) return null;
    try {
      const device = (await navigator.usb.getDevices()).find((d) => d.vendorId === GC_VENDOR && d.productId === GC_PRODUCT);
      if (!device || this.adapter) return null;
      await this.openAdapter(device);
      return device;
    } catch { return null; }
  }

  async openAdapter(device) {
    await device.open();
    if (device.configuration === null) await device.selectConfiguration(1);
    await device.claimInterface(0);
    await device.transferOut(2, new Uint8Array([0x13]));   // start reporting
    this.adapter = { device, port: 0, state: null, origin: null };
    this.pollAdapter();
  }

  async pollAdapter() {
    const a = this.adapter;
    while (this.adapter === a) {
      let r;
      try { r = await a.device.transferIn(1, 37); } catch { if (this.adapter === a) this.adapter = null; return; }
      const p = parseAdapter(r.data, a.origin, a.port);
      if (!p) continue;
      a.state = p.state; a.origin = p.origin;
      if (p.port >= 0) a.port = p.port;
    }
  }
}

/** Whether this browser can read a GameCube adapter (WebUSB: Chrome, Edge and the Drill app; not
 *  Firefox or Safari). The adapter has no gamepad driver, so the Gamepad API never shows it. */
export const canReadAdapter = () => typeof navigator !== "undefined" && !!navigator.usb;
export const NO_ADAPTER = "This browser can't read a GameCube adapter. Use Chrome or Edge, or the Drill app.";

export function fromKeys(k) {
  const has = (c) => k.has(c);
  const tilt = has("ShiftLeft") || has("ShiftRight") ? 0.5 : 1;
  const x = (has("KeyD") ? 1 : 0) - (has("KeyA") ? 1 : 0), y = (has("KeyW") ? 1 : 0) - (has("KeyS") ? 1 : 0);
  const n = x && y ? Math.SQRT1_2 : 1;
  const cx = (has("ArrowRight") ? 1 : 0) - (has("ArrowLeft") ? 1 : 0), cy = (has("ArrowUp") ? 1 : 0) - (has("ArrowDown") ? 1 : 0);
  const buttons = [];
  if (has("KeyJ")) buttons.push("a");
  if (has("KeyK")) buttons.push("b");
  if (has("KeyI")) buttons.push("x");
  if (has("Space")) buttons.push("y");
  if (has("KeyU")) buttons.push("z");
  if (has("KeyL")) buttons.push("r");
  if (has("Enter")) buttons.push("start");
  return { stick: [x * n * tilt, y * n * tilt], c: [cx, cy], l: 0, r: has("KeyL") ? 1 : 0, buttons };
}

/** One report from the adapter (a DataView of its 37 bytes: 0x21, then 9 bytes per port) -> {port,
 *  state, origin}, for the first port with a controller in it (port -1, state null: none); null if
 *  it isn't a report. `was` is the port read last time and `origin` its resting position.
 *  A controller's resting position is whatever it reads when it's plugged in (sticks near 128,
 *  triggers often 20-40, not 0), and the console counts from there: so does this, from the first
 *  report of a controller (taken as 128 / 0 if that isn't near rest: a stick was held). */
export function parseAdapter(d, origin = null, was = -1) {
  if (!d || d.byteLength < 37 || d.getUint8(0) !== 0x21) return null;
  let port = -1;
  for (let p = 0; p < 4; p++) if (d.getUint8(1 + 9 * p) >> 4) { port = p; break; }
  if (port < 0) return { port, state: null, origin: null };
  const o = 1 + 9 * port, b1 = d.getUint8(o + 1), b2 = d.getUint8(o + 2);
  const at = (i) => d.getUint8(o + i);
  if (!origin || port !== was) {
    const stick = (v) => (Math.abs(v - 128) <= 40 ? v : 128), trig = (v) => (v <= 80 ? v : 0);
    origin = [stick(at(3)), stick(at(4)), stick(at(5)), stick(at(6)), trig(at(7)), trig(at(8))];
  }
  const buttons = [];
  const bit = (v, m, n) => { if (v & m) buttons.push(n); };
  bit(b1, 0x01, "a"); bit(b1, 0x02, "b"); bit(b1, 0x04, "x"); bit(b1, 0x08, "y");
  bit(b1, 0x10, "dleft"); bit(b1, 0x20, "dright"); bit(b1, 0x40, "ddown"); bit(b1, 0x80, "dup");
  bit(b2, 0x01, "start"); bit(b2, 0x02, "z"); bit(b2, 0x04, "r"); bit(b2, 0x08, "l");
  // raw steps from rest, kept exact (the server scales sticks by 80 and triggers by 140)
  const st = (i) => (at(3 + i) - origin[i]) / 80, tr = (i) => Math.max(0, at(3 + i) - origin[i]) / 140;
  return { port, origin, state: { stick: [st(0), st(1)], c: [st(2), st(3)], l: tr(4), r: tr(5), buttons } };
}

/** A gamepad in the standard layout (Xbox-style): left stick = control stick, right stick =
 *  C-stick, A = A, X = B, B and Y = jump, RB = Z, triggers = L and R (analog; fully in = click). */
export function fromGamepad(gp) {
  const ax = (i) => gp.axes[i] ?? 0, btn = (i) => gp.buttons[i]?.pressed, val = (i) => gp.buttons[i]?.value ?? 0;
  const dz = (v) => (Math.abs(v) < 0.08 ? 0 : v);
  const buttons = [];
  if (btn(0)) buttons.push("a");
  if (btn(2)) buttons.push("b");
  if (btn(1)) buttons.push("x");
  if (btn(3)) buttons.push("y");
  if (btn(5)) buttons.push("z");
  if (val(6) > 0.95 || btn(4)) buttons.push("l");
  if (val(7) > 0.95) buttons.push("r");
  if (btn(9)) buttons.push("start");
  if (btn(12)) buttons.push("dup");
  if (btn(13)) buttons.push("ddown");
  if (btn(14)) buttons.push("dleft");
  if (btn(15)) buttons.push("dright");
  return { stick: [dz(ax(0)), -dz(ax(1))], c: [dz(ax(2)), -dz(ax(3))], l: Math.max(val(6), btn(4) ? 1 : 0), r: val(7), buttons };
}

/** Whether the gamepad is being touched: a button down, or a stick or trigger well off rest. */
export function padActive(gp) {
  return gp.buttons.some((b) => b?.pressed || b?.value > 0.5) || gp.axes.some((v) => Math.abs(v) > 0.5);
}

export function samePad(a, b) {
  return !!a && !!b && a.stick[0] === b.stick[0] && a.stick[1] === b.stick[1] && a.c[0] === b.c[0] && a.c[1] === b.c[1] &&
    a.l === b.l && a.r === b.r && a.buttons.join() === b.buttons.join();
}
