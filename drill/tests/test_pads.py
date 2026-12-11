"""Controller conversions: a replay's pre-frame -> raw pad (drill/pads.py), and the page's
controller JSON <-> raw pad (drill/live.py). A recorded input must come out of the live path
exactly as it went in, or a scripted attempt would not reproduce the try it follows."""
import struct

import pytest

from live import BUTTONS, json_from_pad, pad_from_json
from pads import pad_from_pre
from rlvr.sim.melee_sim import Pad


def pre_frame(buttons=0, proc=(0.0, 0.0, 0.0, 0.0), trig=(0.0, 0.0), raw=None, n=66):
    """A pre-frame payload (no command byte). raw = (stick_x, stick_y, c_x, c_y) raw bytes."""
    p = bytearray(max(n, 58))
    struct.pack_into(">ffff", p, 24, *proc)
    struct.pack_into(">H", p, 48, buttons)
    struct.pack_into(">ff", p, 50, *trig)
    if raw is not None:
        for off, v in zip((58, 63, 64, 65), raw):
            if off < n:
                struct.pack_into("b", p, off, v)
    return bytes(p[:n])


def test_current_replays_use_the_raw_bytes():
    p = pad_from_pre(pre_frame(buttons=0x0120, raw=(98, -4, -128, 127), trig=(2 / 140, 1.0)))
    assert p == Pad(button=0x0120, stick_x=98, stick_y=-4, sub_x=-128, sub_y=127, trigger_l=2, trigger_r=140)


def test_old_replays_fall_back_to_processed_values():
    # Slippi < 3.15: the payload ends before the raw stick-y and C-stick bytes
    p = pad_from_pre(pre_frame(proc=(0.5, -1.0, 0.25, 1.0), raw=(40, 0, 0, 0), n=59))
    assert (p.stick_x, p.stick_y, p.sub_x, p.sub_y) == (40, -80, 20, 80)
    p = pad_from_pre(pre_frame(proc=(-1.0, 0.0, 0.0, 0.0), n=58))
    assert p.stick_x == -80


def test_trigger_is_capped():
    assert pad_from_pre(pre_frame(trig=(5.0, 0.0))).trigger_l == 255


def test_pad_from_json_scales_and_clamps():
    p = pad_from_json(dict(stick=[1, -1], c=[0.5, 0], l=1, r=0.5, buttons=["a", "x", "z"]))
    assert p == Pad(button=0x0100 | 0x0400 | 0x0010, stick_x=80, stick_y=-80, sub_x=40, sub_y=0, trigger_l=140, trigger_r=70)
    p = pad_from_json(dict(stick=[9, -9], l=9))
    assert (p.stick_x, p.stick_y, p.trigger_l) == (127, -128, 255)


def test_pad_from_json_tolerates_missing_and_unknown():
    assert pad_from_json({}) == Pad()
    assert pad_from_json(dict(stick=None, c=None, buttons=None)) == Pad()
    assert pad_from_json(dict(buttons=["a", "turbo"])).button == 0x0100


def test_every_button_has_its_own_bit():
    bits = list(BUTTONS.values())
    assert len(set(bits)) == len(bits) == 12
    for name, bit in BUTTONS.items():
        assert pad_from_json(dict(buttons=[name])).button == bit
        assert json_from_pad(Pad(button=bit))["buttons"] == [name]


@pytest.mark.parametrize("axis", ["stick_x", "stick_y", "sub_x", "sub_y"])
def test_recorded_sticks_round_trip_through_the_page_format(axis):
    for v in range(-128, 128):
        p = Pad(**{axis: v})
        assert pad_from_json(json_from_pad(p)) == p


def test_recorded_triggers_and_buttons_round_trip():
    for v in range(0, 256):
        p = Pad(trigger_l=v, trigger_r=255 - v, button=v << 4)
        q = pad_from_json(json_from_pad(p))
        assert (q.trigger_l, q.trigger_r) == (p.trigger_l, p.trigger_r)
        known = sum(BUTTONS.values())
        assert q.button == p.button & known


def test_a_replays_pad_survives_the_scripted_path():
    rec = pre_frame(buttons=0x0C60, raw=(-57, 80, 12, -80), trig=(0.3, 43 / 140))
    p = pad_from_pre(rec)
    assert pad_from_json(json_from_pad(p)).pack() == p.pack()
