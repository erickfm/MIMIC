"""drill/labels.py: the plain-words name of what a player did, from their action states."""
import json
from pathlib import Path

import melee
import pytest

import labels as L
from labels import describe, event, special_name

A = melee.Action


def seq(*parts):
    """[(action, frames), ...] -> one action state per frame."""
    out = []
    for a, n in parts:
        out += [int(a.value if hasattr(a, "value") else a)] * n
    return out


def run(char, states, dx=0.0, opp=50.0, **kw):
    """describe() with the player starting at x=0 and moving dx per frame, the opponent at `opp`."""
    xs = [i * dx for i in range(len(states))]
    return describe(char, states, xs, [opp] * len(states), **kw)


def fox_special(prefix):
    t = json.load(open(Path(L.__file__).with_name("special_states.json")))["FOX"]
    return next(int(k) for k, v in sorted(t.items(), key=lambda kv: int(kv[0])) if v.startswith(prefix))


def test_nothing_is_wait():
    assert run("FOX", seq((A.STANDING, 60))) == "wait"
    assert describe("FOX", [], [], []) == "wait"


def test_dash_toward_and_away():
    st = seq((A.STANDING, 2), (A.DASHING, 20))
    assert run("FOX", st, dx=2.0, opp=50.0) == "dash in"
    assert run("FOX", st, dx=-2.0, opp=50.0) == "dash back"
    assert run("FOX", st, dx=2.0, opp=-50.0) == "dash back"
    assert run("FOX", st, dx=0.0) == "dash"


def test_dash_dance_keeps_its_first_direction():
    st = seq((A.DASHING, 10), (A.TURNING, 1), (A.DASHING, 10))
    assert run("FOX", st, dx=2.0) == "dash in"


def test_attack_and_two_attacks_end_the_phrase():
    st = seq((A.STANDING, 3), (A.DOWNTILT, 20), (A.STANDING, 2), (A.UPSMASH, 20), (A.STANDING, 2), (A.NAIR, 10))
    assert run("FOX", st) == "down tilt → up smash"


def test_at_most_three_events():
    st = seq((A.STANDING, 1), (A.DASHING, 4), (A.SHIELD_START, 3), (A.SPOTDODGE, 5), (A.GRAB, 5))
    assert run("FOX", st, max_events=3).count("→") == 2


def test_a_move_already_under_way_is_not_part_of_the_choice():
    st = seq((A.DOWNTILT, 10), (A.STANDING, 3), (A.GRAB, 20))
    assert run("FOX", st) == "grab"
    assert run("FOX", seq((A.DOWNTILT, 30))) == "wait"


def test_shield_under_way_is_kept():
    assert run("FOX", seq((A.SHIELD, 10), (A.GRAB, 10))) == "shield → grab"


def test_wavedash_and_waveland():
    wd = seq((A.KNEE_BEND, 3), (A.AIRDODGE, 2), (A.LANDING_SPECIAL, 10), (A.STANDING, 5))
    assert run("FOX", wd, dx=2.0) == "wavedash in"
    assert run("FOX", wd, dx=-2.0) == "wavedash back"
    wl = seq((A.FALLING, 2), (A.AIRDODGE, 3), (A.LANDING_SPECIAL, 10))
    assert run("FOX", wl, dx=2.0) == "waveland in"


def test_plain_jump():
    st = seq((A.STANDING, 1), (A.KNEE_BEND, 3), (A.JUMPING_FORWARD, 30))
    assert run("FOX", st, dx=0.0) == "jump"


def test_jump_cancel_grab_and_upsmash():
    assert run("FOX", seq((A.DASHING, 1), (A.KNEE_BEND, 2), (A.GRAB, 20)), dx=0.0) == "dash → jump-cancel grab"
    assert run("FOX", seq((A.KNEE_BEND, 2), (A.UPSMASH, 20))) == "jump-cancel up smash"


def test_fox_specials_by_their_nicknames():
    shine, laser = fox_special("SpecialLw"), fox_special("SpecialN")
    assert special_name("FOX", shine) == "shine" and special_name("FOX", laser) == "laser"
    assert special_name("FALCO", shine) == "shine"            # a clone reads Fox's table
    assert run("FOX", seq((A.STANDING, 2), (shine, 10))) == "shine"


def test_a_clone_gets_its_own_names():
    side = fox_special("SpecialS")
    assert special_name("FOX", side) == "illusion" and special_name("FALCO", side) == "phantasm"


def test_unknown_character_gets_generic_names_or_none():
    assert special_name("NOBODY", 341) is None
    assert event("NOBODY", 341) is None


def test_event_kinds():
    assert event("FOX", A.NAIR.value) == ("attack", "nair")
    assert event("FOX", A.FTILT_MID.value) == ("attack", "forward tilt")
    assert event("FOX", A.NAIR_LANDING.value) is None
    assert event("FOX", A.SPOTDODGE.value) == ("defend", "spot dodge")
    assert event("FOX", A.DASHING.value) == ("move", "dash")
    assert event("FOX", A.STANDING.value) is None


def test_with_starts_gives_where_each_move_begins():
    st = seq((A.STANDING, 4), (A.DASHING, 6), (A.GRAB, 10))
    label, starts = run("FOX", st, dx=2.0, with_starts=True)
    assert label == "dash in → grab" and starts == [4, 10]
    assert run("FOX", seq((A.STANDING, 10)), with_starts=True) == ("wait", [])


def test_only_the_first_max_frames_count():
    st = seq((A.STANDING, 60), (A.GRAB, 10))
    assert run("FOX", st) == "wait"
    assert run("FOX", st, max_frames=80) == "grab"


def test_missed_tech_and_getup():
    assert run("FOX", seq((A.TUMBLING, 5), (A.TECH_MISS_UP, 20), (A.GROUND_GETUP, 20))) == "missed tech → get up"


@pytest.mark.parametrize("char", ["FOX", "FALCO", "MARTH", "PEACH", "JIGGLYPUFF", "GANONDORF", "DOC"])
def test_every_special_state_has_a_name_or_none(char):
    for a in range(341, 400):
        n = special_name(char, a)
        assert n is None or isinstance(n, str)
