"""drill/decision_points.py: the frames where a player can act, and the windows they form."""
import melee
import numpy as np
import pytest

import decision_points as D

A = melee.Action


def arrays(states, iasa=None, hitstun=None, hitlag=None, age=None):
    n = len(states)
    st = np.array([s.value if hasattr(s, "value") else s for s in states], np.int64)
    f1 = np.array([D.IASA_BIT if (iasa and iasa[i]) else 0 for i in range(n)], np.uint8)
    f4 = np.array([D.HITSTUN_BIT if (hitstun and hitstun[i]) else 0 for i in range(n)], np.uint8)
    hl = np.array(hitlag or [0] * n, np.float32)
    ag = np.array(age if age is not None else list(range(n)), np.float32)
    return st, f1, f4, hl, ag


def test_free_states_can_act():
    ok, iasa = D.can_act(*arrays([A.STANDING, A.DASHING, A.FALLING, A.SHIELD, A.EDGE_HANGING, A.CROUCHING]))
    assert ok.all() and not iasa.any()


def test_attacks_cannot_act():
    ok, _ = D.can_act(*arrays([A.NAIR, A.DOWNTILT, A.GRAB]))
    assert not ok.any()


def test_hitlag_and_hitstun_block_even_free_states():
    ok, _ = D.can_act(*arrays([A.STANDING] * 3, hitlag=[0, 2, 0], hitstun=[0, 0, 1]))
    assert ok.tolist() == [True, False, False]


def test_landing_frees_after_its_lag():
    ok, _ = D.can_act(*arrays([A.LANDING] * 5, age=[0, 1, 2, 3, 4]))
    assert ok.tolist() == [False, False, False, True, True]


def test_iasa_counts_only_after_it_turns_on_during_the_move():
    # the bit carried over from the previous move: on from the move's first frame -> not counted
    carried, _ = D.can_act(*arrays([A.DOWNTILT] * 4, iasa=[1, 1, 1, 1]))
    assert not carried.any()
    turned_on, iasa = D.can_act(*arrays([A.DOWNTILT] * 5, iasa=[0, 0, 1, 1, 1]))
    assert turned_on.tolist() == [False, False, True, True, True] and iasa.tolist() == turned_on.tolist()
    # a new move resets it
    again, _ = D.can_act(*arrays([A.DOWNTILT] * 3 + [A.UPTILT] * 2, iasa=[0, 1, 1, 1, 1]))
    assert again.tolist() == [False, True, True, False, False]


def test_windows_path_commit_and_who_ended_it():
    states = [A.NAIR] * 3 + [A.STANDING] * 2 + [A.DASHING] * 3 + [A.GRAB] * 4 + [A.STANDING] * 2 + [A.DAMAGE_HIGH_1] * 3
    st, f1, f4, hl, age = arrays(states)
    ok, _ = D.can_act(st, f1, f4, hl, age)
    frames = np.arange(100, 100 + len(st))
    w = D.windows(frames, st, ok)
    assert len(w) == 2
    a, b = w
    assert (a["frame"], a["idx"], a["length"]) == (103, 3, 5)
    assert a["came_from"] == "NAIR" and a["path"] == ["STANDING", "DASHING"] and a["commit"] == "GRAB"
    assert a["ended_by"] == "player"
    assert (b["frame"], b["length"], b["commit"], b["ended_by"]) == (112, 2, "DAMAGE_HIGH_1", "opponent")


def test_window_at_the_start_and_end_of_the_game():
    st, f1, f4, hl, age = arrays([A.STANDING] * 3)
    ok, _ = D.can_act(st, f1, f4, hl, age)
    (w,) = D.windows(np.arange(-123, -120), st, ok)
    assert w["came_from"] is None and w["commit"] is None and w["ended_by"] == "player" and w["frame"] == -123


def test_no_windows_when_never_free():
    st, f1, f4, hl, age = arrays([A.NAIR] * 5)
    ok, _ = D.can_act(st, f1, f4, hl, age)
    assert D.windows(np.arange(5), st, ok) == []


def test_action_name_falls_back_to_the_number():
    assert D.action_name(A.STANDING.value) == "STANDING"
    assert D.action_name(9999) == "9999"


@pytest.mark.replays
def test_load_keeps_one_copy_of_each_frame(replay_set):
    """Rollbacks record a frame more than once: load() keeps the last copy, in order."""
    slp = replay_set.get("hashed") or replay_set["plain"]
    g, frames, st, f1, f4, hl, age, keep = D.load(slp, 0)
    assert frames[0] == -123 and (np.diff(frames) == 1).all()
    assert len(frames) == len(st) == len(f1) == len(f4) == len(hl) == len(age) == len(keep)
    assert len(np.asarray(g.frames.id)) >= len(frames)
    ok, _ = D.can_act(st, f1, f4, hl, age)
    ws = D.windows(frames, st, ok)
    assert len(ws) > 20 and all(w["length"] > 0 for w in ws)
    assert 0.05 < ok.mean() < 0.95
