# Drill tests

    python3 -m pytest drill/tests -m "not slow"     # unit tests, ~5 s, no sim, no models, no browser
    python3 -m pytest drill/tests -m "not ui"       # + the API tests against a private server, ~2-3 min
    python3 -m pytest drill/tests                   # + the page in a headless Chrome, several minutes more

Nothing here touches a running Drill or its data folder: every test server is started on a free
port with a temporary `COACH_HOME` and copies of a few replays, and is stopped at the end.

## What is where

| File | What it covers | Needs |
|---|---|---|
| `test_seeds.py` | per-frame RNG seeds of a replay (`drill/seeds.py`): the three Slippi rules, which games an old sim build can replay, the "lost sync" messages | nothing (synthetic .slp) |
| `test_melee_sim.py` | `rlvr/sim/melee_sim.py`'s wire format against `fake_sim.py`: pads, placement, per-frame seeds, a sim that dies or hangs, old builds | nothing |
| `test_labels.py`, `test_decision_points.py`, `test_pads.py` | move names, decision frames, controller conversions | nothing |
| `test_serve_units.py` | `drill/serve.py`: GPU-or-processor choice, which games can be reviewed, summaries, config, ISO reader, value-model/policy match, the job queue; library scan on real replays | replays for 5 tests |
| `test_live_units.py` | `drill/live.py` session state, the prefix the page loads, the frame stream; lab settle step | nothing |
| `test_api.py` | every HTTP route on a real server: status, games, state, branch, cancel, live (lead, follow, speeds, lab, stream), test, earlier, lab, review, patterns, rescan, config; bad requests; several requests at once; start and end of a game | sim, models, replays |
| `test_defender_units.py` | `drill/defender.py`'s script (DI through hitlag, the tech press and direction, getups, when it hands over to the bot) and `drill/punish.py`'s options | nothing |
| `test_punish.py` | punish practice on a real server: `/api/punishes`, a live attempt where the opponent takes each scripted floor option, DI only, refused options | sim, models, replays |
| `test_js.py` | runs `js/*.test.mjs` (page logic, controllers) and `ui/ui.test.mjs` (the page in headless Chrome) | node; for the UI: Chrome, sim, replays |

Markers: `slow`, `sim` (the native sim and `melee.iso`), `replays` (the player's replays), `ui`
(a headless browser). Tests skip, with the reason, when what they need isn't there.

## Environment

- `DRILL_TEST_REPLAYS`: folder of replays to pick from (default `~/Slippi`). The suite picks a
  player code and one game of each kind (old seed rule, Slippi 3.20's hashed seeds, a seed counter
  that jumps) and remembers the picks in the pytest cache (`pytest --cache-clear` to pick again).
- `DRILL_SIM_EXE`: the sim binary to use instead of `sim/`'s. Games recorded by Slippi 3.20 need a
  build that takes `--env-frame-seeds`; with an older build those tests skip and
  `test_an_older_sim_refuses_games_it_cannot_replay_and_says_what_to_do` runs instead.
- `DRILL_TEST_DEVICE`: `cuda` or `cpu` for the test servers (default: Drill's own choice).
- `DRILL_TEST_ROOT`: start another checkout's `drill/serve.py` (to see a test fail on older code).
- The UI tests have their own variables, listed at the top of `ui/ui.test.mjs`.

The JS tests can be run without pytest:

    node --test drill/tests/js/*.test.mjs
    node --test drill/tests/ui/ui.test.mjs
