# Drill status, 2026-11-28 (practice loop + rename; agent stopped for a shutdown)

## Done

- **Move:** `tools/coach/` is now `drill/`. Every tracked file was moved with `git mv`, so the renames are
  staged and nothing is committed. `coach.sh` is now `drill/drill.sh`. `drill/desktop/` (the Electron shell)
  was left alone. Paths are fixed: `ROOT = parents[1]`, `sys.path` entries and `policies.json` /
  `player_models.json` now point under `drill/`, and docstrings and usage lines are updated. I also fixed
  `tools/h2h_browser.py`, which is untracked but read `policies.json`. I left the `runs/*.sh` queue scripts
  alone; they still say `tools/coach`.
- **Name kept on purpose:** the Hugging Face folder `erickfm/MIMIC/coach/`, the data folder
  `~/.cache/mimic-coach`, `COACH_HOME` (now also read as `DRILL_HOME`), the IndexedDB store
  `coach-game-files`, and `playedOn: "mimic-coach"` in written .slp files.
- **UI copy:** the page title and header say "Drill", and so do the setup page and the "can't reach" and ISO
  messages. The "master" wording is unchanged.
- **Practice loop** (`drill/web/app.js` `makeLive`): each master option has a "Practice this" button;
  "Try this yourself" is still there.
  - Reps repeat until you stop. The first rep has 60 frames (1 s) of the real game before the moment, later
    reps 20 (`/api/live` takes a `lead` of 10–60).
  - Each rep's result stays up for 2 s while the next rep gets ready, then the next rep starts by itself.
    Space pauses, Enter skips the wait, and Esc or Done stops, also in the middle of a rep.
  - Each rep is checked for the master's first move, using `labels.describe` on the rep (`live.py` returns
    `label` and `move`). It is scored the same way as attempts.
  - The tally shows "N of M landed it", the average (± shown from 3 reps on), the gap to your real game and
    the gap to the master's tries. A gap is only called from 3 reps on, and only when it is over 8 and over
    twice the ±.
  - Speeds are full, ¾ and ½; a speed is only offered if the bot keeps up.
- **Esc** now leaves the live panel in every state: setup, playing, result.
- **Server** (`drill/serve.py`):
  - `/api/live` takes `lead` and `follow` (`{job, try}`).
  - Finished attempts stay downloadable (the last 50).
  - Jobs pause while someone plays live (`Jobs.hold_for_live`).
  - `--scripted-player` is a test-only switch: your side presses the followed try's inputs.
  - `--port 0` binds a free port and prints it.
  - `/api/models` returns, per character, whether the policy and review models are on this machine, plus
    downloads in progress and their bytes.
  - The server writes nothing under ROOT; everything goes to `COACH_HOME`.
- **Viewer:**
  - `app.js` now sends replay loads to the viewer one at a time (`viewerSender`).
  - In the built bundle (`drill/web/viewer/assets/embed.d17afee1.js`), the character-preload loop now skips
    a missing frame. This fix is not in `viewer.patch` yet.
  - The live panel says so if the viewer doesn't load a rep within 20 s.
- **Docs:**
  - `docs/coach-design.md` is renamed `docs/drill-design.md`. Its paths, the naming note, the practice-loop
    row and the viewer-fix note are updated.
  - README section renamed to Drill.
  - Paths updated in `docs/coach-loop-goal.md`.
  - `CLAUDE.md` doesn't mention the coach, so it is unchanged.

## Tested (CPU only; the GPU was busy with another project, and CPU load ran 15–50 on 32 cores from other agents)

- **Scripted reps through the API:** 57 reps. The next rep was ready in 0.48–1.5 s. Following a master try
  gave that try's first move in 50 of 57 reps; the misses were moves that depend on the opponent.
- **With jobs paused during play:** 0–1 late ticks per rep and bot p50 of 7–13 ms. Before the pause existed,
  1–49 late ticks per rep.
- **Pause check:** a test job moved 0.229 → 0.244 during 4 reps, then went on afterwards.
- **From `drill/` after the move:**
  - The server starts and `--port 0` works.
  - The library loads (1,872 games).
  - `/api/models` works.
  - An 8-try branch ran (380 s on CPU).
  - Practice reps work.
  - The page title is "Drill".
  - "Try this yourself" works once in headless Chrome.
- **Headless Chrome, before the move:** Practice this → Start → rep 1 → 2-s result → rep 2 started by
  itself → Esc → tally → Esc back to the options.

## Left / broken

- **A viewer hang:** after a Try attempt → Esc → click an option → Practice this, the viewer never answered
  the next rep's load. This happened twice in headless Chrome with software rendering, both times with
  loads taking about 100 s.
  - The viewer stays in its loading state, and seeks are deferred.
  - Sending loads one at a time is my fix for a suspected race between two overlapping loads. The rerun was
    cut short by the shutdown, so it is **unverified**.
  - It is unknown whether this also happens with a real GPU.
- **Not tested:** a real controller or GameCube adapter in practice. ¾ speed was never offered in the UI
  test, because the loaded CPU made the bot too slow (only ½ was offered); ¾ was tested through the API.
- **Still to do:** put the viewer bundle fix into `drill/viewer.patch`. Update the `runs/*.sh` scripts if
  they are ever rerun.
