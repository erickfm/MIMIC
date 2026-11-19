# 2026-11-18/19 — coach rl-v4 on the local 4090 (9 characters), coach fixes

## Coach models: S + rl-v4 (200 updates, lr 2e-5), local runs

Two queues on the local RTX 4090 (`aurora`), one run at a time: Luigi, Captain Falcon, Puff overnight
2026-11-17/18, then Game & Watch, Young Link, Bowser, Mario, Donkey Kong 2026-11-18/19. The order is by
how often each character appears in the owner's games (as opponent or as their own character). Each run
is vs its own BC parent, 192 games, h2h seed 41, bf16. The rl-v2 column is the same parent's 100-update run
at lr 1e-5 (same h2h, same seed).

| character | rl-v4 run | vs BC | rl-v2 vs BC | wall (min) |
|---|---|---|---|---|
| luigi | `luigi-S-bc2-hf4k-s1.rl4-s1` | 143–49 | 146–46 | 161.7 |
| cptfalcon | `cptfalcon-S-bc2-hf12k-s1.rl4-s1` | 185–7 | 160–32 | 157.8 |
| puff | `puff-S-bc2-hf14k-s1.rl4-s1` | 170–22 | 164–28 | 155.4 |
| gameandwatch | `gameandwatch-S-bc2-hf3k-s1.rl4-s1` | 129–63 | 142–49 | 173.4 |
| ylink | `ylink-S-bc2-hf3k-s1.rl4-s1` | 151–41 | 153–39 | 160.4 |
| bowser | `bowser-S-bc2-hf3k-s1.rl4-s1` | 139–53 | 108–83 | 157.8 |
| mario | `mario-S-bc2-hf3k-s1.rl4-s1` | 150–42 | 133–59 | 157.1 |
| dk | `dk-S-bc2-hf4k-s1.rl4-s1` | 171–21 | 153–39 | 295.6 * |

\* Donkey Kong includes a ~2.5 h pause (SIGSTOP at update 90 while the owner used the GPU); about 160 min
of running time, like the others.

- Puff and Captain Falcon are fresh runs from update 0, not resumes of the box 2 partials (u100, u65);
  those folders were moved to `runs/box2-logs/partial-rl4/` (not tracked).
- rl-v4 vs BC is higher than rl-v2 vs BC for 5 of 8 and lower for Luigi, Game & Watch and Young Link.
  These are separate matches against the BC parent, not rl-v4 vs rl-v2, and one 192-game match is about
  ±5–7 points at these rates; Game & Watch (67.2% vs 74.3%) is the only drop bigger than that. Not
  played head to head.

## Value models retrained on the rl-v4 policies

`tools/coach/after_queue.py` per character: features from the RL policy's trunk on ranked master-*
replays (~/Slippi for Luigi, which has 1,544 local perspectives), MLP trained, then
`value_check.py --n 40` on the owner's games. Held-out R² is the 300-frame outcome score; within-spot r
is Q vs the real outcome across tries from the same spot.

| character | held-out R² | within-spot r | games checked |
|---|---|---|---|
| marth | 0.179 | 0.36 | 40 |
| sheik | 0.203 | 0.47 | 40 |
| luigi | 0.127 | 0.32 | 40 |
| cptfalcon | 0.195 | 0.37 | 40 |
| puff | 0.158 | 0.33 | 40 |
| gameandwatch | 0.172 | 0.36 | 36 |
| ylink | 0.140 | 0.48 | 28 |
| bowser | 0.154 | 0.35 | 32 |
| mario | 0.147 | 0.44 | 40 |
| dk | 0.189 | 0.45 | 40 |

Fox and Falco were retrained 2026-11-17 (R² 0.143 / 0.132, r 0.35 / 0.43). The coach
(`tools/coach/policies.json`) now uses rl-v4 for 12 characters: these 10 plus Fox
(`fox-S-bc1-s1.rl4-s1`, which beat `fox-S-bc2-hf51k-s1.rl4-s1` 100–91) and Falco. The other 11 (Doc,
Ganondorf, Mewtwo, Pikachu, Peach, Samus, Roy, Ness, Link, Yoshi, Zelda) stay on rl-v2; each appears in 11
or fewer of the owner's games.

## Coach app changes (2026-11-17/18)

- Watching a try no longer traps the playhead: leaving it clears the viewer's loop range.
- Show/hide toggles for each player's ghost (`G` toggles both).
- Every list of tries is best expected result first, with a "Best here" headline.
- Move labels skip a move already under way at the decision (5.1% of decisions on 12 games).
- Requests the page stops waiting for (asked about another moment, left the page) are cancelled on the
  server: queued ones never run, running ones stop at the next simulated frame. Reviews and the patterns
  report are not cancelled.
- Fixes from a review of the whole program: wrong decision stretch when asking about a moment, crash
  near the end of a game, duplicate reviews, stale data after changing player, library capped at 400
  games, live-play input handling, sims left running after errors. Saved reviews are recomputed (key `ver=2`).
- Played-out tries older than a day are deleted at server start (the cache had grown to 16 GB).
