# 2026-11-25/28 — all-character M: BC + random-matchup RL vs the per-character coach models

## What ran

One M model (20M) for all 23 characters (no Ice Climbers), on the local 4090 (`aurora`), queue
`runs/allm_queue.sh`, code at `d41a480`:

- **Data:** `data/allchar` (`tools/build_allchar_shards.py`, dataset id `allchar` in `recipes/datasets.yaml`):
  the master-rank v2 shards of every character, all normalized with Fox's `mimic_norm.json`. Sampling is
  proportional to frames: Fox is 38% of train frames, Zelda 0.13%.
- **BC:** `all-M-bcall1-s1`, recipe `bc-M-all-v1` (`bc-M-v3` on the all-character data, 280k steps,
  `--mix-shards 8`). 2026-11-25 2:05 AM → 11-26 4:08 AM, about 26 h.
- **RL:** `all-M-bcall1-s1.rl4-lr1e5-u400-s1`: `rl-v4` at lr 1e-5 × 400 updates, `sim_rl.py --char ALL`.
  Every episode draws both players' characters uniformly from the 23 (529 matchups); the opponent is the
  frozen all-character BC. 599 min (~1.5 min per update), finished 11-26 2:07 PM.
- **h2h:** 192 games each, seed 41, bf16, each in a ditto of the named character, against that
  character's coach model (S + `rl-v4`, or S + lr 1e-5 × 400 for the small-data characters;
  `tools/coach/policies.json`), plus fox-master as Fox. 11-26, 2:17 PM–8:24 PM.

## Results

All-character RL (A) and all-character BC (B) against each character's coach model, A/B wins first.
Training games = the character's train games in `data/allchar`.

| character | train games | share of frames | RL vs coach | win % | BC vs coach |
|---|---|---|---|---|---|
| zelda | 271 | 0.13% | 183–9 | 95.3 | 131–61 |
| mewtwo | 493 | 0.26% | 72–120 | 37.5 | 28–164 |
| ylink | 546 | 0.27% | 140–52 | 72.9 | 14–178 |
| ness | 668 | 0.33% | 63–129 | 32.8 | 20–172 |
| roy | 780 | 0.35% | 108–84 | 56.2 | 13–179 |
| mario | 802 | 0.38% | 161–31 | 83.9 | 56–136 |
| bowser | 910 | 0.45% | 74–118 | 38.5 | 21–171 |
| gameandwatch | 1,083 | 0.41% | 138–54 | 71.9 | 27–165 |
| link | 1,669 | 0.75% | 123–69 | 64.1 | 17–175 |
| yoshi | 3,985 | 1.70% | 133–59 | 69.3 | 30–162 |
| ganondorf | 4,027 | 1.62% | 179–13 | 93.2 | 112–80 |
| doc | 4,127 | 1.79% | 176–16 | 91.7 | 34–158 |
| dk | 4,847 | 1.93% | 109–83 | 56.8 | 2–190 |
| luigi | 5,147 | 2.29% | 157–35 | 81.8 | 58–134 |
| pikachu | 5,362 | 2.28% | 148–44 | 77.1 | 55–137 |
| samus | 8,189 | 4.04% | 156–36 | 81.2 | 14–178 |
| peach | 10,978 | 4.91% | 87–105 | 45.3 | 10–182 |
| puff | 14,180 | 6.01% | 131–61 | 68.2 | 17–175 |
| cptfalcon | 14,709 | 5.40% | 142–50 | 74.0 | 28–164 |
| sheik | 17,005 | 7.18% | 148–44 | 77.1 | 10–182 |
| marth | 21,233 | 8.65% | 156–36 | 81.2 | 18–174 |
| falco | 28,379 | 10.90% | 141–51 | 73.4 | 35–157 |
| fox | 97,490 | 37.97% | 127–65 | 66.1 | 19–173 |
| fox vs fox-master (M) | | | 72–120 | 37.5 | |

- After RL the all-character model beats the coach model for 19 of 23 characters and loses Ness, Mewtwo,
  Bowser and Peach. Before RL it loses 21 of 23 (wins Zelda and Ganondorf).
- It loses to fox-master 72–120.
- **Data size does not explain the losses.** Spearman between train games and RL win % is 0.17. Three of
  the four losses are small characters, but so are big wins (Zelda 271 games, 95%; Mario 802, 84%), and
  Peach (11k games) loses. Small data also weakens the coach model, which trains only on that character, so
  this ratio can't show a data effect cleanly (Zelda's coach model loses even to the all-character BC).
- The Mewtwo and Ness coach models are the lr 1e-5 × 400 runs. Young Link, Game & Watch and Link are too,
  and the all-character model beats those, so that isn't the explanation either. The losses are not
  explained.

### RL trajectory (vs the frozen all-character BC)

Mean per 50 updates of the stock-delta reward terms (learner's stocks taken, stocks lost) and anchor KL,
from `logs/train.log`:

| updates | stocks taken | stocks lost | anchor KL |
|---|---|---|---|
| 1–50 | 0.18 | −0.51 | 0.022 |
| 51–100 | 0.33 | −0.63 | 0.027 |
| 101–150 | 0.39 | −0.71 | 0.022 |
| 151–200 | 0.53 | −0.84 | 0.048 |
| 201–250 | 0.60 | −0.91 | 0.041 |
| 251–300 | 0.70 | −1.00 | 0.044 |
| 301–350 | 0.69 | −1.03 | 0.054 |
| 351–400 | 0.73 | −1.07 | 0.045 |

Still rising at update 400, more slowly after 300. KL stays small.

## What this comparison is (and isn't)

It is generalist vs specialist, not RL-specific vs RL-general. They differ in:

| | coach model (specialist) | all-character M |
|---|---|---|
| size | S (5M) | M (20M) |
| BC data | that character only | all 23 characters |
| RL games | that character's ditto, vs its own frozen BC | random matchup per episode, vs the all-character BC |
| RL budget on the tested ditto | all of it | ~1/529 of episodes |

The test is the specialist's home matchup, so it favors the specialists. Size and data are confounded with
the RL difference. A clean test of RL specificity would start both arms from the all-character BC: RL on
random matchups vs RL on Fox dittos only, then h2h in Fox dittos. Not run.

## Next step (decided 2026-11-28, not started)

Goal: one generalist that beats every specialist, fox-master included. Options considered:

1. **Continue RL from u400** (chosen first). RL did most of the work (21/23 losses → 19/23 wins), the reward
   is still rising, and it needs no retrain. `sim_rl.py` uses a constant LR, so extending to 800 updates is
   the same run continued: `--resume runs/all-M-bcall1-s1.rl4-lr1e5-u400-s1/rl/rl_u0400.pt` (restores
   AdamW from `opt_u0400.pt`; the KL reference stays the BC), with `updates=800`. Cost: ~10 h RL + ~3 h
   evals (the 23-character suite, fox-master, and u800 vs u400).
2. **Rebalance BC sampling** (temperature sampling across characters, as for low-resource languages in
   multilingual LMs), then RL again: ~26 h BC + ~10 h RL. Deferred: the data-size hypothesis didn't hold up
   in the table above.
3. **Weight RL matchups toward weak characters** or **use a stronger opponent** (the u400 snapshot instead
   of the frozen BC).

Decision rule after u800: if u800 clearly beats u400 and gains on the specialists, keep extending. If it
ties, RL has saturated against the frozen BC; try option 3 (stronger opponent) or option 2.
Caveat: the opponent is the frozen BC, which the learner now beats by ~1.8 stocks a game; past some point
gains can be exploitation of that BC. The specialist and fox-master h2hs catch this, since none of them is
the training opponent.
