# Poolspike

**A self-play 8-ball player that beats a rebuild of the 2008 tournament
champion at equal compute.**

Poolspike plays every candidate shot many times in a physics simulator with
execution noise. It scores each resulting table with a 2,354-parameter
win-probability network trained by self-play, then refines the stroke of each
of its 9 finalists on shared noise draws, so a stroke changes only when the
change is better, not luckier. Every tournament champion since 2005 searched
shots under noise and scored the results with a hand-written formula.
Poolspike keeps the search and learns the evaluation.

Given the same CPU per shot as its opponent, Poolspike beats our rebuild of
CueCard, the 2008 tournament champion, under our noise and under the 2008
tournament's noise and rules, and it beats our strongest hand-written agent,
EV, by more.

![Poolspike's one-ply search against EV: before each shot it shows its shortlist, with each option's make rate over 24 noisy simulations and its learned win chance, then plays the shot](media/poolspike.gif)

*Poolspike's one-ply search (stripes) runs out against EV. Before each shot,
the right panel shows its shortlist: make rate over 24 noisy simulations and
the judge's win chance for each option. Full game, with sound:
[media/poolspike_vs_ev.mp4](media/poolspike_vs_ev.mp4). Render your own with
[`viz/`](viz/README.md).*

| Match at equal CPU (95% intervals; a win counts 1) | Games | Poolspike score |
|---|---|---|
| vs CueCard rebuild | 1,000 | **0.612 ± 0.030** |
| vs CueCard rebuild, ICGA 2008 tournament noise and rules | 400 | **0.623 ± 0.047** |
| vs EV (our strongest hand-written agent) | 1,000 | **0.684 ± 0.029** |
| vs its own one-ply search, widened to the same CPU | 1,000 | **0.588 ± 0.028** |

Each opponent's search budget was raised until its CPU per shot matched
Poolspike's, measured in the same games (ratios 0.97–1.03): CueCard to 6.3×
its standard budget (5.8× under ICGA noise), EV to 1.7×, and the one-ply
search to 10 aim lanes, a shortlist of 16 and 8 + 120 noisy plays. Poolspike
takes about 12–14 CPU-seconds per shot on one core, well inside the ICGA
tournaments' 10-minute-per-game clock. Logs, CPU times and the budget
calibration: [bench/results/RESULTS.md](bench/results/RESULTS.md).

## Background

In computer pool, a shot has five continuous parameters: aim, elevation, speed
and two cue-tip offsets for spin. Gaussian noise perturbs each one before the
physics runs, so a strong player must pick shots that still work when hit
imperfectly.

The ICGA computational pool tournaments (2005–2008) posed this problem in
8-ball:

- **PickPocket** (University of Alberta; [Smith, AAAI 2006](https://cdn.aaai.org/AAAI/2006/AAAI06-156.pdf)) won in 2005 and 2006.
- **CueCard** (Stanford) won in 2008, taking 64 of 78 games. It later beat
  PickPocket 492–144 ([Archibald et al., IJCAI 2009](https://www.ijcai.org/Proceedings/09/Papers/231.pdf)).

Both used search with a hand-written evaluation. CueCard's code was never
released, so we rebuilt it from its papers in our simulator. The rebuild
scores 0.940 against a greedy player and ties our EV agent (0.500 ± 0.057).

## How it works

Four ideas carry the method.

1. **Noise-aware sampling.** Poolspike builds candidates from 5 aim lanes ×
   14 strokes per pot, plus banks, kicks, combinations and ball-in-hand
   placements. It plays each one 4 times with noise, keeps the best 9, and
   plays those 20 more times. A shot is judged by how it lands, not how it
   was aimed.
2. **A learned judge.** Each landing position is scored as follows. The rules
   settle any win or loss. If the shooter keeps the table, the judge gives the
   shooter's win chance. If the turn passes, Poolspike uses 1 − the judge's
   score for the opponent. Poolspike plays the option with the highest mean
   win chance.
3. **Self-play with gating.** The judge is trained only on games Poolspike's
   one-ply search plays, mostly against itself. A refit judge must beat the
   current champion head to head before it replaces it, as in AlphaZero's
   loop.
4. **Stroke refinement of every finalist.** Around each of its 9 finalists,
   Poolspike tries small changes of speed and spin, all on the same noise
   draws, and keeps a change only when it is clearly better. Without this
   step, the player is the one-ply search (`oneply`).

There is no policy network and no tree search.

### The search

![Poolspike's decision pipeline: candidates, noisy sampling and a shortlist of 9, stroke refinement of every finalist on shared noise draws, then the finalist with the highest refined win chance](media/search.svg)

- **Stroke refinement.** Around each finalist, Poolspike tries 6 variants:
  speed ±0.6 m/s, follow or draw ±0.3 and side spin ±0.25 cue-ball radii, each
  re-aimed. Every variant is played on the same 24 noise draws, so their
  difference is not luck. A variant replaces the stroke only if its paired
  gain beats 2 standard errors. This targets the one-ply search's measured
  weakness: when a much heavier search (7× CPU) disagreed with it, 47 of 63
  times it chose the same ball with a different stroke.
- **The same steps on every shot.** The 9 refined finalists are compared on
  the same 24 draws, and the one with the highest mean win chance is played.
  There is no lookahead and no special case for the end of the rack.
- **Code:** `poolspike/poolspike_search.py`, on top of the one-ply search in
  `poolspike/poolspike_player.py`. It reproduces the logged games move for
  move.

### The judge (VNet2)

The judge is a deep-sets network, so it reads any number of balls in any
order:

![VNet2 judge architecture: per-ball features through a shared encoder, pooled into own, opponent and 8-ball sums, joined with table features, one hidden layer, and an analytic-logit skip to the win-probability output](media/judge.svg)

- Each ball is described by 12 features: position, offset from the cue ball,
  best pot chance, pockets potted at better than even, open lanes, nearest
  ball and rail distance.
- A shared tanh encoder (12 → 16) maps each ball. The encodings are summed into
  three pools: own group, opponent's group and the 8-ball.
- The pools are joined with 17 standardized table features (65 inputs), then
  pass through a 32-unit tanh layer to a single logit.
- EV's analytic win estimate g₀ also feeds the output directly:

```
logit = 0.28 · g₀ + 0.59 + oᵀ tanh(W [ĝ; P_own; P_opp; P_8] + d)
```

The network learns only a correction to the hand-written estimate. That is why
2,354 parameters and about 7,600 games were enough.

### Training

Each round of `poolspike/train_selfplay.py`:

1. **Play.** The champion plays 300 self-play games at temperature 0.3, plus
   100 games against EV.
2. **Refit.** A new judge is trained on every position so far, starting from
   the champion's weights. Training uses logistic loss, Adam at 0.002,
   λ-return targets with λ = 0.7 and mirror augmentation.
3. **Gate.** The new judge plays the champion over 300 games. It is promoted
   only if it scores above 0.5.
4. **Check.** Every third round, the champion plays EV over 300 games.

The final judge was promoted in round 19 of 20. The 20 rounds took about 25
hours on a 10-core Mac mini. Only that final champion was then tested on
1,000 fresh games. Training used the one-ply search; stroke refinement was
added afterwards, with the final judge unchanged.

### What each part is worth

Poolspike's one-ply search alone, without refinement and at about 3–4
CPU-seconds per shot, already beats both reference opponents, with between
0.3× and 1.5× their CPU:

| The one-ply search vs | Games | Score | Its CPU per shot vs the opponent's |
|---|---|---|---|
| CueCard rebuild | 1,000 | 0.583 ± 0.031 | 1.5× |
| CueCard rebuild with 4× its search budget | 1,000 | 0.550 ± 0.031 | 0.4× |
| CueCard rebuild, ICGA 2008 tournament noise | 400 | 0.590 ± 0.048 | about 1.5× |
| EV | 1,000 | 0.595 ± 0.030 | 0.3× |

The judge is the larger lever for the one-ply search:

| The one-ply search, scored by | vs EV |
|---|---|
| EV's hand-written evaluation | 0.535 ± 0.069 (200 games) |
| the learned judge | 0.595 ± 0.030 (1,000 games) |

More of the same search does not help. With 2.3× the CPU (8 aim lanes,
shortlist 12, 8 + 80 noisy plays) the one-ply search scored 0.533 against its
standard budget and 0.597 ± 0.030 against EV; with 7× (12 lanes, shortlist 24,
16 + 200 plays) it scored 0.540 ± 0.056 against the standard budget (300 games
each).

Stroke refinement is where extra compute pays:

| Poolspike vs | Games | Score | Its CPU per shot vs the opponent's |
|---|---|---|---|
| the one-ply search given the same CPU (10 lanes, shortlist 16, 8 + 120 noisy plays) | 1,000 | 0.588 ± 0.028 | 0.98× |
| an earlier version of Poolspike (below), at the same CPU | 1,000 | 0.510 ± 0.029 | 0.97× |

Given the same CPU, refining every finalist beats spending it on a wider
search. In that match Poolspike made 92.9% of its called pots to the one-ply
search's 90.6% and fouled on 2.1% of shots to 2.7%, and it changed the stroke
on 56% of its shots. Against the earlier version, which needed a lookahead and
a ball-count switch, the plain score is a tie. With each shot's luck priced
out (see [`results/search/`](results/search/)), the two scores are 0.581 ±
0.018 and 0.520 ± 0.019: slightly stronger as well as simpler.

Refinement needs that compute. At the one-ply search's budget there is no room
to refine every finalist: a cut-down search plus refinement, at 1.30×
CueCard's CPU, scored 0.545 ± 0.049 against CueCard over 400 games, no better
than the one-ply search on the same racks (−0.020 ± 0.056).

### An earlier version

Poolspike first refined only its best shot. With four or fewer of its balls
left (the 8 counts as one), it refined the top 3 shots and looked two shots
ahead: where the ball drops, the judge's value of the table was replaced by
the value of the best next pot from it. In 150 self-play games of the one-ply
search (1,798 shots), 71% of the win chance a player lost through its own
shots was lost with one to four of its balls left. This version is
`rla_late`, in the logs and as a bench spec. The matches below were not rerun
with the current Poolspike.

| Earlier version vs | Games | Score | Its CPU per shot vs the opponent's |
|---|---|---|---|
| CueCard rebuild | 1,000 | 0.666 ± 0.030 | 5.3× |
| CueCard rebuild, ICGA 2008 noise | 400 | 0.688 ± 0.047 | 5.0× |
| CueCard rebuild with 5× its search budget | 400 | 0.590 ± 0.049 | 1.17× |
| EV | 1,000 | 0.662 ± 0.030 | 1.2× |
| the one-ply search given the same CPU | 1,000 | 0.559 ± 0.029 | 1.03× |

Against CueCard given equal compute it scored 0.590 ± 0.049, about what the
one-ply search scores against CueCard at its standard budget (0.583): most of
the extra margin was compute. Against EV, which already spends about as much
CPU, it scored 0.662.

How the search was chosen: each change was first played against the one-ply
search in a sequential test (0.50 vs 0.55, 5% error rates), and a pass had to
repeat on fresh seeds. Stroke refinement alone passed twice (0.554, then
0.549; 1.3× CPU). Lookahead on every shot without refinement was not shown to
help (0.534 ± 0.035 after 683 games, 6.2× CPU; stopped undecided). Refinement
plus lookahead late in the rack passed twice (0.565, then 0.629; 4.0× CPU) and
became the earlier version. Rejected at equal CPU: an ensemble of 5 judges
(0.488), a judge 4× wider (0.477), more ball-in-hand placements (0.505) and
deliberate safeties (0.495). Two further changes showed no gain against the
earlier version: lookahead after likely misses (0.489 ± 0.046, 279 games;
rejected) and a second, finer round of stroke refinement (0.519 ± 0.041, 419
games; stopped undecided). Refining every finalist instead, with no lookahead,
then replaced it in two fixed 1,000-game runs at equal CPU (table above). A
sequential test stops when the score looks clear, which inflates it, so the
scores in the tables come from fixed-length runs. Logs:
[`results/search/`](results/search/).

## Repository

```
bench/                  pool8-bench: self-contained benchmark. Start here (bench/README.md).
  match.py                seeded match runner, both seats per seed, 95% intervals
  example_agent.py        turn/action interface with an example agent to copy
  reference_agents.py     reference agents: greedy, ev, cc (CueCard rebuild), poolspike, oneply, rla_late
  pool8/                  simulator wrapper, rules, noise, game engine (pooltool 0.6.0)
  ref/                    vendored copies of the agent code, weights and CueCard tables
  results/                RESULTS.md, CUECARD.md and per-game logs
  tools/                  results_table.py, judge_calibration.py
poolspike/              the player and its training
  poolspike_player.py     the one-ply search: candidates, noisy sampling, shortlist, judge
  poolspike_search.py     Poolspike: stroke refinement of every finalist (and the earlier version)
  judge_net.py            the judge, plus data generation, fitting and evaluation
  train_selfplay.py       self-play training loop
  cuecard.py              CueCard rebuild (cc_data/: its precomputed tables)
  nets/v0.npz             starting judge
  nets/poolspike.npz      final Poolspike network (round 19)
sim/                    game engine, rules, physics wrapper and EV policy
results/                logs behind the reported numbers
  training/               20 rounds: loop.log, gate and EV-check games
  vs_cuecard/             one-ply search and CueCard matches, both noise models
  vs_ev/                  1,000-game one-ply search vs EV
  search/                 how Poolspike's search was chosen, and the equal-CPU tests
  runout/                 run-out rate from 200 start positions
viz/                    render any game as a video with table sounds (viz/README.md)
media/                  the game above (GIF, and full video with sound), search and judge diagrams
```

Paths inside the logs in `results/` use development names (`wsp/`, `nets6/`,
`runs/v6`, `vnet2.py`, `shotnet5.py`). In game logs Poolspike is `refine_all`,
the earlier version `rla_late`, and the one-ply search `oneply`; the older
logs in `results/vs_cuecard` and `results/vs_ev` call the one-ply search
`poolspike`.

## Quick start

Requires Python 3.12. On Linux, see the note in `bench/pool8/requirements.txt`
about installing pooltool.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r bench/pool8/requirements.txt
cd bench
../.venv/bin/python -B match.py poolspike cc:6.3 --seeds 600000 600010 --workers 4
```

That plays 20 games of Poolspike against the CueCard rebuild given the same
CPU (`cc:6.3`), about 25 minutes on 4 cores. The headline match is `--seeds
600000 600500 --workers 10`, about 8 hours on a 10-core Mac mini. The
one-ply search alone is `oneply` (`match.py oneply cc --seeds 600000 600500`,
about 80 minutes). Add `--noise icga2008 --rules icga` for tournament
conditions. To score your own agent, pass `py:path/to/file.py:factory`; see
`example_agent.py`.

To retrain (about 25 hours), first set `R` in `poolspike/train_selfplay.py`
to a new directory so the logs in `results/training` are not appended to,
then run from `poolspike/`:

```bash
../.venv/bin/python -B train_selfplay.py nets/v0.npz 20
```

## Evaluation protocol

- **Paired games.** Every seed is played twice, so each player breaks once.
  The two games share the rack and the noise stream, so neither side gets an
  easier rack. In practice this barely narrows the intervals: ±0.031 paired
  and per game in the 1,000-game CueCard match.
- **Held-out seeds.** Reported matches use seeds 600000–604599, plus
  110000–110499 against EV (CPU timings: 606000–606009). The judge trained
  on seeds below 50000. Poolspike's search was chosen on seeds
  810000–862069 and 992000–992019, and its fixed-length checks used fresh
  seeds 870000–880499 and 993000–994499. CueCard was debugged on
  603000–603214. No reported game was seen during development.
- **No access to the real noise.** The game draws its noise from its own
  random generator. Poolspike and the reference agents never read it; they
  plan with their own random numbers.

## Limitations

- **CueCard is a reimplementation.** Its code and the POOLFIZ simulator were
  never released. Our rebuild's standard budget is about 1% of the original's
  simulation budget (6.3× that in Poolspike's equal-CPU match), and some
  parameters fill gaps the papers leave open.
- **One simulator.** All results are in
  [pooltool](https://github.com/ekiefl/pooltool). Transfer to other physics
  engines or real tables is untested.
- **Not learned from scratch.** The judge starts from EV's hand-written
  evaluation and learns a correction.
- **Some tournament rules are missing:** the four-balls-to-a-rail break, the
  8-ball as a legal first contact on an open table, and the game clock.
- **Compute is measured, not capped.** No clock is enforced; CPU ratios are
  measured in the same games, on one shared machine, so they vary by a few
  tens of percent between runs.
- **Small ablations.** The hand-written-evaluation comparison used only 200
  games, and the 2.3× and 7× search tests 300 each.

## References

- Archibald, Altman, Greenspan, Shoham. [Analysis of a Winning Computational Billiards Player](https://www.ijcai.org/Proceedings/09/Papers/231.pdf). IJCAI 2009.
- Archibald, Altman, Greenspan, Shoham. [Computational Pool: A New Challenge for Game Theory Pragmatics](https://aaai.org/ojs/index.php/aimagazine/article/view/2312). AI Magazine, 2010.
- Smith. [Running the Table: An AI for Computer Billiards](https://cdn.aaai.org/AAAI/2006/AAAI06-156.pdf). AAAI 2006.
- Kiefl. [pooltool: a billiards simulator](https://theoj.org/joss-papers/joss.07301/10.21105.joss.07301.pdf). JOSS.

## License

MIT, see [LICENSE](LICENSE).
