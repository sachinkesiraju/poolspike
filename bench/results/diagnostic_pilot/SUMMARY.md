# Poolspike diagnostic prototype

24 positions, 32 noisy rollouts per action, 650.2s wall.
Reference gap is best generated candidate value minus agent action value; negative values mean the agent beat the incomplete reference set.

| agent | positions | mean value | mean ref gap ±95% | median ref gap | selection gap | execution gap | pot-target agree | action-kind agree | continuation | value if continue | foul | loss | fragility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc | 24 | 60.2% | 0.087 ±0.063 | 0.037 | 0.025 | 0.087 | 58.3% | 87.5% | 75.9% | 0.705 | 5.1% | 0.5% | 0.101 |
| greedy | 24 | 42.5% | 0.265 ±0.106 | 0.137 | 0.043 | 0.167 | 33.3% | 62.5% | 37.9% | 0.645 | 17.4% | 0.9% | -0.039 |
| lite | 24 | 58.8% | 0.101 ±0.060 | 0.058 | 0.031 | 0.047 | 54.2% | 83.3% | 74.3% | 0.682 | 2.2% | 0.5% | 0.047 |
| poolspike | 24 | 62.3% | 0.067 ±0.041 | 0.024 | 0.030 | 0.037 | 70.8% | 87.5% | 71.7% | 0.709 | 3.1% | 0.0% | 0.102 |

## Paired mean-value differences

- cc minus greedy: +0.178 ±0.089
- cc minus lite: +0.014 ±0.063
- cc minus poolspike: -0.020 ±0.039
- greedy minus lite: -0.164 ±0.098
- greedy minus poolspike: -0.198 ±0.090
- lite minus poolspike: -0.034 ±0.045

## Position slices

Primary categories: ball_in_hand 6, bank_kick 5, endgame 5, hard_safety 5, open_shape 3
Satisfied overlapping slices: ball_in_hand 6, bank_kick 13, endgame 5, hard_safety 7, open_shape 11

## Diagnostic-position tags

- nominal_noisy_diverge: 21/24
- make_value_tradeoff: 9/24
- fragile_reference: 6/24

## Oracle coverage audit

Reference candidates per position: mean 31.6, max 85.
Negative gaps are places an evaluated action beat the fixed reference on paired noise.

| agent | negative gaps | worst negative gap |
|---|---:|---:|
| cc | 2 | -0.195 |
| greedy | 1 | -0.000 |
| lite | 2 | -0.023 |
| poolspike | 1 | -0.002 |

## Controlled perturbation validation

Independent-repeat mean absolute difference: 0.001 (max 0.005).
Deltas are perturbed-action value minus reference-best value on paired noise streams.
- aim+0.5deg: mean -0.030, median -0.032
- aim-0.5deg: mean -0.036, median -0.010
- speed+20%: mean -0.014, median -0.008
- speed-20%: mean -0.037, median -0.026
- no-vertical: mean -0.037, median -0.037

## Semantic compiler validation

Valid round-trips: 6/6; mean/max absolute paired value delta 0.011/0.034. Aim deltas are diagnostic only because fallback route=any can choose a disjoint physical lane.

## Execution-noise sweep

| agent | value at 0.5× noise | value at 1.0× noise | value at 2.0× noise | value at 3.0× noise | degradation |
|---|---:|---:|---:|---:|---:|
| cc | 0.637 | 0.635 | 0.625 | 0.613 | 0.024 |
| greedy | 0.543 | 0.539 | 0.556 | 0.538 | 0.005 |
| lite | 0.607 | 0.605 | 0.579 | 0.562 | 0.044 |
| poolspike | 0.656 | 0.656 | 0.646 | 0.630 | 0.027 |

## Caveats

- Reference actions are a fixed procedural portfolio (Poolspike-generated candidates, safety-aware EV search, and an independent lane audit), not global-oracle actions; evaluated agents cannot alter the portfolio, but incomplete coverage can still overstate regret. In particular, the continuous action space includes mixed multi-contact routes (for example kick-into-combo) outside the finite lane taxonomy.
- Lite and Poolspike overlap algorithms used in reference construction, so they are sanity controls rather than independent subjects; CueCard, greedy, and future external agents are the less-circular comparisons.
- Positions are still mined heuristically rather than handcrafted; targeted safety/endgame/bank/kick coverage is improving but not yet a final frozen suite.
- The learned judge is calibrated but not exact ground truth.
- Positions are clustered within a small number of games, so intervals are descriptive rather than independent-position inference.
- 32-rollout scores still have Monte-Carlo error; small gaps below roughly 0.03 should not be interpreted.
