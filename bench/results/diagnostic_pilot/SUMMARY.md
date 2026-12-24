# Poolspike diagnostic prototype

8 positions, 48 noisy rollouts per action, 301.0s wall.
Reference gap is best generated candidate value minus agent action value; negative values mean the agent beat the incomplete reference set.

| agent | positions | mean value | mean ref gap ±95% | median ref gap | selection gap | execution gap | decision agree | continuation | value if continue | foul | loss | fragility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 8 | 40.2% | 0.233 ±0.205 | 0.110 | 0.131 | 0.102 | 37.5% | 46.4% | 0.571 | 25.8% | 14.6% | 0.007 |
| lite | 8 | 58.9% | 0.046 ±0.066 | 0.014 | 0.007 | 0.046 | 62.5% | 76.6% | 0.651 | 0.0% | 1.3% | 0.033 |
| poolspike | 8 | 58.8% | 0.047 ±0.079 | 0.000 | 0.047 | 0.000 | 50.0% | 74.2% | 0.673 | 5.5% | 2.6% | 0.006 |

## Paired mean-value differences

- greedy minus lite: -0.187 ±0.222
- greedy minus poolspike: -0.186 ±0.146
- lite minus poolspike: +0.001 ±0.114

## Diagnostic-position tags

- nominal_noisy_diverge: 6/8
- make_value_tradeoff: 2/8
- fragile_reference: 1/8

## Controlled perturbation validation

Independent-repeat mean absolute difference: 0.017 (max 0.065).
Deltas are perturbed-action value minus reference-best value on paired noise streams.
- aim+0.5deg: mean -0.125, median -0.040
- aim-0.5deg: mean -0.145, median -0.081
- speed+20%: mean -0.023, median -0.011
- speed-20%: mean -0.039, median -0.020
- no-vertical: mean -0.073, median -0.008

## Execution-noise sweep

| agent | value at 0.5× noise | value at 1.0× noise | value at 1.5× noise | degradation |
|---|---:|---:|---:|---:|
| greedy | 0.418 | 0.389 | 0.404 | 0.014 |
| lite | 0.580 | 0.583 | 0.560 | 0.020 |
| poolspike | 0.582 | 0.557 | 0.545 | 0.036 |

## Caveats

- Reference actions are generated candidates plus this prototype's portfolio-agent actions, not global-oracle actions; gaps for those portfolio agents are partly circular, so mean value and perturbation controls are the validation evidence.
- Greedy-harvested positions overrepresent easy direct pots; targeted mining is needed for safety/endgame/payoff-depth slices.
- The learned judge is calibrated but not exact ground truth.
- Positions are clustered within a small number of games, so intervals are descriptive rather than independent-position inference.
- 48-rollout scores still have Monte-Carlo error; small gaps below roughly 0.03 should not be interpreted.
