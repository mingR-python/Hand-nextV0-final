# Hand-nextV0 Final Experiment Repository

This repository contains the reproducibility code and audited summaries for the nine-object dexterous-hand sorting experiments.

## Scope

- Frozen BC-T imitation policy; BC-T weights are not modified.
- High-level yaw PPO and per-attempt timing PPO experiments.
- Paired full-scene evaluation with identical layouts, targets, and frozen checkpoints.
- Upright-cylinder recovery controller and strict terminal pose checks.
- Static runtime comparison chart and experiment audit scripts.

## Honest status

The timing PPO reduces simulated control steps relative to the original timing, but the 60-layout confirmation does **not** prove lower wall-clock runtime than the best fixed timing rule. The learned timing actor converged to the fastest fixed action on the observed feature box. Simulated actuator work is a proxy and must not be described as real electrical energy.

The upright recovery controller passed its tested scenario-level checks, but the 12-layout confirmation contained no naturally fallen cylinder, so it is not a general recovery-rate claim.

## Reproduction notes

The project uses WSL Ubuntu with the project `dexsuite-env` environment. Main scripts are kept at the repository root. Large checkpoints, videos, and raw logs are intentionally excluded from Git; audited JSON summaries and SVG charts are included where available.

## Key artifacts

- `full_tempo_ppo.py` — full-scene timing PPO training/evaluation.
- `evaluate_runtime_holdout.py` — frozen 60-layout paired confirmation.
- `upright_sorter.py` — pose-aware cylinder recovery controller.
- `confirm_upright.py` — paired upright-recovery evaluation.
- `make_runtime_chart.py` — runtime comparison chart generator.
- `outputs/paired_yaw_v1/runtime_pilot_v2/confirmation60/summary.json` — timing confirmation summary.
- `outputs/paired_yaw_v1/runtime_pilot_v2/confirmation60/audit.json` — final audit gate.
