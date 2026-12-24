# Model selection (before fresh independent test)

Under the common quantum-exact validation criterion (pair CE difference plus
0.05-scaled calibrated static MAE difference), the zero residual scores 0:

| Full-body fit | Common lower-is-better score |
|---|---:|
| Original calibrated residual | +0.001820087 |
| Direct teacher residual + stronger preference | **-0.000300925** |
| Calibrated rank-dominant body | +0.000740084 |

The direct-target fit is selected, but its margin is tiny. It trained and
exported 1,409,849 nonzero embedding weights, best epoch 4 and output gain
0.25; this is a full body, not a learned output-only adapter. No claim of
playing-strength improvement follows. The independent new 244-root, 775-PV
deeper ranking corpus remains untouched in selection. Rust native parity,
incremental throughput and actual games are required.
