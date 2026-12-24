# Frozen model decision before matches

The completed audit retained 5,377 roots with 17,217 candidate paths replayed,
from 480 original two-game shards. Earlier training positions and predeclared
benchmark roots are excluded; 11 overlapping/duplicate train roots were
discarded. The test set of 563 roots from 94 separate games was not used for
selection. Full source and synthetic data will be attached with the complete
match results.

- Global quarter-unit adapter: 231 nonzero coefficients (maximum two quarter
  units). Validation teacher-best move agreement unchanged at 56.01%;
  validation pair cross entropy improves only 0.60883908 to 0.60883516.
  Fresh test teacher-best agreement unchanged at 55.06%; pair cross entropy
  0.54567001 to 0.54528124, mean teacher regret 22.337 to 22.155 cp.
- Material-phase three-expert model: predeclared validation grid selects
  **zero deltas**, because trained nonzero heads failed to beat the original
  score baseline. This is a negative experimental result. Its match
  binary is an inference-path/phase-selection control, not a learned
  strength improvement.

Both candidates pass Rust feature-specific tests and strict Clippy.
Independent integer parity: 128/128 for global, 384/384 for phase control.
Both binary and model hashes are frozen in [frozen.sha256](frozen.sha256).
No match outcome was available at selection time. Do not promote from these
positional diagnostics. Default Meepo remains unchanged.
