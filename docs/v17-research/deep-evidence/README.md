# Meepo V17 deeper quiet ranking component

This evidence documents a bounded original-data pilot, **not** a win-rate,
Elo, or universal performance claim. No licensed third-party engine binary,
neural model/weight, private checkpoint, or external game content is included.
The trajectories were newly generated locally, with Stockfish as numeric
teacher and the stable Rust Meepo as learner.

## Frozen protocol and actual scale

- Exact Stockfish 19 teacher SHA-256:
  `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`.
  Exact stable Meepo source `1113e0d` rebuilt binary SHA-256:
  `ac5f8619f39f7e5a0f171b46547ad7969b7deafe2dccfb08b98ae7714126d8ed`.
- Reused the V15 raw and encoded schemas, original Python-chess runtime
  and pack verifier. Frozen generation fingerprint
  `b3d932366ac28b034ffc86c00861f627f6e99ba4def179081505bec0a55ace96`.
- **1,000 attempted original whole-game groups**, 100 immutable 10-attempt
  shards. 83 actual terminal trajectories (28 white wins, 24 black wins,
  31 draws); 917 capped/stopped trajectories retain the actual `*` result.
  No invented outcome; ranking-only labels contain null outcome.
- Phase-target attempts: opening 333, middle 334, endgame 333.
  Quiet root must be outside check. Teacher-nominated best move and
  alternatives are noncapture, nonpromotion and nonchecking. Child teacher
  labels use **256,000 fixed nodes** (2.67× V15 96k) per accepted candidate;
  root MultiPV nomination 48k; learner continuation 4k; original mixed
  play 1,200-node decisions and independently randomized plausible openings.
- Accepted **774 ranking roots** and **2,301 distinct encoded candidate
  leaves** (each root 2–3 candidates). Teacher accepted-label nodes totaled
  589,409,900; median depth 18, range 14–42. These node totals exclude
  rejected candidates, opening/play and nomination computations, and are
  not total resource consumption.
- Single low-priority CPU19. Completed per-shard generation times sum
  901.68 seconds (~15.03 min), excluding separate audits/pack.
- Phase bucket uses N/B=1, R=2, Q=4 (both sides), with explicit ply windows.
  Accepted roots O304/M252/E218. Phase attempt quotas are balanced;
  accepted counts differ because game outcomes and eligibility differ.
  If training balances presentation weights, repeats are not novel data.

| Phase | Train roots | Validation roots | Test roots |
|---|---:|---:|---:|
| Opening | 243 | 30 | 31 |
| Middle | 208 | 21 | 23 |
| Endgame | 171 | 23 | 24 |
| Total | 622 | 74 | 78 |

The independently verified **encoded candidate leaves** are respectively
1,849 train, 218 validation and 234 test. The 774 roots are not additional
encoded training positions under the existing ranking format.

## Leakage and exact provenance

`exclusion-audit.json` hashes every prior referenced raw/encoded source,
historic book, PGN and V16 diagnostic. It indexed 234,796 canonical FEN4
keys and 102,542 prior group IDs, including 481 replayed past benchmark
games, all 47 V16 diagnostic trajectories and recorded PVs/reruns.
The giant derived prior key index itself is intentionally not duplicated
in this release; `build_exclusions.py` reproduces it from exact prior
source artifacts and hashes. The canonical prior FEN gzip SHA is
`b9767d02b98079bb84892c046353ef4c3ebf3f25af1bf8b5ab694a2afad2c30c`.

`complete-audit/audit.json` independently replayed every original
trajectory and every accepted learner/teacher continuation, verified
legality, roots, labels, node floor, phase definition, WDL, checksums,
and disjoint split assignments. Zero prior root/leaf overlap, zero prior
continuation overlap, zero accepted root/leaf duplicates, zero game-ID
overlap across splits, and zero cross-split root/leaf/PV overlap.
Original game group assignment is deterministic by gid modulo 10;
capped trajectories are not represented as finished games.

The 12 novel V17 benchmark openings were frozen during generation.
`final_filter.py` derives a separate component with late benchmark root
and whole-path protection and test/validation/train priority for exact
PV conflicts. **Zero records were removed**; the original and derived
record bytes remain identical, while manifests carry provenance links.
`final-keys/` has sorted canonical compressed key lists: 35,029 unique
rank/root/PV keys, 28,037 accepted origin-trajectory prefix keys; heldout
root/leaf/PV 6,658 and heldout origin-prefix 5,611 keys, separately.
Origin prefixes include common opening histories by design; they are
not encoded ranking positions. Protect these keys in all replay/public
training sources as instructed in the integrated protocol.

## Pack fidelity and reproducibility

`packed/dataset.json` SHA-256
`29745eccb873344520340e7b58dcc1cad87fe3d38fd97aaa291c9d196902e597`,
252 packed shards, no pack drops; exact V15 encoder SHA-256
`506571bfd4a8ccf1f58fc762a7df38fce5fdc3839b8641d4078f6e5a4a90df27`.
`packed-audit.json` records each sidecar and NPZ SHA and verifies all
packed records equal the filtered source records, exact CP/WDL/leaf
signs and offsets. 3,075 unique root+leaf FEN4 keys; all 2,301 leaves
are actual encoded positions. Dataset includes heldout labels, which
must not enter model training or checkpoint selection. Validation may
select checkpoints; test is reserved until the final model is frozen.

Scripts require Python chess and the original `tools.gpu` package
from the Meepo repository, using the exact legitimate local engines
and prior data sources. See `generation.json` for immutable settings.
For generation recreate the prior exclusions using `build_exclusions.py`
with the same input folder layout, verify their checksums, and run
`generate.py --help`; reproducible deterministic shard range 0:100,
using one pinned worker and no altered settings. Run `audit.py` to
independently validate all complete shards, and `final_filter.py`
with the three V17 protected/book files in `books/`.
The V15 `tools.gpu.pack` supports the derived raw manifests; pass the
nine supplied UCI-move book files (not protected-fen4.txt) and
`--max-records 1024`. All source+encoded file SHA256 checksums are
in `SHA256SUMS`; the SQLite pack cache is not needed or included.

This component is intentionally a diagnostic/training-data improvement.
Only separate matched games against unrestricted Stockfish at equal
resources can establish chess strength; deeper labels alone do not
justify any win percentage.
