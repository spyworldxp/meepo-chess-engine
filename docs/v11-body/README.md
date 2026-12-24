# Meepo v11: original incremental interaction body (research)

The default engine is unchanged. This branch adds an opt-in **new trainable
hidden body**, not another frozen-output-head adjustment. Frozen Akimbo
v1.0.0 is the independently licensed MIT anchor, with its existing author,
exact binary hash and license in `third_party/akimbo`. No Stockfish or other
teacher code/network assets are embedded. New parameters are learned from
original generated positions and teacher scores.

## Architecture

- 8 canonical king buckets, horizontal mirror and side-relative rank flip.
- 42 absolute bitboard maps: the usual 12 piece-location maps plus 15
  original pawn/knight pressure, pawn structure, open files and king-ring
  interaction features per color. Cheap geometric maps avoid full sliding
  attack enumeration on every searched node.
- 128 clipped-square hidden activations shared across both perspectives.
  A factorized training parameterization combines 2,688 shared square/map
  embeddings with 21,504 king-bucket-specific embedding rows. It fits
  approximately 3.1 million body parameters; export fuses rows, requiring
  only one addition/subtraction per changed feature.
- 32 cached accumulators (color, mirror, king bucket). A board evaluation
  updates the previous absolute-map masks via XOR set differences, adding
  or subtracting quantized rows only for changed features. Arbitrary jumps,
  promotions, king bucket changes, and null moves remain safe. An independent
  full-row reconstruction is the parity oracle.
- Two tapered nonlinear phase heads based on hidden differences; integer
  activation scale 64, output scale 256, 400 centipawn convention. A bounded
  residual adds to the frozen anchor, fading smoothly to zero as its absolute
  score reaches 1200 cp. Output is limited to ±180 cp before the gate, preserving
  its original endgame/search logic. The new body is deliberately not a claim
  of a replacement full-strength evaluation network.

Rust inference format `MBODY001`: 8-byte magic, fused 8×42×64×128 little-endian
i16 embedding rows, 128 i16 bias weights, 2×128 i16 output rows, and two
i16 tempo terms. The original body-free default is identical to the previous
release.

## Data and actual training

The immutable static corpus uses original prior teacher-generation positions,
whole-game splits, and exact FEN deduplication. A separate 5,377-root v10
preference corpus trains joint PV-leaf score adjustments. Validation-only
selection compares exact quantized candidates to a zero-residual control.
A fresh independent v11 ranking cohort, generated with 40k minimum and 60k
adaptive full-strength Stockfish nodes per candidate, is excluded from every
fit and selection. Previous static and ranking test sets remain diagnostic.

No GPU is exposed on the current cloud machine. The CPU backend performs
sparse matrix multiplication with NumPy/SciPy, actual body gradients,
regularized shared/bucket embeddings, straight-through quantization-aware
training, and atomic optimizer checkpoints. The serialized CSR features and
factorized rows are directly applicable to a future sparse embedding training
backend; no GPU throughput is claimed.

Example reproduction paths (the inputs are original synthetic datasets):
```sh
cargo build --release --features body-export
cp target/release/meepo frozen-body-export
python tools/body_data.py ./frozen-body-export body-data \
  --static original-static1.jsonl original-static2.jsonl \
  --independent original-independent.jsonl --ranking original-ranking.jsonl \
  --books tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt
python tools/train_body.py body-data src/body-model.bin body-report.json body-optimizer.npz
cargo test --features body-nnue
cargo build --release --features body-nnue
```
Pass the same flags plus `--resume` to restore an interrupted optimizer state.
Do not overwrite the frozen feature-export executable between builds.
The exact data and feature digests are recorded in [data-manifest.json](data-manifest.json).

Initial calibrated-body fit is preserved in [fit-calibrated/report.json](fit-calibrated/report.json).
It did not establish improvement at validation. The final validation-selected raw-target candidate, independent exact score
parity and faster direct AVX2 kernel are frozen in [frozen/README.md](frozen/README.md).
The completed [RESULTS.md](RESULTS.md) records all matched games and limitations.
The body remains an experimental prototype; no strength promotion.
