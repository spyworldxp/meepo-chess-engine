# Reproduce the V22 diagnostics

Run from this branch. Use python-chess 1.999 (chess 1.11.2). The four accepted inputs are the frozen JSON below, original stable release build at 1113e0d, frozen candidate release build noted in the report, and official Stockfish 19 SHA-256 printed in that JSON. Supply a KPvK WDL table only to the label audit or generator, **never to the playing engines**. Use a reserved physical CPU appropriate for the system and a new output directory. By design the generator does not accept either Meepo build.

```bash
D=docs/v22
python -B tools/v22/diagnostics_audit.py "$D/diagnostics-roots.json" "$KPK_DIR" "$OUT/labels.json"
python -B tools/v22/diagnostics_score.py --roots "$D/diagnostics-roots.json" \
    --out "$OUT/decisions.json" --cpu "$PHYSICAL_CPU" \
    --stable "$STABLE" --candidate "$CANDIDATE" --candidate-commit "$CANDIDATE_COMMIT" --sf "$STOCKFISH19"
```

With a separately rebuilt stable binary, confirm its source, locked dependencies, network hash and release flags yourself, then use `--allow-stable-rebuild`. The reference engine checksum is always enforced. Fixed-time moves and microbench times naturally vary. The V21 development proof replays all legal choices, not just a tactic in a principal variation. Root FEN tests represent positions without an earlier move stack.

For independent regeneration of the 40-item corpus (not necessary to run a benchmark), select an empty temporary OUT directory and run:

```bash
for s in motifs kpk teacher join; do
    python -B tools/v22/diagnostics_freeze.py --section "$s" --sf "$STOCKFISH19" --tb "$KPK_DIR" --out "$OUT"
done
sha256sum "$OUT/diagnostics-roots.json"
```

Exact marker: `759e49c068d85956f2c2dc3a23e6df48501a1d88c33b15f6a7c196961e8fe66e`. The synthetic motifs and KPK were sampled independently of both engines; the middlegame labels are **not independent of Stockfish**: its own 16k choices are a useful comparator but not unbiased evidence of game strength. Do not convert puzzle hits or averaged centipawns to win rate. No model or evaluation was trained on any of these results.
