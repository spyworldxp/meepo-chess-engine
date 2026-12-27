# Replaying the V21 external panel

The immutable input is [openings.json](openings.json), not regenerated roots. Meepo builds used the Rust release profile; the supplied SF19 binary checksum must match the original official Linux universal release. Use separate candidate and stable binaries, never the same checkout/build path for both. Python requires python-chess 1.999 (chess 1.11.2). To re-audit all published matches without either engine:

```sh
python -B tools/v21/panel_compare.py docs/v21-search
```

To rerun matches from the repository root (adjust paths; choose two uncontended physical cores of the same class on Linux):

```bash
OUT=$(mktemp -d)
PY=python3
D=docs/v21-search
mkdir "$OUT/report"
cp "$D/openings.json" "$OUT/report/"
COMMON=(--sf "$FULL_SF19" --stable "$STABLE" --book "$D/openings.json" --raw "$OUT/raw" --publish "$OUT/report" --cores 0,2)
nice -n 12 "$PY" -B tools/v21/panel_run.py "${COMMON[@]}" --stage nodes-stable
nice -n 12 "$PY" -B tools/v21/panel_run.py "${COMMON[@]}" --stage nodes-candidate --candidate "$CANDIDATE" --commit "$FROZEN_COMMIT"
nice -n 12 "$PY" -B tools/v21/panel_run.py "${COMMON[@]}" --stage time-both --candidate "$CANDIDATE" --commit "$FROZEN_COMMIT"
"$PY" -B tools/v21/panel_compare.py "$OUT/report"
```

The original stable build is guarded by checksum; if you rebuilt stable revision 1113e0d yourself, add `--allow-rebuild` to COMMON and verify the newly recorded binary hash yourself. Timed games are naturally nondeterministic. Logs contain wall response time (includes protocol and, at first move, possible newgame overhead), last UCI iteration time/depth/nodes; an interrupted partial iteration may not be reported by Meepo. No raw timings are represented as tournament clock forfeits. Runners resume only if persisted records match engine/book/architecture/core manifests. Do not compare runs on different hardware as matched trials.

Optional regeneration: `tools/v21/panel_book.py --sf "$FULL_SF19" --out "$OUT/regenerated.json" --prior-v20 /path/to/v20/docs/v20-training --prior-text [previous UCI book paths ...]`. Source file content hashes for all original exclusions are in the frozen book; title checks are not substituted for checksums. Independent roots, *not* disjoint opening families or wholly unrelated positions throughout the game, are the level at which separation was tested.
