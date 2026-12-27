# Stage 4 bounded Stockfish 19 comparison

The final comparison is **16 games**: `paired-sf19/stage3.pgn` (8 pinned Stage 3 games) and `qualified-stage4-sf19/stage4.pgn` (8 exact qualified Stage 4 games). Both finished 0W/0D/8L from Meepo's perspective. All 16 games ended by legal checkmate; no timeout, forfeit, resignation, score-based adjudication, or maximum-move draw. No Elo estimate or promotion verdict may be inferred from an 8-game panel where neither build scores a point. The console runner's printed degenerate Elo value is retained solely as an unedited log, not a result or claim.

The runner froze executable snapshots before each run. The original Stage 4 preliminary release had SHA-256 `b68036102b7850129a69463ed71140ca0d6a8622dc1f5c8ffc62cd32dd43ee98`. Its eight games and complete original manifest are retained in `paired-sf19/` for provenance, **not counted in the final panel**. Its result was also 0W/0D/8L by checkmate, without forfeits/timeouts. The final qualified release SHA-256 is `d4675b91e000933e88a7d5dd4aba606cce90b2ee7076d490b973d15f45de906e`. Only Stage 4 needed rerunning; the pinned Stage 3, Stockfish 19, runner and book hashes were unchanged. There are thus 24 historical PGNs on record, 16 in the final comparison.

`qualified-stage4-sf19/per-game.tsv` is the combined final per-game evidence. `qualified-stage4-sf19/verification.txt` records independent legal replay and ending verification using python-chess 1.11.2. The respective `settings.txt` files record the precise frozen hashes and commands, game controls, and official runner/opponent versions.

Reproduce from a checkout of `board-core/` with local executables and a new output path. This uses the same four positions and 2+0.02-second clocks, but time-controlled play is not inherently bit-for-bit deterministic:

```sh
validation/stage4/run-sf19-paired.sh /path/to/fastchess /path/to/stage3 /path/to/stage4 /path/to/stockfish19 19 /path/to/new-evidence
python validation/stage4/verify-paired-pgn.py /path/to/new-evidence
```

To verify the published final panel from the two distinct evidence directories:

```sh
python validation/stage4/verify-paired-pgn.py validation/stage4/paired-sf19 validation/stage4/qualified-stage4-sf19
```
