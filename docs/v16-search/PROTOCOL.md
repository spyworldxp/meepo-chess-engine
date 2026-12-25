# V16 preregistered search experiment

Base: stable Meepo commit `1113e0da0fbafdc4d8f8b32caa4376baccf7aa81` (default existing, licensed pretrained evaluator unchanged). Stockfish 19 official full-strength local reference, SHA-256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`. Rust 1.100.1, default portable release profile, no copied engine search code or new model/weights. No GPU training or paid compute.

## Development and frozen match roots

The separate post-game reviewer diagnoses ALL 16 stable-main 100ms losses and ALL 31 independent V15 50ms losses, with pairs held together when separating development from diagnostic holdout. Initial stable development shows forcing threats after quiet moves; exact baseline fixed-node rerun largely improves with budget, except one persistent quiet-move case. Neither the old loss positions nor the independent diagnostic holdout are the final match book. Do not inspect diagnostic holdout until final candidate is frozen. No move/FEN-specific code or tuning.

The eight fresh opening families in `openings.txt` were frozen before candidate development results. Initial common 12-ply roots overlapped known prior data and were rejected. For each family, eight seeded trials of six additional Stockfish top-four continuations were generated at 4k nodes, restricted to within 70cp of the teacher's top move. First trial meeting a separate 32k-node balance bound +/-100cp and zero prior exact-position overlap is selected. See `opening-audit.json` and generator. Known local prior book, PGN positions and accessible text label FENs were audited; unknown third-party pretrained training material and inaccessible encoded-only records are not asserted held out. Every match uses the same roots with both colors swapped. No scoring or selection on candidate matches before freezing pairing.

## Candidate selection

A: semantically equivalent throughput work: allocation-free usual move lists with safe overflow, avoid duplicate legal-move generation in quiescence while keeping terminal/draw precedence, and portable row-update acceleration only if exact evaluator parity. Test deterministic fixed-depth scores, PVs and node counts versus base, and fixed-depth bench timing (five alternating trials, separate CPU from other jobs). Keep only correctness-preserving changes; if measured optimization is slower it is not a speed claim.

B: same A speed changes, plus development-motivated one-sided progressive aspiration-window retry and conservative PV/strong-history late-quiet reduction adjustment. Preserve terminal handling, draw history, hypothetical-null isolation, legality, mate window exclusions, interrupted iteration behavior, and full-depth verification of any reduced alpha raise. No additional search hypotheses tuned on holdout results.

Use one frozen finalist: B if exact default/all-feature tests and independent tactics/perft pass and its mean teacher regret across the five stable development cases at fixed 32k/128k nodes does not exceed base. Otherwise A (if parity tests pass); no retuning after held-out candidate selection. Compare B and A against base fixed positions and actual elapsed time separately. Report all negative variants and keep research history. Any diagnostic holdout scores only afterward.

## Match matrix

Six independent rows, eight opening pairs / sixteen games each:
- candidate vs stable main, equal 50 ms/move and equal 16,000 nominal nodes/move;
- candidate vs Stockfish 19, equal 50 ms and equal 16,000 nodes;
- stable main vs Stockfish 19 on those same roots and budgets as control.

Identical UCI commands, one search thread, 16 MiB hash, zero move overhead, no books outside designated openings, no ponder/tablebases, Stockfish Skill Level 20 and UCI_LimitStrength=false. Alternate paired colors; pin both engines and referee to a single logical CPU per lane. At most two lanes on Linux, low priority nice +15, sequential rows, no other research load during timing. Record CPU load, depth/nodes/response times, wall time, hashes, move list and legal terminal outcomes. Both node count definitions and reported depths are implementation-specific. At cap 300 plies, an unfinished game remains unfinished; no adjudication, artificial draws or timeout wins. Independent PGN replay verifies all results. Stop rather than escalate workload if user needs the machine or diagnostic puts load on timing lanes.

Outright W/D/L and score (win=1, draw=0.5), pair results and unfinished count are separate. A positive score vs stable at both budgets, nonworsening result vs SF19 control at both budgets, and actual new SF wins would be necessary for even recommending a larger preregistered promotion gate, but this small short-budget pilot **cannot establish a reliable population win rate or prove 90%**. No main promotion in V16; publish research branch only.
