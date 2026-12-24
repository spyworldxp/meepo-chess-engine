# Selected model and exact incremental implementation frozen before games

Raw-target joint body is the common validation-only winner. The independent
fresh deeper ranking audit retains 244 roots and 775 legal candidate PVs;
teacher-best move agreement remains 58.20%, mean regret 23.746→23.648 cp,
pair cross entropy 0.542205→0.542177. No large evaluation-strength signal.

Exact independent native parity on 8,565 static test FENs and 775 fresh
candidate leaves; cache-vs-full direct reconstruction agrees on every one.
Optimized variants preserved all metrics and integer scores. Original model
deploy digest is unchanged through all three kernels.

## Process CPU time controls (six interleaved fixed-depth rounds)

Every zero-body control reproduced all baseline nodes and PVs exactly. We
compare its measured NPS ratio to the frozen v5 baseline to isolate added
evaluation cost; candidate trees may differ.

| Exact kernel | Zero-body CPU NPS ratio | Trained-body CPU NPS ratio |
|---|---:|---:|
| Scalar/automatic-vector row refresh + AVX2 head | 0.806 | 0.821 |
| Batched gather + eight accumulator registers | 0.759 | 0.765 |
| **Direct AVX2 row refresh** | **0.925** | **0.884** |

The direct AVX2 implementation retains portable fallback and identical score
semantics. This is roughly 7.5% pure added CPU cost in the zero control versus
19.4% before optimization; the actual trained candidate has ~11.6% lower NPS
with different search trees. These interleaved process CPU measurements limit
hypervisor wall-clock jitter, and raw wall time remains archived.

All-feature Rust tests, strict Clippy and 64 legal reference positions passed.
Model and binary hashes in [frozen.sha256](frozen.sha256). Paired breadth and
clock conditions were frozen before any game outcome. Do not promote from
positional diagnostics or throughput alone.
