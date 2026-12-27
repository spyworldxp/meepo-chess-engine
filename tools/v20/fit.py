#!/usr/bin/env python3
"""Fit V20's small fixed-point residual; holdout test never selects weights.

Use after generating the frozen, game/opening-disjoint Stockfish labels.
The label format is gzip JSONL (fen, split, teacher_cp in side-to-move POV).
Outputs quantized Rust weights and a metric artifact; no engine match here.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

# Set before importing torch (CUDA deterministic GEMM).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

SEED = 20261227
SCALE = 256
CAP = 32
FEATURES = [
    "tempo", "base_early", "base_middle", "base_late",
    "pawn_material", "knight_material", "bishop_material", "rook_material",
    "queen_material", "bishop_pair", "central_minors", "back_rank_minors",
    "central_pawns", "central_pawn_attacks", "protected_pawns", "pawn_attacked_minors",
    "seventh_rank_rooks", "king_pawn_shield", "enemy_king_pawn_pressure",
    "enemy_king_adjacent_pieces",
]
SPLITS = ("train", "validation", "test")
MAX_CP = 1000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert isinstance(row["fen"], str) and len(row["fen"].split()) == 6
            assert row["split"] in SPLITS
            assert isinstance(row["teacher_cp"], int) and not isinstance(row["teacher_cp"], bool)
            rows.append(row)
    # Fail closed if positions leak across opening/game partitions; do not
    # silently move them between already frozen splits.
    ownership = {}
    for row in rows:
        key = " ".join(row["fen"].split()[:4])
        old = ownership.setdefault(key, row["split"])
        assert old == row["split"], ("cross-split position leakage", key)
    return rows


def extract(extractor, rows):
    fen_input = "\n".join(row["fen"] for row in rows) + "\n"
    output = subprocess.run(
        [str(extractor.resolve()), "residual-features"], input=fen_input,
        text=True, capture_output=True, check=True,
    ).stdout.splitlines()
    assert len(output) == len(rows), (len(output), len(rows))
    data = []
    for row, line in zip(rows, output):
        values = list(map(int, line.split("\t")))
        assert len(values) == 3 + len(FEATURES)
        base, skip, correction, *features = values
        assert skip in (0, 1) and correction == 0, "use the pre-training all-zero extractor"
        data.append((row, base, skip != 0, features))
    return data


def selection_metrics(x, b, y, q):
    # Rust uses signed integer division truncating toward zero, not floor.
    prediction = torch.div(
        x.to(torch.int64) @ q.to(torch.int64), SCALE, rounding_mode="trunc"
    ).clamp(-CAP, CAP)
    score = (b + prediction).clamp(-29000, 29000)
    err = y - score
    return dict(
        count=y.numel(),
        baseline_mae_cp=(y - b).abs().mean().item(),
        residual_mae_cp=err.abs().mean().item(),
        baseline_rmse_cp=(y - b).square().mean().sqrt().item(),
        residual_rmse_cp=err.square().mean().sqrt().item(),
        mean_delta_cp=prediction.to(torch.float64).mean().item(),
        mean_abs_delta_cp=prediction.abs().to(torch.float64).mean().item(),
        nonzero_delta_count=(prediction != 0).sum().item(),
        saturated_count=(prediction.abs() == CAP).sum().item(),
    )


def tensorize(data, split):
    entries = [(row, base, skip, feats) for row, base, skip, feats in data if row["split"] == split]
    counts = Counter({"rows": len(entries)})
    eligible = []
    for row, b, skip, f in entries:
        # Search scores in mate units, conversion endings and unbounded
        # decisive teacher scores are not comparable static regression targets.
        if skip:
            counts["conversion_excluded"] += 1
        elif abs(row["teacher_cp"]) > MAX_CP:
            counts["decisive_or_mate_excluded"] += 1
        else:
            eligible.append((row, b, f))
    counts["fit_eligible"] = len(eligible)
    assert eligible, ("empty eligible split", split)
    return (torch.tensor([f for _, _, f in eligible], dtype=torch.float64),
            torch.tensor([b for _, b, _ in eligible], dtype=torch.float64),
            torch.tensor([row["teacher_cp"] for row, _, _ in eligible], dtype=torch.float64),
            dict(counts))


def train(data, device):
    # Full-batch deterministic, small CPU/GPU tensors. Train only on train split.
    # Target the capped correction (not a replacement evaluator), with Huber
    # loss to reduce teacher-search noise. Select integer model by validation MAE.
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, b, y, counts = tensorize(data, "train")
    vx, vb, vy, val_counts = tensorize(data, "validation")
    xg = x.to(device=device, dtype=torch.float32)
    residual_target = (y - b).clamp(-64, 64).to(device=device, dtype=torch.float32)
    rms = xg.square().mean(dim=0).sqrt().clamp(min=1)
    normalized = xg / rms

    # Frozen before any labels, four model sizes of regularization, no test peeking.
    options = []
    for reg in (0.001, 0.01, 0.1, 1.0):
        weights = torch.zeros(len(FEATURES), device=device, requires_grad=True)
        optimizer = torch.optim.Adam([weights], lr=0.10)
        for step in range(600):
            optimizer.zero_grad(set_to_none=True)
            estimate = (normalized @ weights).clamp(-CAP, CAP)
            loss = torch.nn.functional.huber_loss(estimate, residual_target, delta=16.0)
            loss = loss + reg * weights.square().mean()
            loss.backward()
            optimizer.step()
        # Fixed-point deployed coefficients; bound each to ±64 cp per raw unit.
        unscaled = (weights.detach() / rms).cpu().double()
        q = (unscaled * SCALE).round().clamp(-64 * SCALE, 64 * SCALE).to(torch.int64)
        # Validation chooses only between actual trained nonzero models.
        vm = selection_metrics(vx, vb, vy, q)
        options.append({
            "regularization": reg, "steps": 600,
            "quantized_weights": q.tolist(), "final_train_objective": loss.item(),
            "validation": vm, "l1_fixed_point": q.abs().sum().item(),
        })
    nonzero_models = [o for o in options if o["l1_fixed_point"] > 0 and o["validation"]["nonzero_delta_count"] > 0]
    pool = nonzero_models or options
    chosen = min(pool, key=lambda o: (o["validation"]["residual_mae_cp"], o["l1_fixed_point"], o["regularization"]))
    q = torch.tensor(chosen["quantized_weights"], dtype=torch.int64)
    # Test tensors are materialized only after validation-based selection.
    tx, tb, ty, test_counts = tensorize(data, "test")
    split_metrics = {}
    for split, a, base, teacher, cnt in [
        ("train", x, b, y, counts), ("validation", vx, vb, vy, val_counts),
        ("test", tx, tb, ty, test_counts),
    ]:
        split_metrics[split] = {"filter_counts": cnt, **selection_metrics(a, base, teacher, q)}

    # Report deployment pass-through on all rows including decisive/mate targets.
    # The absolute target scale of mate encodings is not a static-eval metric.
    all_delta = []
    for split in SPLITS:
        subset = [(skip, feats, old) for row, old, skip, feats in data if row["split"] == split]
        f = torch.tensor([f for _, f, _ in subset], dtype=torch.int64)
        old = torch.tensor([b for _, _, b in subset], dtype=torch.int64)
        skipped = torch.tensor([s for s, _, _ in subset], dtype=torch.bool)
        predicted = torch.div(f @ q, SCALE, rounding_mode="trunc").clamp(-CAP, CAP)
        predicted[skipped] = 0
        d = (old + predicted).clamp(-29000, 29000) - old
        d[skipped] = 0
        assert d.abs().max().item() <= CAP
        all_delta.append({"split":split, "rows":len(subset), "max_abs_delta_cp":d.abs().max().item(),
                          "corrected_rows":(d != 0).sum().item()})
    return q.tolist(), {
        "seed": SEED,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "deterministic_algorithms": True,
        "features": FEATURES,
        "cap_cp": CAP, "fixed_point_scale": SCALE,
        "classification": "bounded residual, not WDL model or trained full NNUE",
        "fit_filter": {"max_abs_teacher_cp":MAX_CP, "conversion_endings_excluded":True},
        "selection": "minimum quantized validation MAE among nonzero candidates; ties lower L1 then regularization; never test",
        "options": options,
        "selected_regularization": chosen["regularization"],
        "selected_weights": q.tolist(),
        "validation_improves_baseline": chosen["validation"]["residual_mae_cp"] < chosen["validation"]["baseline_mae_cp"],
        "metrics": split_metrics, "all_rows_correction_bound": all_delta,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("labels", type=Path)
    ap.add_argument("extractor", type=Path)
    ap.add_argument("model_out", type=Path)
    ap.add_argument("metrics_out", type=Path)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; do not silently fall back")
    rows = load(args.labels)
    data = extract(args.extractor, rows)
    weights, metrics = train(data, device)
    metrics["labels_sha256"] = sha(args.labels)
    metrics["extractor_sha256"] = sha(args.extractor)
    text = "// Generated by tools/v20/fit.py. Quantization scale = 256, delta cap = 32 cp.\n"
    text += "pub const WEIGHTS: [i32; FEATURES] = [\n"
    for name, weight in zip(FEATURES, weights):
        text += f"    {weight}, // {name}\n"
    text += "];\n"
    args.model_out.write_text(text)
    metrics["model_source_sha256"] = sha(args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k:metrics[k] for k in ("gpu","device","selected_regularization","validation_improves_baseline","metrics")},indent=2))


if __name__ == "__main__":
    main()
