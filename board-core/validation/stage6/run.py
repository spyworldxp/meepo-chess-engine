"""Reproduce a color-paired Stage 6 vs full Stockfish 19 fastchess panel.
Usage: python run.py FASTCHESS SF19 STAGE6 {nodes,clock} {1,2,4} NEW_OUT
Constrain CPU affinity externally for both engines (e.g., nice -n 10 taskset -c 16-19).
Requires local fastchess alpha 1.8.3 and the official Stockfish 19 executable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "stage5/arena/panel.epd"
SF_SHA = "0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19"
PANEL_SHA = "2b2a1a3966c472a73f4c1e025426d8ee642c88b2655b9d3e93ece90d5b426b66"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for item in ["runner", "stockfish", "meepo"]:
        p.add_argument(item, type=lambda s: Path(s).resolve(strict=True))
    p.add_argument("mode", choices=["nodes", "clock"])
    p.add_argument("threads", type=int, choices=[1, 2, 4])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    sf_hash, panel_hash = digest(a.stockfish), digest(SOURCE)
    if sf_hash != SF_SHA or panel_hash != PANEL_SHA:
        raise SystemExit("Expected pinned official full SF19 and pinned Stage 5 opening panel.")
    panel = SOURCE.read_text().splitlines()
    if len(panel) != 100 or len(set(panel)) != 100:
        raise SystemExit("Incomplete or duplicated opening panel")
    out.mkdir(parents=False, exist_ok=False)
    subset = panel if a.mode == "nodes" else [panel[i] for i in (0, 25, 50, 75)]
    (out / "openings.epd").write_text("\n".join(subset) + "\n")
    tc = "300+5" if a.mode == "nodes" else "4+0.04"
    cmd = [str(a.runner),
           "-engine", f"cmd={a.meepo}", "name=Meepo-stage6", "option.UseNNUE=false",
           "-engine", f"cmd={a.stockfish}", "name=Stockfish19", "option.Ponder=false",
           "option.UCI_LimitStrength=false", "option.Skill Level=20",
           "-each", "proto=uci", f"tc={tc}", f"option.Threads={a.threads}",
           "option.Hash=16", "restart=on"]
    if a.mode == "nodes":
        cmd.append("nodes=4096")
    cmd.extend(["-rounds",str(len(subset)),"-games","2","-concurrency","1",
                "-openings","file=openings.epd","format=epd","order=sequential","start=1",
                "-maxmoves","200","-pgnout","file=games.pgn","notation=san","append=false",
                "nodes=true","-site","Local-Linux","-event",f"S6-{a.mode}-T{a.threads}-vs-SF19",
                "-output","format=cutechess","-ratinginterval","0"])
    record = dict(mode=a.mode, threads_per_side=a.threads, hash_mib_per_side=16,
                  requested_nodes_per_move=4096 if a.mode == "nodes" else None,
                  clock_per_side=tc, opening_pairs=len(subset), concurrency=1,
                  sha256={k: digest(path) for k,path in dict(
                      stockfish=a.stockfish, meepo=a.meepo, fastchess=a.runner,
                      openings=out / "openings.epd", previous_full_panel=SOURCE).items()},
                  command=[s.replace(str(a.runner),"FASTCHESS").replace(str(a.stockfish),"SF19")
                           .replace(str(a.meepo),"STAGE6") for s in cmd],
                  cpu_affinity=sorted(os.sched_getaffinity(0)))
    (out / "settings.json").write_text(json.dumps(record, indent=2)+"\n")
    with (out / "match.log").open("x") as f:
        subprocess.run(cmd, cwd=out, stdout=f, stderr=subprocess.STDOUT, check=True)
    if "Finished match" not in (out / "match.log").read_text():
        raise SystemExit("Match did not finish")
    # Preserve all PGN records and output; trim fastchess's extra terminal blank.
    for result in [out / "games.pgn", out / "match.log"]:
        result.write_bytes(result.read_bytes().rstrip(b"\r\n") + b"\n")


if __name__ == "__main__":
    main()
