#!/usr/bin/env bash
# Reproduce the bounded paired smoke, not a rating or SPRT experiment.
# Usage: ./run-sf19-paired.sh FASTCHESS STAGE3 STAGE4 STOCKFISH19 CPU NEW_OUTPUT_DIRECTORY [3|4]
set -euo pipefail
export LC_ALL=C
[[ $# == 6 || $# == 7 ]] || { printf 'Usage: %s FASTCHESS STAGE3 STAGE4 STOCKFISH19 CPU NEW_OUTPUT_DIRECTORY [3|4]\n' "$0" >&2; exit 2; }
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
runner=$(realpath -- "$1"); baseline=$(realpath -- "$2"); candidate=$(realpath -- "$3"); stockfish=$(realpath -- "$4"); cpu=$5; out=$(realpath -m -- "$6")
for exe in "$runner" "$baseline" "$candidate" "$stockfish"; do [[ -x $exe ]]; done
[[ $cpu =~ ^[0-9]+$ ]]
mkdir -- "$out" # Fresh destination only, never append to earlier results.
run=$(mktemp -d)
trap 'rm -rf -- "$run"' EXIT
# Frozen executable snapshots outside evidence output. Fastchess sees only relative names.
cp -- "$runner" "$run/fastchess"; cp -- "$baseline" "$run/meepo-stage3"; cp -- "$candidate" "$run/meepo-stage4"; cp -- "$stockfish" "$run/stockfish19"
cp -- "$root/tools/preflight-smoke.epd" "$run/openings.epd"
cd -- "$run"
{
    printf 'Match type: bounded 8-game color-paired smoke per Meepo build vs the same SF19 binary. No Elo/strength inference.\n'
    printf 'CPU affinity: logical CPU %s; %s\n' "$cpu" "$(uname -sm)"
    printf 'Runner: '; ./fastchess --version
    printf 'Opponent: '; ./stockfish19 --help | sed -n '1p'
    printf 'Clock: 2 seconds + 0.02 seconds per move per side, time margin 0 ms.\n'
    printf 'Both: Hash=16 MiB, one search thread (Meepo fixed; SF Threads=1), UCI, new process each game, concurrency 1.\n'
    printf 'SF: default full strength, no ponder; no tablebase directory.\n'
    printf 'Meepo: Quiescence, UseTT, MoveOrdering true; Stage4 also PVS, CheckExtension, NullMove, LMR true; Stage3 has no Stage4 selective options.\n'
    printf 'Four distinct sequential EPD roots, two games each with swapped colors. No win/resign/draw-score adjudication; cap 200 moves, nonterminal cap draws recorded.\n'
    printf '\nSHA-256:\n'; sha256sum fastchess meepo-stage3 meepo-stage4 stockfish19 openings.epd
} >"$out/settings.txt"
cp -- openings.epd "$out/openings.epd"
stages=(3 4)
if [[ $# == 7 ]]; then [[ "$7" == 3 || "$7" == 4 ]]; stages=("$7"); fi
for stage in "${stages[@]}"; do
    meepoopts=(option.Quiescence=true option.UseTT=true option.MoveOrdering=true)
    if [[ $stage == 4 ]]; then meepoopts+=(option.PVS=true option.CheckExtension=true option.NullMove=true option.LMR=true); fi
    cmd=(taskset -c "$cpu" ./fastchess
         -engine "cmd=./meepo-stage$stage" "name=Meepo-stage$stage" "${meepoopts[@]}"
         -engine cmd=./stockfish19 name=Stockfish19 option.Threads=1 option.Ponder=false option.UCI_LimitStrength=false
         -each proto=uci tc=2+0.02 timemargin=0 restart=on option.Hash=16
         -rounds 4 -games 2 -concurrency 1
         -openings file=openings.epd format=epd order=sequential start=1
         -maxmoves 200 -pgnout "file=stage$stage.pgn" notation=san append=false nodes=true timeleft=true
         -event "Stage$stage-vs-SF19-paired-smoke" -site Local-Linux -output format=cutechess -ratinginterval 0)
    printf '\nStage %s command: ' "$stage" >>"$out/settings.txt"; printf '%q ' "${cmd[@]}" >>"$out/settings.txt"; printf '\n' >>"$out/settings.txt"
    # Preserve the complete match console and PGN. The runner's untracked resume
    # config remains in the temporary directory and is never copied to output.
    "${cmd[@]}" 2>&1 | tee "$out/stage$stage.log"
    cp -- "stage$stage.pgn" "$out/stage$stage.pgn"
done
