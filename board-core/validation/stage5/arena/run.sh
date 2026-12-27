#!/usr/bin/env bash
# Pre-generated panel.epd, same order/budget/colors/build settings, no rating adjudication.
set -euo pipefail
[[ $# = 5 ]] || { echo "usage: bash run.sh FASTCHESS STOCKFISH19 MEEPO 4|5 NEW_OUTPUT_DIR"; exit 2; }
runner=$(realpath "$1"); sf=$(realpath "$2"); meepo=$(realpath "$3"); stage="$4"; [[ $stage = 4 || $stage = 5 ]]
root=$(cd "$(dirname "$0")" && pwd); out=$(realpath -m "$5"); mkdir "$out"; cd "$out"
sha256sum "$runner" "$sf" "$meepo" "$root/panel.epd" | sed -E 's, [^ ]*/,  ,' > hashes.txt
cmd=("$runner" -engine "cmd=$meepo" "name=Meepo-stage$stage" -engine "cmd=$sf" name=Stockfish19 option.Threads=1 option.Ponder=false option.UCI_LimitStrength=false option.Skill\ Level=20
 -each proto=uci tc=300+5 nodes=4096 option.Hash=16 restart=on -rounds 100 -games 2 -concurrency 3
 -openings "file=$root/panel.epd" format=epd order=sequential start=1 -maxmoves 200
 -pgnout file=games.pgn notation=san append=false nodes=true -site Local-Linux -event "Stage$stage-vs-SF19" -output format=cutechess -ratinginterval 0)
"${cmd[@]}" > match.log 2>&1
