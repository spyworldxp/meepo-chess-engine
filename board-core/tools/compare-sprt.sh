#!/usr/bin/env bash
# Standalone Linux UCI engines, GNU coreutils, Bash 4+. No match by default.
set -euo pipefail
export LC_ALL=C
usage() {
    cat <<'HELP'
Usage: compare-sprt.sh --candidate BIN --baseline BIN --book BOOK.epd [options]
  --pairs N       Maximum opening pairs, not games (default: 1000)
  --tc S+I        Shared seconds + increment, e.g. 10+0.1 (default: 10+0.1)
  --threads N     Set on both; default 1 if both advertise UCI Threads
  --hash MB       Set on both; default 16 if both advertise UCI Hash
  --fastchess BIN Use a local fastchess executable; otherwise search PATH
  --out NEW_DIR   New run directory (required with --run); never overwrite
  --dry-run       Preflight only (default); no games and no output files
  --run           Snapshot standalone builds and book, then start the match

Supply one distinct orthodox position per EPD line, in a predeclared order.
The first N openings each play twice, swapping colors. SPRT measures candidate
vs baseline, normalized Elo [0, 3], alpha=beta=0.05. Never count reaching the
cap as a pass. Inspect the log and PGN for errors/forfeits before interpreting
any outcome. Dry-run starts engines only for a UCI handshake, never search.
HELP
}
die() { printf 'error: %s\n' "$*" >&2; exit 2; }
positive() { [[ $1 =~ ^[1-9][0-9]{0,8}$ ]] || die "$2 must be a positive integer of at most 9 digits"; }
candidate='' baseline='' book='' out='' runner='' mode=dry-run pairs=1000 tc=10+0.1 threads='' hash=''
declare -A seen=()
while (($#)); do
    key=$1; shift
    case "$key" in
        -h|--help) usage; exit 0 ;;
        --dry-run|--run) [[ ! ${seen[mode]+x} ]] || die 'choose one execution mode'; mode=${key#--}; seen[mode]=1 ;;
        --candidate|--baseline|--book|--out|--pairs|--tc|--threads|--hash|--fastchess)
            [[ $# -gt 0 && -n $1 && $1 != --* ]] || die "missing value for $key"
            [[ ! ${seen[$key]+x} ]] || die "duplicate $key"; seen[$key]=1
            if [[ $key == --fastchess ]]; then runner=$1; else printf -v "${key#--}" %s "$1"; fi; shift ;;
        *) die "unknown argument: $key" ;;
    esac
done
[[ -n $candidate && -n $baseline && -n $book ]] || die 'supply --candidate, --baseline and --book (see --help)'
[[ $mode != run || -n $out ]] || die '--run requires --out NEW_DIR'
positive "$pairs" --pairs
[[ -z $hash ]] || positive "$hash" --hash
[[ -z $threads ]] || positive "$threads" --threads
[[ $tc =~ ^([0-9]{1,6}(\.[0-9]{1,3})?)\+([0-9]{1,6}(\.[0-9]{1,3})?)$ ]] && \
    awk -v s="${tc%+*}" 'BEGIN{exit !(s>0)}' || die '--tc requires positive base seconds + nonnegative increment (up to three decimals)'
exe() { [[ -f $1 && -x $1 ]] || die "not an executable file: $1"; realpath -e -- "$1"; }
candidate=$(exe "$candidate"); baseline=$(exe "$baseline")
[[ -f $book && -r $book && -s $book ]] || die "missing or empty opening book: $book"
book=$(realpath -e -- "$book")
if [[ -n $out ]]; then
    [[ ! -e $out && ! -L $out ]] || die "output already exists: $out"
    [[ -d $(dirname -- "$out") ]] || die 'parent of --out must already exist'
    out=$(realpath -m -- "$out")
fi
if [[ -n $runner ]]; then runner=$(exe "$runner"); elif command -v fastchess >/dev/null; then runner=$(exe "$(command -v fastchess)"); fi
[[ -n $runner || $mode == dry-run ]] || die 'fastchess not found; select --fastchess BIN'
# Reject accidentally supplying PGN, coordinate move lists or repeating a small
# book. This is a structural check, not a substitute for a legal, curated book.
awk -v n="$pairs" '
    NR<=n {
        k=split($1,r,"/"); ok=(k==8 && ($2=="b" || $2=="w") && ($3=="-" || $3~/^K?Q?k?q?$/ && $3!="") && ($4=="-" || $4~/^[a-h][36]$/));
        for(i=1;i<=k;i++){w=0; for(j=1;j<=length(r[i]);j++){p=substr(r[i],j,1); if(p~/^[1-8]$/)w+=p;else if(p~/^[prnbqkPRNBQK]$/)w++;else ok=0};if(w!=8)ok=0}
        if(!ok) {print "invalid EPD prefix at line " NR > "/dev/stderr";exit 2}
        pos=$1" "$2" "$3" "$4;if(seen[pos]++){print "duplicate opening at line " NR > "/dev/stderr";exit 2}
    }
    END{if(NR<n){print "need " n " distinct EPD lines for this pair cap" > "/dev/stderr";exit 2}}
' "$book" || die 'opening preflight failed'
# Short, non-search handshake for trusted local builds (fixed options are not
# invented for a stage that does not provide UCI knobs). GNU timeout bounds it.
handshake() {
    local result
    result=$(printf 'uci\nquit\n' | timeout -k 1s 5s "$1") || die "UCI handshake failed: $1"
    result=${result//$'\r'/}; grep -qx 'uciok' <<< "$result" || die "missing uciok: $1"
    printf '%s\n' "$result"
}
c_uci=$(handshake "$candidate"); b_uci=$(handshake "$baseline")
# Return the advertised interval, or nothing if the engine lacks this option.
interval() {
    awk -v key="$1" 'tolower($1" "$2" "$3" "$4)=="option name "tolower(key)" type" {
        for(i=6;i<NF;i++) {if(tolower($i)=="min") mi=$(i+1); if(tolower($i)=="max") ma=$(i+1)}
        if(tolower($5)!="spin" || mi!~/^[0-9]+$/ || ma!~/^[0-9]+$/ || found++) exit 2;
        print mi,ma
    }'
}
each=(proto=uci "tc=$tc" restart=on); resources=()
for option in Threads Hash; do
    c=$(interval "$option" <<< "$c_uci") || die "invalid candidate UCI $option range"; b=$(interval "$option" <<< "$b_uci") || die "invalid baseline UCI $option range"
    if [[ $option == Threads ]]; then requested=$threads; default=1; else requested=$hash; default=16; fi
    if [[ -z $c && -z $b ]]; then
        [[ -z $requested ]] || die "$option is not configurable on these builds"
        resources+=("$option: not advertised by either build; compiled defaults, not enforced"); continue
    fi
    [[ -n $c && -n $b ]] || die "$option advertised by only one build; cannot enforce equal settings"
    value=${requested:-$default}
    for range in "$c" "$b"; do read -r lo hi <<< "$range"; ((value>=lo && value<=hi)) || die "$option=$value outside advertised range [$lo,$hi]"; done
    each+=("option.$option=$value"); resources+=("$option: $value on both builds")
done
version='unavailable (preview only)'
if [[ -n $runner ]]; then version=$(timeout -k 1s 5s "$runner" -version) || die 'fastchess -version failed'; [[ -n $version ]] || die 'empty fastchess version'; fi
digest() { sha256sum < "$1" | cut -d' ' -f1; }
csum=$(digest "$candidate"); bsum=$(digest "$baseline"); osum=$(digest "$book")
if [[ $csum == "$bsum" ]]; then [[ $mode == dry-run ]] || die 'identical builds: refusing a strength test'; printf 'warning: identical build hashes; preview only\n' >&2; fi
cmd=(./fastchess -engine cmd=./candidate name=candidate -engine cmd=./baseline name=baseline -each "${each[@]}"
    -rounds "$pairs" -games 2 -concurrency 1 -openings file=openings.epd format=epd order=sequential
    -sprt elo0=0 elo1=3 alpha=0.05 beta=0.05 model=normalized -pgnout file=games.pgn notation=san nodes=true -strict)
manifest() {
    printf 'mode: %s\nSPRT perspective: candidate first; each opening plays both colors\n' "$mode"
    printf 'candidate: %q\n  sha256: %s\nbaseline: %q\n  sha256: %s\nopenings: %q\n  sha256: %s\n' "$candidate" "$csum" "$baseline" "$bsum" "$book" "$osum"
    printf 'fastchess version: %s\n' "$version"; if [[ -n $runner ]]; then printf 'fastchess: %q\n  sha256: %s\n' "$runner" "$rsum"; fi
    printf '%s\n' "${resources[@]}"; printf 'run directory: %q\ncommand (within snapshot):' "${out:-<new directory>}"; printf ' %q' "${cmd[@]}"; printf '\n'
}
if [[ -n $runner ]]; then rsum=$(digest "$runner"); fi
if [[ $mode == dry-run ]]; then manifest; printf 'DRY RUN: no games started; no files written.\n'; exit 0; fi
# mkdir is exclusive, even under concurrent invocations. Snapshot stage builds
# before executing so subsequent rebuilds cannot silently alter this match.
mkdir -- "$out" || die 'cannot create fresh run directory'; cd -- "$out"
manifest | tee manifest.txt
cp -- "$candidate" candidate; cp -- "$baseline" baseline; cp -- "$book" openings.epd; cp -- "$runner" fastchess
printf '%s  candidate\n%s  baseline\n%s  openings.epd\n%s  fastchess\n' "$csum" "$bsum" "$osum" "$rsum" > SHA256SUMS
sha256sum --check SHA256SUMS
printf '%s\n' "$c_uci" > candidate.uci; printf '%s\n' "$b_uci" > baseline.uci
"${cmd[@]}" 2>&1 | tee match.log
printf 'See match.log for the SPRT verdict. A capped match without a decision is inconclusive.\n'
