//! Independent UCI front end: a command thread and one coordinator per search.
//! Stage 6 may use additional search workers, joined by the coordinator.
use meepo_board::{
    search, Limits, Position, SearchFeatures, SearchMemory, SearchResult, MATE, MAX_THREADS, START,
    WHITE,
};
use std::{
    env,
    io::{self, BufRead, Write},
    process::ExitCode,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

const MAX_DEPTH: u8 = 64;
const BENCH: [&str; 3] = [
    START,
    "r3k2r/p4ppp/8/3p4/3P4/8/P4PPP/R3K2R w KQkq - 0 16",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
];

type Game = (Position, Vec<u64>);

fn startpos() -> Game {
    (Position::from_fen(START).expect("built-in start"), vec![])
}

/// Build the whole replacement off to the side: a bad last move must not
/// change either the previous board or its repetition history.
fn parse_position(args: &[&str]) -> Result<Game, String> {
    let (mut p, rest) = match args {
        ["startpos", rest @ ..] => (startpos().0, rest),
        ["fen", board, side, castle, ep, half, full, rest @ ..] => {
            let fen = [*board, *side, *castle, *ep, *half, *full].join(" ");
            (Position::from_fen(&fen).map_err(|e| e.to_string())?, rest)
        }
        _ => return Err("expected startpos or a six-field FEN".into()),
    };
    let moves = match rest {
        [] => &[][..],
        ["moves", moves @ ..] => moves,
        _ => return Err("expected moves after position".into()),
    };
    // Once 100 reversible halfmoves have passed the rule-50 draw applies.
    // Replay every move, but never store or clone an unbounded key history.
    let skip = moves.len().saturating_sub(100);
    let mut history = Vec::with_capacity(moves.len() - skip);
    for (i, &text) in moves.iter().enumerate() {
        let previous = p.key();
        if !p.apply_uci(text) {
            return Err(format!("illegal move {text}"));
        }
        if i >= skip {
            history.push(previous);
        }
    }
    Ok((p, history))
}

fn unsigned(value: &str) -> Result<u64, &'static str> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err("expected a nonnegative integer");
    }
    value.parse().map_err(|_| "integer out of range")
}

fn depth(value: u64) -> Result<u8, &'static str> {
    if (1..=u64::from(MAX_DEPTH)).contains(&value) {
        Ok(value as u8)
    } else {
        Err("depth must be 1..64")
    }
}

fn bench_depth(args: &[&str]) -> Result<u8, &'static str> {
    match args {
        [] => Ok(4),
        [d] => depth(unsigned(d)?),
        _ => Err("usage: bench [depth]"),
    }
}

// Reserve a little time for delivery and the next move. Never spend an
// increment before receiving it, i.e. don't exceed the remaining clock.
fn clock_budget(remaining: u64, increment: u64, moves: u64) -> u64 {
    let available = remaining - (remaining / 10).min(50);
    (available / moves)
        .saturating_add(increment / 2)
        .max(1)
        .min(available)
}

fn parse_go(
    args: &[&str],
    side: u8,
    quiescence: bool,
    allow_zero_nodes: bool,
) -> Result<(Limits, bool), &'static str> {
    let mut args = args.iter().copied();
    let (mut d, mut nodes, mut movetime, mut mtg) = (None, None, None, None);
    let (mut clocks, mut increments) = ([None; 2], [None; 2]);
    let mut infinite = false;
    while let Some(k) = args.next() {
        if k == "infinite" {
            infinite = true;
            continue;
        }
        let value = unsigned(
            args.next()
                .ok_or("missing go value or unsupported go option")?,
        )?;
        match k {
            "depth" => d = Some(depth(value)?),
            "nodes" if value > 0 || allow_zero_nodes => nodes = Some(value),
            "movetime" => movetime = Some(value),
            "wtime" => clocks[0] = Some(value),
            "btime" => clocks[1] = Some(value),
            "winc" => increments[0] = Some(value),
            "binc" => increments[1] = Some(value),
            "movestogo" if value > 0 => mtg = Some(value),
            "nodes" | "movestogo" => return Err("nodes and movestogo must be positive"),
            _ => return Err("unsupported go option"),
        }
    }
    let has_clock = clocks.iter().chain(&increments).any(Option::is_some) || mtg.is_some();
    let budget = if let Some(ms) = movetime {
        Some(ms)
    } else if has_clock {
        let us = usize::from(side != WHITE);
        Some(clock_budget(
            clocks[us].ok_or("missing clock for the side to move")?,
            increments[us].unwrap_or(0),
            mtg.unwrap_or(30),
        ))
    } else {
        None
    };
    let bounded = d.is_some() || nodes.is_some() || budget.is_some();
    if infinite && bounded {
        return Err("infinite cannot be combined with finite limits");
    }
    let deadline = budget
        .map(|ms| {
            Instant::now()
                .checked_add(Duration::from_millis(ms))
                .ok_or("deadline out of range")
        })
        .transpose()?;
    Ok((
        Limits {
            depth: d.unwrap_or(MAX_DEPTH),
            nodes,
            deadline,
            quiescence,
        },
        !bounded,
    ))
}

fn nps(nodes: u64, elapsed: Duration) -> u128 {
    u128::from(nodes) * 1_000_000_000 / elapsed.as_nanos().max(1)
}

fn publish(result: SearchResult, elapsed: Duration) {
    // A legal fallback without a completed iteration is not an evaluation;
    // avoid reporting its neutral placeholder as a centipawn prediction.
    let score = if result.depth == 0 && result.best_move.is_some() {
        String::new()
    } else if result.score.abs() >= MATE - 256 {
        let plies = MATE - result.score.abs();
        format!(" score mate {}", (plies + 1) / 2 * result.score.signum())
    } else {
        format!(" score cp {}", result.score)
    };
    let best = result
        .best_move
        .map_or_else(|| "0000".into(), |m| m.to_string());
    // One stdout lock for both records so readyok cannot split the final report.
    let mut out = io::stdout().lock();
    let _ = writeln!(
        out,
        "info depth {}{score} nodes {} time {} nps {}",
        result.depth,
        result.nodes,
        elapsed.as_millis(),
        nps(result.nodes, elapsed)
    );
    let _ = writeln!(out, "bestmove {best}");
    let _ = out.flush();
}

struct Worker {
    stop: Arc<AtomicBool>,
    handle: thread::JoinHandle<()>,
}

impl Worker {
    fn spawn(f: impl FnOnce(&AtomicBool) + Send + 'static) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let token = Arc::clone(&stop);
        // Each recursive frame owns its fixed-capacity legal move/ordering buffers.
        let handle = thread::Builder::new()
            .name("meepo-search".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || f(&token))
            .expect("create search worker");
        Self { stop, handle }
    }
}

fn finish(active: &mut Option<Worker>) {
    if let Some(w) = active.take() {
        w.stop.store(true, Ordering::Release);
        w.handle.thread().unpark();
        // No replacement may print or run until the previous worker is joined.
        w.handle.join().expect("search worker panicked");
    }
}

#[derive(Clone, Copy)]
struct Options {
    features: SearchFeatures,
    stage3: bool,
    nnue: bool,
    tt: bool,
    order: bool,
    hash_mb: usize,
    threads: usize,
    smp: bool,
}
impl Options {
    fn feature(&mut self, name: &str) -> Option<&mut bool> {
        if name.eq_ignore_ascii_case("PVS") {
            Some(&mut self.features.pvs)
        } else if name.eq_ignore_ascii_case("CheckExtension") {
            Some(&mut self.features.check_extension)
        } else if name.eq_ignore_ascii_case("NullMove") {
            Some(&mut self.features.null_move)
        } else if name.eq_ignore_ascii_case("LMR") {
            Some(&mut self.features.lmr)
        } else {
            None
        }
    }
    fn new(stage: u8) -> Self {
        let stage3 = stage >= 3;
        Self {
            features: SearchFeatures {
                pvs: stage >= 4,
                check_extension: stage >= 4,
                null_move: stage >= 4,
                lmr: stage >= 4,
            },
            stage3,
            nnue: stage == 5,
            smp: stage >= 6,
            threads: 1,
            tt: stage3,
            order: stage3,
            hash_mb: if stage3 { 16 } else { 0 },
        }
    }
}

#[derive(Clone, Copy)]
enum BenchLimit {
    Depth(u8),
    Millis(u64),
}

fn threads(value: &str) -> Result<usize, &'static str> {
    let n = unsigned(value)?;
    if n == 0 || n > MAX_THREADS as u64 {
        return Err("thread count outside supported range");
    }
    Ok(n as usize)
}

fn run_bench(
    limit: BenchLimit,
    quiescence: bool,
    stop: &AtomicBool,
    options: Options,
) -> Result<(), String> {
    let mut memory = SearchMemory::new(if options.tt { options.hash_mb } else { 0 });
    bench_using(&mut memory, limit, quiescence, stop, options)
}

fn bench_using(
    memory: &mut SearchMemory,
    limit: BenchLimit,
    quiescence: bool,
    stop: &AtomicBool,
    options: Options,
) -> Result<(), String> {
    if options.smp {
        memory.set_threads(options.threads);
    }
    memory.set_features(options.features);
    let now = Instant::now();
    let mut nodes = 0u64;
    let mut depths = [0; BENCH.len()];
    for (i, fen) in BENCH.iter().enumerate() {
        let mut p = Position::from_fen(fen).expect("built-in bench FEN");
        p.set_nnue(options.nnue);
        let (depth, deadline) = match limit {
            BenchLimit::Depth(d) => (d, None),
            BenchLimit::Millis(ms) => (
                MAX_DEPTH,
                Some(
                    Instant::now()
                        .checked_add(Duration::from_millis(ms))
                        .ok_or("bench deadline out of range")?,
                ),
            ),
        };
        let result = memory.search(
            &mut p,
            &[],
            Limits {
                depth,
                nodes: None,
                deadline,
                quiescence,
            },
            stop,
            options.tt,
            options.order,
        );
        if stop.load(Ordering::Acquire) {
            return Err("bench interrupted".into());
        }
        if matches!(limit, BenchLimit::Depth(d) if d != result.depth) {
            return Err(format!(
                "bench incomplete: requested depth {depth}, reached {} for {fen}",
                result.depth
            ));
        }
        depths[i] = result.depth;
        nodes = nodes.saturating_add(result.nodes);
    }
    let elapsed = now.elapsed();
    let mode = match limit {
        BenchLimit::Depth(d) => format!("depth={d}"),
        BenchLimit::Millis(ms) => format!(
            "movetime_ms_per_position={ms} depths={},{},{}",
            depths[0], depths[1], depths[2]
        ),
    };
    println!("info string bench positions={} {mode} quiescence={quiescence} nodes={nodes} time_ms={} nps={} requested_threads={} threads={} hash_mib={} eval={}",
        BENCH.len(), elapsed.as_millis(), nps(nodes, elapsed), options.threads, memory.threads(), if options.tt {options.hash_mb} else {0},
        if options.nnue {"nnue"} else {"classical"});
    Ok(())
}

// Describe options from the same defaults used to construct this instance.
fn identify(stage: u8, defaults: Options) {
    println!("id name Meepo Independent Stage {stage}\nid author Meepo contributors");
    if stage >= 6 {
        println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
    }
    println!("option name Quiescence type check default true");
    if stage >= 3 {
        println!(
            "option name Hash type spin default {} min 1 max 256",
            defaults.hash_mb
        );
        println!("option name UseTT type check default true\noption name MoveOrdering type check default true");
    }
    if stage >= 4 {
        for name in ["PVS", "CheckExtension", "NullMove", "LMR"] {
            println!("option name {name} type check default true");
        }
    }
    if stage >= 5 {
        println!("option name UseNNUE type check default {}", defaults.nnue);
    }
    if stage >= 3 {
        println!("option name Clear Hash type button");
    }
    println!("uciok");
}

fn run_uci(stage: u8) -> io::Result<()> {
    let stage3 = stage >= 3;
    let mut options = Options::new(stage);
    let mut memory = Arc::new(Mutex::new(SearchMemory::new(options.hash_mb)));
    let (mut game, mut active, mut qs) = (startpos(), None, true);
    for line in io::stdin().lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(e) => {
                finish(&mut active);
                return Err(e);
            }
        };
        let tokens = line.split_ascii_whitespace().collect::<Vec<_>>();
        let Some((&cmd, args)) = tokens.split_first() else {
            continue;
        };
        match cmd {
            "uci" => identify(stage, Options::new(stage)),
            "isready" => println!("readyok"),
            "stop" => finish(&mut active),
            "quit" => break,
            "ucinewgame" => {
                finish(&mut active);
                game = startpos();
                memory.lock().unwrap().clear();
            }
            "setoption" => match args {
                ["name", name, "value", val]
                    if options.smp && name.eq_ignore_ascii_case("Threads") =>
                {
                    match threads(val) {
                        Ok(n) => {
                            finish(&mut active);
                            memory.lock().unwrap().set_threads(n);
                            options.threads = n;
                        }
                        Err(_) => println!("info string error: Threads expects 1..{MAX_THREADS}"),
                    }
                }
                ["name", name, "value", val]
                    if stage >= 5 && name.eq_ignore_ascii_case("UseNNUE") =>
                {
                    match val.parse::<bool>() {
                        Ok(v) => {
                            finish(&mut active);
                            options.nnue = v;
                        }
                        Err(_) => println!("info string error: UseNNUE expects true or false"),
                    }
                }
                ["name", name, "value", val] if stage >= 4 && options.feature(name).is_some() => {
                    match val.parse::<bool>() {
                        Ok(enabled) => {
                            if options.smp {
                                finish(&mut active);
                            }
                            *options.feature(name).expect("checked option") = enabled;
                        }
                        Err(_) => println!("info string error: {name} expects true or false"),
                    }
                }
                ["name", name, "value", val] if stage3 && name.eq_ignore_ascii_case("Hash") => {
                    match unsigned(val) {
                        Ok(size @ 1..=256) => {
                            finish(&mut active);
                            options.hash_mb = size as usize;
                            let mut next = SearchMemory::new(options.hash_mb);
                            if options.smp {
                                next.set_threads(options.threads);
                            }
                            memory = Arc::new(Mutex::new(next));
                        }
                        _ => println!("info string error: Hash expects 1..256 MiB"),
                    }
                }
                ["name", "Clear", "Hash"] if stage3 => {
                    finish(&mut active);
                    memory.lock().unwrap().clear();
                }
                ["name", name, "value", val]
                    if stage3
                        && (name.eq_ignore_ascii_case("UseTT")
                            || name.eq_ignore_ascii_case("MoveOrdering")) =>
                {
                    match *val {
                        "true" | "false" => {
                            if options.smp {
                                finish(&mut active);
                            }
                            let enabled = *val == "true";
                            if name.eq_ignore_ascii_case("UseTT") {
                                options.tt = enabled
                            } else {
                                options.order = enabled
                            }
                        }
                        _ => println!("info string error: {name} expects true or false"),
                    }
                }

                ["name", name, "value", val] if name.eq_ignore_ascii_case("Quiescence") => {
                    match *val {
                        "true" | "false" => {
                            if options.smp {
                                finish(&mut active);
                            }
                            qs = *val == "true";
                        }
                        _ => println!("info string error: Quiescence expects true or false"),
                    }
                }
                _ => println!("info string error: unsupported option"),
            },
            "position" => match parse_position(args) {
                Ok(g) => {
                    finish(&mut active);
                    game = g;
                }
                Err(e) => println!("info string error: position: {e}"),
            },
            "go" => match parse_go(args, game.0.side_to_move(), qs, options.smp) {
                Ok((limits, wait_for_stop)) => {
                    finish(&mut active);
                    let (mut p, history) = game.clone();
                    p.set_nnue(options.nnue);
                    let mem = Arc::clone(&memory);
                    active = Some(Worker::spawn(move |stop| {
                        let now = Instant::now();
                        let result = if options.stage3 {
                            let mut lock = mem.lock().unwrap();
                            lock.set_features(options.features);
                            lock.search(&mut p, &history, limits, stop, options.tt, options.order)
                        } else {
                            search(&mut p, &history, limits, stop)
                        };
                        let elapsed = now.elapsed();
                        // Even terminal positions and the depth safety ceiling must
                        // not emit bestmove unprompted in infinite analysis mode.
                        while wait_for_stop && !stop.load(Ordering::Acquire) {
                            thread::park();
                        }
                        publish(result, elapsed);
                    }));
                }
                Err(e) => println!("info string error: go: {e}"),
            },
            "bench" => match bench_depth(args) {
                Ok(d) => {
                    finish(&mut active);
                    let mem = Arc::clone(&memory);
                    active = Some(Worker::spawn(move |stop| {
                        let limit = BenchLimit::Depth(d);
                        let result = if options.smp {
                            // Keep one Hash allocation even for an interactive bench.
                            // Bench starts cold and leaves no test-position hints behind.
                            let mut state = mem.lock().unwrap();
                            state.clear();
                            let r = bench_using(&mut state, limit, qs, stop, options);
                            state.clear();
                            r
                        } else {
                            run_bench(limit, qs, stop, options)
                        };
                        if let Err(e) = result {
                            println!("info string {e}");
                        }
                    }));
                }
                Err(e) => println!("info string error: {e}"),
            },
            _ => {} // UCI clients may send extension commands.
        }
    }
    finish(&mut active);
    Ok(())
}

fn eval(fen: &str, nnue: bool) -> Result<(), String> {
    let mut p = Position::from_fen(fen).map_err(|e| e.to_string())?;
    p.set_nnue(nnue);
    println!("{}", meepo_board::evaluate(&p));
    Ok(())
}

pub fn entry(stage: u8) -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    let result = match args.as_slice() {
        [] => run_uci(stage).map_err(|e| e.to_string()),
        ["eval", fen] if stage >= 5 => eval(fen, Options::new(stage).nnue),
        ["eval", mode, fen] if stage >= 6 && matches!(*mode, "classical" | "nnue") => {
            eval(fen, *mode == "nnue")
        }
        ["evalbench", mode] if stage >= 5 && matches!(*mode, "classical" | "nnue") => {
            let mut ps = BENCH.map(|f| Position::from_fen(f).expect("bench FEN"));
            for p in &mut ps {
                p.set_nnue(*mode == "nnue");
            }
            let mut sum = 0i64;
            let start = Instant::now();
            let n = 1_000_000;
            for i in 0..n {
                sum += i64::from(std::hint::black_box(meepo_board::evaluate(
                    std::hint::black_box(&ps[i % ps.len()]),
                )));
            }
            println!(
                "mode={mode} calls={n} checksum={sum} elapsed_ns={}",
                start.elapsed().as_nanos()
            );
            Ok(())
        }
        ["bench", rest @ ..] if stage >= 4 => (|| {
            let first_option = rest
                .iter()
                .position(|s| s.contains('='))
                .unwrap_or(rest.len());
            let mut limit = BenchLimit::Depth(bench_depth(&rest[..first_option])?);
            let mut has_movetime = false;
            let mut options = Options::new(stage);
            let mut qs = true;
            for arg in &rest[first_option..] {
                let (key, val) = arg.split_once('=').ok_or("expected option=true|false")?;
                if stage >= 6 && key.eq_ignore_ascii_case("Threads") {
                    options.threads = threads(val)?;
                    continue;
                }
                if stage >= 6 && key.eq_ignore_ascii_case("Hash") {
                    let size = unsigned(val)?;
                    if !(1..=256).contains(&size) {
                        return Err("Hash expects 1..256 MiB".into());
                    }
                    options.hash_mb = size as usize;
                    continue;
                }
                if stage >= 6 && key.eq_ignore_ascii_case("movetime") {
                    if first_option != 0 || has_movetime {
                        return Err("choose one bench limit: depth or movetime".into());
                    }
                    limit = BenchLimit::Millis(unsigned(val)?);
                    has_movetime = true;
                    continue;
                }
                let enabled = val.parse::<bool>().map_err(|_| "expected true or false")?;
                if key.eq_ignore_ascii_case("Quiescence") {
                    qs = enabled;
                } else if stage >= 5 && key.eq_ignore_ascii_case("UseNNUE") {
                    options.nnue = enabled;
                } else if key.eq_ignore_ascii_case("UseTT") {
                    options.tt = enabled;
                } else if key.eq_ignore_ascii_case("MoveOrdering") {
                    options.order = enabled;
                } else {
                    *options.feature(key).ok_or("unknown Stage 4 bench option")? = enabled;
                }
            }
            run_bench(limit, qs, &AtomicBool::new(false), options)
        })(),
        ["bench", rest @ ..] => bench_depth(rest).map_err(str::to_owned).and_then(|d| {
            run_bench(
                BenchLimit::Depth(d),
                true,
                &AtomicBool::new(false),
                Options::new(stage),
            )
        }),
        _ => Err("usage: engine [bench [depth]]".into()),
    };
    if let Err(e) = result {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_last_100_predecessors_retained_with_root_excluded() {
        let mut args = vec!["startpos", "moves"];
        for _ in 0..27 {
            args.extend(["g1f3", "g8f6", "f3g1", "f6g8"]);
        }
        args.extend(["e2e4", "e7e5"]);
        let (result, actual) = parse_position(&args).unwrap();
        let (mut reference, mut all_keys) = startpos();
        for text in &args[2..] {
            all_keys.push(reference.key());
            assert!(reference.apply_uci(text));
        }
        assert_eq!(result, reference);
        assert_eq!(actual, &all_keys[all_keys.len() - 100..]);
        assert_ne!(actual.last(), Some(&result.key()));
    }

    #[test]
    fn safe_clock_math_uses_own_clock_and_explicit_movetime() {
        assert_eq!(clock_budget(0, u64::MAX, 1), 0);
        assert_eq!(clock_budget(20, u64::MAX, 1), 18);
        assert_eq!(clock_budget(1050, 100, 10), 150);
        assert_eq!(clock_budget(u64::MAX, u64::MAX, 1), u64::MAX - 50);
        assert!(parse_go(&["wtime", "0"], 1, true, false).is_err());
        let (white, wait) =
            parse_go(&["wtime", "0", "btime", "50000"], WHITE, true, false).unwrap();
        assert!(white.deadline.unwrap() <= Instant::now() && !wait);
        let (black, _) = parse_go(&["wtime", "0", "btime", "50000"], 1, true, false).unwrap();
        assert!(black.deadline.unwrap() > Instant::now() + Duration::from_millis(500));
        let (fixed, _) =
            parse_go(&["wtime", "0", "movetime", "50000"], WHITE, true, false).unwrap();
        assert!(fixed.deadline.unwrap() > Instant::now() + Duration::from_secs(1));
    }
}
