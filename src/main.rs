mod play;
use cozy_chess::{Board, Move};
use meepo_chess_engine::{
    game,
    refinement::Refinement,
    root::{RootOptions, RootPolicy},
    search::{search, search_with_root, uci_score, Limits, ResultLine, Table},
};
use std::{
    io::{self, BufRead, Write},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

fn say(line: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}
fn format_pv(b: &Board, moves: &[Move]) -> String {
    let mut b = b.clone();
    moves
        .iter()
        .map(|&m| {
            let s = game::coordinate(&b, m);
            b.play_unchecked(m);
            s
        })
        .collect::<Vec<_>>()
        .join(" ")
}
fn pv_string(b: &Board, result: &ResultLine) -> String {
    format_pv(b, &result.pv)
}
fn go_keyword(s: &str) -> bool {
    matches!(
        s,
        "infinite"
            | "depth"
            | "nodes"
            | "movetime"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "searchmoves"
    )
}
fn go_limits(
    s: &str,
    b: &Board,
    overhead: u64,
) -> Result<(Limits, bool, Option<Vec<Move>>), String> {
    let mut l = Limits::default();
    let mut infinite = false;
    let mut time = None;
    let mut clocks = [None; 2];
    let mut inc = [0; 2];
    let mut to_go = 28;
    let mut it = s.split_whitespace().peekable();
    let mut restricted = None;
    while let Some(k) = it.next() {
        if k == "infinite" {
            infinite = true;
            continue;
        }
        if k == "searchmoves" {
            if restricted.is_some() {
                return Err("duplicate searchmoves".into());
            }
            let mut selected = Vec::new();
            while it.peek().is_some_and(|x| !go_keyword(x)) {
                let m = game::parse_move(b, it.next().unwrap())?;
                if !selected.contains(&m) {
                    selected.push(m);
                }
            }
            if selected.is_empty() {
                return Err("searchmoves requires at least one legal move".into());
            }
            restricted = Some(selected);
            continue;
        }
        let n = it
            .next()
            .ok_or_else(|| format!("missing value for {k}"))?
            .parse::<u64>()
            .map_err(|_| format!("invalid value for {k}"))?;
        match k {
            "depth" => l.depth = n.clamp(1, 96) as u8,
            "nodes" => l.nodes = n,
            "movetime" => time = Some(n),
            "wtime" => clocks[0] = Some(n),
            "btime" => clocks[1] = Some(n),
            "winc" => inc[0] = n,
            "binc" => inc[1] = n,
            "movestogo" => to_go = n.clamp(1, 1000),
            _ => return Err(format!("unsupported go parameter: {k}")),
        }
    }
    let side = b.side_to_move() as usize;
    if !infinite {
        let budget = time
            .map(|n| n.saturating_sub(overhead.min(n / 10)))
            .or_else(|| {
                clocks[side].map(|ms: u64| {
                    let left = ms.saturating_sub(overhead);
                    (left / to_go)
                        .saturating_add(inc[side].saturating_mul(3) / 4)
                        .min(left / 2)
                })
            });
        l.time = budget.map(|n| Duration::from_millis(n.max(1)));
    }
    Ok((l, infinite, restricted))
}
struct Job {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}
fn join(job: &mut Option<Job>) {
    if let Some(j) = job.take() {
        j.stop.store(true, Ordering::Relaxed);
        let _ = j.thread.join();
    }
}
fn uci() {
    let (mut board, mut hist) = game::position("startpos").unwrap();
    let mut table = Arc::new(Mutex::new(Table::new(16)));
    let mut job = None;
    let mut overhead = 20u64;
    let mut multi = 1usize;
    let mut root_policy = RootPolicy::Classic;
    let mut trace = false;
    let mut refinement = Refinement::Classic;
    let mut search_stats = false;
    for line in io::stdin().lock().lines().map_while(Result::ok) {
        let txt = line.trim();
        let (cmd, tail) = txt.split_once(char::is_whitespace).unwrap_or((txt, ""));
        let tail = tail.trim();
        match cmd {
            "uci" => {
                let evaluation = if cfg!(feature = "nnue") {
                    "Meepo research NNUE"
                } else if cfg!(feature = "fitted") {
                    "fitted"
                } else if cfg!(feature = "pretrained") {
                    "Akimbo v1.0.0 eval"
                } else {
                    "classical"
                };
                say(&format!(
                    "id name Meepo {} ({evaluation})",
                    env!("CARGO_PKG_VERSION")
                ));
                say("id author Meepo Chess Engine contributors");
                say("option name Hash type spin default 16 min 1 max 256");
                say("option name Move Overhead type spin default 20 min 0 max 5000");
                say("option name Clear Hash type button");
                say("option name MultiPV type spin default 1 min 1 max 16");
                say("option name Root Policy type combo default classic var classic var ranked var review var challenge");
                say("option name Root Trace type check default false");
                say("option name Search Refinement type combo default classic var classic var singular var adaptive var correction");
                say("option name Search Stats type check default false");
                say("uciok");
            }
            "isready" => say("readyok"),
            "ucinewgame" => {
                join(&mut job);
                table.lock().unwrap().clear();
                (board, hist) = game::position("startpos").unwrap();
            }
            "setoption" => {
                join(&mut job);
                let (name, value) = tail
                    .strip_prefix("name ")
                    .unwrap_or(tail)
                    .split_once(" value ")
                    .unwrap_or((tail.strip_prefix("name ").unwrap_or(tail), ""));
                match name.to_ascii_lowercase().as_str() {
                    "hash" => {
                        if let Ok(n) = value.parse() {
                            let mut fresh = Table::new(n);
                            fresh.set_refinement(refinement);
                            table = Arc::new(Mutex::new(fresh));
                        } else {
                            say("info string invalid Hash value");
                        }
                    }
                    "multipv" => {
                        if let Ok(n) = value.parse::<usize>() {
                            multi = n.clamp(1, 16)
                        } else {
                            say("info string invalid MultiPV value")
                        }
                    }
                    "root policy" => {
                        if let Some(policy) = RootPolicy::parse(value) {
                            root_policy = policy
                        } else {
                            say("info string invalid Root Policy value")
                        }
                    }
                    "root trace" => match value {
                        "true" => trace = true,
                        "false" => trace = false,
                        _ => say("info string invalid Root Trace value"),
                    },
                    "search refinement" => {
                        if let Some(mode) = Refinement::parse(value) {
                            refinement = mode;
                            table.lock().unwrap().set_refinement(mode);
                        } else {
                            say("info string invalid Search Refinement value")
                        }
                    }
                    "search stats" => match value {
                        "true" => search_stats = true,
                        "false" => search_stats = false,
                        _ => say("info string invalid Search Stats value"),
                    },
                    "clear hash" => table.lock().unwrap().clear(),
                    "move overhead" => {
                        if let Ok(n) = value.parse::<u64>() {
                            overhead = n.min(5000)
                        } else {
                            say("info string invalid Move Overhead value")
                        }
                    }
                    _ => say("info string unknown option"),
                }
            }
            "position" => {
                join(&mut job);
                match game::position(tail) {
                    Ok(pair) => (board, hist) = pair,
                    Err(e) => say(&format!("info string {e}")),
                }
            }
            "go" => {
                join(&mut job);
                match go_limits(tail, &board, overhead) {
                    Err(e) => say(&format!("info string {e}")),
                    Ok((limits, infinite, restrict)) => {
                        let root = RootOptions {
                            policy: root_policy,
                            restrict,
                            multipv: multi,
                            trace,
                        };
                        let (b, h, t) = (board.clone(), hist.clone(), table.clone());
                        let stop = Arc::new(AtomicBool::new(false));
                        let signal = stop.clone();
                        let thread = thread::spawn(move || {
                            let r = search_with_root(
                                &b,
                                h,
                                &mut t.lock().unwrap(),
                                limits,
                                &root,
                                signal.clone(),
                                |r| {
                                    let ms = r.elapsed.as_millis() as u64;
                                    let nps = r.nodes.saturating_mul(1000) / ms.max(1);
                                    if r.lines.is_empty() {
                                        say(&format!(
                                            "info depth {} score {} nodes {} time {} nps {} pv {}",
                                            r.depth,
                                            uci_score(r.score),
                                            r.nodes,
                                            ms,
                                            nps,
                                            pv_string(&b, r)
                                        ));
                                    } else {
                                        for (i, line) in r.lines.iter().enumerate() {
                                            say(&format!("info depth {} multipv {} score {} nodes {} time {} nps {} pv {}",r.depth,i+1,uci_score(line.score),r.nodes,ms,nps,format_pv(&b,&line.pv)));
                                        }
                                    }
                                    if root.trace {
                                        for c in &r.coverage {
                                            say(&format!("info string root depth {} move {} score {} bound {} searched_depth {} nodes {} probes {}",r.depth,game::coordinate(&b,c.mv),c.score,c.bound.label(),c.depth,c.nodes,c.probes));
                                        }
                                    }
                                },
                            );
                            if search_stats {
                                say(&format!(
                                    "info string refinements {:?}",
                                    t.lock().unwrap().refinement_stats()
                                ));
                            }
                            while infinite && !signal.load(Ordering::Relaxed) {
                                thread::sleep(Duration::from_millis(2));
                            }
                            say(&format!(
                                "bestmove {}",
                                r.pv.first()
                                    .map_or_else(|| "0000".into(), |&m| game::coordinate(&b, m))
                            ));
                        });
                        job = Some(Job { stop, thread });
                    }
                }
            }
            "stop" => join(&mut job),
            "quit" => break,
            "" => {}
            _ => say(&format!("info string unsupported command: {cmd}")),
        }
    }
    join(&mut job);
}
const BENCH: &[&str] = &[
    "startpos",
    "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "fen r4rk1/1pp1qppp/p1np1n2/8/2B1P1b1/2N2N2/PPP2PPP/R2QR1K1 w - - 0 14",
];
fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("uci") => uci(),
        #[cfg(feature = "nnue")]
        Some("nnue-score") => {
            use meepo_chess_engine::nnue::Accumulator;
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                println!(
                    "{}",
                    Accumulator::from_board(&b).white_score(b.side_to_move())
                );
            }
        }
        #[cfg(feature = "nnue")]
        Some("nnue-bench") => {
            use meepo_chess_engine::nnue::Accumulator;
            use std::hint::black_box;
            let steps = args
                .get(1)
                .map_or(Ok(10000), |s| s.parse::<usize>())
                .map_err(|_| "invalid steps")?;
            if !(100..=100000).contains(&steps) {
                return Err("nnue-bench supports 100..100000 transitions".into());
            }
            let mut rng = 8412u64;
            let mut samples = Vec::with_capacity(steps);
            let mut b = Board::default();
            for i in 0..steps {
                let mut moves = game::legal_moves(&b);
                if moves.is_empty() || i % 80 == 0 {
                    b = Board::default();
                    moves = game::legal_moves(&b);
                }
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let m = moves[((rng >> 32) as usize) % moves.len()];
                let next = game::after(&b, m);
                samples.push((b.clone(), next.clone(), m, Accumulator::from_board(&b)));
                b = next;
            }
            let clock = Instant::now();
            let mut full = 0i64;
            for (_, n, _, _) in &samples {
                full += i64::from(black_box(Accumulator::from_board(black_box(n)).score(n)));
            }
            let full_ns = clock.elapsed().as_nanos();
            let clock = Instant::now();
            let mut delta = 0i64;
            for (b, n, m, a) in &samples {
                delta += i64::from(black_box(black_box(a).after_move(b, n, *m).score(n)));
            }
            let delta_ns = clock.elapsed().as_nanos();
            if full != delta {
                return Err("incremental checksum mismatch".into());
            }
            println!("transitions {steps} refresh_ns_per {:.1} incremental_ns_per {:.1} speedup {:.2} checksum {full}",full_ns as f64/steps as f64,delta_ns as f64/steps as f64,full_ns as f64/delta_ns as f64);
        }
        #[cfg(feature = "pretrained")]
        Some("pretrained-score") => {
            let mut cache = meepo_chess_engine::pretrained::Cache::default();
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                println!("{}", cache.score(&b));
            }
        }
        Some("features") => {
            use meepo_chess_engine::{eval, tuned};
            let (mg, eg) = tuned::prior();
            let prior = mg
                .into_iter()
                .chain(eg)
                .map(|w| w.to_string())
                .collect::<Vec<_>>()
                .join(",");
            println!("prior\t{prior}");
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let mut f = [0i32; tuned::FEATURE_COUNT];
                let phase = tuned::visit(&b, |i, n| f[i] += n);
                let white = if b.side_to_move() == cozy_chess::Color::White {
                    1
                } else {
                    -1
                };
                let static_cp = eval::evaluate_classical(&b) * white;
                let feature = f
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0)
                    .map(|(i, v)| format!("{i}:{v}"))
                    .collect::<Vec<_>>()
                    .join(",");
                println!("{phase}\t{static_cp}\t{feature}");
            }
        }
        Some("play") => {
            let depth = args
                .get(1)
                .map_or(Ok(5), |s| s.parse::<u8>())
                .map_err(|_| "invalid depth")?;
            play::run(depth)?;
        }
        Some("perft") => {
            let d = args
                .get(1)
                .ok_or("usage: meepo perft DEPTH [six FEN fields]")?
                .parse::<u8>()
                .map_err(|_| "invalid depth")?;
            if d > 8 {
                return Err("perft supports depths 0..8".into());
            }
            let b = if args.len() > 2 {
                game::position(&format!("fen {}", args[2..].join(" ")))?.0
            } else {
                Board::default()
            };
            let t = Instant::now();
            let nodes = game::perft(&b, d);
            println!(
                "perft depth {d} nodes {nodes} time {:.3}s",
                t.elapsed().as_secs_f64()
            );
        }
        Some("bench") => {
            let d = args
                .get(1)
                .map_or(Ok(5), |v| v.parse::<u8>())
                .map_err(|_| "invalid depth")?;
            if !(1..=16).contains(&d) {
                return Err("bench supports depths 1..16".into());
            }
            let mode = args
                .get(2)
                .map_or(Some(Refinement::Classic), |s| Refinement::parse(s))
                .ok_or("unknown refinement")?;
            let clock = Instant::now();
            let mut total = 0;
            for (idx, pos) in BENCH.iter().enumerate() {
                let (b, h) = game::position(pos)?;
                let mut table = Table::new(16);
                table.set_refinement(mode);
                let r = search(
                    &b,
                    h,
                    &mut table,
                    Limits {
                        depth: d,
                        ..Default::default()
                    },
                    Arc::new(AtomicBool::new(false)),
                    |_| {},
                );
                println!(
                    "position {} depth {} score {} nodes {} pv {}",
                    idx + 1,
                    r.depth,
                    uci_score(r.score),
                    r.nodes,
                    pv_string(&b, &r)
                );
                if args.get(2).is_some() {
                    println!("refinements {:?}", table.refinement_stats());
                }
                total += r.nodes;
            }
            let s = clock.elapsed().as_secs_f64();
            println!(
                "bench nodes {total} elapsed {s:.3}s nps {:.0}",
                total as f64 / s
            );
        }
        _ => {
            return Err(
                "usage: meepo [uci | play [DEPTH] | perft DEPTH [FEN] | bench [DEPTH]]".into(),
            )
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
