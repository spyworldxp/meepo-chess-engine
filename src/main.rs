mod play;
use cozy_chess::Board;
use meepo_chess_engine::{
    game,
    search::{search, uci_score, Limits, ResultLine, Table},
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
fn pv_string(b: &Board, result: &ResultLine) -> String {
    let mut b = b.clone();
    result
        .pv
        .iter()
        .map(|&m| {
            let s = game::coordinate(&b, m);
            b.play_unchecked(m);
            s
        })
        .collect::<Vec<_>>()
        .join(" ")
}
fn go_limits(s: &str, b: &Board, overhead: u64) -> Result<(Limits, bool), String> {
    let mut l = Limits::default();
    let mut infinite = false;
    let mut time = None;
    let mut clocks = [None; 2];
    let mut inc = [0; 2];
    let mut to_go = 28;
    let mut it = s.split_whitespace();
    while let Some(k) = it.next() {
        if k == "infinite" {
            infinite = true;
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
    Ok((l, infinite))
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
    for line in io::stdin().lock().lines().map_while(Result::ok) {
        let txt = line.trim();
        let (cmd, tail) = txt.split_once(char::is_whitespace).unwrap_or((txt, ""));
        let tail = tail.trim();
        match cmd {
            "uci" => {
                let evaluation = if cfg!(feature = "gpu-hybrid") {
                    "Experimental fixed bounded anchor/independent blend"
                } else if cfg!(feature = "gpu-backbone") {
                    "Independent Meepo GPU-trained NNUE backbone"
                } else if cfg!(feature = "nnue") {
                    "Meepo research NNUE"
                } else if cfg!(feature = "fitted") {
                    "fitted"
                } else if cfg!(feature = "body-nnue") {
                    "Akimbo + Meepo incremental 128-wide interaction body"
                } else if cfg!(feature = "ranking-q4") {
                    "Akimbo + Meepo quarter-unit PV-leaf ranking head"
                } else if cfg!(feature = "ranking-head") {
                    "Akimbo + Meepo PV-leaf ranking head"
                } else if cfg!(feature = "teacher-head-uncapped") {
                    "Akimbo + Meepo unrestricted-calibration output head"
                } else if cfg!(feature = "teacher-head") {
                    "Akimbo + Meepo supervised output head"
                } else if cfg!(feature = "threat-conditioned") {
                    "Akimbo + Meepo conditioned threat residual"
                } else if cfg!(feature = "threat-residual") {
                    "Akimbo + Meepo threat residual"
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
                            table = Arc::new(Mutex::new(Table::new(n)));
                        } else {
                            say("info string invalid Hash value");
                        }
                    }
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
                    Ok((limits, infinite)) => {
                        let (b, h, t) = (board.clone(), hist.clone(), table.clone());
                        let stop = Arc::new(AtomicBool::new(false));
                        let signal = stop.clone();
                        let thread = thread::spawn(move || {
                            let r = search(
                                &b,
                                h,
                                &mut t.lock().unwrap(),
                                limits,
                                signal.clone(),
                                |r| {
                                    let ms = r.elapsed.as_millis() as u64;
                                    say(&format!(
                                        "info depth {} score {} nodes {} time {} nps {} pv {}",
                                        r.depth,
                                        uci_score(r.score),
                                        r.nodes,
                                        ms,
                                        r.nodes.saturating_mul(1000) / ms.max(1),
                                        pv_string(&b, r)
                                    ));
                                },
                            );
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
    #[cfg(feature = "gpu-backbone")]
    if matches!(
        args.first().map(String::as_str),
        None | Some("uci" | "play" | "bench" | "gpu-score" | "gpu-info" | "v17-active-score")
    ) {
        meepo_chess_engine::gpu_body::model_width()?;
    }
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
        #[cfg(feature = "threat-residual")]
        Some("threat-features") => {
            let mut cache = meepo_chess_engine::pretrained::Cache::default();
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let base = cache.base_score(&b);
                let f = meepo_chess_engine::threat::features(&b, base);
                let delta = meepo_chess_engine::threat::delta(&f);
                println!(
                    "{base} {delta} {}",
                    f.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        #[cfg(feature = "gpu-export")]
        Some("gpu-features") => {
            use meepo_chess_engine::{body_features as body, gpu_body};
            use std::io::Write;
            let mut out = std::io::BufWriter::new(io::stdout().lock());
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let mat = gpu_body::material(&b);
                let maps = body::maps(&b);
                let side = b.side_to_move();
                out.write_all(&mat.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                out.write_all(&(body::phase(&b) as u16).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                for c in [side, !side] {
                    let ids = body::ids(&b, &maps, c);
                    out.write_all(&(ids.len() as u16).to_le_bytes())
                        .map_err(|e| e.to_string())?;
                    for i in ids {
                        out.write_all(&i.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                }
            }
            out.flush().map_err(|e| e.to_string())?;
        }
        #[cfg(feature = "gpu-export")]
        Some("gpu-score") => {
            use meepo_chess_engine::gpu_body;
            gpu_body::model_width()?;
            let mut cache = gpu_body::Cache::default();
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let val = cache.score(&b);
                if val != gpu_body::full_score(&b) {
                    return Err(format!("Backbone cache/full mismatch: {fen}"));
                }
                println!("{val}");
            }
        }
        Some("v17-active-score") => {
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                println!("{}", meepo_chess_engine::eval::evaluate(&b));
            }
        }
        #[cfg(feature = "gpu-export")]
        Some("gpu-info") => {
            println!(
                "MGPU0001 width {}",
                meepo_chess_engine::gpu_body::model_width()?
            );
        }
        #[cfg(feature = "body-export")]
        Some("body-features") => {
            use meepo_chess_engine::body;
            use std::io::Write;
            let mut buf = std::io::BufWriter::new(io::stdout().lock());
            let mut anchor = meepo_chess_engine::pretrained::Cache::default();
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let base = anchor.base_score(&b);
                let z = body::maps(&b);
                let side = b.side_to_move();
                buf.write_all(&base.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                buf.write_all(&(body::phase(&b) as u16).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                for c in [side, !side] {
                    let ids = body::ids(&b, &z, c);
                    buf.write_all(&(ids.len() as u16).to_le_bytes())
                        .map_err(|e| e.to_string())?;
                    for i in ids {
                        buf.write_all(&i.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                }
            }
            buf.flush().map_err(|e| e.to_string())?;
        }
        #[cfg(feature = "body-export")]
        Some("body-bench") => {
            use meepo_chess_engine::body;
            use std::hint::black_box;
            let steps = args
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10000)
                .max(1);
            let mut b = Board::default();
            let mut rng = 741293u64;
            let mut anchor = meepo_chess_engine::pretrained::Cache::default();
            let mut items = Vec::with_capacity(steps);
            for i in 0..steps {
                let mut moves = game::legal_moves(&b);
                if moves.is_empty() || i % 101 == 100 {
                    b = Board::default();
                    moves = game::legal_moves(&b);
                }
                let base = anchor.base_score(&b).clamp(-1000, 1000);
                items.push((b.clone(), base));
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                b = game::after(&b, moves[((rng >> 32) as usize) % moves.len()]);
            }
            let mut c = body::Cache::default();
            let time = Instant::now();
            let mut incremental = 0i64;
            for (b, base) in &items {
                incremental += i64::from(black_box(c.correction(black_box(b), *base)));
            }
            let inc = time.elapsed().as_nanos();
            let time = Instant::now();
            let mut full = 0i64;
            for (b, base) in &items {
                full += i64::from(black_box(body::full_correction(black_box(b), *base)));
            }
            let plain = time.elapsed().as_nanos();
            if full != incremental {
                return Err("body benchmark checksum mismatch".into());
            }
            println!("positions {steps} incremental_ns {:.2} full_ns {:.2} speedup {:.2} checksum {full}",inc as f64/steps as f64,plain as f64/steps as f64,plain as f64/inc as f64);
        }
        #[cfg(feature = "body-export")]
        Some("body-score") => {
            use meepo_chess_engine::body;
            let mut anchor = meepo_chess_engine::pretrained::Cache::default();
            let mut cache = body::Cache::default();
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let base = anchor.base_score(&b);
                let delta = cache.correction(&b, base);
                let full = body::full_correction(&b, base);
                if delta != full {
                    return Err(format!("body cache mismatch at {fen}"));
                }
                println!("{base} {delta}");
            }
        }
        #[cfg(feature = "head-export")]
        Some("head-export") => {
            use std::io::Write;
            let mut buf = std::io::BufWriter::new(io::stdout().lock());
            let mut cache = meepo_chess_engine::pretrained::Cache::default();
            for line in io::stdin().lock().lines() {
                let fen = line.map_err(|e| e.to_string())?;
                let (b, _) = game::position(&format!("fen {fen}"))?;
                let (base, sum, offset, mat, x) = cache.export_head(&b);
                buf.write_all(&base.to_le_bytes())
                    .and_then(|_| buf.write_all(&sum.to_le_bytes()))
                    .and_then(|_| buf.write_all(&offset.to_le_bytes()))
                    .and_then(|_| buf.write_all(&mat.to_le_bytes()))
                    .and_then(|_| buf.write_all(&x))
                    .map_err(|e| e.to_string())?;
            }
            buf.flush().map_err(|e| e.to_string())?;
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
            let clock = Instant::now();
            let mut total = 0;
            for (idx, pos) in BENCH.iter().enumerate() {
                let (b, h) = game::position(pos)?;
                let r = search(
                    &b,
                    h,
                    &mut Table::new(16),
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
