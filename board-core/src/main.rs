use meepo_board::{Position, START};
use std::{
    env,
    io::{self, BufRead},
    process::ExitCode,
    time::Instant,
};

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let head = args
        .next()
        .ok_or("usage: meepo-perft <0..8> [quoted-FEN] | oracle")?;
    if head == "oracle" {
        if args.next().is_some() {
            return Err("oracle takes FEN records on standard input".into());
        }
        for line in io::stdin().lock().lines() {
            let mut p =
                Position::from_fen(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let legal = p.legal_moves();
            let moves = legal
                .as_slice()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            println!("{}\t{}", p.perft(2), moves);
        }
    } else {
        let d: u8 = head.parse().map_err(|_| "depth must be 0..8")?;
        if d > 8 {
            return Err("depth must be 0..8".into());
        }
        let fen = args.next().unwrap_or_else(|| START.to_string());
        if args.next().is_some() {
            return Err("quote the entire FEN as one argument".into());
        }
        let mut p = Position::from_fen(&fen).map_err(|e| e.to_string())?;
        let now = Instant::now();
        let count = p.perft(d);
        let t = now.elapsed().as_secs_f64();
        println!(
            "depth={d} nodes={count} elapsed={t:.6}s nps={:.0}",
            count as f64 / t.max(1e-9)
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
