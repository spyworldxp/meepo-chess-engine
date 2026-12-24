use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};
struct Engine {
    child: Child,
    input: ChildStdin,
    rx: Receiver<String>,
}
impl Engine {
    fn new() -> Self {
        let mut c = Command::new(env!("CARGO_BIN_EXE_meepo"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = c.stdin.take().unwrap();
        let out = c.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child: c,
            input,
            rx,
        }
    }
    fn send(&mut self, s: &str) {
        writeln!(self.input, "{s}").unwrap();
        self.input.flush().unwrap();
    }
    fn expect(&mut self, prefix: &str) -> String {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            let line = self
                .rx
                .recv_timeout(until.saturating_duration_since(Instant::now()))
                .expect("engine response timeout");
            if line.starts_with(prefix) {
                return line;
            }
        }
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
#[test]
fn ready_during_search_and_stop_returns_one_bestmove() {
    let mut e = Engine::new();
    e.send("uci");
    e.expect("uciok");
    e.send("setoption name Hash value 2");
    e.send("ucinewgame");
    e.send("position startpos moves e2e4 e7e5");
    e.send("go infinite");
    e.expect("info depth 1 ");
    e.send("isready");
    e.expect("readyok");
    e.send("stop");
    let line = e.expect("bestmove ");
    let b = meepo_chess_engine::game::position("startpos moves e2e4 e7e5")
        .unwrap()
        .0;
    assert!(meepo_chess_engine::game::parse_move(&b, &line[9..]).is_ok());
    e.send("isready");
    assert_eq!(
        e.rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        "readyok"
    );
    e.send("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    e.send("go depth 3");
    assert_eq!(e.expect("bestmove "), "bestmove 0000");
    e.send("quit");
    assert!(e.child.wait().unwrap().success());
}
#[test]
fn budgets_malformed_position_and_reuse() {
    let mut e = Engine::new();
    e.send("position startpos");
    e.send("position startpos moves e2e9");
    e.expect("info string");
    for go in [
        "go nodes 1",
        "go movetime 30",
        "go wtime 100 btime 100 movestogo 10",
        "go depth 2",
    ] {
        e.send(go);
        let s = e.expect("bestmove ");
        assert!(
            meepo_chess_engine::game::parse_move(&cozy_chess::Board::default(), &s[9..]).is_ok()
        );
    }
    e.send("quit");
    assert!(e.child.wait().unwrap().success());
}

#[test]
fn terminal_client_plays_a_reply() {
    let mut c = Command::new(env!("CARGO_BIN_EXE_meepo"))
        .args(["play", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin
        .take()
        .unwrap()
        .write_all(b"bad\ne2e4\nquit\n")
        .unwrap();
    let out = c.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("invalid move: bad"));
    let m = text
        .split("Meepo: ")
        .nth(1)
        .unwrap()
        .lines()
        .next()
        .unwrap();
    let (b, _) = meepo_chess_engine::game::position("startpos moves e2e4").unwrap();
    assert!(meepo_chess_engine::game::parse_move(&b, m).is_ok());
}

#[test]
fn restricted_analysis_honors_legal_root_moves_and_multipv() {
    let mut e = Engine::new();
    e.send("uci");
    e.expect("uciok");
    e.send("setoption name MultiPV value 3");
    e.send("setoption name Root Trace value true");
    e.send("position startpos");
    e.send("go searchmoves e2e4 e2e4 d2d4 g1f3 depth 2");
    let mut roots = std::collections::HashSet::new();
    let mut values = Vec::new();
    for i in 1..=3 {
        let line = e.expect(&format!("info depth 2 multipv {i} score cp "));
        let fields: Vec<_> = line.split_whitespace().collect();
        values.push(fields[7].parse::<i32>().unwrap());
        let mv = fields[fields.iter().position(|s| *s == "pv").unwrap() + 1];
        assert!(["e2e4", "d2d4", "g1f3"].contains(&mv));
        roots.insert(mv.to_string());
    }
    assert_eq!(roots.len(), 3);
    assert!(values.windows(2).all(|w| w[0] >= w[1]));
    let mut covered = std::collections::HashSet::new();
    for _ in 0..3 {
        let s = e.expect("info string root depth 2 move ");
        let f: Vec<_> = s.split_whitespace().collect();
        covered.insert(f[6].to_string());
        assert!(s.contains("bound exact"));
        assert!(s.contains("searched_depth 2"));
    }
    assert_eq!(covered, roots);
    let best = e.expect("bestmove ");
    assert!(roots.contains(&best[9..]));
    e.send("setoption name MultiPV value 1");
    e.send("go depth 1 searchmoves e2e5");
    e.expect("info string illegal move");
    e.send("go depth 1 searchmoves");
    e.expect("info string searchmoves requires");
    e.send("go searchmoves d2d4 nodes 0");
    assert_eq!(e.expect("bestmove "), "bestmove d2d4");
    e.send("quit");
    assert!(e.child.wait().unwrap().success());
}

#[test]
fn ranked_and_review_keep_node_budget_and_stop() {
    let mut e = Engine::new();
    e.send("uci");
    e.expect("uciok");
    for policy in ["ranked", "review", "challenge"] {
        e.send(&format!("setoption name Root Policy value {policy}"));
        e.send("position startpos");
        e.send("go nodes 300");
        let line = e.expect("info depth 1 ");
        assert!(line.contains("multipv 1"));
        let n: u64 = line
            .split(" nodes ")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(n <= 300);
        let best = e.expect("bestmove ");
        assert!(
            meepo_chess_engine::game::parse_move(&cozy_chess::Board::default(), &best[9..]).is_ok()
        );
        e.send("go infinite");
        e.expect("info depth 1 ");
        e.send("stop");
        e.expect("bestmove ");
    }
    e.send("quit");
    assert!(e.child.wait().unwrap().success());
}

#[test]
fn classic_trace_does_not_switch_root_policy() {
    let mut e = Engine::new();
    e.send("uci");
    e.expect("uciok");
    e.send("position startpos");
    e.send("go nodes 2500");
    let untraced = e.expect("bestmove ");
    e.send("setoption name Clear Hash");
    e.send("setoption name Root Trace value true");
    e.send("go nodes 2500");
    let first = e.expect("info depth 1 ");
    assert!(!first.contains("multipv"));
    e.expect("info string root depth 1 move ");
    let traced = e.expect("bestmove ");
    assert_eq!(traced, untraced);
    e.send("quit");
    assert!(e.child.wait().unwrap().success());
}

#[test]
fn optional_refinements_are_legal_bounded_and_can_be_switched() {
    let mut e = Engine::new();
    e.send("uci");
    e.expect("uciok");
    e.send("setoption name Search Stats value true");
    for policy in ["singular", "adaptive", "correction", "classic"] {
        e.send(&format!("setoption name Search Refinement value {policy}"));
        e.send("setoption name Hash value 4");
        e.send("position startpos moves e2e4 e7e5");
        e.send("go nodes 8000");
        e.expect("info string refinements ");
        let s = e.expect("bestmove ");
        let b = meepo_chess_engine::game::position("startpos moves e2e4 e7e5")
            .unwrap()
            .0;
        assert!(meepo_chess_engine::game::parse_move(&b, &s[9..]).is_ok());
    }
    e.send("quit");
    assert!(e.child.wait().unwrap().success());
}
