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
