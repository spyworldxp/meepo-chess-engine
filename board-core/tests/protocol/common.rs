// Protocol tests drive the actual executable over pipes, just like a chess GUI.
use meepo_board::{Position, START};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};


const MATED: &str = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1";
const WAIT: Duration = Duration::from_secs(8);

struct Gui {
    child: Child,
    input: ChildStdin,
    output: Receiver<String>,
}

impl Gui {
    fn new() -> Self {
        let mut child = Command::new(EXE)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("launch real UCI executable");
        let input = child.stdin.take().unwrap();
        let reader = BufReader::new(child.stdout.take().unwrap());
        let (tx, output) = mpsc::channel();
        thread::spawn(move || {
            for line in reader.lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            input,
            output,
        }
    }

    fn send(&mut self, commands: &str) {
        writeln!(self.input, "{commands}").unwrap();
        self.input.flush().unwrap();
    }

    fn until(&self, prefix: &str) -> Vec<String> {
        let timeout = Instant::now() + WAIT;
        let mut lines = Vec::new();
        loop {
            let line = self
                .output
                .recv_timeout(timeout.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|e| panic!("waiting for {prefix:?}: {e}; got {lines:?}"));
            let found = line.starts_with(prefix);
            lines.push(line);
            if found {
                return lines;
            }
        }
    }

    fn search(&mut self, args: &str) -> (String, String) {
        self.send(&format!("go {args}"));
        let output = self.until("bestmove ");
        assert_eq!(output.len(), 2, "{output:?}");
        assert!(output[0].starts_with("info depth "), "{output:?}");
        (output[0].clone(), output[1][9..].to_owned())
    }
}

impl Drop for Gui {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn number(line: &str, field: &str) -> u64 {
    let words = line.split_ascii_whitespace().collect::<Vec<_>>();
    words
        .windows(2)
        .find(|w| w[0] == field)
        .unwrap_or_else(|| panic!("missing {field} in {line}"))[1]
        .parse()
        .unwrap()
}

fn is_legal(fen: &str, mv: &str) -> bool {
    Position::from_fen(fen).unwrap().apply_uci(mv)
}

#[test]
fn handshake_infinite_isready_immediate_stop_and_replacement_order() {
    let mut gui = Gui::new();
    gui.send("uci");
    assert!(gui
        .until("uciok")
        .iter()
        .any(|s| s == "option name Quiescence type check default true"));
    gui.send("position startpos\ngo infinite\nisready");
    assert_eq!(gui.until("readyok"), ["readyok"]);
    gui.send("stop\nisready");
    let stopped = gui.until("readyok");
    assert_eq!(stopped.len(), 3, "{stopped:?}");
    assert!(is_legal(
        START,
        stopped[1].strip_prefix("bestmove ").unwrap()
    ));
    // A pre-start stop is not lost, even immediately after go.
    gui.send("go infinite\nstop\nstop\nisready");
    let stopped = gui.until("readyok");
    assert_eq!(stopped.len(), 3, "{stopped:?}");
    assert!(is_legal(
        START,
        stopped[1].strip_prefix("bestmove ").unwrap()
    ));
    // Superseding a job must complete it exactly once, before any reply from
    // the new position. Only the terminal position can have bestmove 0000.
    gui.send(&format!("go infinite\nposition fen {MATED}\ngo depth 2"));
    let first = gui.until("bestmove ");
    let second = gui.until("bestmove ");
    assert!(is_legal(
        START,
        first.last().unwrap().strip_prefix("bestmove ").unwrap()
    ));
    assert_eq!(second.last().unwrap(), "bestmove 0000");
    gui.send("stop\nisready");
    assert_eq!(gui.until("readyok"), ["readyok"]);
}

#[test]
fn terminal_unbounded_search_waits_for_stop_not_just_completion() {
    let mut gui = Gui::new();
    gui.send(&format!("position fen {MATED}"));
    for command in ["go infinite", "go"] {
        gui.send(&format!("{command}\nisready"));
        assert_eq!(gui.until("readyok"), ["readyok"]);
        assert_eq!(
            gui.output.recv_timeout(Duration::from_millis(80)),
            Err(RecvTimeoutError::Timeout)
        );
        gui.send("stop");
        let output = gui.until("bestmove ");
        assert!(output[0].contains("score mate 0 "), "{output:?}");
        assert_eq!(output[1], "bestmove 0000");
    }
}

#[test]
fn bad_position_is_atomic_and_bad_limit_does_not_start_search() {
    let mut gui = Gui::new();
    gui.send(&format!("position fen {MATED}"));
    for invalid in [
        "position startpos moves e2e4 e7e4",
        "position fen invalid",
        "position startpos e2e4",
        "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
    ] {
        gui.send(invalid);
        gui.until("info string error: position:");
        let (_, best) = gui.search("depth 1");
        assert_eq!(best, "0000");
    }
    for invalid in [
        "go depth 65",
        "go depth 0",
        "go nodes 0",
        "go movetime -2",
        "go nodes 18446744073709551616",
        "go movestogo 0",
        "go depth",
        "go infinite nodes 1",
        "go wtime 20",
    ] {
        // Stage 6 accepts an explicit zero-node budget as a safe no-search fallback.
        if invalid == "go nodes 0"
            && std::path::Path::new(EXE).file_stem() == Some(std::ffi::OsStr::new("meepo-stage6"))
        {
            continue;
        }
        gui.send(&format!("{invalid}\nisready"));
        let output = gui.until("readyok");
        assert_eq!(output.len(), 2, "{output:?}");
        assert!(
            output[0].starts_with("info string error: go:"),
            "{output:?}"
        );
    }
    gui.send("ucinewgame");
    assert!(is_legal(START, &gui.search("depth 1").1));
}

#[test]
fn completed_depth_and_warm_searches_are_reproducible_and_clocks_return_legal_moves() {
    let mut gui = Gui::new();
    gui.send("position startpos moves e2e4");
    let black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
    let (report, best) = gui.search("depth 2");
    assert_eq!(number(&report, "depth"), 2);
    assert!(number(&report, "nodes") > 0 && report.contains(" score cp "));
    assert!(is_legal(black_fen, &best));
    if STAGE3 { gui.send("setoption name Clear Hash"); }
    let (again, best_again) = gui.search("depth 2");
    assert_eq!(number(&report, "nodes"), number(&again, "nodes"));
    assert_eq!(best, best_again);
    if STAGE3 { gui.send("setoption name Clear Hash"); }
    let (node_report, node_best) = gui.search("nodes 2");
    assert!(number(&node_report, "nodes") <= 2);
    assert!(is_legal(black_fen, &node_best));
    assert_eq!(number(&node_report, "depth"), 0);
    assert!(!node_report.contains(" score "));
    for limit in [
        "movetime 0",
        "movetime 20",
        "wtime 600000 btime 0 winc 20000 binc 10 movestogo 1",
    ] {
        let (info, best) = gui.search(limit);
        assert!(is_legal(black_fen, &best), "{limit}: {info}, {best}");
    }
    // The options snapshot is used by subsequent interactive searches/bench.
    gui.send("setoption name Quiescence value false\nbench 1");
    let output = gui.until("info string bench positions=");
    assert!(output[0].contains("quiescence=false"), "{output:?}");
}

#[test]
fn fixed_suite_cli_bench_has_repeatable_nodes_and_explicit_nps() {
    let mut previous = None;
    for _ in 0..2 {
        let mut child = Command::new(EXE)
            .args(["bench", "2"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let until = Instant::now() + WAIT;
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= until {
                let _ = child.kill();
                let _ = child.wait();
                panic!("bench exceeded test time limit");
            }
            thread::sleep(Duration::from_millis(10));
        }
        let r = child.wait_with_output().unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let line = String::from_utf8(r.stdout).unwrap();
        assert!(
            line.contains("positions=3 depth=2 quiescence=true"),
            "{line}"
        );
        let fields = line.replace('=', " ");
        let nodes = number(&fields, "nodes");
        assert!(nodes > 0 && number(&fields, "nps") > 0);
        if let Some(last) = previous {
            assert_eq!(nodes, last);
        }
        previous = Some(nodes);
    }
}

#[test]
fn repetition_requires_two_prior_occurrences_and_survives_rejected_position() {
    let mut gui = Gui::new();
    let cycle = "g1f3 g8f6 f3g1 f6g8";
    gui.send(&format!("position startpos moves {cycle}"));
    assert_eq!(number(&gui.search("depth 1").0, "depth"), 1);
    gui.send(&format!("position startpos moves {cycle} {cycle}"));
    gui.send("position startpos moves e2e4 e2e3");
    gui.until("info string error: position:");
    let (info, mv) = gui.search("depth 1");
    assert_eq!(number(&info, "depth"), 0);
    assert!(
        !info.contains(" score ") && is_legal(START, &mv),
        "{info}: {mv}"
    );
}
