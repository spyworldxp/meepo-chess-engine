const EXE: &str = env!("CARGO_BIN_EXE_meepo-stage6");
const STAGE3: bool = true;
include!("protocol/common.rs");

#[test]
fn default_classical_advertised_thread_bounds_and_zero_budget() {
    let mut g = Gui::new();
    g.send("uci");
    let lines = g.until("uciok");
    assert!(lines.contains(&"id name Meepo Independent Stage 6".into()));
    assert!(lines.contains(&"option name Threads type spin default 1 min 1 max 16".into()));
    assert!(lines.contains(&"option name UseNNUE type check default false".into()));
    for bad in ["-1", "0", "17", "2.0", "18446744073709551616"] {
        g.send(&format!("setoption name Threads value {bad}\nisready"));
        let lines = g.until("readyok");
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("Threads expects 1..16"));
    }
    for threads in [1, 2, 4] {
        g.send(&format!(
            "setoption name Threads value {threads}\nposition startpos"
        ));
        for cap in [0, 1, 12, 100, 2048] {
            let (info, mv) = g.search(&format!("nodes {cap}"));
            assert!(is_legal(START, &mv), "{info} => {mv}");
            assert_eq!(number(&info, "nodes"), cap, "{info}");
            if cap == 0 {
                assert_eq!(number(&info, "depth"), 0);
                assert!(!info.contains(" score "));
            }
        }
    }
}

#[test]
fn active_workers_stop_once_before_every_valid_reconfiguration() {
    let mut g = Gui::new();
    g.send("setoption name Threads value 4\nposition startpos");
    for option in [
        "setoption name Threads value 2",
        "setoption name Hash value 1",
        "setoption name Clear Hash",
        "setoption name UseNNUE value true",
        "setoption name PVS value false",
        "setoption name LMR value false",
        "setoption name Quiescence value false",
        "setoption name UseTT value false",
        "setoption name MoveOrdering value false",
        "ucinewgame",
    ] {
        g.send("go infinite\nisready");
        assert_eq!(g.until("readyok"), ["readyok"]);
        g.send(&format!("{option}\nisready"));
        let lines = g.until("readyok");
        assert_eq!(lines.len(), 3, "{option}: {lines:?}");
        assert!(lines[0].starts_with("info depth "), "{lines:?}");
        assert!(is_legal(START, lines[1].strip_prefix("bestmove ").unwrap()));
    }
    let (info, mv) = g.search("depth 2");
    assert_eq!(number(&info, "depth"), 2);
    assert!(is_legal(START, &mv));
    g.send("stop\nisready");
    assert_eq!(g.until("readyok"), ["readyok"]);
}

#[test]
fn thread_count_persists_across_hash_resize_and_new_game_and_nnue_switch_works() {
    let mut g = Gui::new();
    g.send("setoption name Threads value 4\nsetoption name Hash value 2\nucinewgame\nbench 2");
    let output = g.until("info string bench positions=");
    assert!(
        output[0].contains("requested_threads=4 ")
            && output[0].ends_with(" hash_mib=2 eval=classical"),
        "{output:?}"
    );
    g.send("setoption name UseNNUE value true\nbench 2");
    assert!(g.until("info string bench positions=")[0].ends_with("eval=nnue"));
    for cmd in ["movetime 0", "wtime 0 btime 60000", "movetime 25"] {
        let (info, mv) = g.search(cmd);
        assert!(is_legal(START, &mv), "{info} => {mv}");
    }
}

#[test]
fn parallel_search_returns_root_draws_and_mate_without_illegal_fallback() {
    let mut g = Gui::new();
    g.send("setoption name Threads value 4\nsetoption name UseNNUE value true");
    let cycle = "g1f3 g8f6 f3g1 f6g8";
    g.send(&format!("position startpos moves {cycle} {cycle}"));
    let (info, mv) = g.search("depth 3");
    assert_eq!(number(&info, "nodes"), 0);
    assert!(is_legal(START, &mv));
    g.send(&format!("position fen {MATED}"));
    let (info, mv) = g.search("nodes 0");
    assert!(info.contains("score mate 0"));
    assert_eq!(mv, "0000");
    let mate1 = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1";
    g.send(&format!("position fen {mate1}"));
    let (info, mv) = g.search("depth 2");
    assert!(info.contains("score mate 1 "), "{info}");
    let mut p = Position::from_fen(mate1).unwrap();
    assert!(p.apply_uci(&mv));
    assert!(p.in_check(p.side_to_move()) && p.legal_moves().as_slice().is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn four_threads_run_simultaneously_and_stop_joins_all_before_readyok() {
    let mut g = Gui::new();
    let task_dir = format!("/proc/{}/task", g.child.id());
    let count = || std::fs::read_dir(&task_dir).unwrap().count();
    g.send("setoption name Threads value 4\nposition startpos\nisready");
    assert_eq!(g.until("readyok"), ["readyok"]);
    let idle = count();
    let active = idle + std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    for _ in 0..3 {
        g.send("go infinite\nisready");
        assert_eq!(g.until("readyok"), ["readyok"]);
        let until = Instant::now() + WAIT;
        while count() < active && Instant::now() < until {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            count() >= active,
            "expected >= {active} living OS threads (including {idle} idle), saw {}",
            count()
        );
        g.send("stop\nisready");
        let lines = g.until("readyok");
        assert_eq!(lines.len(), 3, "{lines:?}");
        let until = Instant::now() + WAIT;
        while count() > idle && Instant::now() < until {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(count(), idle);
    }
}

#[test]
fn cli_bench_fixed_time_and_worker_configuration_validate() {
    let output = Command::new(EXE)
        .args(["bench", "movetime=10", "Threads=2", "Hash=1"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let line = String::from_utf8(output.stdout).unwrap();
    assert!(
        line.contains("movetime_ms_per_position=10 depths=")
            && line.contains("requested_threads=2 ")
            && line.trim().ends_with(" hash_mib=1 eval=classical"),
        "{line}"
    );
    assert!(number(&line.replace('=', " "), "nodes") > 0, "{line}");
    for opts in [
        &["bench", "2", "movetime=10"][..],
        &["bench", "Threads=17"][..],
    ] {
        assert!(!Command::new(EXE)
            .args(opts)
            .output()
            .unwrap()
            .status
            .success());
    }
}
