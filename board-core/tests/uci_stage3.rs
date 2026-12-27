const EXE: &str = env!("CARGO_BIN_EXE_meepo-stage3");
const STAGE3: bool = true;
include!("protocol/common.rs");

#[test]
fn toggles_hash_resizing_and_clock_draws_on_persistent_worker_cache() {
    let mut g = Gui::new();
    g.send("uci");
    let opts = g.until("uciok");
    for option in ["Hash", "UseTT", "MoveOrdering", "Quiescence", "Clear Hash"] {
        assert!(
            opts.iter()
                .any(|line| line.starts_with(&format!("option name {option} type "))),
            "{opts:?}"
        );
    }
    for bad in [
        "setoption name Hash value 257",
        "setoption name Hash value 0",
        "setoption name UseTT value yes",
        "setoption name MoveOrdering value huh",
    ] {
        g.send(bad);
        g.until("info string error:");
    }
    g.send("setoption name Hash value 1\nposition startpos");
    let a = g.search("depth 1");
    let b = g.search("depth 1");
    assert!(number(&a.0, "nodes") > 1);
    assert_eq!(number(&b.0, "nodes"), 1);
    assert_eq!(a.1, b.1);
    g.send("setoption name UseTT value false\nsetoption name MoveOrdering value false");
    assert_eq!(number(&g.search("depth 1").0, "nodes"), 21);
    g.send("setoption name UseTT value true\nsetoption name MoveOrdering value true\nucinewgame");
    assert_eq!(number(&g.search("depth 1").0, "nodes"), 21);
    g.send("position fen 4k3/8/8/8/8/8/8/K3Q3 b - - 0 1");
    assert!(g.search("depth 1").0.contains("score cp -"));
    g.send("position fen 4k3/8/8/8/8/8/8/K3Q3 b - - 99 1");
    assert!(g.search("depth 1").0.contains("score cp 0 "));
}
