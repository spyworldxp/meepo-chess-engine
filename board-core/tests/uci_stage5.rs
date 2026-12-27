const EXE: &str = env!("CARGO_BIN_EXE_meepo-stage5");
const STAGE3: bool = true;
include!("protocol/common.rs");

#[test]
fn default_nnue_and_eval_switch_invalidates_exact_tt() {
    let mut g = Gui::new();
    g.send("uci");
    assert!(g
        .until("uciok")
        .iter()
        .any(|s| s == "option name UseNNUE type check default true"));
    g.send(
        "position startpos\nsetoption name LMR value false\nsetoption name NullMove value false",
    );
    let orig = g.search("depth 1");
    assert_eq!(number(&g.search("depth 1").0, "nodes"), 1);
    g.send("setoption name UseNNUE value false");
    assert!(number(&g.search("depth 1").0, "nodes") > 1);
    assert_eq!(number(&g.search("depth 1").0, "nodes"), 1);
    g.send("setoption name UseNNUE value true");
    let next = g.search("depth 1");
    assert!(number(&next.0, "nodes") > 1);
    assert_eq!(next.1, orig.1);
    g.send("setoption name UseNNUE value potato\nisready");
    assert!(g.until("readyok")[0].contains("expects true or false"));
}
