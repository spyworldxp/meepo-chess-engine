//! End-to-end UCI regressions using the same pipes/stop/time harness as Stage 3.
const EXE: &str = env!("CARGO_BIN_EXE_meepo-stage4");
const STAGE3: bool = true; // Common harness may clear Stage 3's persistent hash.
include!("protocol/common.rs");

const SELECTIVE_OPTIONS: [&str; 4] = ["PVS", "CheckExtension", "NullMove", "LMR"];

fn configure(g: &mut Gui, mask: u8, qs: bool) {
    for (bit, opt) in SELECTIVE_OPTIONS.iter().enumerate() {
        g.send(&format!(
            "setoption name {opt} value {}",
            mask & (1 << bit) != 0
        ));
    }
    g.send(&format!("setoption name Quiescence value {qs}"));
}

fn reported_score(line: &str) -> (&str, i32) {
    let mut iter = line.split_ascii_whitespace().skip_while(|w| *w != "score");
    assert_eq!(iter.next(), Some("score"), "{line}");
    (iter.next().unwrap(), iter.next().unwrap().parse().unwrap())
}

#[test]
fn independent_options_are_advertised_once_and_validate_inputs() {
    let mut g = Gui::new();
    g.send("uci");
    let lines = g.until("uciok");
    for (opt, typ) in SELECTIVE_OPTIONS.into_iter().map(|o| (o, "check")).chain([
        ("UseTT", "check"),
        ("MoveOrdering", "check"),
        ("Quiescence", "check"),
        ("Hash", "spin"),
        ("Clear Hash", "button"),
    ]) {
        let prefix = format!("option name {opt} type {typ}");
        assert_eq!(
            lines.iter().filter(|l| l.starts_with(&prefix)).count(),
            1,
            "{lines:?}"
        );
        if typ == "check" {
            g.send(&format!("setoption name {opt} value garbage\nisready"));
            let reply = g.until("readyok");
            assert_eq!(reply.len(), 2, "{opt}: {reply:?}");
            assert!(
                reply[0].starts_with("info string error:"),
                "{opt}: {reply:?}"
            );
        }
    }
}

#[test]
fn selective_options_off_reproduce_pinned_stage3_cold_nodes_scores_and_moves() {
    // Golden reports from the separate, pinned Stage 3 release executable at
    // 31f3fa5c9cac4120917ed5068262611d56fa222c (Hash=2, UseTT/MoveOrdering on).
    // Comparing nodes as well as scores detects a changed baseline search tree.
    let rows = [
        ("startpos", true, 4, 2106, 0, "b1c3"),
        ("startpos", false, 4, 2021, 0, "b1c3"),
        (
            "startpos moves e2e4 e7e5 g1f3 b8c6",
            true,
            3,
            1516,
            24,
            "f1d3",
        ),
        (
            "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            true,
            3,
            38279,
            -5,
            "e2a6",
        ),
        (
            "fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            false,
            4,
            1338,
            31,
            "b4f4",
        ),
    ];
    let mut g = Gui::new();
    g.send("setoption name Hash value 2\nsetoption name UseTT value true\nsetoption name MoveOrdering value true");
    for (pos, qs, depth, nodes, cp, best) in rows {
        configure(&mut g, 0, qs);
        g.send(&format!("setoption name Clear Hash\nposition {pos}"));
        let (info, mv) = g.search(&format!("depth {depth}"));
        assert_eq!(
            (
                number(&info, "depth"),
                number(&info, "nodes"),
                reported_score(&info),
                mv.as_str()
            ),
            (depth, nodes, ("cp", cp), best),
            "{pos}: {info}"
        );
    }
}

#[test]
fn changed_search_semantics_do_not_reuse_a_stale_exact_root() {
    let mut g = Gui::new();
    g.send("setoption name Hash value 2\nposition startpos");
    configure(&mut g, 0, true);
    let (first, _) = g.search("depth 1");
    let (warm, _) = g.search("depth 1");
    assert!(number(&first, "nodes") > 1);
    assert_eq!(
        number(&warm, "nodes"),
        1,
        "expected exact Stage 3 cache hit on identical configuration"
    );
    // Each transition flips precisely one option from the just-warmed baseline.
    // A mode may still use legal ordering hints but must not take the old score.
    for (mask, qs) in [(1, true), (2, true), (4, true), (8, true), (0, false)] {
        configure(&mut g, mask, qs);
        let (after, best) = g.search("depth 1");
        assert!(number(&after, "nodes") > 1, "mask={mask} qs={qs}: {after}");
        assert!(is_legal(START, &best));
        configure(&mut g, 0, true);
        g.search("depth 1");
        assert_eq!(number(&g.search("depth 1").0, "nodes"), 1);
    }
}

#[test]
fn all_on_interrupted_iteration_returns_last_completed_root_and_score() {
    let mut g = Gui::new();
    g.send("setoption name Hash value 2\nposition startpos");
    configure(&mut g, 15, true);
    let (complete, expected_best) = g.search("depth 3");
    assert_eq!(number(&complete, "depth"), 3);
    let depth_three = number(&complete, "nodes");
    let (score_type, score) = reported_score(&complete);
    assert!(is_legal(START, &expected_best));
    g.send("setoption name Clear Hash");
    let budget = depth_three + 1; // enter the next iteration, then stop immediately.
    let (interrupted, best) = g.search(&format!("nodes {budget}"));
    assert_eq!(number(&interrupted, "nodes"), budget);
    assert_eq!(number(&interrupted, "depth"), 3, "{interrupted}");
    assert_eq!(reported_score(&interrupted), (score_type, score));
    assert_eq!(best, expected_best);
}
