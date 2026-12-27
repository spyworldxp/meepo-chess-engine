//! Search oracle: ordinary white-max / black-min exhaustive minimax with no
//! bounds, negation recursion, iteration, cutoff or engine search helpers.
//! Stage 1 move legality and the published static evaluator are shared inputs;
//! checkmate, draw decisions, mate ply and optimal tied moves are scored here.
use crate::*;
use std::{sync::atomic::AtomicBool, time::Instant};

fn board(f: &str) -> Position {
    Position::from_fen(f).unwrap()
}
fn limits(depth: u8, quiescence: bool) -> Limits {
    Limits {
        depth,
        nodes: None,
        deadline: None,
        quiescence,
    }
}
fn run(p: &mut Position, h: &[u64], l: Limits) -> SearchResult {
    let before = p.clone();
    let r = search(p, h, l, &AtomicBool::new(false));
    assert_eq!(*p, before, "search did not restore the entire root");
    r
}
fn sign(turn: u8) -> i32 {
    if turn == WHITE {
        1
    } else {
        -1
    }
}

// Material recognition using square contents, not the engine's bitboard masks.
fn dead(p: &Position) -> bool {
    let (mut knights, mut bishops, mut shades) = (0, 0, 0u8);
    for (i, &pc) in p.squares.iter().enumerate() {
        match kind(pc) {
            EMPTY | KING => (),
            KNIGHT => knights += 1,
            BISHOP => {
                bishops += 1;
                shades |= 1 << ((i / 8 + i % 8) % 2);
            }
            _ => return false,
        }
    }
    knights + bishops <= 1 || (knights == 0 && shades.count_ones() <= 1)
}

#[derive(Default)]
struct Visits {
    quiet_promotions: usize,
    ep: usize,
    quiet_evasions: usize,
    captures: usize,
}

fn oracle(
    p: &mut Position,
    left: u8,
    q: bool,
    ply: usize,
    path: &mut Vec<u64>,
    stat: &mut Visits,
) -> i32 {
    assert!(
        ply < 40,
        "small oracle fixture unexpectedly failed to quiesce"
    );
    let s = sign(p.side);
    let moves = p.legal_moves();
    let check = p.in_check(p.side);
    if moves.as_slice().is_empty() {
        return if check { s * (ply as i32 - MATE) } else { 0 };
    }
    if p.halfmove >= 100
        || dead(p)
        || path
            .iter()
            .rev()
            .take(p.halfmove as usize)
            .filter(|&&k| k == p.key)
            .count()
            >= 2
    {
        return 0;
    }
    let static_white = s * evaluate(p);
    if left == 0 && !q {
        return static_white;
    }
    let mut best = if left == 0 && !check {
        static_white
    } else {
        -s * (MATE + 1)
    };
    path.push(p.key);
    for &m in moves.as_slice() {
        if left == 0 {
            let ep = m.flag() == EN_PASSANT;
            let promotion = m.promoted().is_some();
            let capture = p.squares[m.to() as usize] != EMPTY;
            if !check && !capture && !ep && !promotion {
                continue;
            }
            stat.quiet_promotions += usize::from(promotion && !capture);
            stat.ep += usize::from(ep);
            stat.quiet_evasions += usize::from(check && !ep && !promotion && !capture);
            stat.captures += usize::from(capture);
        }
        let undo = p.make(m);
        let score = oracle(p, left.saturating_sub(1), q, ply + 1, path, stat);
        p.unmake(m, undo);
        best = if s == 1 {
            best.max(score)
        } else {
            best.min(score)
        };
    }
    path.pop();
    best
}

// Enumerate every root move and retain ALL optimal moves, not just the first.
// The caller only supplies nonterminal, non-drawn roots to this helper.
fn optimal(p: &mut Position, depth: u8, q: bool, stat: &mut Visits) -> (i32, Vec<Move>) {
    assert!(depth > 0);
    let original = p.clone();
    let side = sign(p.side);
    let mut scores = Vec::new();
    let mut path = vec![p.key];
    for &m in p.legal_moves().as_slice() {
        let undo = p.make(m);
        let sc = side * oracle(p, depth - 1, q, 1, &mut path, stat);
        p.unmake(m, undo);
        scores.push((sc, m));
    }
    assert_eq!(*p, original);
    assert_eq!(path, [p.key]);
    let top = scores.iter().map(|&(sc, _)| sc).max().unwrap();
    (
        top,
        scores
            .into_iter()
            .filter(|&(sc, _)| sc == top)
            .map(|(_, m)| m)
            .collect(),
    )
}

#[test]
fn alpha_beta_matches_unpruned_white_max_black_min_at_every_depth() {
    for f in [
        START,
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 9",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "7k/8/8/3pP3/8/8/8/K7 w - d6 0 9",
        "k7/1P6/8/8/8/8/7p/4K3 b - - 0 53",
    ] {
        let mut p = board(f);
        for d in 1..=3 {
            let (score, choices) = optimal(&mut p, d, false, &mut Visits::default());
            let actual = run(&mut p, &[], limits(d, false));
            assert_eq!((actual.depth, actual.score), (d, score), "{f} d{d}");
            assert!(
                choices.contains(&actual.best_move.unwrap()),
                "{f} d{d}: chose suboptimal move"
            );
        }
    }
}

#[test]
fn quiescence_matches_unpruned_oracle_including_quiet_promotions_ep_and_check_evasions() {
    let mut visits = Visits::default();
    for f in [
        "7k/1P6/5K2/8/8/8/8/8 b - - 0 16",
        "7k/8/8/8/3p4/8/4P3/7K w - - 0 21",
        "3r2k1/8/8/3p4/8/8/8/3R2K1 w - - 0 1",
    ] {
        let mut p = board(f);
        let (score, choices) = optimal(&mut p, 1, true, &mut visits);
        let actual = run(&mut p, &[], limits(1, true));
        assert_eq!((actual.depth, actual.score), (1, score), "{f}");
        assert!(choices.contains(&actual.best_move.unwrap()), "{f}");
    }
    assert!(
        visits.quiet_promotions > 0
            && visits.ep > 0
            && visits.quiet_evasions > 0
            && visits.captures > 0
    );
}

#[test]
fn exact_mate_distances_for_attacker_and_defender() {
    for (f, plies, winning) in [
        ("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", 1, true),
        ("7k/8/1Q6/5K2/8/8/8/8 w - - 0 1", 3, true),
        ("7k/8/6Q1/5K2/8/8/8/8 w - - 0 1", 5, true),
        // Black has three moves: ...Kf8 loses in two plies; ...Kh8 / ...Kh7
        // delay the unavoidable mate to four plies. Both must beat ...Kf8.
        ("6k1/8/5K2/8/8/8/8/Q7 b - - 0 1", 4, false),
    ] {
        let mut p = board(f);
        let mut stat = Visits::default();
        let (score, choices) = optimal(&mut p, plies, false, &mut stat);
        let expected = if winning { 1 } else { -1 } * (MATE - i32::from(plies));
        assert_eq!(
            score, expected,
            "independent oracle disagrees with fixture: {f}"
        );
        if plies > 1 {
            let (shallow, _) = optimal(&mut p, plies - 1, false, &mut stat);
            assert!(
                shallow.abs() < MATE - 100,
                "mate exists at shorter distance: {f}"
            );
        }
        if !winning {
            assert_eq!(choices.len(), 2);
            assert!(choices
                .iter()
                .all(|m| matches!(m.to_string().as_str(), "g8h8" | "g8h7")));
        }
        for q in [false, true] {
            let actual = run(&mut p, &[], limits(plies, q));
            assert_eq!(actual.score, expected, "{f}, q={q}");
            assert!(choices.contains(&actual.best_move.unwrap()), "{f}, q={q}");
        }
    }
}

#[test]
fn terminal_precedence_at_root_and_horizon_and_fifty_move_boundary() {
    for q in [false, true] {
        for (f, sc, terminal) in [
            ("7k/6Q1/5K2/8/8/8/8/8 b - - 100 79", -MATE, true),
            ("7k/5K2/6Q1/8/8/8/8/8 b - - 100 79", 0, true),
            ("7k/8/8/8/8/8/8/R1K5 w - - 100 79", 0, false),
        ] {
            let mut p = board(f);
            let key = p.key;
            let r = run(&mut p, &[key, 123, key, 456], limits(2, q));
            assert_eq!(r.score, sc, "{f}");
            assert_eq!(r.best_move.is_none(), terminal);
        }
        let mut p = board("7k/8/5KQ1/8/8/8/8/8 w - - 99 79");
        assert_eq!(run(&mut p, &[], limits(1, q)).score, MATE - 1);
        let mut p = board("7k/8/8/8/8/8/8/R1K5 w - - 99 79");
        assert_eq!(run(&mut p, &[], limits(1, q)).score, 0);
        let mut p = board("7k/8/8/8/8/8/8/R1K5 w - - 98 79");
        assert!(run(&mut p, &[], limits(1, q)).score > 0);
    }
}

#[test]
fn real_played_threefold_at_root_and_on_winning_draw_resource() {
    let mut p = board("6nk/8/8/8/8/8/8/3Q2NK w - - 0 1");
    let initial = p.key;
    let mut hist = vec![];
    let cycle = ["g1f3", "g8f6", "f3g1", "f6g8"];
    for i in 0..8 {
        if i == 4 {
            assert_eq!(initial, p.key);
            assert!(
                run(&mut p, &hist, limits(1, false)).score > 0,
                "twofold is not a draw"
            );
        }
        if i == 7 {
            for q in [false, true] {
                let r = run(&mut p, &hist, limits(1, q));
                assert_eq!(r.score, 0);
                assert_eq!(r.best_move.unwrap().to_string(), "f6g8");
                assert!(
                    run(&mut p, &[], limits(1, q)).score < 0,
                    "history was needed for the draw"
                );
            }
        }
        hist.push(p.key);
        assert!(p.apply_uci(cycle[i % 4]));
    }
    assert_eq!(p.key, initial);
    let r = run(&mut p, &hist, limits(2, true));
    assert_eq!(r.score, 0);
    assert!(p.legal_moves().as_slice().contains(&r.best_move.unwrap()));
}

#[test]
fn dead_material_not_the_same_as_no_forced_mate() {
    for (f, expected) in [
        ("7k/8/8/8/8/8/8/K7 b - - 0 1", true),
        ("7k/8/8/8/8/8/8/KN6 w - - 0 1", true),
        ("7k/8/8/8/8/8/8/K1B5 w - - 0 1", true),
        ("6bk/8/8/8/8/8/8/KB6 w - - 0 1", true),
        ("7k/8/8/8/8/8/8/KNN5 w - - 0 1", false),
        ("6bk/8/8/8/8/8/8/K1B5 w - - 0 1", false),
        ("7k/8/8/8/8/8/P7/K7 b - - 0 1", false),
    ] {
        let mut p = board(f);
        assert_eq!(dead(&p), expected, "bad fixture {f}");
        assert_eq!(is_material_draw(&p), expected, "{f}");
        if expected {
            assert_eq!(run(&mut p, &[], limits(2, true)).score, 0);
        }
    }
}

#[test]
fn interrupted_search_never_publishes_partial_depth_or_alters_root() {
    let mut p = board(START);
    for q in [false, true] {
        let full = run(&mut p, &[], limits(2, q));
        let next = run(&mut p, &[], limits(3, q));
        assert_eq!((full.depth, next.depth), (2, 3));
        assert!(next.nodes > full.nodes + 5);
        for cap in [full.nodes, full.nodes + 1, full.nodes + 5, next.nodes - 1] {
            let r = run(
                &mut p,
                &[],
                Limits {
                    nodes: Some(cap),
                    ..limits(3, q)
                },
            );
            assert_eq!(
                (r.best_move, r.score, r.depth),
                (full.best_move, full.score, full.depth)
            );
            assert_eq!(r.nodes, cap);
        }
        let zero = run(
            &mut p,
            &[],
            Limits {
                nodes: Some(0),
                ..limits(3, q)
            },
        );
        let expired = run(
            &mut p,
            &[],
            Limits {
                deadline: Some(Instant::now()),
                ..limits(3, q)
            },
        );
        let original = p.clone();
        let stopped = search(&mut p, &[], limits(3, q), &AtomicBool::new(true));
        assert_eq!(p, original);
        let legal = p.legal_moves();
        for r in [zero, expired, stopped] {
            assert_eq!((r.depth, r.nodes, r.score), (0, 0, 0));
            assert!(legal.as_slice().contains(&r.best_move.unwrap()));
        }
    }
}
