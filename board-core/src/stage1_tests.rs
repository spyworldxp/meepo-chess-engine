use crate::*;
use std::mem::size_of;
const KIWI: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
const END: &str = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
fn board(f: &str) -> Position {
    Position::from_fen(f).unwrap()
}
#[test]
fn published_perft_counts_do_not_change() {
    for (name, fen, expected) in [
        ("start", START, &[20, 400, 8902, 197281, 4865609][..]),
        ("kiwipete", KIWI, &[48, 2039, 97862, 4085603]),
        ("endgame", END, &[14, 191, 2812, 43238, 674624]),
    ] {
        let mut p = board(fen);
        let original = p.clone();
        for (i, &n) in expected.iter().enumerate() {
            let d = i as u8 + 1;
            let got = p.perft(d);
            println!("{name} d{d}: {got}");
            assert_eq!(got, n, "{name} depth {d}");
            assert_eq!(&p, &original);
        }
    }
}
#[test]
fn malformed_fens_are_errors() {
    for f in [
        "",
        "🦀",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "k7/8/8/8/8/8/8/7K x - - 0 1",
        "k7/8/8/8/8/8/8/6KK w - - 0 1",
        "k7/8/8/8/8/8/8/7K w Q - 0 1",
        "7k/8/8/8/8/8/3p4/4K3 w - d6 0 1",
        "8/8/8/8/8/8/1k6/K7 w - - 0 1",
        "k7/8/8/8/8/8/8/7K w - - 0 0",
        "k7/8/8/8/8/8/8/7K w - - -1 3",
        "k7/8/8/8/8/8/8/7K w - - 0 1 extra",
        "k7/17/8/8/8/8/8/7K w - - 0 1",
        "k7/8/8/8/8/8/8/6PK w - - 0 1",
        "k7/8/8/8/8/8/8/7K w - - 0 4294967296",
    ] {
        assert!(
            Position::from_fen(f).is_err(),
            "accepted malformed FEN: {f}"
        );
    }
}
fn legal(p: &mut Position, uci: &str) -> Option<Move> {
    p.legal_moves()
        .as_slice()
        .iter()
        .copied()
        .find(|m| m.to_string() == uci)
}
#[test]
fn en_passant_hash_tracks_legal_rights_not_syntactic_targets() {
    let pairs = [
        (
            "k7/8/8/r4pPK/8/8/8/8 w - f6 0 1",
            "k7/8/8/r4pPK/8/8/8/8 w - - 0 1",
            false,
            "g5f6",
        ),
        (
            "k7/8/8/5pPK/8/8/8/8 w - f6 0 1",
            "k7/8/8/5pPK/8/8/8/8 w - - 0 1",
            true,
            "g5f6",
        ),
        (
            "k7/8/8/5p1K/8/8/8/8 w - f6 0 1",
            "k7/8/8/5p1K/8/8/8/8 w - - 0 1",
            false,
            "g5f6",
        ),
        (
            "4k3/8/8/3pP3/4K3/8/8/8 w - d6 0 30",
            "4k3/8/8/3pP3/4K3/8/8/8 w - - 0 30",
            true,
            "e5d6",
        ),
    ];
    for (a, b, capturable, m) in pairs {
        let mut a = board(a);
        let b = board(b);
        assert_eq!(a.key != b.key, capturable);
        assert_eq!(legal(&mut a, m).is_some(), capturable);
        assert_eq!(a.key, a.compute_key());
    }
}
#[test]
fn rights_and_clocks_special_move_roundtrips() {
    let mut p = board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 12 23");
    let original = p.clone();
    for (uci, after) in [
        ("e1g1", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 13 23"),
        ("e1c1", "r3k2r/8/8/8/8/8/8/2KR3R b kq - 13 23"),
        ("a1a8", "R3k2r/8/8/8/8/8/8/4K2R b Kk - 0 23"),
    ] {
        let m = legal(&mut p, uci).unwrap();
        let u = p.make(m);
        assert_eq!(p, board(after));
        p.unmake(m, u);
        assert_eq!(p, original)
    }
    let mut p = board("4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1");
    assert!(legal(&mut p, "e1g1").is_none());
    assert!(legal(&mut p, "e1c1").is_some());
    let mut p = board("7k/1P6/8/8/8/8/8/K7 w - - 0 1");
    for promo in ["b7b8n", "b7b8b", "b7b8r", "b7b8q"] {
        assert!(legal(&mut p, promo).is_some());
    }
    let mut p = board(START);
    let first = p.key;
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
        let m = legal(&mut p, uci).unwrap();
        let _ = p.make(m);
        assert_eq!(p.compute_key(), p.key)
    }
    assert_eq!(p.key, first);
    assert_eq!(p.halfmove, 4);
    assert_eq!(p.fullmove, 3);
    assert_ne!(
        board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").key,
        board("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1").key
    );
}
#[test]
fn terminal_and_move_encoding() {
    assert_eq!(size_of::<Move>(), 2);
    #[cfg(not(debug_assertions))]
    assert!(size_of::<position::Undo>() <= 32);
    for (fen, check) in [
        ("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1", true),
        ("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", false),
    ] {
        let mut p = board(fen);
        assert!(p.legal_moves().as_slice().is_empty());
        assert_eq!(p.in_check(BLACK), check);
        assert_eq!(p.perft(0), 1);
        assert_eq!(p.perft(1), 0);
    }
}
#[test]
fn seeded_walks_unwind_full_state() {
    let mut rng = 0xbadc0ffee24017u64;
    let mut edges = 0;
    for i in 0..48 {
        let mut p = board([START, KIWI, END][i % 3]);
        let mut stack = Vec::new();
        for _ in 0..80 {
            let moves = p.legal_moves();
            if moves.as_slice().is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let m = moves.as_slice()[rng as usize % moves.as_slice().len()];
            let before = p.clone();
            let u = p.make(m);
            assert_eq!(p.compute_key(), p.key);
            stack.push((before, m, u));
            edges += 1;
        }
        while let Some((before, m, u)) = stack.pop() {
            p.unmake(m, u);
            assert_eq!(p, before);
        }
    }
    assert!(edges > 3000);
    println!("{edges} seeded legal moves made and unmade");
}

#[test]
fn double_push_creates_the_correct_ep_target_for_both_colors() {
    for (fen, push, after, reply) in [
        (
            "k7/8/8/8/3p4/8/4P3/7K w - - 0 1",
            "e2e4",
            "k7/8/8/8/3pP3/8/8/7K b - e3 0 1",
            "d4e3",
        ),
        (
            "k7/4p3/8/3P4/8/8/8/7K b - - 14 42",
            "e7e5",
            "k7/8/8/3Pp3/8/8/8/7K w - e6 0 43",
            "d5e6",
        ),
    ] {
        let mut p = board(fen);
        let orig = p.clone();
        let m = legal(&mut p, push).unwrap();
        let u = p.make(m);
        assert_eq!(p, board(after));
        assert!(legal(&mut p, reply).is_some());
        p.unmake(m, u);
        assert_eq!(p, orig);
    }
}
