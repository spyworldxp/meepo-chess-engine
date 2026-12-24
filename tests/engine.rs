use cozy_chess::{Board, Color, Piece, Square};
use meepo_chess_engine::{
    eval, game,
    search::{search, Limits, Table, MATE},
};
use std::sync::{atomic::AtomicBool, Arc};

fn setup(f: &str) -> Board {
    game::position(&format!("fen {f}")).unwrap().0
}
fn solve(b: &Board, depth: u8) -> meepo_chess_engine::search::ResultLine {
    search(
        b,
        vec![game::key(b)],
        &mut Table::new(1),
        Limits {
            depth,
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    )
}

#[test]
fn start_perft() {
    let b = Board::default();
    for (d, n) in [1, 20, 400, 8902, 197281].into_iter().enumerate() {
        assert_eq!(game::perft(&b, d as u8), n);
    }
}
#[test]
fn special_position_perfts() {
    for (fen, counts) in [
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            [48, 2039, 97862],
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812]),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            [6, 264, 9467],
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            [44, 1486, 62379],
        ),
    ] {
        let b = setup(fen);
        for (i, n) in counts.into_iter().enumerate() {
            assert_eq!(game::perft(&b, i as u8 + 1), n, "{fen}");
        }
    }
}
#[test]
fn castle_uses_standard_coordinates() {
    let b = setup("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    for s in ["e1c1", "e1g1"] {
        let m = game::parse_move(&b, s).unwrap();
        assert_eq!(game::coordinate(&b, m), s);
        assert_eq!(game::capture(&b, m), None);
    }
    assert!(game::parse_move(&b, "e1h1").is_err());
    let next = game::after(&b, game::parse_move(&b, "e1g1").unwrap());
    assert_eq!(next.king(Color::White), Square::G1);
    assert_eq!(next.piece_on(Square::F1), Some(Piece::Rook));
    assert_eq!(b.king(Color::White), Square::E1);
    let attacked = setup("4kr2/8/8/8/8/8/8/4K2R w K - 0 1");
    assert!(game::parse_move(&attacked, "e1g1").is_err());
}
#[test]
fn en_passant_pins_and_position_identity() {
    let b = setup("k7/8/8/r4pPK/8/8/8/8 w - f6 0 1");
    assert!(game::parse_move(&b, "g5f6").is_err());
    assert_eq!(
        game::key(&b),
        game::key(&setup("k7/8/8/r4pPK/8/8/8/8 w - - 0 1"))
    );
    let legal = setup("k7/8/8/5pPK/8/8/8/8 w - f6 0 1");
    let m = game::parse_move(&legal, "g5f6").unwrap();
    assert_eq!(game::capture(&legal, m), Some(Piece::Pawn));
    assert!(game::after(&legal, m).piece_on(Square::F5).is_none());
    assert_ne!(
        game::key(&legal),
        game::key(&setup("k7/8/8/5pPK/8/8/8/8 w - - 0 1"))
    );
}
#[test]
fn all_promotions_and_rejections() {
    let b = setup("7k/P7/8/8/8/8/8/7K w - - 0 1");
    for (c, p) in [
        ("n", Piece::Knight),
        ("b", Piece::Bishop),
        ("r", Piece::Rook),
        ("q", Piece::Queen),
    ] {
        let m = game::parse_move(&b, &format!("a7a8{c}")).unwrap();
        assert_eq!(game::after(&b, m).piece_on(Square::A8), Some(p));
    }
    for s in ["a7a8", "a7a8k", "m7m8", "棋棋", "a7a7", "a7a8♚"] {
        assert!(game::parse_move(&b, s).is_err(), "{s}");
    }
    assert!(game::position("startpos moves e2e5").is_err());
    assert!(game::position("fen 8/8/8/8/8/8/8/8 w - - 0 1").is_err());
}
#[test]
fn repetition_and_one_reversible_cycle_are_distinct() {
    let (b, h) = game::position("startpos moves g1f3 g8f6 f3g1 f6g8").unwrap();
    assert!(!game::repeated(&b, &h));
    assert_eq!(game::key(&b), game::key(&Board::default()));
    let (b, h) = game::position("startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8").unwrap();
    assert!(game::repeated(&b, &h));
    let r = search(
        &b,
        h,
        &mut Table::new(1),
        Limits::default(),
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert_eq!((r.score, r.nodes), (0, 0));
}
#[test]
fn hash_and_fen_roundtrip_without_mutating_parent() {
    let mut b = Board::default();
    for idx in 0..50 {
        let moves = game::legal_moves(&b);
        if moves.is_empty() {
            break;
        }
        let original = b.clone();
        let f = b.to_string();
        let m = moves[(idx * 11) % moves.len()];
        let next = game::after(&b, m);
        assert_eq!(b, original);
        assert_eq!(game::key(&setup(&f)), game::key(&b));
        assert_ne!(game::key(&next), game::key(&b));
        b = next;
    }
}
#[test]
fn draw_and_mate_precedence() {
    let mate = setup("7k/6Q1/6K1/8/8/8/8/8 b - - 100 50");
    assert_eq!(solve(&mate, 2).score, -MATE);
    let stale = setup("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    let r = solve(&stale, 3);
    assert_eq!(r.score, 0);
    assert!(r.pv.is_empty());
    let claim = setup("6k1/8/8/8/8/8/8/R5K1 w - - 100 51");
    assert_eq!(solve(&claim, 3).nodes, 0);
    assert!(game::insufficient(&setup("7k/8/8/8/8/8/8/1B5K w - - 0 1")));
    assert!(!game::insufficient(&setup("7k/8/8/8/8/8/8/NN5K w - - 0 1")));
}
#[test]
fn finds_forced_mate_and_winning_capture() {
    let b = setup("7k/8/5KQ1/8/8/8/8/8 w - - 0 1");
    let r = solve(&b, 4);
    assert_eq!(r.score, MATE - 1);
    let child = game::after(&b, r.pv[0]);
    assert!(!game::has_legal(&child));
    assert!(!child.checkers().is_empty());
    let b = setup("7k/8/8/8/3q4/8/3R4/7K w - - 0 1");
    let r = solve(&b, 4);
    assert_eq!(game::coordinate(&b, r.pv[0]), "d2d4");
}
#[test]
fn bounded_search_and_evaluation() {
    let b = Board::default();
    for n in [0, 1, 50, 500] {
        let r = search(
            &b,
            vec![game::key(&b)],
            &mut Table::new(1),
            Limits {
                nodes: n,
                ..Default::default()
            },
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        assert!(r.nodes <= n);
        assert!(b.is_legal(r.pv[0]));
    }
    let white = setup("6k1/8/8/8/8/8/8/R5K1 w - - 0 1");
    let black = setup("6k1/8/8/8/8/8/8/R5K1 b - - 0 1");
    assert!(eval::evaluate(&white) > 300);
    assert_eq!(eval::evaluate(&white) + eval::evaluate(&black), 18);
}

#[test]
fn public_game_status_and_from_fen_clock_policy() {
    use game::Status;
    let b = setup("7k/6Q1/6K1/8/8/8/8/8 b - - 120 63");
    assert_eq!(
        game::status(&b, &[game::key(&b)]),
        Status::Checkmate {
            winner: Color::White
        }
    );
    let b = setup("6k1/8/8/8/8/8/8/R5K1 w - - 101 51");
    assert_eq!(game::status(&b, &[game::key(&b)]), Status::FiftyMove);
    let (b, h) = game::position("startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8").unwrap();
    assert_eq!(game::status(&b, &h), Status::Threefold);
}
