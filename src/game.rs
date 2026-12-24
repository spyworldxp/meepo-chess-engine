//! Rules boundary: use legal moves from cozy-chess, expose standard UCI castling.
use crate::hotpath::{Area, Span};
use cozy_chess::{util, BitBoard, Board, Color, Move, Piece, Rank, Square};

pub fn legal_moves(b: &Board) -> Vec<Move> {
    let _span = Span::new(Area::FullMoves);
    let mut moves = Vec::with_capacity(48);
    b.generate_moves(|batch| {
        moves.extend(batch);
        false
    });
    moves
}
pub fn has_legal(b: &Board) -> bool {
    let _span = Span::new(Area::AnyLegal);
    b.generate_moves(|_| true)
}
/// Clone the board and play a move already produced or validated by this module.
pub fn after(b: &Board, mv: Move) -> Board {
    let mut n = {
        let _span = Span::new(Area::BoardClone);
        b.clone()
    };
    {
        let _span = Span::new(Area::BoardPlay);
        n.play_unchecked(mv);
    }
    n
}
pub fn coordinate(b: &Board, mv: Move) -> String {
    util::display_uci_move(b, mv).to_string()
}
pub fn parse_move(b: &Board, text: &str) -> Result<Move, String> {
    if !text.is_ascii() || !(4..=5).contains(&text.len()) {
        return Err(format!("invalid move: {text}"));
    }
    let m = util::parse_uci_move(b, text).map_err(|_| format!("invalid move: {text}"))?;
    if !b.is_legal(m) || coordinate(b, m) != text {
        return Err(format!("illegal move: {text}"));
    }
    Ok(m)
}
pub fn perft(b: &Board, depth: u8) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut n = 0;
    b.generate_moves(|group| {
        if depth == 1 {
            n += group.len() as u64;
        } else {
            for m in group {
                n += perft(&after(b, m), depth - 1);
            }
        }
        false
    });
    n
}
pub fn capture(b: &Board, m: Move) -> Option<Piece> {
    if b.colors(!b.side_to_move()).has(m.to) {
        b.piece_on(m.to)
    } else if b.piece_on(m.from) == Some(Piece::Pawn) && m.from.file() != m.to.file() {
        Some(Piece::Pawn)
    } else {
        None
    }
}
/// FIDE position identity ignores an EP square when no *legal* EP capture exists,
/// including an apparent capturer pinned along its rank or file.
pub fn key(b: &Board) -> u64 {
    let _span = Span::new(Area::BoardKey);
    let Some(f) = b.en_passant() else {
        return b.hash();
    };
    let side = b.side_to_move();
    let to = Square::new(
        f,
        if side == Color::White {
            Rank::Sixth
        } else {
            Rank::Third
        },
    );
    let candidates = cozy_chess::get_pawn_attacks(to, !side) & b.colored_pieces(side, Piece::Pawn);
    if !candidates.is_empty()
        && b.generate_moves_for(candidates, |group| group.into_iter().any(|m| m.to == to))
    {
        b.hash()
    } else {
        b.hash_without_ep()
    }
}
/// Conservative dead-material cases (do not assume KNN v K is dead).
pub fn insufficient(b: &Board) -> bool {
    if !(b.pieces(Piece::Pawn) | b.pieces(Piece::Rook) | b.pieces(Piece::Queen)).is_empty() {
        return false;
    }
    let bishops = b.pieces(Piece::Bishop);
    let knights = b.pieces(Piece::Knight);
    if (bishops | knights).len() <= 1 {
        return true;
    }
    let dark = BitBoard(0xaa55aa55aa55aa55);
    knights.is_empty() && ((bishops & dark).is_empty() || (bishops & !dark).is_empty())
}
/// History includes the current position, in chronological order; the last
/// irreversible pawn move or capture bounds how far back a match is possible.
pub fn repeated(b: &Board, keys: &[u64]) -> bool {
    let Some(&current) = keys.last() else {
        return false;
    };
    keys.iter()
        .rev()
        .take(b.halfmove_clock() as usize + 1)
        .step_by(2)
        .filter(|&&k| k == current)
        .take(3)
        .count()
        >= 3
}
pub fn position(cmd: &str) -> Result<(Board, Vec<u64>), String> {
    let mut it = cmd.split_whitespace().peekable();
    let mut b = match it.next() {
        Some("startpos") => Board::default(),
        Some("fen") => {
            let fields: Vec<_> = it.by_ref().take(6).collect();
            if fields.len() != 6 || fields.iter().any(|x| !x.is_ascii()) {
                return Err("expected six ASCII FEN fields".into());
            }
            // cozy-chess caps the reversible-ply counter at the claim threshold.
            let mut fen = fields.iter().map(|x| x.to_string()).collect::<Vec<_>>();
            let n = fen[4].parse::<u32>().map_err(|_| "bad halfmove clock")?;
            fen[4] = n.min(100).to_string();
            Board::from_fen(&fen.join(" "), false)
                .map_err(|_| "invalid standard chess FEN".to_string())?
        }
        _ => return Err("expected startpos or fen".into()),
    };
    let mut history = vec![key(&b)];
    if let Some(k) = it.next() {
        if k != "moves" {
            return Err("expected moves".into());
        }
        for text in it {
            let mv = parse_move(&b, text)?;
            b.play_unchecked(mv);
            if b.halfmove_clock() == 0 {
                history.clear();
            }
            history.push(key(&b));
        }
    }
    Ok((b, history))
}

/// Standard game outcome under an immediate threefold / fifty-move claim policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Playing,
    Checkmate { winner: Color },
    Stalemate,
    DeadMaterial,
    Threefold,
    FiftyMove,
}
pub fn status(b: &Board, h: &[u64]) -> Status {
    if !has_legal(b) {
        if b.checkers().is_empty() {
            Status::Stalemate
        } else {
            Status::Checkmate {
                winner: !b.side_to_move(),
            }
        }
    } else if insufficient(b) {
        Status::DeadMaterial
    } else if repeated(b, h) {
        Status::Threefold
    } else if b.halfmove_clock() >= 100 {
        Status::FiftyMove
    } else {
        Status::Playing
    }
}
