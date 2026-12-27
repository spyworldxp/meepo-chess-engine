use crate::*;
pub const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FenError(pub &'static str);
impl std::fmt::Display for FenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for FenError {}

impl Position {
    /// Parses orthodox six-field FEN. En passant is retained as supplied even if no
    /// capture exists; only a legally capturable target participates in the key.
    /// This checks local legality, not complete retrograde reachability.
    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        crate::attacks::init();
        if fen.len() > 256 || !fen.is_ascii() {
            return Err(FenError("FEN must be short ASCII"));
        }
        let mut fields = fen.split_ascii_whitespace();
        let board = fields.next().ok_or(FenError("missing board"))?;
        let side = fields.next().ok_or(FenError("missing side"))?;
        let rights = fields.next().ok_or(FenError("missing castling rights"))?;
        let ep = fields.next().ok_or(FenError("missing en-passant target"))?;
        let half = fields.next().ok_or(FenError("missing halfmove clock"))?;
        let full = fields.next().ok_or(FenError("missing fullmove number"))?;
        if fields.next().is_some() {
            return Err(FenError("extra FEN fields"));
        }
        let mut p = Self::empty();
        let mut ranks = board.split('/');
        for r in (0..8u8).rev() {
            let mut file = 0u8;
            let mut prev_digit = false;
            for b in ranks.next().ok_or(FenError("missing rank"))?.bytes() {
                if (b'1'..=b'8').contains(&b) {
                    if prev_digit {
                        return Err(FenError("adjacent empty-square counts"));
                    }
                    file += b - b'0';
                    prev_digit = true;
                } else {
                    prev_digit = false;
                    if file >= 8 {
                        return Err(FenError("overfull rank"));
                    }
                    let c = if b.is_ascii_uppercase() { WHITE } else { BLACK };
                    let k = match b.to_ascii_lowercase() {
                        b'p' => PAWN,
                        b'n' => KNIGHT,
                        b'b' => BISHOP,
                        b'r' => ROOK,
                        b'q' => QUEEN,
                        b'k' => KING,
                        _ => return Err(FenError("unknown piece")),
                    };
                    if k == PAWN && (r == 0 || r == 7) {
                        return Err(FenError("pawn on back rank"));
                    }
                    p.put(r * 8 + file, piece(c, k));
                    file += 1;
                }
                if file > 8 {
                    return Err(FenError("overfull rank"));
                }
            }
            if file != 8 {
                return Err(FenError("short rank"));
            }
        }
        if ranks.next().is_some() {
            return Err(FenError("extra rank"));
        }
        for c in 0..2usize {
            if p.bb[c][KING as usize].count_ones() != 1 {
                return Err(FenError("one king required per side"));
            }
            let pawns = p.bb[c][PAWN as usize].count_ones();
            if pawns > 8 || p.occ[c].count_ones() > 16 {
                return Err(FenError("too many pieces"));
            }
            let extras = [(KNIGHT, 2), (BISHOP, 2), (ROOK, 2), (QUEEN, 1)]
                .iter()
                .map(|&(k, n)| p.bb[c][k as usize].count_ones().saturating_sub(n))
                .sum::<u32>();
            if extras > 8 - pawns {
                return Err(FenError("too many promoted pieces"));
            }
        }
        p.side = match side {
            "w" => WHITE,
            "b" => BLACK,
            _ => return Err(FenError("invalid active color")),
        };
        p.rights = 0;
        if rights != "-" {
            for b in rights.bytes() {
                let (mask, c, king, rook) = match b {
                    b'K' => (1, WHITE, 4, 7),
                    b'Q' => (2, WHITE, 4, 0),
                    b'k' => (4, BLACK, 60, 63),
                    b'q' => (8, BLACK, 60, 56),
                    _ => return Err(FenError("invalid castling rights")),
                };
                if p.rights & mask != 0
                    || p.squares[king] != piece(c, KING)
                    || p.squares[rook] != piece(c, ROOK)
                {
                    return Err(FenError("inconsistent castling rights"));
                }
                p.rights |= mask;
            }
        }
        if !half.bytes().all(|b| b.is_ascii_digit()) || !full.bytes().all(|b| b.is_ascii_digit()) {
            return Err(FenError("invalid clock"));
        }
        p.halfmove = half
            .parse()
            .map_err(|_| FenError("invalid halfmove clock"))?;
        p.fullmove = full
            .parse()
            .map_err(|_| FenError("invalid fullmove number"))?;
        if p.fullmove == 0 {
            return Err(FenError("fullmove number starts at 1"));
        }
        p.ep = if ep == "-" {
            None
        } else {
            let s = ep.as_bytes();
            if s.len() != 2
                || !(b'a'..=b'h').contains(&s[0])
                || s[1] != if p.side == WHITE { b'6' } else { b'3' }
            {
                return Err(FenError("invalid en-passant square"));
            }
            let target = (s[1] - b'1') * 8 + s[0] - b'a';
            let (victim, origin) = if p.side == WHITE {
                (target - 8, target + 8)
            } else {
                (target + 8, target - 8)
            };
            if p.squares[target as usize] != EMPTY
                || p.squares[origin as usize] != EMPTY
                || p.squares[victim as usize] != piece(p.side ^ 1, PAWN)
            {
                return Err(FenError("inconsistent en-passant board"));
            }
            if p.halfmove != 0 {
                return Err(FenError("en-passant requires a zero halfmove clock"));
            }
            Some(target)
        };
        if p.in_check(p.side ^ 1) {
            return Err(FenError("side that just moved is in check"));
        }
        p.key = p.compute_key();
        Ok(p)
    }
}
