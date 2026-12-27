use crate::{Position, BISHOP, KNIGHT, QUEEN, ROOK};

impl Position {
    /// Interpret one orthodox coordinate move. Only commit a move present in
    /// the legal list; a bad square or promotion leaves the board unchanged.
    pub fn apply_uci(&mut self, token: &str) -> bool {
        let bytes = token.as_bytes();
        if !(4..=5).contains(&bytes.len()) {
            return false;
        }
        fn square(file: u8, rank: u8) -> Option<u8> {
            if (b'a'..=b'h').contains(&file) && (b'1'..=b'8').contains(&rank) {
                Some((rank - b'1') * 8 + file - b'a')
            } else {
                None
            }
        }
        let (Some(from), Some(to)) = (square(bytes[0], bytes[1]), square(bytes[2], bytes[3]))
        else {
            return false;
        };
        let promoted = match bytes.get(4) {
            None => None,
            Some(b'n') => Some(KNIGHT),
            Some(b'b') => Some(BISHOP),
            Some(b'r') => Some(ROOK),
            Some(b'q') => Some(QUEEN),
            _ => return false,
        };
        if let Some(m) = self
            .legal_moves()
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.from() == from && m.to() == to && m.promoted() == promoted)
        {
            self.make(m);
            true
        } else {
            false
        }
    }
}
