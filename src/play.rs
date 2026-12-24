//! Tiny terminal client; the engine itself is independent of the UI.
use cozy_chess::{Board, Color, File, Piece, Rank, Square};
use meepo_chess_engine::{
    game,
    search::{search, Limits, Table},
};
use std::{
    io::{self, Write},
    sync::{atomic::AtomicBool, Arc},
};

fn draw(b: &Board) {
    for r in Rank::ALL.into_iter().rev() {
        print!("{}  ", r as u8 + 1);
        for f in File::ALL {
            let sq = Square::new(f, r);
            let c = if let Some(p) = b.piece_on(sq) {
                let symbol = match p {
                    Piece::Pawn => 'p',
                    Piece::Knight => 'n',
                    Piece::Bishop => 'b',
                    Piece::Rook => 'r',
                    Piece::Queen => 'q',
                    Piece::King => 'k',
                };
                if b.color_on(sq) == Some(Color::White) {
                    symbol.to_ascii_uppercase()
                } else {
                    symbol
                }
            } else {
                '.'
            };
            print!("{c} ");
        }
        println!();
    }
    println!("   a b c d e f g h");
}
pub fn run(depth: u8) -> Result<(), String> {
    if !(1..=12).contains(&depth) {
        return Err("play supports depths 1..12".into());
    }
    let (mut b, mut h) = game::position("startpos")?;
    let mut table = Table::new(16);
    println!("You are White. Enter coordinate moves (e2e4, e1g1, a7a8q), or quit.");
    loop {
        draw(&b);
        match game::status(&b, &h) {
            game::Status::Playing => {}
            s => {
                println!("Game ended: {s:?}");
                break;
            }
        }
        let m = if b.side_to_move() == Color::White {
            print!("Your move: ");
            io::stdout().flush().map_err(|e| e.to_string())?;
            let mut text = String::new();
            if io::stdin()
                .read_line(&mut text)
                .map_err(|e| e.to_string())?
                == 0
                || text.trim() == "quit"
            {
                break;
            }
            match game::parse_move(&b, text.trim()) {
                Ok(m) => m,
                Err(e) => {
                    println!("{e}");
                    continue;
                }
            }
        } else {
            let r = search(
                &b,
                h.clone(),
                &mut table,
                Limits {
                    depth,
                    ..Default::default()
                },
                Arc::new(AtomicBool::new(false)),
                |_| {},
            );
            let m = r.pv[0];
            println!("Meepo: {}", game::coordinate(&b, m));
            m
        };
        b.play_unchecked(m);
        if b.halfmove_clock() == 0 {
            h.clear();
        }
        h.push(game::key(&b));
    }
    Ok(())
}
