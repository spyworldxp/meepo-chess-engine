# Akimbo v1.0.0 evaluation weights

Unmodified `resources/net.bin` from the [Akimbo v1.0.0 tag](https://github.com/jw1912/akimbo/tree/3bfea08c8c56c462a28cb1f3b76a442938e8085f), by Jamie Whiting. The MIT license from that exact commit is included here. SHA-256: `427ec8722bbadc8799c0b1d6a9bce725d4fe17df0a706bff17bab067466e4139`; 6,297,664 bytes. The upstream README identifies v1.0.0 as the final release trained on Akimbo's own self-play data.

Meepo interprets this file in Rust and searches with its own engine. Akimbo's move search is not embedded, and neither Stockfish code nor Stockfish weights are embedded. This does not give Meepo Akimbo's rating. The older, independently trained Meepo research evaluator remains available with `--features nnue`.
