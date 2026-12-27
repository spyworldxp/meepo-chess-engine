"""Independently audit each fastchess PGN, color pair, board result and node count."""
import argparse
import collections
import json
from pathlib import Path
import re
import statistics
import chess
import chess.pgn


def audit(out):
    expected = (out / 'openings.epd').read_text().splitlines()
    meta = json.loads((out / 'settings.json').read_text())
    if meta.get('candidate_status') == 'superseded-before-finalization':
        raise ValueError("Preliminary executable was superseded; not final qualification evidence")
    if len(expected) != meta['opening_pairs'] or len(set(expected)) != len(expected):
        raise ValueError("Invalid opening panel")
    seen = set(); lengths = []
    term = collections.Counter(); wdl = collections.Counter()
    nodes = {"Meepo-stage6": [], "Stockfish19": []}
    depths = {k: [] for k in nodes}
    wins = []
    outcome_for_pair = {}
    with (out / 'games.pgn').open() as f:
        while (g := chess.pgn.read_game(f)) is not None:
            assert not g.errors
            h = g.headers; b = g.board()
            assert {h['White'], h['Black']} == set(nodes)
            assert h.get('Termination', '').lower() in ('normal', 'adjudication'), h
            player_white = h['White'] == "Meepo-stage6"
            root = b.epd(); k = (root, player_white)
            assert root in expected and k not in seen
            seen.add(k)
            length = 0
            last_san = None
            for child in g.mainline():
                side = h['White'] if b.turn else h['Black']
                assert b.is_legal(child.move), (b.fen(), child.move)
                match = re.search(r'\bn=(\d+)\b', child.comment)
                if match:
                    nodes[side].append(int(match.group(1)))
                depth = re.search(r"^\S+/(\d+)\s", child.comment)
                if depth:
                    depths[side].append(int(depth.group(1)))
                last_san = b.san(child.move)
                b.push(child.move); length += 1
            result = h['Result']; verdict = b.outcome(claim_draw=True)
            if verdict:
                assert verdict.result() == result, (h, b.fen(), verdict)
                reason = verdict.termination.name
            else:
                # The only non-board terminal allowed is fastchess's move cap.
                assert result == "1/2-1/2" and length >= 398 and 'time' not in h['Termination'].lower(), h
                reason = "200-move cap"
            o = "D" if result == "1/2-1/2" else ("W" if (result == "1-0") == player_white else "L")
            term[reason] += 1; lengths.append(length); wdl[o] += 1
            outcome_for_pair.setdefault(root, {})["white" if player_white else "black"] = (o,len(lengths))
            if o == 'W':
                wins.append(dict(game=len(lengths), opening_index=expected.index(root)+1,
                                 round_tag=h['Round'], meepo_color='white' if player_white else 'black',
                                 final_move=last_san, plies=length, starting_epd=root,
                                 final_fen=b.fen(), termination=reason))
    assert len(lengths) == 2 * len(expected) and all((k, c) in seen for k in expected for c in (False, True))
    assert all(nodes.values())
    for win in wins:
        other = 'black' if win['meepo_color'] == 'white' else 'white'
        win['mirror_outcome_for_meepo'], win['mirror_game'] = outcome_for_pair[win['starting_epd']][other]
    cap = meta['requested_nodes_per_move']
    if cap:
        assert max(nodes['Meepo-stage6']) <= cap, max(nodes['Meepo-stage6'])
    return dict(games=len(lengths), completed_color_swapped_pairs=len(expected), W=wdl["W"],
                D=wdl["D"], L=wdl["L"], score_points=wdl["W"] + wdl["D"]/2,
                score_pct=100*(wdl["W"] + wdl["D"]/2)/len(lengths),
                outright_win_pct=100*wdl["W"]/len(lengths), endings=dict(term), plies=sum(lengths), wins=wins,
                reported_depth={side:dict(annotated_moves=len(vals),median=statistics.median(vals),
                                          min=min(vals),max=max(vals)) for side,vals in depths.items() if vals},
                node_stats={side: dict(annotated_moves=len(vals), median=statistics.median(vals),
                                       max=max(vals), min=min(vals), total=sum(vals),
                                       exceeding_nominal_cap=sum(i > cap for i in vals) if cap else None)
                            for side, vals in nodes.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path); a = p.parse_args()
    print(json.dumps(audit(a.directory), indent=2))
