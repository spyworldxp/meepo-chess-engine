"""KPK tablebase oracle for direct opposition. No match engine may access the TB."""
import argparse, hashlib, json, random
from contextlib import ExitStack
from pathlib import Path
import chess, chess.engine, chess.syzygy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path);p.add_argument('stable');p.add_argument('candidate');p.add_argument('report',type=Path);a=p.parse_args()
tb_path=a.directory/'KPvK.rtbw'
digest=hashlib.sha256(tb_path.read_bytes()).hexdigest()
assert digest=='63ad9e15cd0f5e91e42e6f669a9f6116ae9f9eabd85757e9fb28d2be6074aed9'
sources=[]; selected=[]; rng=random.Random(210052)
for wp in chess.SQUARES:
    if not 1<=chess.square_rank(wp)<=4:continue
    for wk in chess.SQUARES:
        if chess.square_distance(wk,wp)>2: continue
        for bk in chess.SQUARES:
            if chess.square_distance(bk,wp)>3 or not 2<=chess.square_distance(wk,bk)<=4 or len({wp,wk,bk})<3:continue
            sources.append((wp,wk,bk))
rng.shuffle(sources)
with ExitStack() as ex:
    tb=ex.enter_context(chess.syzygy.open_tablebase(str(a.directory)))
    es={k:ex.enter_context(chess.engine.SimpleEngine.popen_uci(v)) for k,v in [('stable',a.stable),('candidate',a.candidate)]}
    for e in es.values(): e.configure({'Hash':16})
    for wp,wk,bk in sources:
        b=chess.Board(None)
        for sq,pc,c in [(wp,chess.PAWN,True),(wk,chess.KING,True),(bk,chess.KING,False)]:
            b.set_piece_at(sq,chess.Piece(pc,c))
        b.turn=len(selected)%2==0
        if not b.is_valid() or b.is_check() or b.is_game_over():continue
        null=b.copy();null.push(chess.Move.null())
        if not null.is_valid() or null.is_check() or null.is_game_over():continue
        v=tb.probe_wdl(b); passed=-tb.probe_wdl(null)
        opts={}; zug=[]
        for m in b.legal_moves:
            n=b.copy();n.push(m);nv=tb.probe_wdl(n);opts[m.uci()]=-nv
            if -nv!=v or n.is_game_over() or n.is_check():continue
            z=n.copy();z.push(chess.Move.null())
            if z.is_valid() and not z.is_game_over() and -tb.probe_wdl(z)>nv:
                zug.append(m.uci())
        if len(set(opts.values()))==1 or not zug:continue # best play can impose zugzwang
        row={'fen':b.fen(),'wdl':v,'hypothetical_pass_wdl':passed,'optimal_zugzwang_moves':zug,'legal_choices':opts,'result':{}}
        for name,e in es.items():
            row['result'][name]={}
            for budget in [16000,128000]:
                m=e.play(b,chess.engine.Limit(nodes=budget),game=object()).move.uci()
                row['result'][name][budget]={'move':m,'wdl':opts[m],'optimal':opts[m]==v}
        selected.append(row)
        if len(selected)==12:break
assert len(selected)==12, (len(selected), [x['fen'] for x in selected])
doc={'oracle':'python-chess KPvK.rtbw (WDL only) external test fixture; independent of both entrants. The test harness alone loaded this file. Starting positions chosen by fixed seed before UCI evaluation. A WDL-optimal legal move must impose a child where the opponent would improve true WDL by a hypothetical pass; at the parent there are both WDL-preserving and worse legal choices. No clock simulation: all roots are at 0.', 'source':'https://github.com/niklasf/python-chess/blob/master/data/syzygy/regular/KPvK.rtbw','sha256':digest,'cases':selected,'optimal':{k:{n:sum(x['result'][k][n]['optimal'] for x in selected) for n in [16000,128000]} for k in ['stable','candidate']}}
a.report.write_text(json.dumps(doc,indent=2)+'\n');print(doc['optimal'])
