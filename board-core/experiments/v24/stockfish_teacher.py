"""Offline Stockfish UCI teacher. All returned values use root side-to-move POV."""
import argparse, hashlib, json
from pathlib import Path
import chess,chess.engine
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def run(engine,work):
    inp=work/'positions.jsonl'; tmp=work/'stockfish.partial'
    counts={'completed':0,'mates':0,'actual_nodes':0,'different_final_move':0}
    with chess.engine.SimpleEngine.popen_uci(str(engine)) as sf,tmp.open('w') as out:
        sf.configure({'Threads':1,'Hash':16,'UCI_ShowWDL':True})
        name=sf.id['name']; assert name=='Stockfish 19'
        for l in inp.read_text().splitlines():
            r=json.loads(l); b=chess.Board(r['fen']); exact=[]; seen=0
            with sf.analysis(b,chess.engine.Limit(nodes=8192),game=object()) as info:
                for i in info:
                    seen=max(seen,i.get('nodes',0))
                    if i.get('pv') and i.get('score') and not i.get('upperbound') and not i.get('lowerbound'):
                        exact.append(i)
                best=info.wait().move
            assert best in b.legal_moves and exact
            agree=[i for i in exact if i['pv'][0]==best]
            if not agree:
                counts['different_final_move']+=1; continue
            i=agree[-1]
            score=i['score'].pov(b.turn); wdl=i.get('wdl')
            row=dict(id=r['id'],fen=r['fen'],cp=score.score(),mate=score.mate(),bestmove=i['pv'][0].uci(),depth=i['depth'],nodes=seen,score_nodes=i['nodes'],final_bestmove=best.uci(),wdl=list(wdl.pov(b.turn))if wdl else None)
            assert (row['cp']is None)!=(row['mate']is None)
            counts['completed']+=1;counts['mates']+=int(score.is_mate());counts['actual_nodes']+=seen
            out.write(json.dumps(row,separators=(',',':'))+'\n')
            if counts['completed']%128==0:out.flush()
    tmp.replace(work/'stockfish.jsonl')
    meta=dict(name=name,version='sf_19',source='https://github.com/official-stockfish/Stockfish/releases/tag/sf_19',license='GPL-3.0 (external process, not redistributed)',sha256=digest(engine),requested_nodes=8192,options={'Threads':1,'Hash':16,'UCI_ShowWDL':True},pov='side to move',policy='deepest exact PV matching final bestmove when available, otherwise omit row without inventing a label; tables/hashes reset for every position',input_sha256=digest(inp),labels_sha256=digest(work/'stockfish.jsonl'),counts=counts)
    (work/'stockfish-provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('engine',type=Path);p.add_argument('work',type=Path);a=p.parse_args();run(a.engine,a.work)
