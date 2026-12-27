"""Verify independent scalar export against CUDA held-out metrics and FEN legality."""
import argparse, json, math, subprocess, tempfile
from pathlib import Path
import chess
from reference import Reference, metrics
from prepare import key

def run(a):
    net=Reference(a.model); m=json.loads((a.artifacts/'metrics.json').read_bytes())
    assert m['model_sha256']==net.sha
    for row in (a.artifacts/'parity.tsv').read_text().splitlines():
        fen,cp=row.split('\t')
        assert chess.Board(fen).is_valid() and net.evaluate(fen)==int(cp)
    seen=set()
    for p in a.panel:
        if p.suffix=='.epd':
            seen.update(key(line) for line in p.read_text().splitlines() if line.strip())
        else:
            for o in json.loads(p.read_bytes())['openings']:
                b=chess.Board();seen.add(key(b.fen()))
                for move in o['line'].split():
                    b.push_uci(move);seen.add(key(b.fen()))
                assert b.fen()==o['fen']
    check={}; held={}
    for split in ['test','validation']:
        pred=[]; y=[]; fens=[]
        for path in sorted(a.teacher.glob('G*.json')):
            g=json.loads(path.read_bytes())
            if g['split']!=split:continue
            for r in g['rows']:
                fen=r['fen']
                if r['teacher_mate'] is not None or key(fen) in seen:continue
                seen.add(key(fen)); assert chess.Board(fen).is_valid()
                pred.append(net.evaluate(fen)); y.append(r['teacher_cp']); fens.append(fen)
        stats=metrics(y,pred)
        for k,v in stats.items():
            assert math.isclose(v,m['heldout'][split]['network'][k],rel_tol=1e-12),(split,k,v,m['heldout'][split]['network'][k])
        check[split]=len(y); held[split]=(fens,y)
    if a.stage4_dir:
        # Directly link the clean frozen Stage 4 evaluator; no reimplementation.
        commit=subprocess.check_output(['git','-C',str(a.stage4_dir),'rev-parse','HEAD'],text=True).strip()
        assert commit=='b72538a50ad01db8fcf6ff9da797bce9dc2fce55'
        subprocess.run(['git','-C',str(a.stage4_dir),'diff','--quiet','HEAD','--','board-core/src'],check=True)
        with tempfile.TemporaryDirectory() as td:
            lib=Path(td)/'libmeepo_board.rlib'; exe=Path(td)/'score'
            subprocess.run(['rustc','--edition=2021','-O','--crate-type=rlib','--crate-name','meepo_board',
                            str(a.stage4_dir/'board-core/src/lib.rs'),'-o',str(lib)],check=True)
            src='use std::io::BufRead; fn main(){for f in std::io::stdin().lock().lines(){println!("{}",meepo_board::evaluate(&meepo_board::Position::from_fen(&f.unwrap()).unwrap()));}}'
            subprocess.run(['rustc','--edition=2021','-O','--extern','meepo_board='+str(lib),'-','-o',str(exe)],input=src,text=True,check=True)
            results={}
            for split,(fens,y) in held.items():
                scores=[int(line) for line in subprocess.check_output([str(exe)],input='\n'.join(fens)+'\n',text=True).splitlines()]
                assert len(scores)==len(y)
                results[split]=metrics(y,scores)
        info=dict(stage4_commit=commit,baseline='actual clean Rust Stage 4 evaluate(Position::from_fen(fen)); tapered material + PST; no search, scores for mover',results=results)
        a.classical_report.write_text(json.dumps(info,indent=2)+'\n')
    print('verified: independent integer FEN decoder vs GPU held-out metrics',check,net.sha)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['teacher','artifacts','model']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel',nargs='+',type=Path,required=True)
    p.add_argument('--stage4-dir',type=Path);p.add_argument('--classical-report',type=Path);run(p.parse_args())
