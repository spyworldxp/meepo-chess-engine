"""Run a new fixed, color-swapped panel against full SF19 and replay every game."""
from pathlib import Path
import argparse, importlib.util, json, os, shutil, subprocess, hashlib
CORE=Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(a):
    panel=a.data/'holdout.epd'; config=json.loads((a.data/'preregistration.json').read_text())
    assert digest(panel)==config['arena_sha'] and len(set(panel.read_text().splitlines()))==100
    assert digest(a.sf)=='0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'
    out=a.data/('arena-'+a.variant);out.mkdir(exist_ok=False)
    shutil.copy(panel,out/'openings.epd')
    cmd=[str(a.runner),'-engine',f'cmd={a.meepo}','name=Meepo-stage6','option.UseNNUE='+('false'if a.variant=='classical'else'true'),'-engine',f'cmd={a.sf}','name=Stockfish19','option.Ponder=false','option.UCI_LimitStrength=false','option.Skill Level=20','-each','proto=uci','tc=300+5','nodes=4096','option.Threads=1','option.Hash=16','restart=on','-rounds','100','-games','2','-concurrency','2','-openings','file=openings.epd','format=epd','order=sequential','start=1','-maxmoves','200','-pgnout','file=games.pgn','notation=san','append=false','nodes=true','-site','Local-Linux','-event','V24-'+a.variant+'-vs-SF19','-output','format=cutechess','-ratinginterval','0']
    meta=dict(mode='nodes',variant=a.variant,opening_pairs=100,threads_per_side=1,requested_nodes_per_move=4096,hash_MiB=16,runner_sha256=digest(a.runner),meepo_sha256=digest(a.meepo),stockfish_sha256=digest(a.sf),opening_sha256=digest(panel),params=cmd[1:],cpu_affinity=sorted(os.sched_getaffinity(0)))
    (out/'settings.json').write_text(json.dumps(meta,indent=2)+'\n')
    with (out/'match.log').open('x') as log: subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert 'Finished match' in (out/'match.log').read_text()
    mod=importlib.util.spec_from_file_location('replay',CORE/'validation/stage6/replay.py');r=importlib.util.module_from_spec(mod);mod.loader.exec_module(r)
    audit=r.audit(out);(out/'replay.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(a.variant, audit['W'],audit['D'],audit['L'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['classical','sf-only','ensemble']);p.add_argument('data',type=Path)
    for k in ('runner','sf','meepo'):p.add_argument(k,type=lambda x:Path(x).resolve(strict=True))
    run(p.parse_args())
