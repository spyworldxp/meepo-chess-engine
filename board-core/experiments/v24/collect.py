"""Save reproducible, compact public experiment evidence; never copy third-party weights or binaries."""
import argparse, gzip, json, hashlib, re
from pathlib import Path
import shutil
TEACHERS=('stockfish','reckless','pawnocchio','gaia','lc0')
def pack(p,d):
    content=p.read_bytes()
    d.write_bytes(gzip.compress(content,compresslevel=9,mtime=0));assert gzip.decompress(d.read_bytes())==content
def clean(s,work):
    return s.replace(str(work),'$DATA').replace(str(Path.home()/'meepo-gpu-starter-A0K1owsm/stockfish/stockfish-linux-x86-64-universal'),'$SF19').replace('/tmp/meepo-s2-fastchess.LdJuzEot/fastchess','$FASTCHESS').replace('/tmp/meepo-stage6-qualification-release/meepo-stage6-final','$BASELINE').replace(str(Path.home()),'$HOME')
def run(work,out):
    out.mkdir(exist_ok=True);(out/'teachers').mkdir(exist_ok=True);(out/'arena').mkdir(exist_ok=True)
    for k in ('aggregation.json','holdout.json','common-test.json','sf-only-training.json','ensemble-training.json'):
        shutil.copyfile(work/k,out/k)
    pack(work/'positions.jsonl',out/'positions.jsonl.gz')
    for t in TEACHERS:
        pack(work/(t+'.jsonl'),out/'teachers'/(t+'.jsonl.gz'))
        p=t+'-provenance.json';(out/'teachers'/p).write_text(clean((work/p).read_text(),work))
    auditdir=out/'teacher-replay';auditdir.mkdir(exist_ok=True)
    for src in ('pawnocchio-work/pawnocchio_teacher.py','reckless-local/label_reckless.py','reckless-local/replay_reckless.py','gaia-work/gaia_teacher.py','lc0-replay.py'):
        p=work/src;shutil.copyfile(p,auditdir/p.name)
    for variant in ('classical','sf-only','ensemble'):
        src=work/('arena-'+variant);dst=out/'arena'/variant;dst.mkdir(exist_ok=True)
        pack(src/'games.pgn',dst/'games.pgn.gz')
        (dst/'settings.json').write_text(clean((src/'settings.json').read_text(),work))
        shutil.copyfile(src/'replay.json',dst/'replay.json')
        pack(src/'match.log',dst/'match.log.gz')
        if variant!='classical':
            for suffix in ('-parity.txt','-compliance.log'):
                p=work/(variant+suffix);(out/(variant+suffix)).write_text(clean(p.read_text(),work))
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*'))if p.is_file() and p.name!='sha256.json'}
    (out/'sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.work,a.out)
