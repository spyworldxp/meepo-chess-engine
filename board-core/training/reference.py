"""Independent stdlib integer inference for the MEEPNN01 on-disk contract."""
import argparse, array, hashlib, json, math, statistics, struct, sys
from pathlib import Path

class Reference:
    def __init__(self,path):
        blob=Path(path).read_bytes()
        assert len(blob)==196812 and blob[:8]==b'MEEPNN01'
        self.sha=hashlib.sha256(blob).hexdigest()
        w=array.array('h');w.frombytes(blob[8:-4]); assert w.itemsize==2
        if sys.byteorder!='little': w.byteswap()
        self.w=w[:98304]; self.h=w[98304:98336]; self.y=w[98336:]
        self.z,=struct.unpack('<i',blob[-4:])
    def evaluate(self,fen):
        placement,turn=fen.split()[:2]; assert turn in ['w','b']
        grid={}
        for r,rank in enumerate(placement.split('/')):
            file=0
            for c in rank:
                if c in '12345678': file+=int(c);continue
                grid[(file,7-r)]=c;file+=1
            assert file==8
        halves=[]
        for white in [turn=='w',turn=='b']:
            king='K' if white else 'k'
            (kf,kr),= [square for square,p in grid.items() if p==king]
            king_bucket=int(kf>=4)+2*int((kr if white else 7-kr)>=4)
            sums=list(self.h)
            for (f,r),p in grid.items():
                bank='PNBRQKpnbrqk' if white else 'pnbrqkPNBRQK'
                feature=(768*king_bucket+64*bank.index(p)+8*(r if white else 7-r)+f)*32
                for j in range(32): sums[j]+=self.w[feature+j]
            halves.extend(min(max(0,h),127) for h in sums)
        raw=self.z+sum(w*h for w,h in zip(self.y,halves))
        return raw//64 if raw>=0 else -((-raw)//64)

def metrics(y,pred):
    errs=[x-z for x,z in zip(y,pred)]
    clip=lambda x:min(1000,max(-1000,x))
    return dict(rows=len(y),mean_absolute_cp=statistics.mean(abs(x) for x in errs),
                median_absolute_cp=statistics.median(abs(x) for x in errs),
                clipped_mae_cp=statistics.mean(abs(clip(x)-clip(z))for x,z in zip(y,pred)),
                win_proxy_mae=statistics.mean(abs(math.tanh(x/400)-math.tanh(z/400))/2 for x,z in zip(y,pred)),
                rmse_cp=math.sqrt(statistics.mean(x*x for x in errs)))
# Fixed coordinates exercise bucket edges, turns, both castlings, EP and promotions.
FIXED=[
'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1',
'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
'7k/8/8/3pP3/8/8/8/K7 w - d6 0 1',
'7k/8/8/8/3Pp3/8/8/K7 b - d3 0 1',
'8/1P4k1/8/8/8/8/6p1/K7 w - - 0 1',
'8/1P4k1/8/8/8/8/6p1/K7 b - - 0 1',
'7k/8/8/3K4/8/8/1P6/8 w - - 0 1',
'7k/8/8/4K3/8/8/1P6/8 w - - 0 1',
'8/2p5/8/8/3k4/8/8/7K b - - 0 1',
'8/2p5/8/8/4k3/8/8/7K b - - 0 1',
'4k3/8/7N/8/8/7b/4P3/4K3 b - - 0 1',
'4k3/8/4n3/8/8/2B5/4P3/4K3 w - - 0 1',
'4k3/8/8/3q4/8/8/PPPP4/4K3 w - - 0 1',
'4k3/p7/8/8/4Q3/8/8/4K3 b - - 0 1',
]
def run(a):
    ref=Reference(a.model)
    if a.fen:
        print(ref.evaluate(a.fen));return
    with a.parity.open('w')as f:
        for fen in FIXED:
            f.write(f'{fen}\t{ref.evaluate(fen)}\n')
    if a.panel:
        rows=json.loads(a.panel.read_bytes())['openings']
        y=[r['teacher_white_cp']*(1 if r['fen'].split()[1]=='w' else -1)for r in rows]
        scores=[ref.evaluate(r['fen'])for r in rows]
        info=dict(model_sha256=ref.sha,panel_sha256=hashlib.sha256(a.panel.read_bytes()).hexdigest(),
                  network=metrics(y,scores),zero=metrics(y,[0]*len(y)),
                  note='SF19 8,192-node balanced opening screening values, not rank labels or game results')
        a.report.write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path)
    p.add_argument('--fen');p.add_argument('--panel',type=Path);p.add_argument('--parity',type=Path)
    p.add_argument('--report',type=Path);run(p.parse_args())
