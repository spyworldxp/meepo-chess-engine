#!/usr/bin/env python3
"""Train and quantize a threat-aware residual MLP on labeled whole-game splits.
Requires numpy, and ./target/release/meepo built with threat-residual. No paid services.
Standalone base score and features come from the same Rust extractor used in search.
Never select on the optional independent evaluation corpus."""
import argparse, hashlib, json, subprocess, struct
from pathlib import Path
import numpy as np
N,H=192,24

def read(paths):
    rows=[];seen=set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r=json.loads(line);k=' '.join(r['fen'].split()[:4])
            if k in seen:continue
            seen.add(k);r['gid']=str(path)+':'+str(r['game']);rows.append(r)
    return rows

def encode(engine,rows):
    proc=subprocess.run([engine,'threat-features'],input='\n'.join(r['fen'] for r in rows)+'\n',text=True,capture_output=True,check=True)
    m=np.fromstring(proc.stdout,sep=' ',dtype=np.int32).reshape(len(rows),N+2)
    y=np.array([r['white_cp']*(1 if r['fen'].split()[1]=='w' else -1) for r in rows])
    return m[:,2:],m[:,0],y

def truncate(a,b):return np.trunc(a/b).astype(np.int64)
def predictq(x,weights):
    w,b,o,bi,g=weights
    act=np.clip(x.astype('int64')@w.astype('int64').T+b,0,8192)
    return truncate(np.clip(truncate(act@o,8192)+bi,-240,240)*g,256)
def quant(w):
    def q(x,scale):return np.clip(np.rint(x*scale),-32768,32767).astype('<i2')
    return q(w[0].T,128),q(w[1],512),q(w[2].ravel(),1536),int(q(w[3][0],96)),256

def metrics(pred,y):
    e=np.abs(pred-y); sigmoid=lambda a:1/(1+np.exp(-np.clip(a,-2000,2000)/220))
    return dict(mae_cp=round(float(e.mean()),3),median_abs_cp=float(np.median(e)),wdl_mse=round(float(np.mean((sigmoid(pred)-sigmoid(y))**2)),7),count=len(e))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('engine');p.add_argument('output');p.add_argument('report');p.add_argument('data',nargs='+');p.add_argument('--independent');p.add_argument('--condition-on-scale',help='JSON trained scale-only control. Learn errors beyond the pre-fitted curve.');p.add_argument('--epochs',type=int,default=32);p.add_argument('--seed',type=int,default=7317);a=p.parse_args()
    rows=read(a.data); tr=np.array([r['split']=='train' for r in rows]); dev=~tr
    train_g=set(r['gid'] for r,t in zip(rows,tr) if t); val_g=set(r['gid'] for r,t in zip(rows,tr) if not t);assert not train_g&val_g
    x,rawbase,y=encode(a.engine,rows)
    control=None
    if a.condition_on_scale:control=json.loads(Path(a.condition_on_scale).read_text())
    def shift(b):
        if control is None:return np.zeros_like(b)
        knots=control['knots']; grid=control['origin']+np.arange(len(knots))*control['step']
        return np.rint(np.interp(b,grid,knots)).astype(int)
    base=rawbase+shift(rawbase)
    rng=np.random.default_rng(a.seed);f=x.astype('float32')/4
    # Bounded residual and Huber robust loss: deeper search labels include tactics
    # which cannot be reconstructed reliably from a static position alone.
    target=np.clip(y-base,-400,400).astype('float32')/96
    w=[rng.normal(0,.055,(N,H)).astype('f'),np.full(H,.25,dtype='f'),rng.normal(0,.009,(H,1)).astype('f'),np.zeros(1,dtype='f')]
    m=[np.zeros_like(t) for t in w];v=[np.zeros_like(t) for t in w];count=0;best=None;hist=[]
    for epoch in range(a.epochs):
        order=rng.permutation(np.where(tr)[0])
        for inds in np.array_split(order,max(1,len(order)//384)):
            bx=f[inds];h=np.clip(bx@w[0]+w[1],0,16);pred=(h@w[2]).ravel()+w[3][0]
            importance=(0.30+0.70/(1+(base[inds]/420)**2)).astype('float32') if control is not None else np.ones(len(inds),dtype='float32'); d=(np.clip(pred-target[inds],-1.2,1.2)*importance/importance.sum())[:,None];dh=(d@w[2].T)*((h>0)&(h<16))
            grads=[bx.T@dh+0.0004*w[0],dh.sum(0),h.T@d+0.001*w[2],d.sum(0)]
            count+=1;lr=0.0018/(1+epoch*.035)
            for i,gr in enumerate(grads):
                m[i]=.9*m[i]+.1*gr;v[i]=.999*v[i]+.001*gr*gr
                w[i]-=lr*(m[i]/(1-.9**count))/(np.sqrt(v[i]/(1-.999**count))+1e-7)
        q=quant(w);z=predictq(x[dev],q); results=[]
        for gain in (64,128,192,256):
            met=metrics(base[dev]+truncate(z*gain,256),y[dev]);results.append((met['wdl_mse'],gain,met))
        loss,gain,met=min(results,key=lambda r:r[0]);hist.append(dict(epoch=epoch+1,gain=gain,**met))
        if best is None or loss<best[0]:best=(loss,epoch+1,(*q[:4],gain))
    _,epoch,q=best;ww,bb,oo,bi,g=q;raw=b'MTHR0001'+ww.tobytes()+bb.tobytes()+oo.tobytes()+struct.pack('<hh',bi,g);Path(a.output).write_bytes(raw)
    def scores(x,b,y):return dict(base=metrics(b,y),residual=metrics(b+predictq(x,q),y))
    report=dict(architecture='192 geometric board-interaction features -> 24 clipped rectifiers -> bounded quantized residual added to frozen Akimbo score',parameters=N*H+2*H+1,seed=a.seed,epochs=a.epochs,training_games=len(train_g),validation_games=len(val_g),selected_epoch=epoch,gain_256=g,training=scores(x[tr],base[tr],y[tr]),validation=scores(x[dev],base[dev],y[dev]),epochs_log=hist,model_sha256=hashlib.sha256(raw).hexdigest(),data={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.data})
    if a.independent:
        keys={' '.join(r['fen'].split()[:4]) for r in rows}; independent=[r for r in read([a.independent]) if ' '.join(r['fen'].split()[:4]) not in keys];xx,ba,yy=encode(a.engine,independent);report['independent']=scores(xx,ba+shift(ba),yy);report['independent_native_scale']=scores(xx,ba,yy);report['independent_games']=len({r['gid'] for r in independent})
    parity=Path(a.report).with_suffix('.parity.tsv');ids=rng.choice(np.where(dev)[0],size=min(256,sum(dev)),replace=False);zz=predictq(x[ids],q)
    parity.write_text(''.join(f"{rows[i]['fen']}\t{rawbase[i]}\t{z}\n" for i,z in zip(ids,zz)))
    report['conditioning_curve']=a.condition_on_scale;Path(a.report).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='epochs_log'},indent=2))
if __name__=='__main__':main()
