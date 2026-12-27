"""Shared five-teacher distillation pilot. No third-party model is loaded into Meepo."""
from pathlib import Path
import argparse, collections, hashlib, json, os, random, sys, time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np, torch, chess
from torch import nn
CORE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CORE/'training'))
from prepare import encode,key
from train import Model,stats
from reference import Reference
TEACHERS=('stockfish','reckless','pawnocchio','gaia','lc0')
def sha(x):return hashlib.sha256(x).hexdigest()
def readl(p):return [json.loads(l) for l in p.read_text().splitlines() if l]
def writej(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def proxy(cp):return np.tanh(np.array(cp)/400.)
def feat_key(ix):
    a=np.sort(ix,axis=-1).astype('int16');mir=np.where(ix==768,768,ix^7);b=np.sort(mir,axis=-1).astype('int16')
    return [min(x.tobytes(),y.tobytes()) for x,y in zip(a,b)]
def prior_overlap(prior,data,panel):
    keys={}
    for r in data:keys.setdefault(feat_key(encode(r['fen'])[0][None,0,:])[0],[]).append(r['id'])
    for i,fen in enumerate(panel):keys.setdefault(feat_key(encode(fen)[0][None,0,:])[0],[]).append('arena:'+str(i))
    hit=set()
    with np.load(prior) as f:a=f['idx'][:,0,:]
    for i in range(0,len(a),16000):
        for k in feat_key(a[i:i+16000]):
            if k in keys:hit.update(keys[k])
    return hit
def load_inputs(work,prior):
    meta=json.loads((work/'preregistration.json').read_text()); assert sha((work/'positions.jsonl').read_bytes())==meta['data_sha']
    data=readl(work/'positions.jsonl'); info={}; tables={}
    for t in TEACHERS:
        p=work/(t+'.jsonl'); tab={}
        for row in readl(p):
            assert row['id'] not in tab;tab[row['id']]=row
        assert set(tab).issubset({r['id']for r in data});info[t]=dict(rows=len(tab),sha=sha(p.read_bytes()))
        tables[t]=tab
    keep=[];rejected=collections.Counter()
    prior_ids=prior_overlap(prior,data,(work/'holdout.epd').read_text().splitlines())
    assert not any(i.startswith('arena:')for i in prior_ids),'locked arena root was present in prior training'
    for r in data:
        if r['id']in prior_ids:
            rejected['warm_start_training_overlap']+=1;continue
        if any(r['id']not in tables[t]for t in TEACHERS):rejected['missing_teacher']+=1;continue
        b=chess.Board(r['fen']);vs={}
        for t in TEACHERS:
            z=tables[t][r['id']]
            assert z['fen']==r['fen'] and (z.get('cp')is None)!=(z.get('mate')is None)
            assert chess.Move.from_uci(z['bestmove'])in b.legal_moves
            assert z.get('depth',0)>=0 and z.get('nodes',0)>0
            if z.get('mate')==0:raise ValueError('nonterminal mate-zero label')
            vs[t]=z
        keep.append((r,vs))
    assert len(keep)>=.9*len(data) and all(sum(r['split']==s for r,_ in keep)>128 for s in ('train','validation','test'))
    return keep,info,dict(rejected),len(prior_ids)
def calibrate(data):
    # A positive monotone, sign-preserving calibration to SF CP scale; no validation or test fitting.
    Q=[0,.1,.25,.4,.55,.7,.8,.9,.95,.98,1.]
    out={}
    for t in TEACHERS:
        rows=[v for r,v in data if r['split']=='train'and v[t]['cp']is not None and v['stockfish']['cp']is not None]
        x=np.array([min(abs(v[t]['cp']),1600)for v in rows]); y=np.array([min(abs(v['stockfish']['cp']),1600)for v in rows])
        xp=np.quantile(x,Q);yp=np.quantile(y,Q);xp[0]=yp[0]=0
        uniq,ix=np.unique(xp,return_index=True)
        out[t]=dict(x=uniq.tolist(),y=yp[ix].tolist(),n=len(rows))
    return out
def val(z,t,cal):
    if z['mate']is not None:return float(np.sign(z['mate']))*.999
    cp=z['cp']; adj=cp if t=='stockfish'else np.sign(cp)*np.interp(min(abs(cp),1600),cal[t]['x'],cal[t]['y'])
    return float(proxy(np.clip(adj,-1600,1600)))
def pair(r,vs,ts):
    b=chess.Board(r['fen']); votes=collections.Counter(vs[t]['bestmove'] for t in ts)
    top=min(votes,key=lambda m:(-votes[m],m!=vs['stockfish']['bestmove'],m))
    opts=sorted(m.uci()for m in b.legal_moves if m.uci()!=top)
    if not opts:return r['fen'],r['fen'],0.
    # Alternatives drawn independently of other teachers for the single-teacher ablation.
    rr=random.Random(r['id']);alt=rr.choice(opts)
    wt=(votes[top]-votes[alt])/len(ts)
    c=b.copy(stack=False);c.push_uci(top);b.push_uci(alt)
    if b.is_game_over() or c.is_game_over():wt=0.
    return c.fen(),b.fen(),float(wt)
def arr(fens):
    v=[encode(fen)for fen in fens];x=np.zeros((len(v),2,769),dtype='uint8')
    ix=np.stack([row[0]for row in v]).astype(int);np.put_along_axis(x,ix,1,axis=2)
    return torch.as_tensor(x[:,:,:768],device='cuda'),torch.as_tensor(np.stack([row[1]for row in v]),device='cuda',dtype=torch.long)
def arr1(x):return torch.tensor(x,device='cuda',dtype=torch.float32)
def init(base):
    raw=base.read_bytes(); net=Model().cuda()
    assert len(raw)==196812 and raw[:8]==b'MEEPNN01'
    p=8
    with torch.no_grad():
        for w,scale,dt in [(net.emb,32,'<i2'),(net.hidden,32,'<i2'),(net.out,256,'<i2'),(net.bias,64,'<i4')]:
            a=np.frombuffer(raw,dtype=dt,count=w.numel(),offset=p).astype('float32');p+=w.numel()*np.dtype(dt).itemsize
            w.copy_(arr1(a.reshape(w.shape)/scale))
    assert p==len(raw) and net.export()==raw
    return net
def prepare(data,ts,cal,s):
    ds=[(r,v)for r,v in data if r['split']==s]
    target=[];sf=[];wd=[];prefer=[];alt=[];weights=[]
    for r,v in ds:
        probs=[val(v[t],t,cal)for t in ts]; target.append(float(np.median(probs)));sf.append(val(v['stockfish'],'stockfish',cal));wd.append(r['observed_wdl'])
        h,l,w=pair(r,v,ts);prefer.append(h);alt.append(l);weights.append(w)
    return dict(x=arr([r['fen']for r,_ in ds]),hi=arr(prefer),lo=arr(alt),w=arr1(weights),target=arr1(target),sf=arr1(sf),wdl=arr1(wd))
def pred(net,features,ids=None):
    x,b=features;return net(x if ids is None else x[ids],b if ids is None else b[ids],True)
@torch.no_grad()
def evaluate(net,d):
    raw=pred(net,d['x']);q=torch.tanh(raw/400);w=d['w'];margin=pred(net,d['lo'])-pred(net,d['hi'])
    return dict(rows=len(q),sf_proxy_mae=float(((q-d['sf']).abs()/2).mean()),
                consensus_proxy_mae=float(((q-d['target']).abs()/2).mean()),game_outcome_brier=float((((q-d['wdl'])/2)**2).mean()),
                preferred_move_beats_alternative=float((((margin>0).float()+.5*(margin==0).float())*w).sum()/w.sum()),mean_abs_raw_eval=float(raw.abs().mean()))
def train_one(tag,ts,data,cal,work):
    base=CORE/'networks/meepo-s5.nnue';torch.manual_seed(240003);torch.cuda.manual_seed_all(240003)
    gen=torch.Generator(device='cuda').manual_seed(240004)
    net=init(base);tr=prepare(data,ts,cal,'train');va=prepare(data,ts,cal,'validation');n=len(tr['sf'])
    base_val=evaluate(net,va);opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.00002,foreach=False)
    steps=0;best=None;history=[];start=time.monotonic()
    for epoch in range(12):
        lr=.00075 if epoch<5 else .00035 if epoch<9 else .00015
        for grp in opt.param_groups:grp['lr']=lr
        order=torch.randperm(n,generator=gen,device='cuda')
        for ix in order.split(64):
            y=.95*tr['target'][ix]+.05*tr['wdl'][ix];p=pred(net,tr['x'],ix)
            values=(torch.tanh(p/400)-y).square().mean()
            hi=pred(net,tr['hi'],ix);lo=pred(net,tr['lo'],ix)
            # Child scores are from the opponent's perspective, so the good child is lower.
            move=(torch.nn.functional.softplus((hi-lo+25)/150)*tr['w'][ix]).mean()
            loss=values+.025*move
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.0);opt.step();steps+=1
        m=evaluate(net,va);history.append(m)
        if best is None or m['sf_proxy_mae']<best[0]:best=(m['sf_proxy_mae'],epoch+1,net.export(),{k:v.detach().clone() for k,v in net.state_dict().items()})
    _,epoch,blob,st=best;net.load_state_dict(st);assert net.export()==blob
    refpath=work/(tag+'.nnue');refpath.write_bytes(blob);ref=Reference(refpath)
    te=prepare(data,ts,cal,'test');testrows=[r for r,v in data if r['split']=='test']
    predicted=pred(net,te['x']).detach().cpu().numpy().astype('int32')
    checked=[ref.evaluate(r['fen'])for r in testrows];assert list(predicted)==checked
    metrics=dict(name=tag,teachers=ts,network_sha256=sha(blob),original_warm_start_sha256=sha(base.read_bytes()),actual_cuda=torch.cuda.get_device_name(),
        optimizer_steps=steps,epochs=12,seed=240003,batch_size=64,train_rows=n,selection='minimum common validation Stockfish probability-proxy MAE; no test or arena selection',selected_epoch=epoch,
        frozen_validation=base_val,validation=evaluate(net,va),frozen_test=evaluate(init(base),te),test=evaluate(net,te),integer_decoder_equal=len(checked),seconds=time.monotonic()-start,history=history)
    writej(work/(tag+'-training.json'),metrics);print(tag,steps,metrics['test'],flush=True)
def main(work,prior):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    assert torch.cuda.is_available() and 'RTX 5080'in torch.cuda.get_device_name(0)
    data,info,rejected,over=load_inputs(work,prior);cal=calibrate(data)
    profile={}
    for s in ['train','validation','test']:
        sub=[(r,v)for r,v in data if r['split']==s]
        cnt=collections.Counter(max(collections.Counter(z['bestmove'] for z in v.values()).values())for _,v in sub)
        profile[s]=dict(rows=len(sub),majority_size=dict(cnt),any_mate=sum(any(z['mate']is not None for z in v.values()) for _,v in sub))
    writej(work/'aggregation.json',dict(calibration=cal,teacher_inputs=info,rejected=rejected,prior_model_overlaps=over,profile=profile))
    for name,ts in [('sf-only',('stockfish',)),('ensemble',TEACHERS)]:train_one(name,ts,data,cal,work)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('prior_data',type=Path);a=p.parse_args();main(a.work,a.prior_data)
