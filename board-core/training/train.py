"""Train & export the original 4x768x32 shared feature transformer, local CUDA only."""
import argparse, hashlib, io, json, os, platform, time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn

def tensor(x):
    return torch.as_tensor(x,device='cuda')

def ste(x,scale):
    return x+(torch.round(x*scale)/scale-x).detach()

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Parameter(torch.randn(4,768,32)*0.08)
        self.hidden=nn.Parameter(torch.ones(32)*1.6)
        self.out=nn.Parameter(torch.randn(64)*0.35)
        self.bias=nn.Parameter(torch.zeros(()))
    def forward(self,x,b,quant):
        e,h,o,z=self.emb,self.hidden,self.out,self.bias
        if quant:
            e=ste(e,32); h=ste(h,32); o=ste(o,256); z=ste(z,64)
        # Project every bucket in one dense matmul; gather only the two active ones.
        both=(x.float().reshape(-1,768)@e.transpose(0,1).reshape(768,128)).reshape(-1,4,32)
        pair=both[torch.arange(len(both),device='cuda'),b.reshape(-1)]
        q=(pair+h).clamp(0,127/32).reshape(-1,64)
        cp=(q*o).sum(dim=1)*128+z
        # Use exact integer-toward-zero inference semantics for QAT forward.
        return cp+(cp.trunc()-cp).detach() if quant else cp
    def export(self):
        return b''.join([b'MEEPNN01',to_bytes(self.emb,32,'<i2'),to_bytes(self.hidden,32,'<i2'),
                         to_bytes(self.out,256,'<i2'),to_bytes(self.bias,64,'<i4')])

def to_bytes(t,scale,dtype):
    a=np.rint(t.detach().cpu().numpy()*scale)
    lim=np.iinfo(dtype)
    assert np.all(np.isfinite(a)) and np.all((a>=lim.min)&(a<=lim.max))
    return a.astype(dtype).tobytes()

def get_data(path):
    with np.load(path) as f:
        n=len(f['cp']); a=torch.zeros(n,2,769,dtype=torch.uint8,device='cuda')
        for s in range(0,n,8192):
            # Only duplicate is discarded padding. Avoid a non-deterministic repeated
            # scatter by constructing directly with a defined reduction (amax).
            ix=tensor(f['idx'][s:s+8192]).long()
            a[s:s+8192].scatter_reduce_(2,ix,torch.ones_like(ix,dtype=torch.uint8),reduce='amax')
        return (a[:,:,:768],tensor(f['bucket']).long(),tensor(f['cp']).float(),f['mat'].astype(float),f['src'])

def stats(pred,cp):
    err=pred-cp
    return dict(rows=len(cp),mean_absolute_cp=float(np.mean(abs(err))),
                median_absolute_cp=float(np.median(abs(err))),
                clipped_mae_cp=float(np.mean(abs(np.clip(pred,-1000,1000)-np.clip(cp,-1000,1000)))),
                win_proxy_mae=float(np.mean(abs((np.tanh(pred/400)-np.tanh(cp/400))/2))),
                rmse_cp=float(np.sqrt(np.mean(err**2))))
@torch.no_grad()
def evaluate(net,d):
    x,b,y,material,src=d
    pred=torch.cat([net(x[k:k+1024],b[k:k+1024],True) for k in range(0,len(x),1024)]).cpu().numpy().astype('float64')
    return pred,stats(pred,y.cpu().numpy().astype('float64'))
def run(a):
    assert torch.cuda.is_available() and 'RTX 5080' in torch.cuda.get_device_name()
    if torch.cuda.mem_get_info()[0] < 1250*1024**2: raise RuntimeError('insufficient free VRAM')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    begin=time.monotonic(); ds={s:get_data(a.data/(s+'.npz'))for s in ['train','validation']}
    net=Model().cuda(); init_sha=hashlib.sha256(net.export()).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=0.000025,foreach=False)
    x,b,y,_,src=ds['train']
    local=tensor(np.flatnonzero(src)); gen=torch.Generator(device='cuda').manual_seed(a.seed+1)
    # Slightly oversample independent SF19 training games, never validation/test.
    ids=torch.cat([torch.arange(len(x),device='cuda'),local.repeat(3)])
    a.out.mkdir(parents=True,exist_ok=True); best=None; history=[]; steps=0
    for epoch in range(a.epochs):
        if time.monotonic()-begin>360: raise RuntimeError('6 min local GPU budget exhausted')
        lr=.005 if epoch<4 else (.003 if epoch<8 else .0015 if epoch<12 else .0007)
        for g in opt.param_groups:g['lr']=lr
        perm=ids[torch.randperm(len(ids),generator=gen,device='cuda')]
        losses=[]; quant=epoch>=3
        for j in range(0,len(ids),a.batch):
            ii=perm[j:j+a.batch]; p=net(x[ii],b[ii],quant); target=y[ii]
            prob=(torch.tanh(p/400)-torch.tanh(target/400)).square().mean()
            cp=nn.functional.smooth_l1_loss(p/500,target.clamp(-1000,1000)/500,beta=.3)
            loss=0.65*prob+0.35*cp
            opt.zero_grad(set_to_none=True);loss.backward(); opt.step(); losses.append(loss.detach());steps+=1
        vpred,metric=evaluate(net,ds['validation'])
        row=dict(epoch=epoch+1,lr=lr,qat=quant,avg_loss=torch.stack(losses).mean().item(),validation=metric)
        history.append(row)
        if best is None or metric['win_proxy_mae']<best['validation']['win_proxy_mae']:
            best=row; blob=net.export()
            candidate={k:v.detach().clone() for k,v in net.state_dict().items()}
        print('epoch',epoch+1,'validation proxy MAE',metric['win_proxy_mae'],'clipped CP MAE',metric['clipped_mae_cp'],flush=True)
    net.load_state_dict(candidate)
    assert net.export()==blob
    ds['test']=get_data(a.data/'test.npz')
    panel={}
    for s in ('validation','test'):
        pred,metric=evaluate(net,ds[s]); cp=ds[s][2].cpu().numpy().astype('float64')
        panel[s]=dict(network=metric,material=stats(ds[s][3],cp),zero=stats(np.zeros_like(cp),cp))
    sha=hashlib.sha256(blob).hexdigest()
    tmp=a.model.with_suffix('.tmp'); tmp.write_bytes(blob); tmp.replace(a.model)
    report=dict(seed=a.seed,epochs=a.epochs,steps=steps,batch=a.batch,examples_per_epoch=len(ids),row_count=len(x),
                torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                elapsed_seconds=time.monotonic()-begin,deterministic_algorithms=True,matmul_precision='highest',tensor_float32=False,
                initialization_sha256=init_sha,model_sha256=sha,bytes=len(blob),selection='lowest validation mean absolute tanh/2 proxy error; test first evaluated after selection',best_epoch=best['epoch'],history=history,heldout=panel)
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print('finished',sha,'seconds',report['elapsed_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','out','model']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,default=2305001);p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--epochs',type=int,default=16);run(p.parse_args())
