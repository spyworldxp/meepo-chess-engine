#!/usr/bin/env python3
"""Portable resumable GPU/CPU training; test split never opened here."""
import argparse,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from .common import hash_json,read_json,write_json_atomic,digest
from .model import Backbone,resolve_device,loss_components
from .stream import Data,to_torch

def config(path):return read_json(path)
def atomic_torch(path,obj):
 tmp=Path(str(path)+f'.{os.getpid()}.tmp')
 with tmp.open('xb')as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def rng_state():
 # Pure tensors/primitives for weights_only safe loading and portability.
 return dict(python=random.getstate(),numpy=json.dumps([np.random.get_state()[0],np.random.get_state()[1].tolist(),int(np.random.get_state()[2]),int(np.random.get_state()[3]),float(np.random.get_state()[4])]),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()if torch.cuda.is_available()else [],xpu=torch.xpu.get_rng_state_all()if hasattr(torch,'xpu')and torch.xpu.is_available()else [])
def restore_rng(r,device,seed,step):
 random.setstate(r['python']);n=json.loads(r['numpy']);np.random.set_state((n[0],np.array(n[1],dtype='u4'),n[2],n[3],n[4]));torch.set_rng_state(r['torch'].cpu())
 if device.type=='cuda':
  if len(r['cuda'])==torch.cuda.device_count():torch.cuda.set_rng_state_all(r['cuda'])
  else:torch.cuda.manual_seed_all(seed+step)
 if device.type=='xpu'and hasattr(torch.xpu,'set_rng_state_all'):
  if len(r.get('xpu',[]))==torch.xpu.device_count():torch.xpu.set_rng_state_all(r['xpu'])
  else:torch.xpu.manual_seed_all(seed+step)
def weighted(terms,cfg):return sum(cfg['loss_weights'][k]*v for k,v in terms.items())
@torch.no_grad()
def assess(model,data,split,cfg,device,precision):
 model.eval();sums={k:0. for k in cfg['loss_weights']};counts={k:0 for k in sums};n=0;best=[];reg=[];mae=0.;nstatic=0;actual=0
 for raw in data.batches(split,cfg['seed'],0,cfg['batch_positions'],shuffle=False):
  b=to_torch(raw,device);pred=model(b['ids'],b['offsets'],b['phase'],b['material'],precision)
  terms,c=loss_components(pred,b);n+=1;actual+=c['teacher_wdl'];cnt=dict(cp=c['static'],wdl=c['static'],outcome=c['outcomes'],ranking=c['pairs'])
  for k,v in terms.items():sums[k]+=float(v)*cnt[k];counts[k]+=cnt[k]
  vals=pred.cpu().numpy();mask=raw['static'];mae+=float(np.abs(vals[mask]-raw['cp'][mask]).sum());nstatic+=int(mask.sum())
  for a,b0 in raw['groups']:
   y=raw['cp'][a:b0];q=vals[a:b0]*raw['sign'][a:b0];r=float(max(y)-y[np.argmax(q)]);best.append(r==0);reg.append(r)
 metrics={k:sums[k]/max(1,counts[k])for k in sums}
 return dict(split=split,loss=sum(cfg['loss_weights'][k]*v for k,v in metrics.items()),components=metrics,counts=counts,teacher_wdl_positions=actual,static_mae_cp=mae/max(1,nstatic),ranking_roots=len(reg),best_choice_fraction=float(np.mean(best))if best else None,rank_regret_cp=float(np.mean(reg))if reg else None,batches=n)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('data');p.add_argument('out');p.add_argument('--config',required=True);p.add_argument('--device',default='auto');p.add_argument('--precision',default='auto');p.add_argument('--resume',help='trusted own last.pt')
 p.add_argument('--allow-backend-change',action='store_true',help='permit CPU/GPU or AMP change; preserves model/optimizer/order, not bitwise numerical equivalence')
 p.add_argument('--warm-start',help='trusted checkpoint weights for a new/expanded dataset with the same width; fresh optimizer and sampler, not exact resume')
 p.add_argument('--stop-after-steps',type=int,default=0,help='test/checkpoint pause after this cumulative optimizer step')
 a=p.parse_args();cfg=config(a.config);data=Data(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);d,precision=resolve_device(a.device,a.precision)
 # Epoch count can extend after a checkpoint; LR is constant. These are the
 # actual invariant trajectory settings, excluding device/threads and save cadence.
 invariants={k:v for k,v in cfg.items()if k not in ('epochs','save_every','threads','deterministic')}
 code={name:digest(Path(__file__).parent/name)for name in ('train.py','model.py','stream.py','common.py')}
 fingerprint=hash_json(dict(data_sha256=data.sha256,settings=invariants,code_sha256=code))
 if a.resume and a.warm_start:raise ValueError('choose exact resume or warm-start, not both')
 if cfg['epochs']<1 or cfg['batch_positions']<4 or cfg['save_every']<1 or not 1<=cfg.get('deep_rank_repeats',1)<=32:raise ValueError('invalid training config')
 assert set(cfg['loss_weights'])=={'cp','wdl','outcome','ranking'} and all(x>=0 for x in cfg['loss_weights'].values())and sum(cfg['loss_weights'].values())>0
 torch.set_num_threads(cfg.get('threads',1))
 deterministic=bool(cfg.get('deterministic',d.type=='cpu'))
 torch.use_deterministic_algorithms(deterministic)
 random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
 model=Backbone(cfg['width']).to(d);opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
 scaler=torch.amp.GradScaler('cuda',enabled=(d.type=='cuda'and precision=='fp16'))
 backend=dict(device=str(d),precision=precision,torch=str(torch.__version__),hip=getattr(torch.version,'hip',None),cuda=getattr(torch.version,'cuda',None),deterministic=deterministic)
 ep=0;next_batch=0;step=0;best=float('inf');history=[];migrations=[];warm_parent=None
 if a.resume:
  # Only load an owner-generated/trusted checkpoint. weights_only forbids
  # executing arbitrary pickled custom classes.
  q=torch.load(a.resume,map_location='cpu',weights_only=True)
  assert q['schema']=='meepo-gpu-checkpoint-v1'and q['fingerprint']==fingerprint,'data or immutable training config mismatch'
  old=q['backend']
  if old!=backend:
   if not a.allow_backend_change:raise RuntimeError(f'backend changed ({old} -> {backend}); pass --allow-backend-change to resume with preserved state')
   migrations=list(q.get('migrations',[]))+[dict(step=q['step'],from_backend=old,to_backend=backend)]
  else:migrations=list(q.get('migrations',[]))
  model.load_state_dict(q['model']);opt.load_state_dict(q['optimizer'])
  # PyTorch maps optimizer tensors for parameters to their device on load.
  if old['precision']==precision and old['device'].split(':')[0]==str(d).split(':')[0] and scaler.is_enabled():scaler.load_state_dict(q['scaler'])
  ep=int(q['epoch']);next_batch=int(q['next_batch']);step=int(q['step']);best=float(q['best']);history=list(q['history'])
  warm_parent=q.get('warm_parent_checkpoint_sha256')
  restore_rng(q['rng'],d,cfg['seed'],step)
  print(f'resumed epoch={ep} next_batch={next_batch} step={step}',flush=True)
 else:
  if (out/'last.pt').exists():raise FileExistsError('existing checkpoint; pass --resume')
  if a.warm_start:
   q=torch.load(a.warm_start,map_location='cpu',weights_only=True)
   assert q['schema']=='meepo-gpu-checkpoint-v1'and q['config']['width']==cfg['width'],'warm-start architecture mismatch'
   model.load_state_dict(q['model']);warm_parent=digest(a.warm_start)
   print('warm-started existing model weights; new dataset/sampler and optimizer',flush=True)
 def state(epoch,nxt):
  return dict(schema='meepo-gpu-checkpoint-v1',fingerprint=fingerprint,code_sha256=code,warm_parent_checkpoint_sha256=warm_parent,config=cfg,backend=backend,data_sha256=data.sha256,model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),epoch=epoch,next_batch=nxt,step=step,best=best,history=history,migrations=migrations)
 print(json.dumps(dict(backend=backend,params=sum(x.numel()for x in model.parameters()),fingerprint=fingerprint)),flush=True)
 while ep<cfg['epochs']:
  model.train();st=time.monotonic()
  for bi,raw in enumerate(data.batches('train',cfg['seed'],ep,cfg['batch_positions'],deep_rank_repeats=cfg.get('deep_rank_repeats',1))):
   if bi<next_batch:continue
   b=to_torch(raw,d);opt.zero_grad(set_to_none=True)
   pred=model(b['ids'],b['offsets'],b['phase'],b['material'],precision)
   terms,_=loss_components(pred,b);loss=weighted(terms,cfg)
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('clip_grad',2.))
   scaler.step(opt);scaler.update();model.clamp();step+=1
   if step%cfg['save_every']==0 or (a.stop_after_steps and step>=a.stop_after_steps):atomic_torch(out/'last.pt',state(ep,bi+1))
   if a.stop_after_steps and step>=a.stop_after_steps:
    print(f'paused at step {step}, epoch {ep}, next_batch {bi+1}',flush=True);return
  val=assess(model,data,'validation',cfg,d,precision);history.append(dict(epoch=ep+1,step=step,**val))
  improved=val['loss']<best
  if improved:best=val['loss']
  ep+=1;next_batch=0
  if improved:atomic_torch(out/'best.pt',state(ep,0))
  atomic_torch(out/'last.pt',state(ep,0))
  print(f'epoch {ep} step {step} validation {val["loss"]:.6f} time {time.monotonic()-st:.2f}s',flush=True)
 write_json_atomic(out/'training-report.json',dict(fingerprint=fingerprint,data_sha256=data.sha256,config=cfg,backend=backend,history=history,best_validation_loss=best,migrations=migrations,code_sha256=code,warm_parent_checkpoint_sha256=warm_parent,checkpoint_sha256=digest(out/'last.pt'),best_checkpoint_sha256=digest(out/'best.pt'),test_opened=False))
if __name__=='__main__':main()
