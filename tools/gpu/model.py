"""Independent full NNUE backbone and portable torch device selection.
No pretrained anchor weights are used by this model.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as tf
from .common import F,INPUT,BUCKETS,QA,QO,CPS

def resolve_device(request,precision):
 has_cuda=torch.cuda.is_available()
 has_xpu=hasattr(torch,'xpu')and torch.xpu.is_available()
 if request=='auto':request='cuda'if has_cuda else 'xpu'if has_xpu else 'cpu'
 if request=='rocm':
  if not has_cuda or not torch.version.hip:raise RuntimeError('ROCm requested but this PyTorch wheel/device has no HIP accelerator')
  request='cuda'
 if request.startswith('cuda')and not has_cuda:raise RuntimeError('CUDA/HIP requested but unavailable; install matching torch accelerator wheel or use --device cpu')
 if request.startswith('xpu')and not has_xpu:raise RuntimeError('XPU requested but unavailable; install matching torch XPU wheel or use --device cpu')
 d=torch.device(request)
 if d.type not in ('cpu','cuda','xpu'):raise ValueError('supported devices: cpu, cuda[:n], rocm, xpu[:n], auto')
 if precision=='auto':
  precision=('bf16'if torch.cuda.is_bf16_supported()else 'fp16')if d.type=='cuda'else 'fp32'
 if precision not in ('fp32','bf16','fp16'):raise ValueError(precision)
 if precision=='fp16'and d.type!='cuda':raise ValueError('fp16 GradScaler path requires CUDA/HIP; CPU/XPU use fp32 or bf16')
 if precision=='bf16'and d.type=='cuda'and not torch.cuda.is_bf16_supported():raise ValueError('device does not report bfloat16 support')
 return d,precision

class Backbone(nn.Module):
 def __init__(self,width=512):
  super().__init__()
  if width%16 or not 32<=width<=1024:raise ValueError('width must be 32..1024 and multiple of 16')
  self.width=width
  self.shared=nn.EmbeddingBag(F,width,mode='sum',include_last_offset=True)
  self.bucket=nn.EmbeddingBag(INPUT,width,mode='sum',include_last_offset=True)
  self.bias=nn.Parameter(torch.full((width,),.35))
  self.output=nn.Parameter(torch.empty(width,2))
  self.tempo=nn.Parameter(torch.full((2,),.02))
  nn.init.normal_(self.shared.weight,0,.017);nn.init.normal_(self.bucket.weight,0,.006)
  nn.init.normal_(self.output,0,.035)
 def forward(self,ids,offsets,phase,material,precision='fp32'):
  # FP32 sparse accumulation regardless of AMP. The tiny dense output head
  # may use hardware-supported autocast; scores and all losses return FP32.
  with torch.autocast(device_type=ids.device.type,enabled=False):
   x=self.shared(ids.remainder(F),offsets)+self.bucket(ids,offsets)+self.bias
   h=x.clamp(0.,1.).square()
   delta=h[0::2]-h[1::2]
  dtype=torch.bfloat16 if precision=='bf16'else torch.float16
  with torch.autocast(device_type=ids.device.type,dtype=dtype,enabled=precision!='fp32'):
   heads=delta @ self.output
  heads=heads.float()+self.tempo.float()
  p=phase.float()/24.
  return material.float()+CPS*(heads[:,0]*p+heads[:,1]*(1-p))
 @torch.no_grad()
 def clamp(self):
  self.shared.weight.clamp_(-.45,.45);self.bucket.weight.clamp_(-.45,.45)
  self.bias.clamp_(-1.9,1.9);self.output.clamp_(-1.99,1.99);self.tempo.clamp_(-1.99,1.99)

def wdl_from_cp(cp):
 # Explicit smooth three-class target with draw margin; actual teacher WDL
 # replaces it when available. This is a training transform, not an Elo claim.
 win=torch.sigmoid((cp-80.)/160.)
 loss=torch.sigmoid((-cp-80.)/160.)
 draw=(1.-win-loss).clamp_min(1e-6)
 out=torch.stack((win,draw,loss),dim=-1)
 return out/out.sum(dim=-1,keepdim=True)
def loss_components(pred,b):
 static=b['static'];zero=pred.sum()*0.
 if static.any():
  ps=pred[static];cp=b['cp'][static]
  cp_loss=tf.smooth_l1_loss(ps/CPS,cp/CPS,beta=.5)
  wdl=b['wdl'][static];actual=(wdl[:,0]>=0)
  desired=torch.where(actual[:,None],wdl,wdl_from_cp(cp))
  pp=wdl_from_cp(ps).clamp_min(1e-7)
  wdl_loss=-(desired*pp.log()).sum(dim=1).mean()
  games=b['outcome'][static];known=torch.isfinite(games)
  if known.any():
   o=games[known];goal=torch.stack(((o==1).float(),(o==.5).float(),(o==0).float()),dim=-1)
   outcome_loss=-(goal*pp[known].log()).sum(dim=1).mean()
  else:outcome_loss=zero
 else:
  cp_loss=wdl_loss=outcome_loss=zero
  actual=torch.zeros(0,dtype=torch.bool,device=pred.device);known=actual
 pi,pj=b['pair_i'],b['pair_j']
 if pi.numel():
  r=pred*b['sign'];logits=(r[pi]-r[pj])/96.
  targets=torch.sigmoid(b['pair_gap']/65.)
  each=tf.binary_cross_entropy_with_logits(logits,targets,reduction='none')
  rank_loss=(each*b['pair_weight']).sum()/b['pair_weight'].sum().clamp_min(1.)
 else:rank_loss=zero
 terms=dict(cp=cp_loss,wdl=wdl_loss,outcome=outcome_loss,ranking=rank_loss)
 counts=dict(static=int(static.sum()),teacher_wdl=int(actual.sum()),outcomes=int(known.sum()),pairs=int(pi.numel()))
 return terms,counts
