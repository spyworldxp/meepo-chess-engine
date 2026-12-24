#!/usr/bin/env python3
"""Export a trusted own training checkpoint as exact portable MGPU0001."""
import argparse,json,struct
from pathlib import Path
import numpy as np,torch
from .common import *
def quantize(checkpoint):
 q=torch.load(checkpoint,map_location='cpu',weights_only=True)
 assert q['schema']=='meepo-gpu-checkpoint-v1'
 w=q['config']['width'];s=q['model'];shared=s['shared.weight'].numpy();bucket=s['bucket.weight'].numpy()
 assert shared.shape==(F,w)and bucket.shape==(INPUT,w)
 fused=bucket.reshape(BUCKETS,F,w)+shared
 def quant(a,scale,bound):
  x=np.rint(a*scale)
  if not np.isfinite(x).all()or np.max(np.abs(x))>bound:raise ValueError('unbounded model; refuse unsafe integer export')
  return x.astype('<i2')
 return w,quant(fused.reshape(INPUT,w),QA,64),quant(s['bias'].numpy(),QA,128),quant(s['output'].numpy().T,QO,512),quant(s['tempo'].numpy(),QO,512),q
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint');p.add_argument('model');a=p.parse_args()
 w,rows,bias,output,tempo,q=quantize(a.checkpoint)
 out=Path(a.model);out.parent.mkdir(parents=True,exist_ok=True);raw=b'MGPU0001'+struct.pack('<6H',w,MAPS,BUCKETS,QA,QO,0)+rows.tobytes()+bias.tobytes()+output.tobytes()+tempo.tobytes()
 tmp=out.with_name(out.name+'.tmp');tmp.write_bytes(raw);tmp.replace(out)
 manifest=dict(model_sha256=digest(out),checkpoint_sha256=digest(a.checkpoint),width=w,maps=MAPS,buckets=BUCKETS,qa=QA,qo=QO,bytes=len(raw),training_fingerprint=q['fingerprint'],validation_loss=q['best'],format='MGPU0001')
 write_json_atomic(out.with_suffix('.manifest.json'),manifest);print(json.dumps(manifest))
if __name__=='__main__':main()
