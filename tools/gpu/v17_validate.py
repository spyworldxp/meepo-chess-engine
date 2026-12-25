#!/usr/bin/env python3
"""Component and phase-aware validation; exact independent quantized/Rust parity.

Pure mode compares new/old labels to independently computed integer backbone,
with native gpu-score agreement. Active mode is optional anchor/blend evaluation.
"""
import argparse,collections,json,os,pathlib,subprocess
import numpy as np
from .stream import Data,collate
from .validate import read_model,predict
from .common import digest,safe_relative,write_json_atomic
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);p.add_argument('--split',choices=['validation','test'],required=True);p.add_argument('--engine',required=True,type=pathlib.Path);p.add_argument('--model',type=pathlib.Path);p.add_argument('--active',action='store_true')
 a=p.parse_args();assert a.active or a.model is not None;assert not a.output.exists()
 data=Data(a.data);env={k:v for k,v in os.environ.items()if k!='MEEPO_NNUE_MODEL'}
 if a.model:env['MEEPO_NNUE_MODEL']=str(a.model.resolve())
 mdl=None if a.active else read_model(a.model)
 groups=[];fens=[];want=[];nstatic=0;nrank=0
 # Holdout cohorts are small, still bounded model array math in each <=128 batch.
 for entry in data.shards(a.split):
  comp=entry.get('component','unknown');z=data.load(entry)
  sidecars=[json.loads(x)for x in safe_relative(entry['records_file'],data.root).read_text().splitlines()if x]
  assert len(sidecars)==entry['records'];ro=z['record_offsets']
  for i,r in enumerate(sidecars):
   batch=collate(z,[i]);fs=[r['fen']]if r['kind']=='static'else[c['fen']for c in r['candidates']]
   assert len(fs)==int(ro[i+1]-ro[i])
   offset=len(fens);fens.extend(fs)
   if mdl is not None:want.extend(map(int,predict(mdl,batch)))
   if r['kind']=='static':
    ph=int(batch['phase'][0]);grp='early'if ph>=18 else 'middle'if ph>=11 else 'late';nstatic+=1
    groups.append((comp,grp,r['kind'],offset,len(fs),list(map(float,batch['cp'])),list(map(float,batch['sign']))))
   else:
    grp=r.get('phase_group','unknown');nrank+=1
    groups.append((comp,grp,r['kind'],offset,len(fs),list(map(float,batch['cp'])),list(map(float,batch['sign']))))
 assert groups and len(fens)<=100000,'bounded holdout only'
 cmd='v17-active-score'if a.active else 'gpu-score'
 got=subprocess.run([str(a.engine.resolve()),cmd],input='\n'.join(fens)+'\n',text=True,capture_output=True,check=True,env=env)
 values=list(map(int,got.stdout.split()));assert len(values)==len(fens),(len(values),len(fens))
 if not a.active:assert values==want,'independent quantized/native mismatch'
 stats=collections.defaultdict(lambda:{'static_abs':[],'static_sign':[],'regret':[],'best':[]})
 for comp,phase,kind,off,n,labels,sign in groups:
  pred=np.array(values[off:off+n],dtype='f8');y=np.array(labels)
  for k in ['all',comp,comp+'/'+phase]:
   q=stats[k]
   if kind=='static':
    q['static_abs'].extend(abs(pred-y));q['static_sign'].extend(np.sign(pred)==np.sign(y))
   else:
    ix=int(np.argmax(pred*np.array(sign)));r=max(y)-y[ix]
    q['regret'].append(float(r));q['best'].append(r==0)
 report={'split':a.split,'active_runtime':a.active,'dataset_sha256':data.sha256,'engine_sha256':digest(a.engine),'model_sha256':digest(a.model)if a.model else None,'exact_integer_parity':len(fens)if mdl is not None else None,'static_positions':nstatic,'ranking_roots':nrank,'encoded_positions':len(fens),'groups':{}}
 for k,v in sorted(stats.items()):
  mean=lambda x:float(np.mean(x))if x else None
  report['groups'][k]={'static_positions':len(v['static_abs']),'static_mae_cp':mean(v['static_abs']),'static_sign_agreement':mean(v['static_sign']),'ranking_roots':len(v['regret']),'ranking_regret_cp':mean(v['regret']),'ranking_best_fraction':mean(v['best'])}
 write_json_atomic(a.output,report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
