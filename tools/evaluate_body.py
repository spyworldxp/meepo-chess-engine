#!/usr/bin/env python3
"""Post-selection independent static and fresh deeper ranking evaluation."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from body_data import encode,unpack,read,sha
from train_body import parse_model,qpredict,Ranking,static_metrics
def verify_native(binary,fens,base,delta):
 q=subprocess.run([binary,'body-score'],input='\n'.join(fens)+'\n',capture_output=True,text=True,check=True)
 result=np.array([tuple(map(int,l.split()))for l in q.stdout.splitlines()],'i8')
 assert result.shape==(len(fens),2)
 assert np.array_equal(result[:,0],base) and np.array_equal(result[:,1],delta),np.flatnonzero(result[:,1]!=delta)[:10]
 return len(fens)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('encoder','binary','model','data','selection','fresh_rank','report'):p.add_argument(k)
 a=p.parse_args();folder=Path(a.data)
 selection=json.loads(Path(a.selection).read_text());assert sha(a.model)==selection['model_sha256']
 q=parse_model(Path(a.model).read_bytes());rows=read(folder/'static.jsonl')
 x,b,ph=unpack(folder/'static-features');idx=np.flatnonzero(np.array([r['split']=='test'for r in rows]));y=np.array([r['teacher_cp']for r in rows])
 corr=qpredict(q,x,idx,ph,b)
 static_parity=verify_native(a.binary,[rows[i]['fen']for i in idx],b[idx],corr)
 # Training-only calibration parameters are from the selected fit report,
 # not re-fit using the independent positions.
 run=Path(a.selection).parent;filename={'calibrated':'body-report.json','raw':'fit-raw.json','rank':'fit-rank.json'}[selection['selected']]
 fit=json.loads((run/filename).read_text())
 cal=np.interp(b[idx],fit['calibration']['knots'],fit['calibration']['centers'])
 stat=dict(rows=len(idx),base=static_metrics(y[idx],b[idx]),body=static_metrics(y[idx],b[idx]+corr),calibration_only=static_metrics(y[idx],cal),calibrated_body=static_metrics(y[idx],cal+corr),median_abs_delta=float(np.median(abs(corr))),p95_abs_delta=float(np.percentile(abs(corr),95)))
 fresh=read(a.fresh_rank)
 for r in fresh:r['split']='independent'
 rank=Ranking(fresh);xf,bf,pf=encode(a.encoder,rank.fens);iv=np.arange(len(bf));vf=qpredict(q,xf,iv,pf,bf);fresh_parity=verify_native(a.binary,rank.fens,bf,vf)
 val=rank.metric(rank.cp+rank.sign*vf,'independent');baseline=rank.metric(rank.cp,'independent')
 # Previously inspected v10 test is a historical comparison only.
 old=Ranking(read(folder/'ranking.jsonl'));xo,bo,po=unpack(folder/'ranking-features')
 ri=np.concatenate([old.groups[r]for r in np.where(old.splits=='test')[0]])
 vo=qpredict(q,xo,ri,po,bo);pred=old.cp.copy();pred[ri]+=old.sign[ri]*vo
 report=dict(selected=selection['selected'],model_sha256=sha(a.model),binary_sha256=sha(a.binary),static_independent=stat,fresh_ranking=dict(fresh_data_sha256=sha(a.fresh_rank),baseline=baseline,candidate=val,candidate_leaves=len(rank.fens),median_abs_delta=float(np.median(abs(vf))),p95_abs_delta=float(np.percentile(abs(vf),95))),historical_v10_test=dict(baseline=old.metric(old.cp,'test'),candidate=old.metric(pred,'test')),exact_native_integer_parity=dict(static_test=static_parity,fresh_rank_leaves=fresh_parity),selection=selection)
 Path(a.report).write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items()if k!='selection'},indent=2))
if __name__=='__main__':main()
