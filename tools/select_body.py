#!/usr/bin/env python3
"""Select frozen nonzero body candidate using the common validation metric."""
import argparse,json,shutil
from pathlib import Path
from body_data import sha
def main():
 p=argparse.ArgumentParser();p.add_argument('runs');p.add_argument('model');p.add_argument('report');a=p.parse_args()
 r=Path(a.runs);choices=[]
 for name,report in [('calibrated','body-report.json'),('raw','fit-raw.json'),('rank','fit-rank.json')]:
  j=json.loads((r/report).read_text());model=r/f'model-{name}.bin';assert sha(model)==j['model_sha256']
  s=j['static']['validation'];v=j['ranking']['validation']
  loss=v['candidate']['pair_cross_entropy']-v['baseline']['pair_cross_entropy']+.05*(s['calibrated_body']['mae']-s['calibration_only']['mae'])/400
  choices.append(dict(name=name,model_sha256=j['model_sha256'],score=loss,rank_validation=v,static_validation=s,best_epoch=j['best_epoch'],best_gain=j['best_gain']))
 best=min(choices,key=lambda q:q['score'])
 shutil.copyfile(r/f'model-{best["name"]}.bin',a.model);assert sha(a.model)==best['model_sha256']
 out=dict(selected=best['name'],model_sha256=best['model_sha256'],common_validation_score=best['score'],zero_score=0,validation_eligible=best['score']<0,criterion='difference in validation pair cross entropy plus 0.05*calibrated static MAE difference /400',all_candidates=choices)
 Path(a.report).write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items()if k!='all_candidates'}))
if __name__=='__main__':main()
