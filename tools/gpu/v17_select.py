"""Frozen validation-only V17 standalone selection and fixed hybrid gate."""
import argparse,json,pathlib,statistics
from .common import digest,read_json,write_json_atomic

def metrics(path):
 j=read_json(path)
 assert j['split']=='validation'
 deep=j['groups']['deep'];old=j['groups']['replay']
 assert deep['ranking_roots']>0 and old['static_positions']>0
 return j,dict(deep_roots=deep['ranking_roots'],rank_regret=deep['ranking_regret_cp'],best_fraction=deep['ranking_best_fraction'],prior_static=old['static_positions'],prior_static_mae=old['static_mae_cp'])
def select(a):
 checks={}
 for name in ['v15','A','B']:
  report,value=metrics(getattr(a,name))
  assert report['exact_integer_parity']==report['encoded_positions'] and not report['active_runtime']
  checks[name]=value|{'report_sha256':digest(getattr(a,name)),'dataset_sha256':report['dataset_sha256'],'model_sha256':report['model_sha256']}
 base=checks['v15']
 for r in checks.values():
  assert all(r[k]==base[k]for k in ['deep_roots','prior_static','dataset_sha256'])
 order=sorted(['A','B'],key=lambda n:(checks[n]['rank_regret'],checks[n]['prior_static_mae'],n))
 eligible=[n for n in order if checks[n]['prior_static_mae']<=1.10*base['prior_static_mae']]
 chosen=(eligible or order)[0]
 report={'variant':chosen,'passed_static_guard':bool(eligible),'threshold':1.10*base['prior_static_mae'],'checks':checks,'decision':'lower new deep validation regret among candidates passing prior static MAE <=1.10 V15; otherwise lowest-regret experimental failed-gate research variant; tie lower prior MAE then A','test_used':False}
 write_json_atomic(a.out,report);print(json.dumps(report,indent=2))
def hybrid(a):
 anchor,x=metrics(a.anchor);hybrid,y=metrics(a.hybrid)
 assert anchor['active_runtime']is True and hybrid['active_runtime']is True
 assert anchor['dataset_sha256']==hybrid['dataset_sha256'] and x['deep_roots']==y['deep_roots'] and x['prior_static']==y['prior_static']
 bench=read_json(a.timing); assert len(bench['anchor_seconds'])==5 and len(bench['hybrid_seconds'])==5
 ratio=statistics.median(bench['hybrid_seconds'])/statistics.median(bench['anchor_seconds'])
 checks={'rank_strictly_better_than_anchor':y['rank_regret']<x['rank_regret'],'static_mae_within_105pct_anchor':y['prior_static_mae']<=1.05*x['prior_static_mae'],'fixed_depth_time_within_120pct_anchor':ratio<=1.2}
 report={'eligible_for_screen':all(checks.values()),'checks':checks,'anchor':x,'hybrid':y,'timing_ratio':ratio,'anchor_report_sha256':digest(a.anchor),'hybrid_report_sha256':digest(a.hybrid),'timing_sha256':digest(a.timing),'test_used':False}
 write_json_atomic(a.out,report);print(json.dumps(report,indent=2))
def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
 for mode,fields in [('standalone',['v15','A','B','out']),('hybrid',['anchor','hybrid','timing','out'])]:
  cmd=s.add_parser(mode)
  for k in fields:cmd.add_argument('--'+k,type=pathlib.Path,required=True)
 a=p.parse_args();assert not a.out.exists()
 (select if a.mode=='standalone'else hybrid)(a)
if __name__=='__main__':main()
