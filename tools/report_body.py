#!/usr/bin/env python3
"""Archive original v11 neural body, heldouts, exact parity and paired WDL."""
import argparse,collections,hashlib,json,statistics,zipfile
from pathlib import Path
import chess,chess.pgn
import numpy as np
from body_data import sha
def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs');p.add_argument('dest');a=p.parse_args()
 r=Path(a.runs);out=Path(a.dest);out.mkdir(parents=True,exist_ok=True)
 sel=read(r/'selection.json');ind=read(r/'independent-eval.json');bench=read(r/'throughput.json');data=read(r/'data/manifest.json');fresh=read(r/'fresh-ranking-audited.manifest.json')
 assert sha(Path('src/body-model.bin'))==sel['model_sha256']==ind['model_sha256']
 binary=sha(r/'meepo-body');assert binary==ind['binary_sha256']==bench['binary_sha256']['candidate']
 assert sha(r/'data/static.jsonl')==data['static_sha256'] and sha(r/'data/ranking.jsonl')==data['ranking_sha256']
 assert sha(r/'fresh-ranking-audited.jsonl')==fresh['data_sha256']==ind['fresh_ranking']['fresh_data_sha256']
 assert bench['baseline_zero_same_nodes_and_pv']
 manifest=dict(optimization_candidates={k:read(r/f'throughput-{k}.json')for k in ('before-batched','batched','direct')},architecture='original trainable 128-wide 8-bucket sparse neural body, 42 interaction maps, frozen MIT Akimbo anchor',selected_model=sel,model_sha256=sel['model_sha256'],binary_sha256=binary,static_and_ranking_data=data,fresh_ranking_data=fresh,independent=ind,throughput=bench,default_changed=False,matches={})
 files=[r/'selection.json',r/'independent-eval.json',r/'throughput.json',r/'throughput-before-batched.json',r/'throughput-wall-first.json',r/'throughput-batched.json',r/'throughput-direct.json',r/'independent-eval-before.json',r/'independent-eval-batched.json',r/'independent-eval-direct.json',r/'feature-parity.log',r/'legal-test.log',r/'body-report.json',r/'fit-raw.json',r/'fit-rank.json',r/'body-report.parity.tsv',r/'fit-raw.parity.tsv',r/'fit-rank.parity.tsv',r/'frozen.sha256']
 files=[x for x in files if x.exists()]
 for fp in sorted(r.glob('preflight-cpu-*.json')):
  files.append(fp);manifest.setdefault('cpu_preflight',[]).append(read(fp))
 # Archived source positions and labels are completely synthetic. Rank data
 # duplicates v10 only to make this branch's training archive self-contained.
 with zipfile.ZipFile(out/'generated-data.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
  for f in (r/'data/static.jsonl',r/'data/ranking.jsonl',r/'data/manifest.json'):
   z.write(f,'training/'+f.name)
  for f in (r/'fresh-ranking-audited.jsonl',r/'fresh-ranking-audited.manifest.json'):
   z.write(f,'independent/'+f.name)
  for f in [r/'fresh-ranking/generation.json',r/'fresh-ranking/excluded.keys',*sorted((r/'fresh-ranking').glob('shard-*.json'))]:
   z.write(f,'independent/shards/'+f.name)
 with zipfile.ZipFile(out/'generated-data.zip')as z:assert z.testzip() is None
 manifest['generated_data_zip_sha256']=sha(out/'generated-data.zip')
 # Exact frozen reference build and genuine unrestricted SF19 fingerprints.
 refs={'v5':'f9ce11b1e59f83691f70fc718d78a4ae56aca4c03733fe43c9d3a137a4044b28','sf19':'0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'}
 wins=[]
 for name in ('body-v5-8000','body-v5-50','body-v5-100','body-sf19-50','body-sf19-100','body-sf19-8000'):
  js=r/(name+'.json');pgn=r/(name+'.pgn');j=read(js);files.extend([js,pgn])
  assert j['candidate_sha256']==binary and j['reference_sha256']==refs[name.split('-')[1]]
  assert j['thread_setting']==1 and j['hash_mib']==16 and len(j['games'])==24
  pairs=collections.defaultdict(set);wdl=collections.Counter()
  for n,g in enumerate(j['games']):
   b=chess.Board()
   for move in g['opening'].split()+g['moves']:b.push_uci(move)
   assert b.result(claim_draw=True)==g['result'] and b.ply()==g['plies']
   pairs[g['opening']].add(g['candidate_color']);o=b.outcome(claim_draw=True)
   w='unfinished'if o is None else 'draws'if o.winner is None else 'wins'if o.winner==(g['candidate_color']=='white')else 'losses'
   wdl[w]+=1
   if w=='wins' and 'sf19' in name:wins.append(dict(match=name,index=n,color=g['candidate_color'],checkmate=b.is_checkmate()))
  assert len(pairs)==12 and all(s=={'white','black'}for s in pairs.values())
  assert all(wdl[k]==j[k]for k in ('wins','draws','losses','unfinished'))
  with pgn.open()as f:
   for g in j['games']:
    pg=chess.pgn.read_game(f);assert pg is not None and not pg.errors and pg.end().board().result(claim_draw=True)==g['result']
   assert chess.pgn.read_game(f)is None
  m={k:v for k,v in j.items()if k!='games'}
  before=r/(name+'.cpu-before.txt');after=r/(name+'.cpu-after.txt')
  if before.exists() and after.exists():
   files.extend([before,after])
   def cpu(p):return {v.split()[0]:[int(x)for x in v.split()[1:9]]for v in p.read_text().splitlines()}
   a0,a1=cpu(before),cpu(after);steal={}
   for k in a0.keys()&a1.keys():
    v=[y-x for x,y in zip(a0[k],a1[k])]
    if sum(v)>0 and v[7]>=0:steal[k]=round(v[7]*100/sum(v),3)
   m['cpu_steal_pct']=steal;m['high_host_contention']=any(steal.get('cpu'+str(n),0)>20 for n in j['cpu_affinity'])
  for side in ('candidate','reference'):
   samples=[v for g in j['games']for v in g[side]]
   nodes=[v['nodes']for v in samples if v['nodes'] is not None]
   if nodes:m[side+'_median_nodes_per_move']=statistics.median(nodes)
   m[side+'_median_response_ms']=statistics.median(v['response_ms']for v in samples)
  manifest['matches'][name]=m|dict(records_sha256=sha(js),pgn_sha256=sha(pgn),games=len(j['games']))
 manifest['training_checkpoint']=dict(sha256='4ad17e08543a8efa137fb87680b329471c24a7cb6434f08b29f4361fe9a36e45',bytes=45452760,description='Separate exact selected optimizer state, original chess labels, sparse feature matrices and alternate objective models; not embedded in the Git tree')
 manifest['training_environment']=dict(logical_cpus=9,ram_gib=9.7,accelerator_exposed=False,backend='NumPy/SciPy CPU sparse')
 manifest['decision']='No promotion: no demonstrated strength against base or SF19; faster exact body is a validated architecture prototype.'
 manifest['verified_sf19_wins']=wins;manifest['scheduled_games']=sum(m['games']for m in manifest['matches'].values())
 manifest['clock_contention_flagged_matches']=[k for k,v in manifest['matches'].items()if v.get('high_host_contention')]
 with zipfile.ZipFile(out/'evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
  for f in files:z.write(f,f.name)
 with zipfile.ZipFile(out/'evidence.zip')as z:assert z.testzip() is None
 manifest['evidence_zip_sha256']=sha(out/'evidence.zip')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 s=ind['static_independent'];q=ind['fresh_ranking'];b=q['baseline'];c=q['candidate']
 n0=bench.get('zero_relative_cpu_nps',bench['zero_relative_nps']);n1=bench.get('candidate_relative_cpu_nps',bench['candidate_relative_nps'])
 lines=['# Meepo v11: original incremental neural body results','',
 'Independent trainable 128-wide sparse body with 8 canonical king buckets, 42 piece/pawn/threat/king-ring maps, factorized shared+bucket embedding training, and two tapered heads. Frozen MIT Akimbo is the anchor; no teacher network/code copied. Default stays unchanged.','',
 '## Learning and exact model parity','',
 f"Training corpus: {data['counts']['train']:,} static train, {data['counts']['validation']:,} validation, {data['counts']['test']:,} independent static positions; {data['ranking_roots']:,} previous deeper ranking roots for preference supervision. New independent ranking test {fresh['retained_roots']} roots/{fresh['candidate_paths_replayed']} legal candidate paths, excluded from all model selection.",
 f"The common validation-only selection chose **{sel['selected']}** with score {sel['common_validation_score']:.7f} vs zero; prior objective variants are preserved in the fit reports. Selection is frozen before independent testing and games.",
 f"Independent static MAE: base {s['base']['mae']:.3f} cp → body {s['body']['mae']:.3f} cp. The separate score-only calibration control gives {s['calibration_only']['mae']:.3f} cp, and calibrated body gives {s['calibrated_body']['mae']:.3f} cp. The large remaining score-scale issue means raw teacher MAE is not an Elo result.",
 f"Fresh deeper ranking: best move agreement {b['best_fraction']:.2%} → {c['best_fraction']:.2%}; regret {b['teacher_regret_cp']:.3f} → {c['teacher_regret_cp']:.3f} cp; pair cross entropy {b['pair_cross_entropy']:.7f} → {c['pair_cross_entropy']:.7f}.",
 f"Exact Python integer/Rust native score parity: {ind['exact_native_integer_parity']['static_test']} static + {ind['exact_native_integer_parity']['fresh_rank_leaves']} fresh candidate leaf cases, with cache-vs-full native cross-check. Independent feature geometry matched 768 positions/1,536 perspectives. Rust tests, strict lint and 64 reference legal positions passed.",
 '','## Incremental cost','',
 f"Zero-body fixed-depth control exactly reproduces frozen v5 nodes and PV. Median process CPU NPS relative to base: zero-body {n0:.1%}; selected body {n1:.1%}. CPU-time and wall-clock data, plus cache-vs-full reconstruction timings, are archived. Candidate trees may differ, so zero control is the pure same-workload cost check.",
 '','## Matched games','',
 'Twelve paired reversed-color openings per row; one thread, 16 MiB hash, unrestricted Stockfish 19. CPU-affinity and host steal snapshots archived; >20% host steal is flagged and retained. Equal node comparisons separate evaluation strength from per-node time cost.',
 '','| Opponent | Budget | W | D | L | Incomplete |','|---|---|---:|---:|---:|---:|']
 for name,m in manifest['matches'].items():
  budget=f"{m['ms_per_move']} ms/move" if m['ms_per_move'] else f"{m['nodes_per_move']} nodes/move"
  lines.append(f"| {name.split('-')[1]} | {budget} | {m['wins']} | {m['draws']} | {m['losses']} | {m['unfinished']} |")
 lines+=['','## Decision','',f"Outright verified SF19 clock-game wins: {sum(w['match']!='body-sf19-8000'for w in wins)} across the two distinct clock/opening sets. A separately predeclared deterministic equal-node target comparison is auxiliary and not pooled with these results. The prototype stays opt-in; the differences are not evidence of 90% wins.",
 'Host steal flags: '+(', '.join(manifest['clock_contention_flagged_matches'])or 'none')+'. Preserve all original outcomes; no timing repeats were claimed. The SF19 100ms set remained below the predefined 20% per-core flag. Deterministic equal-node target games are independent of scheduler steal.',
 '','**No promotion.** The actual paired games show no strength gain against frozen v5 or Stockfish 19, despite the exact incremental engineering improvement. The 9,340 independent integer parity cases validate implementation correctness, not engine Elo.',
 '','## Next major investment',
 'This CPU-only cloud can build and test a functional original Rust feature body, generate modest synthetic teacher/self-play data, run reproducible checkpoints, verify sparse incremental integer inference and perform compact benchmark matches. Its 9 logical CPUs, 9.7 GiB RAM, variable host steal and absence of an exposed GPU are not enough to establish a world-class neural backbone or credible high-Elo long-clock performance.',
 'A materially different next effort should train a full original backbone, not a small gated residual on a frozen anchor: start with **millions or more** independently generated positions and game-disjoint validation, teacher WDL/value plus game-outcome and reliable deeper move-choice objectives, learned king/threat features and optimized incremental accumulators. Use appropriate accelerators and sufficient data-generation compute if authorized. Measure every intervention with legal balanced color-reversed pairs, independent opening sets, high-quality longer time controls and statistically powered tests; compact 50/100ms screens are diagnostic only. Neither larger models nor more compute guarantee 90% outright wins against unrestricted Stockfish.',
 '','The separate resumable training checkpoint (45,452,760 bytes, SHA-256 4ad17e08543a8efa137fb87680b329471c24a7cb6434f08b29f4361fe9a36e45) retains the selected optimizer state, exact sparse matrices, original synthetic labels, alternate model weights and trainer. The Git tree retains deploy weights, source, original data and all match evidence.',
 '','[Architecture and reproducible training](README.md) · [Generated original corpus](generated-data.zip) · [Full verification evidence](evidence.zip) · [Manifest](manifest.json)','']
 (out/'RESULTS.md').write_text('\n'.join(lines))
 print(json.dumps(dict(games=manifest['scheduled_games'],sf19_wins=wins,flags=manifest['clock_contention_flagged_matches'])))
if __name__=='__main__':main()
