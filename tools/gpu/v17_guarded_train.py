"""Run one actual RTX 5080 training job, monitor resource thresholds, own-process stop."""
import argparse,csv,json,os,pathlib,shutil,signal,subprocess,sys,time

def sample():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=8)
 row=next(csv.reader([x for x in raw.splitlines()if 'RTX 5080'in x]))
 name=row[0].strip();total,used,util,temp=map(lambda x:int(x.strip()),row[1:])
 mem={}
 with open('/proc/meminfo')as f:
  for ln in f:
   k,vs=ln.split(':',1);mem[k]=int(vs.split()[0])
 return {'gpu_name':name,'gpu_total_mib':total,'gpu_used_mib':used,'gpu_util_pct':util,'gpu_temp_c':temp,'ram_available_mib':mem['MemAvailable']//1024,'swap_used_mib':(mem['SwapTotal']-mem['SwapFree'])//1024,'load_average':list(os.getloadavg())}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=pathlib.Path);p.add_argument('run',type=pathlib.Path);p.add_argument('config',type=pathlib.Path);p.add_argument('warm_start',type=pathlib.Path);p.add_argument('--cpu',default='18,19');p.add_argument('--max-seconds',type=int,default=600);a=p.parse_args()
 assert 1<=a.max_seconds<=600
 assert a.data.is_dir() and a.config.is_file() and a.warm_start.is_file() and not (a.run/'last.pt').exists()
 a.run.mkdir(parents=True,exist_ok=False);out=a.run
 cpus=list(map(int,a.cpu.split(',')));assert 1<=len(cpus)<=2 and len(set(cpus))==len(cpus) and set(cpus)<=os.sched_getaffinity(0)
 def snap():
  s=sample();s['disk_free_gib']=shutil.disk_usage(out).free/2**30;return s
 def unsafe(q):
  return q['gpu_used_mib']>=15500 or q['ram_available_mib']<6144 or q['disk_free_gib']<30
 first=snap();assert not unsafe(first)and first['gpu_temp_c']<82,first
 assert 'RTX 5080'in first['gpu_name']
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
 cmd=['nice','-n','15','taskset','-c',a.cpu,sys.executable,'-m','tools.gpu.train',str(a.data),str(out), '--config',str(a.config),'--device','cuda:0','--precision','bf16','--warm-start',str(a.warm_start)]
 # Trainer accepts output dir already existing, but never overwrite checkpoint.
 begin=time.monotonic();hot=0;failure=None;resources=[]
 with (out/'trainer.log').open('x')as log,(out/'resources.jsonl').open('x')as monitor:
  child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   while True:
    q=snap();q['elapsed_seconds']=time.monotonic()-begin;resources.append(q);monitor.write(json.dumps(q)+'\n');monitor.flush()
    print(json.dumps(q),flush=True)
    hot=hot+1 if q['gpu_temp_c']>=82 else 0
    if unsafe(q)or hot>=3 or q['elapsed_seconds']>a.max_seconds:
     failure='resource or finite wall cap reached';break
    code=child.poll()
    if code is not None:break
    time.sleep(5)
  except BaseException as e:
   failure='monitor failed/interrupted: '+type(e).__name__
  if failure and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=15)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  rc=child.wait()
 report={'elapsed_seconds':time.monotonic()-begin,'returncode':rc,'stopped_reason':failure,'gpu_name':first['gpu_name'],'gpu_max_used_mib':max(x['gpu_used_mib']for x in resources)if resources else None,'gpu_max_temp_c':max(x['gpu_temp_c']for x in resources)if resources else None,'gpu_max_util_pct':max(x['gpu_util_pct']for x in resources)if resources else None,'ram_min_available_mib':min(x['ram_available_mib']for x in resources)if resources else None,'disk_min_free_gib':min(x['disk_free_gib']for x in resources)if resources else None}
 (out/'guard-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 if rc or failure:raise SystemExit(1)
 train=json.loads((out/'training-report.json').read_text());assert train['backend']['device']=='cuda:0'and train['backend']['precision']=='bf16'and train['test_opened']is False
 print('GPU training completed and backend verified',flush=True)
if __name__=='__main__':main()
