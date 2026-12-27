"""Offline depth-11 search accounting. Profile builds only; never use in games."""
import argparse,collections,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('stable');p.add_argument('combined');p.add_argument('out',type=Path);a=p.parse_args()
doc={}
for name in ['stable','combined']:
    r=subprocess.run([getattr(a,name),'bench','11'],text=True,capture_output=True,check=True)
    data=[dict((k,int(v)) for k,v in re.findall(r'(\w+): (\d+)',line)) for line in r.stderr.splitlines() if line.startswith('meepo-profile')]
    assert len(data)==4
    overall=collections.Counter()
    for row in data: overall.update(row)
    nodes=int(re.search(r'bench nodes (\d+)',r.stdout)[1])
    assert overall['q_nodes']+overall['full_nodes']==nodes
    doc[name]={'roots':data,'total':dict(overall),'nodes':nodes,'q_node_share':overall['q_nodes']/nodes}
a.out.write_text(json.dumps(doc,indent=2)+'\n')
print([(k,x['nodes'],x['total']['q_hit'],x['q_node_share']) for k,x in doc.items()])
