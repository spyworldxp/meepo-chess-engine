#!/usr/bin/env python3
import subprocess,sys
from pathlib import Path
lines=[x.split('\t') for x in Path(sys.argv[2]).read_text().splitlines()]
out=subprocess.run([sys.argv[1],'threat-features'],input='\n'.join(x[0] for x in lines)+'\n',text=True,capture_output=True,check=True)
prediction=[tuple(map(int,l.split()[:2])) for l in out.stdout.splitlines()]
assert prediction==[(int(b),int(d)) for _,b,d in lines]
print('Rust vs exported quantized Python scores:',len(lines),'/',len(lines))
