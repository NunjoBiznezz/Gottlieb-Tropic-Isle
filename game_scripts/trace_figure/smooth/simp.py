import sys,re; sys.path.insert(0,'s')
from fit import simplify_d
import numpy as np
Z=np.load('new.npz')
src,dst,E=sys.argv[1],sys.argv[2],float(sys.argv[3])
s=open(src).read(); res={}
for k in [k for k in Z.files if k!='fig']:
  m=re.search(r'(<path\s+id="%s-fill"[^>]*?\sd=")([^"]*)(")'%k,s,re.S)
  d2,n=simplify_d(m.group(2),E=E); res[k]=n
  s=s[:m.start(2)]+d2+s[m.end(2):]
open(dst,'w').write(s); print(res,sum(res.values()))
