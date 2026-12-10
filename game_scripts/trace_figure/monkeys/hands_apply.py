"""Step 3: splice new.npz into the SVG; nodes outside the hand zones are kept exactly.
Run in the scratch folder: python3 hands_apply.py <in.svg> <out.svg>"""
import re,sys,numpy as np,cv2,json
from scipy import ndimage as ndi
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from hands_splice import splice,trace_mask,polys
from shapely.ops import unary_union
S=2
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
dil=lambda m,k:cv2.dilate(u8(m),disk(k)).astype(bool)
ero=lambda m,k:cv2.erode(u8(m),disk(k)).astype(bool)
up=lambda m:cv2.resize(u8(m),None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST).astype(bool)
src,dst=sys.argv[1],sys.argv[2]
txt=open(src).read()
N=np.load('new.npz'); M0=dict(np.load('old.npz'))
SKIN={'red':'yellow','blue':'tan','green':'tan'}; BODY={'red':'red','blue':'blue','green':'green'}
TRAP=4*S
report={}
for mn in ['red','blue','green']:
  Z=N['Z_'+mn]; bk=N['black_'+mn]; sk=N['skin_'+mn]; bd=N['body_'+mn]
  fig=bk|sk|bd
  Zp=trace_mask(Z,S,blur=1.0).simplify(0.3)
  oldsil=np.zeros_like(Z)
  for k in M0:
    if k.endswith(f'-{mn}-monkey'): oldsil|=up(M0[k])
  comb=(oldsil&~Z)|(fig&Z)
  new={
    f'black-{mn}-monkey':bk,
    f'{SKIN[mn]}-{mn}-monkey':(sk|(bk&dil(sk,TRAP))|(bd&dil(sk,S)))&Z,
    f'{BODY[mn]}-{mn}-monkey':(bd|(bk&dil(bd,TRAP)))&Z,
    f'white-{mn}-monkey':ero(comb,2*S)&Z,
  }
  # every other layer of this monkey: cleared inside the zone
  for k in M0:
    if k.endswith(f'-{mn}-monkey') and k not in new and (up(M0[k])&Z).any(): new[k]=np.zeros_like(Z); print('clearing',k,(up(M0[k])&Z).sum())
  band=Z&dil(~Z,3*S)
  for pid,m in new.items():
    o=up(M0[pid]); m=m.copy(); m[band]=o[band]; m=np.where(Z,m,o)
    mt=re.search(r'<path\b[^>]*?id="%s"[^>]*?/>'%re.escape(pid),txt,re.S)
    dm=re.search(r'\bd="([^"]*)"',mt.group(0))
    d2,n=splice(dm.group(1),m,Zp,S)
    if n is None: continue
    newtag=mt.group(0)[:dm.start(1)]+d2+mt.group(0)[dm.end(1):]
    txt=txt[:mt.start()]+newtag+txt[mt.end():]
    report[pid]=n; print(pid,n,flush=True)
open(dst,'w').write(txt)
json.dump(report,open('report.json','w'))
