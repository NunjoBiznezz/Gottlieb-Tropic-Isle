# yellow band below the sling (board units: 300 = 1in from the board's top-left corner) -> <side>_band.json
import numpy as np,json,sys
from svgpathtools import parse_path,Path,Line
side=sys.argv[1]
OVER=0.03*300     # yellow runs this far under the (not yet drawn) blue water and brown centre
L=json.load(open('band_lines.json'))[side]
SL={'LL':("M 198.27 124.91 L 57.95 642.09 C 55.41 651.45 53.97 661.07 53.67 670.76 L 35.19 1256.08 C 33.51 1309.24 65.55 1357.68 115.13 1376.93 L 1097.26 1758.38 C 1137.51 1774.01 1183.23 1762.97 1211.92 1730.70 C 1240.60 1698.43 1246.21 1651.73 1225.97 1613.59 L 422.58 99.80 C 399.23 55.81 351.38 30.55 301.89 36.09 C 252.39 41.63 211.31 76.85 198.27 124.91 Z",(1.58,27.32)),
    'LR':("M 47.98 1598.55 L 855.97 97.00 C 879.06 54.09 926.05 29.69 974.43 35.49 C 1022.80 41.29 1062.70 76.11 1074.99 123.26 L 1213.18 653.37 C 1215.19 661.07 1216.25 668.99 1216.33 676.94 L 1222.75 1267.05 C 1223.24 1311.58 1196.24 1351.79 1154.85 1368.20 L 185.14 1752.65 C 142.25 1769.65 93.32 1758.04 62.65 1723.58 C 31.98 1689.12 26.12 1639.17 47.98 1598.55 Z",(12.41,27.25))}
d,(ox,oy)=SL[side]
sling=parse_path(d).translated(complex(ox*300,oy*300))
def line(nm,shift=0.0,away=None):
  c,dv=L[nm]; c=np.array(c)*300; dv=np.array(dv); n=np.array([-dv[1],dv[0]])
  if away is not None and np.dot(n,away-c)<0: n=-n    # normal pointing towards 'away' (out of the yellow)
  return c+n*shift,dv
def X(l1,l2):
  (c1,d1),(c2,d2)=l1,l2; A=np.array([d1,-d2]).T; t=np.linalg.solve(A,c2-c1); return c1+d1*t[0]
def hit(path,l,pick):
  c,dv=l; seg=Line(complex(*(c-dv*5000)),complex(*(c+dv*5000)))
  hs=[]
  for T1,seg1,t2 in [(a[0],a[1],a[2]) for a in []]: pass
  for (T1,s1,t1),(T2,s2,t2) in path.intersect(Path(seg)):
    hs.append((path.point(T1),T1))
  return pick(hs)
cen=np.array([sling.point(t) for t in np.linspace(0,1,400)]); cen=np.c_[cen.real,cen.imag].mean(0)
water=line('water',OVER,away=cen*0+np.array([cen[0],cen[1]-3000]))        # shifted up into the blue
brown_raw=line('brown')
# brown: shift away from the yellow, i.e. towards the board centre (x ~ 10.1in)
if side=='LL':   # fitted on the brown itself, so the yellow runs 0.02in under it
  L['brown']=L['brown_true']; brown_raw=line('brown')
  brown=line('brown',0.02*300,away=np.array([10.1*300,brown_raw[0][1]]))
else: brown=line('brown',OVER,away=np.array([10.1*300,brown_raw[0][1]]))
bottom=line('bottom')
if side=='LL': outer=(np.array([0.0,0.0]),np.array([0.0,1.0]))      # board's left edge
else: outer=line('side',0.0)
A=X(outer,water); B=X(outer,bottom); C=X(bottom,brown)
# sling corner nearest the brown edge -> short cut line onto the brown edge
Ts=np.linspace(0,1,4000); P=np.array([[sling.point(t).real,sling.point(t).imag] for t in Ts])
bc,bd=brown; bn=np.array([-bd[1],bd[0]])
dist=np.abs((P-bc)@bn); dist[P[:,1]<P[:,1].max()-0.8*300]=1e9; iPc=int(np.argmin(dist)); Tpc=Ts[iPc]; Pc=P[iPc]
Dcut=bc+bd*np.dot(Pc-bc,bd)
# water line meets the sling's outer side
Wh=hit(sling,water,lambda hs:min(hs,key=lambda h:abs(h[0].real-(A[0])) ) )
Tw=Wh[1]; W=np.array([Wh[0].real,Wh[0].imag])
f=lambda p:'%.2f %.2f'%(p[0],p[1])
if side=='LR':   # the tip runs into the board cutout under the apron: stop it at the cutout's edge (x 10.40in)
  vx=(np.array([10.40*300,0.0]),np.array([0.0,1.0]))
  s='M '+f(A)+' L '+f(B)+' L '+f(X(bottom,vx))+' L '+f(X(brown,vx))+(' L '+f(Dcut) if np.linalg.norm(Pc-Dcut)>3 else '')+' L '+f(Pc); nseg=5
  T0,T1=min(Tw,Tpc),max(Tw,Tpc); arc=sling.cropped(T0,T1)
  if Tw<Tpc: arc=arc.reversed()
else:            # LL: brown edge from brown_edge.json (straight + rounded top into the post); tip ends in a short vertical edge
  from svgpathtools import CubicBezier
  BE=json.load(open('brown_edge.json'))['LL']
  segs=[]
  for k,p in BE['segs']:
    p=[complex(*q) for q in p]
    segs.append(Line(*p) if k=='L' else CubicBezier(*p))
  edge=Path(*segs)                                   # top -> down
  lc,ld=np.array(BE['line'][0]),np.array(BE['line'][1])
  vx=(np.array([L['tip_x']*300,0.0]),np.array([0.0,1.0]))
  low=X((lc,ld),vx)
  # extend the straight part down to the tip's vertical edge
  last=edge[-1]; edge=Path(*list(edge[:-1]),Line(last.start,complex(*low)))
  hits=edge.intersect(sling)
  (Te,_,_),(Ts,_,_)=min(hits,key=lambda hh:hh[0][0])   # first crossing from the top
  edge_part=edge.cropped(Te,1).reversed()                 # tip -> up to the sling
  s='M '+f(A)+' L '+f(B)+' L '+f(X(bottom,vx))+' L '+f(low)
  nseg=3
  merged=[]
  for sg in edge_part:      # merge consecutive collinear lines
    if merged and isinstance(sg,Line) and isinstance(merged[-1],Line):
      u=merged[-1].end-merged[-1].start; w=sg.end-sg.start
      if abs((u.conjugate()*w).imag)/(abs(u)*abs(w)+1e-9)<0.02: merged[-1]=Line(merged[-1].start,sg.end); continue
    merged.append(sg)
  for sg in merged:
    if isinstance(sg,Line): s+=' L '+f((sg.end.real,sg.end.imag))
    else: s+=' C '+' '.join(f((q.real,q.imag)) for q in (sg.control1,sg.control2,sg.end))
    nseg+=1
  T0,T1=min(Tw,Ts),max(Tw,Ts); arc=sling.cropped(T0,T1)
  if Tw<Ts: arc=arc.reversed()
for sg in arc:
  if isinstance(sg,Line): s+=' L '+f((sg.end.real,sg.end.imag))
  else: s+=' C '+' '.join(f((q.real,q.imag)) for q in (sg.control1,sg.control2,sg.end))
  nseg+=1
s+=' Z'; nseg+=1
print(side,'A',A/300,'B',B/300,'C',C/300,'Dcut',Dcut/300,'Pc',Pc/300,'W',W/300,'segments',nseg,'cut len %.3fin'%(np.linalg.norm(Pc-Dcut)/300))
json.dump(dict(d=s,n=nseg,pts=[A.tolist(),B.tolist(),C.tolist(),Dcut.tolist(),Pc.tolist(),W.tolist()]),open(side+'_band.json','w'))
