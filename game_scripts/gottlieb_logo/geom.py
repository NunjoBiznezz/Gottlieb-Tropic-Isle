# Banner geometry: corners from fitted keyline centre lines, regions, black frame
import json,numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
L=json.load(open('lines.json'))
WF=0.030*300; WD=0.020*300; TRAP=0.013*300
def X(a,b):
  c1=np.array(L[a]['c']);d1=np.array(L[a]['d']);c2=np.array(L[b]['c']);d2=np.array(L[b]['d'])
  t=np.linalg.solve(np.c_[d1,-d2],c2-c1); return c1+d1*t[0]
TL=X('top','left');TR=X('top','right');BR=X('right','bottom');BL=X('bottom','left')
PL=X('div_up','left');PR=X('div_lo','right')
F=X('fold_diag','fold_vert');FV=X('fold_vert','bottom')
T=X('tab_vert','tab_diag');TV=X('tab_vert','top')
# region: list of (vertex, half-width of the edge from this vertex to the next)
REG={
 'red top':[(TL,WF/2),(TR,WD/2),(PL,WF/2)],
 'white':[(PL,WD/2),(TR,WF/2),(PR,WD/2),(BL,WF/2)],
 'red bottom':[(BL,WD/2),(PR,WF/2),(BR,WF/2)],
 'yellow fold':[(BL,WF/2),(F,WF/2),(FV,WF/2)],
 'yellow tab':[(T,WF/2),(TR,WF/2),(TV,WF/2)],
}
def inset(reg,extra=0.0):
  V=[np.array(v) for v,_ in reg]; n=len(V)
  P=Polygon(V); s=1 if P.exterior.is_ccw else -1
  lines=[]
  for i in range(n):
    a=V[i];b=V[(i+1)%n];d=(b-a)/np.linalg.norm(b-a); nv=s*np.array([-d[1],d[0]])
    off=reg[i][1]+extra; lines.append((a+nv*off,d))
  out=[]
  for i in range(n):
    (c1,d1),(c2,d2)=lines[i-1],lines[i]
    t=np.linalg.solve(np.c_[d1,-d2],c2-c1); out.append(c1+d1*t[0])
  return Polygon(out)
def regions(): return {k:Polygon([v for v,_ in r]) for k,r in REG.items()}
def frame():
  outer=unary_union([Polygon([TL,TR,BR,BL]),Polygon([BL,F,FV]),Polygon([T,TR,TV])]).buffer(WF/2,join_style=2,mitre_limit=10)
  holes=unary_union([inset(r) for r in REG.values()])
  return outer.difference(holes)
def fills(): return {k:inset(r,-TRAP) for k,r in REG.items()}
if __name__=='__main__':
  for n,v in [('TL',TL),('TR',TR),('BR',BR),('BL',BL),('PL',PL),('PR',PR),('F',F),('FV',FV),('T',T),('TV',TV)]: print(n,v.round(1))
  print(frame().geom_type, len(frame().exterior.coords) if frame().geom_type=='Polygon' else '')
