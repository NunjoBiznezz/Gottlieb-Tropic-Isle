from geo import *
import json,re,pickle
from shapely.geometry import Point,box,LineString
from shapely import affinity
P=paths()
L=json.load(open('band_lines.json')); D=json.load(open('dome.json'))
S=300; OVER=0.03*S; UNDER=0.013*S
src=open('band2_sl.txt').read() if False else None
SL={'LL':("M 198.27 124.91 L 57.95 642.09 C 55.41 651.45 53.97 661.07 53.67 670.76 L 35.19 1256.08 C 33.51 1309.24 65.55 1357.68 115.13 1376.93 L 1097.26 1758.38 C 1137.51 1774.01 1183.23 1762.97 1211.92 1730.70 C 1240.60 1698.43 1246.21 1651.73 1225.97 1613.59 L 422.58 99.80 C 399.23 55.81 351.38 30.55 301.89 36.09 C 252.39 41.63 211.31 76.85 198.27 124.91 Z",(1.58,27.32)),
    'LR':("M 47.98 1598.55 L 855.97 97.00 C 879.06 54.09 926.05 29.69 974.43 35.49 C 1022.80 41.29 1062.70 76.11 1074.99 123.26 L 1213.18 653.37 C 1215.19 661.07 1216.25 668.99 1216.33 676.94 L 1222.75 1267.05 C 1223.24 1311.58 1196.24 1351.79 1154.85 1368.20 L 185.14 1752.65 C 142.25 1769.65 93.32 1758.04 62.65 1723.58 C 31.98 1689.12 26.12 1639.17 47.98 1598.55 Z",(12.41,27.25))}
sling={k:filled(d,dx=o[0]*S,dy=o[1]*S) for k,(d,o) in SL.items()}
# brown centre: disc (fitted arc) cut by the two straight side edges; shrunk by OVER so yellow runs under it
c=np.array(D['c'])*S; R=D['R']*S
def half(side,shrink):
  p,dv=L[side]['brown']; p=np.array(p)*S; dv=np.array(dv); n=np.array([-dv[1],dv[0]])
  if np.dot(n,c-p)<0: n=-n          # n points into the brown
  p=p+n*shrink; t=dv*5000; far=n*5000
  return Polygon([p-t,p+t,p+t+far,p-t+far])
def brown(shrink): return Point(*c).buffer(R-shrink,resolution=256)&half('LL',shrink)&half('LR',shrink)
B0=brown(0); Bs=brown(OVER)
# blockers: both arrows; bridge the gap under the red monkey's feet in the right arrow
arrows={a:unary_union([filled(P[f'black-{a}-arrow']),filled(P[f'red-{a}-arrow'])]) for a in ('left','right')}
ra=arrows['right']; gs=sorted(ra.geoms,key=lambda g:g.bounds[0])
win=box(10.55*S,0,11.10*S,99999)
bridge=unary_union([gs[0]&win,gs[1]&win]).convex_hull
arrows['right']=unary_union([ra,bridge])
W=json.load(open('water.json'))
def wblock(m,b,xa,xb):   # area above the water edge (shifted up by OVER so yellow runs under the blue)
  f=lambda x:m*x+b-OVER*np.sqrt(1+m*m)
  return Polygon([(xa,f(xa)),(xb,f(xb)),(xb,28.0*S),(xa,28.0*S)])
water=unary_union([wblock(*W['L'],3.8*S,4.80*S),wblock(*W['R'],13.45*S,14.6*S)])
U=unary_union(list(arrows.values()))
BOX=box(3.8*S,28.6*S,14.6*S,34.5*S)
free=BOX.difference(unary_union([sling['LL'],sling['LR'],B0.buffer(0.05*S),U,water]))
gl=list(free.geoms) if hasattr(free,'geoms') else [free]
fields={}
for side,seed in (('left',Point(5.9*S,30.55*S)),('right',Point(11.2*S,30.55*S))):
  comp=[g for g in gl if g.contains(seed)][0]
  print(side,'field bounds in',[round(v/S,3) for v in comp.bounds])
  # run under the arrows' black by UNDER, under the brown by OVER (the corner gap at the sling stays closed)
  y=unary_union([comp,comp.buffer(UNDER,join_style=2)&U,comp.buffer(OVER+0.03*S,join_style=2)&B0.buffer(0.05*S)]).buffer(0)
  y=y.difference(unary_union([sling['LL'],sling['LR'],Bs,water]))
  if hasattr(y,'geoms'): y=max(y.geoms,key=lambda g:g.area)
  fields[side]=y; print(side,'area sq in %.2f'%(y.area/S/S),'holes',len(y.interiors))
pickle.dump(dict(fields=fields,U=U,B0=B0,c=c,R=R,sling=sling,bridge=bridge,water=water),open('field.pkl','wb'))
