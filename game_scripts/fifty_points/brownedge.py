# brown-centre edge beside the yellow band, from the brown itself on playfield-rectified.png:
# straight middle + one fitted curve where it rounds off (top, near the post; LR also at the bottom).
# usage: brownedge.py <repo>  -> brown_edge.json (board units, 300 = 1in, offset 0.02in into the brown)
import cv2,numpy as np,json,sys
from fit import fit,unit
root=sys.argv[1] if len(sys.argv)>1 else '..'
b=cv2.imread(root+'/playfield-rectified.png')
hsv=cv2.cvtColor(cv2.GaussianBlur(b,(3,3),0),cv2.COLOR_BGR2HSV); h,s,v=[x.astype(int) for x in cv2.split(hsv)]
brn=(h<=14)&(v<165)
OVER=0.02*300
EFIT=6.0
CFG={'LL':dict(y=(3300,3616),x=(520,700),from_right=False),
     'LR':dict(y=(3285,3696),x=(1000,1330),from_right=True)}
out={}
for side,c in CFG.items():
  P=[]
  for y in range(*c['y']):
    row=brn[y,c['x'][0]:c['x'][1]]
    if c['from_right']: row=row[::-1]
    for x in range(len(row)-5):
      if row[x:x+5].all():
        P.append(((c['x'][1]-x) if c['from_right'] else (c['x'][0]+x), y+0.5)); break
  P=np.array(P,float)*3                      # board units
  # smooth along the edge
  k=12; Ps=np.array([P[max(0,i-k):i+k+1].mean(0) for i in range(len(P))])
  # offset into the brown (brown is to the right for LL, left for LR)
  T=np.gradient(Ps,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
  N=np.c_[-T[:,1],T[:,0]]               # points down the edge: for LL (+y dir) normal (-ty,tx) -> left... fix by sign
  s_=1 if (N[:,0].mean()>0)!=c['from_right'] else -1
  Q=Ps+s_*N*OVER
  # straight part: RANSAC line
  rng=np.random.default_rng(0); best=None
  for _ in range(3000):
    i,j=rng.choice(len(Q),2,replace=False); d=Q[j]-Q[i]; n=np.array([-d[1],d[0]])/np.linalg.norm(d)
    inl=np.abs((Q-Q[i])@n)<2.0
    if best is None or inl.sum()>best.sum(): best=inl
  idx=np.where(best)[0]; i0,i1=idx.min(),idx.max()
  cL=Q[best].mean(0); _,_,vt=np.linalg.svd(Q[best]-cL); dL=vt[0]
  if dL[1]<0: dL=-dL                     # pointing down the board
  proj=lambda p: cL+dL*np.dot(p-cL,dL)
  segs=[]                                # from the top down
  top=Q[:i0+1]
  if len(top)>4:
    a=proj(Q[i0]); pts=np.vstack([top[:-1],a])
    o=[]; fit(pts,unit(pts[min(3,len(pts)-1)]-pts[0]),-dL,EFIT,o); segs+=[('C',x.tolist()) for x in o]
    start=pts[0]
  else: start=proj(Q[0]); a=start
  bot=Q[i1:]
  if len(bot)>4:
    e=proj(Q[i1]); segs.append(('L',[a.tolist(),e.tolist()]))
    pts=np.vstack([e,bot[1:]]); o=[]; fit(pts,dL,unit(pts[-min(4,len(pts))]-pts[-1]),EFIT,o); segs+=[('C',x.tolist()) for x in o]
  else:
    e=proj(Q[-1]); segs.append(('L',[a.tolist(),e.tolist()]))
  out[side]=dict(segs=segs,line=[cL.tolist(),dL.tolist()],start=start.tolist())
  print(side,'points',len(P),'straight',i0,i1,'of',len(Q),'segments',len(segs),'line angle %.2f'%np.degrees(np.arctan2(dL[1],dL[0])))
json.dump(out,open('brown_edge.json','w'))
