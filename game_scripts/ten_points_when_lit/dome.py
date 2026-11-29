import cv2,numpy as np,json
import os; ROOT=os.environ.get("REPO","..")
b=cv2.imread(ROOT+'/playfield-rectified.png')
hsv=cv2.cvtColor(cv2.GaussianBlur(b,(5,5),0),cv2.COLOR_BGR2HSV); h,s,v=[x.astype(int) for x in cv2.split(hsv)]
yel=(h>=19)&(h<=34)&(s>110)&(v>170)
P=[]
for x in range(520,1300):
  col=yel[3000:3400,x]
  # last yellow run starting from top before long non-yellow
  for y in range(5,395):
    if col[y-5:y].all() and not col[y:y+12].any():
      P.append((x+0.5,3000+y)); break
P=np.array(P,float)
# RANSAC circle
rng=np.random.default_rng(0);best=None
def circ3(a,b,c):
  A=np.array([[b[0]-a[0],b[1]-a[1]],[c[0]-a[0],c[1]-a[1]]])*2
  B=np.array([b@b-a@a,c@c-a@a])
  try: o=np.linalg.solve(A,B)
  except: return None
  return o,np.linalg.norm(a-o)
for _ in range(4000):
  i=rng.choice(len(P),3,replace=False); r=circ3(*P[i])
  if r is None or r[1]>2000: continue
  k=np.abs(np.linalg.norm(P-r[0],axis=1)-r[1])<1.5
  if best is None or k.sum()>best[0]: best=(k.sum(),k,r)
Q=P[best[1]]
# LSQ refine
A=np.c_[2*Q,np.ones(len(Q))]; sol=np.linalg.lstsq(A,(Q**2).sum(1),rcond=None)[0]
o=sol[:2]; R=np.sqrt(sol[2]+o@o); res=np.linalg.norm(Q-o,axis=1)-R
print('inliers',len(Q),'/',len(P),'centre in',o/100,'R in',R/100,'rms px',np.sqrt((res**2).mean()),'x range',Q[:,0].min()/100,Q[:,0].max()/100)
json.dump(dict(c=(o/100).tolist(),R=R/100,x0=Q[:,0].min()/100,x1=Q[:,0].max()/100),open('dome.json','w'))
vis=b[2850:3450,400:1450].copy()
for p in P: cv2.circle(vis,(int(p[0]-400),int(p[1]-2850)),1,(255,0,0),-1)
cv2.circle(vis,(int(o[0]-400),int(o[1]-2850)),int(R),(0,0,255),1)
cv2.imwrite('dome.jpg',vis)
