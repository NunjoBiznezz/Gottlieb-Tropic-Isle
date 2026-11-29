import cv2,numpy as np,json
from scipy import ndimage as ndi
S200=np.load('S200.npy'); H,W=S200.shape
out={}
# --- 200: components left to right
lab,k=ndi.label(S200); objs=sorted(range(1,k+1),key=lambda i:ndi.find_objects(lab)[i-1][1].start)
def efit(m):
  c,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=max(c,key=cv2.contourArea)
  (cx,cy),(MA,ma),ang=cv2.fitEllipse(c)
  # residual: distance of contour pts to ellipse (approx, by radial)
  P=c.reshape(-1,2).astype(float)-[cx,cy]; t=np.radians(ang); R=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
  Q=P@R.T; r=np.hypot(Q[:,0]/(MA/2),Q[:,1]/(ma/2)); res=(r-1)*np.hypot(*Q.T)
  return dict(cx=cx,cy=cy,a=MA/2,b=ma/2,ang=ang,res=float(np.median(np.abs(res))),rmax=float(np.percentile(np.abs(res),95)))
for j,i in enumerate(objs):
  m=lab==i
  if j==0: out['200 2']=m; continue
  e=efit(ndi.binary_fill_holes(m)); hole=ndi.binary_fill_holes(m)&~m
  hl,hk=ndi.label(hole); hs=ndi.sum(hole,hl,range(1,hk+1)); cnt=hl==1+np.argmax(hs)
  e2=efit(cnt); out[f'200 0{j}']=(e,e2)
  print('200 0',j,'outer',{k:round(v,2) for k,v in e.items()},'\n   counter',{k:round(v,2) for k,v in e2.items()})
np.save('S200_2.npy',out['200 2'])
json.dump({k:v for k,v in out.items() if k!='200 2'},open('ell200.json','w'))
