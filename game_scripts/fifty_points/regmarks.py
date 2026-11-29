# registration: through-hole (photo, dark blob fit) + posts (screw centre on the board photo)
import cv2,numpy as np,sys,json
from scipy import ndimage as ndi
side=sys.argv[1]
HOLE={'LL':(1235,355),'LR':(458,407)}[side]
POSTS={'LL':{'post 1':(510,170),'post 2':(1495,575)},'LR':{'post 1':(205,630),'post 2':(1185,220)}}[side]
ph=cv2.imread(side+'_ph.png'); g=cv2.cvtColor(ph,cv2.COLOR_BGR2GRAY)
x,y=HOLE; c=g[y-120:y+120,x-120:x+120].astype(float)
m=c<0.5*np.median(c)
L,n=ndi.label(m); i=L[120,120]
if i==0: i=1+np.argmax(ndi.sum(m,L,range(1,n+1)))
blob=ndi.binary_fill_holes(L==i)
cs,_=cv2.findContours(blob.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); P=max(cs,key=cv2.contourArea)[:,0,:].astype(float)
for it in range(3):
  s=np.linalg.lstsq(np.c_[2*P,np.ones(len(P))],(P**2).sum(1),rcond=None)[0]; cc=s[:2]; R=np.sqrt(s[2]+cc@cc)
  res=np.linalg.norm(P-cc,axis=1)-R; P=P[np.abs(res)<max(2,2.5*np.median(np.abs(res)))]
hc=(cc[0]+x-120,cc[1]+y-120); print(side,'hole centre',np.round(hc,1),'dia in %.3f'%(2*R/300))
b=cv2.imread(side+'_board.png'); gb=cv2.GaussianBlur(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),(0,0),2).astype(float)
posts={}
for nm,(px,py) in POSTS.items():
  w=gb[py-45:py+45,px-45:px+45]; yy,xx=np.unravel_index(np.argmin(w),w.shape)
  # centroid of the darkest blob
  t=w<w.min()+0.35*(np.median(w)-w.min()); L,n=ndi.label(t); j=L[yy,xx]; cy,cx=ndi.center_of_mass(L==j)
  posts[nm]=(px-45+cx,py-45+cy); print(' ',nm,np.round(posts[nm],1))
json.dump({'holes':{'hole 1':[hc[0],hc[1],2*R/300]},'posts':posts},open(side+'_reg.json','w'))
v=cv2.addWeighted(ph,0.6,b,0.4,0)
cv2.circle(v,(int(hc[0]),int(hc[1])),int(R),(255,0,0),2)
for p in posts.values(): cv2.circle(v,(int(p[0]),int(p[1])),int(300*11/64),(255,0,0),2); cv2.circle(v,(int(p[0]),int(p[1])),10,(255,0,0),2)
cv2.imwrite(side+'_regck.jpg',cv2.resize(v,None,fx=0.4,fy=0.4))
