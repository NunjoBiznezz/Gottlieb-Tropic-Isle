import cv2,numpy as np,sys,json
root=sys.argv[1]
board=cv2.imread(root+'/playfield-rectified.png')
DPI=300
X0,Y0,X1,Y1=5.6,33.2,12.2,37.6
cl=cv2.createCLAHE(2.0,(8,8)); sift=cv2.SIFT_create(20000)
R=cv2.imread(root+'/Playfield Tropic Isle.jpg'); s=R.shape[1]/20.25
W=int(round((X1-X0)*DPI)); Hh=int(round((Y1-Y0)*DPI))
bc=board[int(Y0*100):int(Y1*100),int(X0*100):int(X1*100)]
bu=cv2.resize(bc,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
g2=cl.apply(cv2.cvtColor(bu,cv2.COLOR_BGR2GRAY)); k2,d2=sift.detectAndCompute(g2,None)
O=np.array([[DPI/200,0,0],[0,DPI/200,0],[0,0,1]])
cv2.imwrite('board.png',cv2.resize(bc,(W,Hh),interpolation=cv2.INTER_CUBIC))
im=cv2.imread(root+'/images/LC 20 points when lit.jpg'); best=None
for sc in [0.15,0.2,0.25,0.3,0.35,0.4,0.5]:
  sm=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
  g1=cl.apply(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)); k1,d1=sift.detectAndCompute(g1,None)
  m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a for a,b in m if a.distance<0.75*b.distance]
  if len(good)<8: continue
  p1=np.float32([k1[a.queryIdx].pt for a in good])/sc; p2=np.float32([k2[a.trainIdx].pt for a in good])
  H,mk=cv2.findHomography(p1,p2,cv2.RANSAC,3.0)
  if H is not None and (best is None or mk.sum()>best[1]): best=(H,int(mk.sum()),len(good),sc)
H,ni,ng,sc=best; print('scale',sc,'matches',ng,'inliers',ni)
HH=O@H; print('photo->page scale', np.sqrt(abs(np.linalg.det(HH[:2,:2]/HH[2,2]))))
ph=cv2.warpPerspective(im,HH,(W,Hh),flags=cv2.INTER_AREA,borderValue=(255,0,255))
cv2.imwrite('ph.png',ph); np.save('H.npy',HH)
rx0,ry0=max(0,int((X0-0.5)*s)),max(0,int((Y0-0.5)*s)); rc=R[ry0:int((Y1+0.5)*s),rx0:min(R.shape[1],int((X1+0.5)*s))]
f=300/s; rcu=cv2.resize(rc,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC)
def prep(x): return cl.apply(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
q=0.5; g1=prep(cv2.resize(rcu,None,fx=q,fy=q)); g2b=prep(cv2.resize(ph,None,fx=q,fy=q))
k1,d1=sift.detectAndCompute(g1,None); k3,d3=sift.detectAndCompute(g2b,None)
m=cv2.BFMatcher().knnMatch(d1,d3,k=2); good=[x for x,y in m if x.distance<0.8*y.distance]
p1=np.float32([k1[x.queryIdx].pt for x in good])/q; p2=np.float32([k3[x.trainIdx].pt for x in good])/q
A,mk=cv2.estimateAffine2D(p1,p2,ransacReprojThreshold=5.0)
res=(p1[mk.ravel()>0]@A[:,:2].T+A[:,2])-p2[mk.ravel()>0]
print('rend',len(good),int(mk.sum()),'resid',np.median(np.linalg.norm(res,axis=1)))
wr=cv2.warpAffine(rcu,A,(W,Hh),flags=cv2.INTER_CUBIC)
cv2.imwrite('rend.png',wr)
b=cv2.imread('board.png')
cv2.imwrite('ov.jpg',cv2.resize(np.vstack([np.hstack([ph,wr]),np.hstack([b,cv2.addWeighted(ph,0.5,wr,0.5,0)])]),None,fx=0.25,fy=0.25))
json.dump(dict(X0=X0,Y0=Y0),open('info.json','w'))
