import cv2,numpy as np,sys
root=sys.argv[1]
R=cv2.imread(root+'/Playfield Tropic Isle.jpg'); s=R.shape[1]/20.25
X0,Y0,X1,Y1=4.3,26.3,14.0,31.2
b=cv2.imread('board.png'); comp=b.copy(); h,w=b.shape[:2]
for n in ['green','red']:
  p=cv2.imread(f'ph_{n}.png'); v=~((p[:,:,0]==255)&(p[:,:,1]==0)&(p[:,:,2]==255))
  v=cv2.erode(v.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool); comp[v]=p[v]
cv2.imwrite('comp.png',comp)
rx0,ry0=int((X0-0.5)*s),int((Y0-0.5)*s); rc=R[ry0:int((Y1+0.5)*s),rx0:int((X1+0.5)*s)]
f=300/s; rcu=cv2.resize(rc,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC)
sift=cv2.SIFT_create(15000)
def prep(x): return cv2.createCLAHE(2,(8,8)).apply(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
sc=0.5
g1=prep(cv2.resize(rcu,None,fx=sc,fy=sc)); g2=prep(cv2.resize(comp,None,fx=sc,fy=sc))
k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[x for x,y in m if x.distance<0.8*y.distance]
p1=np.float32([k1[x.queryIdx].pt for x in good])/sc; p2=np.float32([k2[x.trainIdx].pt for x in good])/sc
H,mk=cv2.findHomography(p1,p2,cv2.RANSAC,5.0); print('rend',len(good),int(mk.sum()))
res=cv2.perspectiveTransform(p1[mk.ravel()>0].reshape(-1,1,2),H).reshape(-1,2)-p2[mk.ravel()>0]
print('resid px med',np.median(np.linalg.norm(res,axis=1)))
wr=cv2.warpPerspective(rcu,H,(w,h),flags=cv2.INTER_CUBIC)
cv2.imwrite('rend.png',wr)
cv2.imwrite('rend_ov.jpg',cv2.resize(cv2.addWeighted(comp,0.5,wr,0.5,0),None,fx=0.35,fy=0.35))
cv2.imwrite('comp_s.jpg',cv2.resize(comp,None,fx=0.35,fy=0.35))
