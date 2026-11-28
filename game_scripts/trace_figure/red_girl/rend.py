import cv2,numpy as np,sys
root=sys.argv[1]
R=cv2.imread(root+'/Playfield Tropic Isle.jpg'); s=R.shape[1]/20.25
a=cv2.imread('rg.png'); h,w=a.shape[:2]
X0,Y0=6.8,18.0
rx0,ry0=int(6.2*s),int(17.4*s); rc=R[ry0:int(30.6*s),rx0:int(15.8*s)]
f=300/s
rcu=cv2.resize(rc,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC)
sift=cv2.SIFT_create(15000)
def prep(x): g=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY); return cv2.createCLAHE(2,(8,8)).apply(g)
sc=0.4
g1=prep(cv2.resize(rcu,None,fx=sc,fy=sc)); g2=prep(cv2.resize(a,None,fx=sc,fy=sc))
k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[x for x,y in m if x.distance<0.8*y.distance]
p1=np.float32([k1[x.queryIdx].pt for x in good])/sc; p2=np.float32([k2[x.trainIdx].pt for x in good])/sc
H,mk=cv2.findHomography(p1,p2,cv2.RANSAC,6.0); print('global',len(good),int(mk.sum()))
wr=cv2.warpPerspective(rcu,H,(w,h),flags=cv2.INTER_CUBIC)
cv2.imwrite('rend.png',wr)
ov=cv2.addWeighted(a,0.5,wr,0.5,0)
cv2.imwrite('rend_ov.jpg',cv2.resize(np.hstack([ov,wr]),None,fx=0.25,fy=0.25))
