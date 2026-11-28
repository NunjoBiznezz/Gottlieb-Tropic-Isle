import cv2,numpy as np
root=__import__('sys').argv[1]
R=cv2.imread(root+'/Playfield Tropic Isle.jpg'); s=R.shape[1]/20.25
X0,Y0=2.9,17.9
# rough crop of rendition around the girl
rx0,ry0=int(2.6*s),int(17.4*s); rc=R[ry0:int(24.5*s),rx0:int(10*s)]
a=cv2.imread('dg.png')
# match rendition crop (upsampled to 300dpi) to dg.png
f=300/s
rcu=cv2.resize(rc,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC)
sift=cv2.SIFT_create(10000)
def prep(x): g=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY); return cv2.createCLAHE(2,(8,8)).apply(g)
sc=0.5
g1=prep(cv2.resize(rcu,None,fx=sc,fy=sc)); g2=prep(cv2.resize(a,None,fx=sc,fy=sc))
k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[x for x,y in m if x.distance<0.8*y.distance]
p1=np.float32([k1[x.queryIdx].pt for x in good])/sc; p2=np.float32([k2[x.trainIdx].pt for x in good])/sc
H,mk=cv2.findHomography(p1,p2,cv2.RANSAC,5.0); print('global',len(good),int(mk.sum()))
w=cv2.warpPerspective(rcu,H,(a.shape[1],a.shape[0]),flags=cv2.INTER_CUBIC)
# local refine on the head: ECC affine in head box
x0,y0,x1,y1=380,60,1050,620
A=cv2.cvtColor(a[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32); B=cv2.cvtColor(w[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32)
A=cv2.GaussianBlur(A,(0,0),3);B=cv2.GaussianBlur(B,(0,0),3)
Wm=np.eye(2,3,dtype=np.float32)
try:
  cc,Wm=cv2.findTransformECC(A,B,Wm,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-6),None,5)
  print('ecc',cc,Wm.round(4).tolist())
except Exception as e: print('ecc fail',e)
T=np.vstack([Wm,[0,0,1]]); Sh=np.array([[1,0,x0],[0,1,y0],[0,0,1]],np.float32)
Hl=np.linalg.inv(Sh@T@np.linalg.inv(Sh))   # map w -> a frame
w2=cv2.warpPerspective(w,Hl.astype(np.float64),(a.shape[1],a.shape[0]),flags=cv2.INTER_CUBIC)
cv2.imwrite('rend.png',w2)
ov=cv2.addWeighted(a,0.5,w2,0.5,0)
cv2.imwrite('rend_ov.jpg',np.hstack([ov[y0:y1,x0:x1],w2[y0:y1,x0:x1]]))
