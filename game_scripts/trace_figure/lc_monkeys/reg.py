import cv2,numpy as np,sys
root=sys.argv[1]
board=cv2.imread(root+'/playfield-rectified.png')
X0,Y0,X1,Y1=4.3,26.3,14.0,31.2; DPI=300
W=int(round((X1-X0)*DPI)); Hh=int(round((Y1-Y0)*DPI))
bx0,by0=int(round(X0*100)),int(round(Y0*100))
bc=board[by0:int(round(Y1*100)),bx0:int(round(X1*100))]
bu=cv2.resize(bc,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
cl=cv2.createCLAHE(2.0,(8,8)); sift=cv2.SIFT_create(20000)
g2=cl.apply(cv2.cvtColor(bu,cv2.COLOR_BGR2GRAY)); k2,d2=sift.detectAndCompute(g2,None)
O=np.array([[DPI/200,0,0],[0,DPI/200,0],[0,0,1]])
cv2.imwrite('board.png',cv2.resize(bc,(W,Hh),interpolation=cv2.INTER_CUBIC))
for n,f in [('green','LL green monkey'),('red','LR red monkey')]:
  im=cv2.imread(root+f'/images/{f}.jpg'); best=None
  for s in [0.2,0.25,0.3,0.35,0.4]:
    sm=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    g1=cl.apply(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)); k1,d1=sift.detectAndCompute(g1,None)
    m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a for a,b in m if a.distance<0.75*b.distance]
    if len(good)<8: continue
    p1=np.float32([k1[a.queryIdx].pt for a in good])/s; p2=np.float32([k2[a.trainIdx].pt for a in good])
    H,mk=cv2.findHomography(p1,p2,cv2.RANSAC,3.0)
    if H is not None and (best is None or mk.sum()>best[1]): best=(H,int(mk.sum()),len(good),s)
  H,ni,ng,s=best; print(n,'scale',s,'matches',ng,'inliers',ni)
  out=cv2.warpPerspective(im,O@H,(W,Hh),flags=cv2.INTER_AREA,borderValue=(255,0,255))
  cv2.imwrite(f'ph_{n}.png',out); np.save(f'H_{n}.npy',O@H)
