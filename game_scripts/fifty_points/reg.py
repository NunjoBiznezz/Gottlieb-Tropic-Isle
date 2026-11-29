# photo -> board (SIFT homography) -> 300 dpi page.  usage: reg.py <repo> <side LL|LR>
import cv2,numpy as np,sys,json
root,side=sys.argv[1],sys.argv[2]
WIN={'LL':(0.4,30.9,5.9,34.6),'LR':(12.2,30.7,17.7,34.6)}
X0,Y0,X1,Y1=WIN[side]; DPI=300
board=cv2.imread(root+'/playfield-rectified.png')
cl=cv2.createCLAHE(2.0,(8,8)); sift=cv2.SIFT_create(20000)
W=int(round((X1-X0)*DPI)); Hh=int(round((Y1-Y0)*DPI))
bc=board[int(Y0*100):int(Y1*100),int(X0*100):int(X1*100)]
bu=cv2.resize(bc,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
g2=cl.apply(cv2.cvtColor(bu,cv2.COLOR_BGR2GRAY)); k2,d2=sift.detectAndCompute(g2,None)
O=np.array([[DPI/200,0,0],[0,DPI/200,0],[0,0,1]])
cv2.imwrite(side+'_board.png',cv2.resize(bc,(W,Hh),interpolation=cv2.INTER_CUBIC))
im=cv2.imread(root+f'/images/{side} 50 points.jpg'); best=None
for sc in [0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5]:
  sm=cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
  g1=cl.apply(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)); k1,d1=sift.detectAndCompute(g1,None)
  m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a for a,b in m if a.distance<0.75*b.distance]
  if len(good)<8: continue
  p1=np.float32([k1[a.queryIdx].pt for a in good])/sc; p2=np.float32([k2[a.trainIdx].pt for a in good])
  H,mk=cv2.findHomography(p1,p2,cv2.RANSAC,3.0)
  if H is not None and (best is None or mk.sum()>best[1]): best=(H,int(mk.sum()),len(good),sc)
H,ni,ng,sc=best; print(side,'scale',sc,'matches',ng,'inliers',ni)
HH=O@H; print('photo->page scale', np.sqrt(abs(np.linalg.det(HH[:2,:2]/HH[2,2]))))
ph=cv2.warpPerspective(im,HH,(W,Hh),flags=cv2.INTER_AREA,borderValue=(255,0,255))
cv2.imwrite(side+'_ph.png',ph); np.save(side+'_H.npy',HH)
b=cv2.imread(side+'_board.png')
cv2.imwrite(side+'_ov.jpg',cv2.resize(np.hstack([ph,cv2.addWeighted(ph,0.5,b,0.5,0)]),None,fx=0.3,fy=0.3))
json.dump(dict(X0=X0,Y0=Y0),open(side+'_info.json','w'))
