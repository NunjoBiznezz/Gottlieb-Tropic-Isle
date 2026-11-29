import cv2,numpy as np,json
comp=cv2.imread('comp.png'); rend=cv2.imread('rend.png'); h,w=comp.shape[:2]
boxes={'green':(0,0,1480,h),'red':(1430,0,w,h)}
json.dump(boxes,open('boxes.json','w'))
sift=cv2.SIFT_create(10000)
def prep(x): return cv2.createCLAHE(2,(8,8)).apply(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
out=rend.copy()
for n,(x0,y0,x1,y1) in boxes.items():
  a=comp[y0:y1,x0:x1]; r=rend[y0:y1,x0:x1]; sc=0.5
  g1=prep(cv2.resize(r,None,fx=sc,fy=sc)); g2=prep(cv2.resize(a,None,fx=sc,fy=sc))
  k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
  m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[x for x,y in m if x.distance<0.8*y.distance]
  p1=np.float32([k1[x.queryIdx].pt for x in good])/sc; p2=np.float32([k2[x.trainIdx].pt for x in good])/sc
  A,mk=cv2.estimateAffine2D(p1,p2,ransacReprojThreshold=3.0)
  r_=(p1[mk.ravel()>0]@A[:,:2].T+A[:,2])-p2[mk.ravel()>0]
  print(n,len(good),int(mk.sum()),np.round(A,3).tolist(),'resid',np.median(np.linalg.norm(r_,axis=1)))
  A3=np.vstack([A,[0,0,1]]); T=np.array([[1,0,-x0],[0,1,-y0],[0,0,1]]); Af=(np.linalg.inv(T)@A3@T)[:2]
  wr=cv2.warpAffine(rend,Af,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  xs=slice(x0,x1) if n=='red' else slice(0,1455)
  if n=='red': xs=slice(1455,w)
  out[:,xs]=wr[:,xs]
cv2.imwrite('rendL.png',out)
cv2.imwrite('rendL_ov.jpg',cv2.resize(cv2.addWeighted(comp,0.5,out,0.5,0),None,fx=0.35,fy=0.35))
cv2.imwrite('rendL_s.jpg',cv2.resize(out,None,fx=0.35,fy=0.35))
