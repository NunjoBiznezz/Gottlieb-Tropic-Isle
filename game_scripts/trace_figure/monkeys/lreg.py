# local registration of the rendition onto each monkey photo
import cv2,numpy as np,json
comp=cv2.imread('comp.png'); rend=cv2.imread('rend.png'); h,w=comp.shape[:2]
boxes={'red':(0,450,650,1350),'blue':(550,50,1650,820),'green':(1450,500,2250,1500)}
json.dump(boxes,open('boxes.json','w'))
sift=cv2.SIFT_create(8000)
def prep(x): return cv2.createCLAHE(2,(8,8)).apply(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
out=rend.copy()
for n,(x0,y0,x1,y1) in boxes.items():
  a=comp[y0:y1,x0:x1]; r=rend[y0:y1,x0:x1]
  sc=0.5
  g1=prep(cv2.resize(r,None,fx=sc,fy=sc)); g2=prep(cv2.resize(a,None,fx=sc,fy=sc))
  k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
  m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[x for x,y in m if x.distance<0.8*y.distance]
  p1=np.float32([k1[x.queryIdx].pt for x in good])/sc; p2=np.float32([k2[x.trainIdx].pt for x in good])/sc
  A,mk=cv2.estimateAffine2D(p1,p2,ransacReprojThreshold=4.0)
  print(n,len(good),int(mk.sum()),np.round(A,3).tolist())
  np.save(f'A_{n}.npy',A)
  # also ECC refine on edges
  wr=cv2.warpAffine(rend,np.array([[1,0,0],[0,1,0]],np.float32),(w,h))
  A3=np.vstack([A,[0,0,1]]); T=np.array([[1,0,-x0],[0,1,-y0],[0,0,1]]); Ti=np.linalg.inv(T)
  Af=(Ti@A3@T)[:2]
  wr=cv2.warpAffine(rend,Af,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  out[y0:y1,x0:x1]=wr[y0:y1,x0:x1]
  cv2.imwrite(f'lov_{n}.jpg',cv2.addWeighted(a,0.5,wr[y0:y1,x0:x1],0.5,0))
cv2.imwrite('rendL.png',out)
