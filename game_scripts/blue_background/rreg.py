import cv2, numpy as np, json
b=cv2.imread('/mnt/user-data/uploads/Gottlieb-Tropic-Isle/playfield-rectified.png',0)
r=cv2.imread('/mnt/user-data/uploads/Gottlieb-Tropic-Isle/Playfield Tropic Isle.jpg',0)
s=0.6; rs=cv2.resize(r,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
sift=cv2.SIFT_create(nfeatures=60000)
m=np.zeros_like(b); m[300:2600]=255
kb,db=sift.detectAndCompute(b,m)
kr,dr=sift.detectAndCompute(rs,None)
fl=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64))
mm=fl.knnMatch(dr,db,k=2)
g=[x for x,y in mm if x.distance<0.8*y.distance]
src=np.float32([kr[x.queryIdx].pt for x in g])/s; dst=np.float32([kb[x.trainIdx].pt for x in g])
H,inl=cv2.findHomography(src,dst,cv2.RANSAC,4.0)
inl=inl.ravel()==1
print(len(g),inl.sum())
p=cv2.perspectiveTransform(src[inl].reshape(-1,1,2),H).reshape(-1,2); d=p-dst[inl]
print('median',np.median(np.linalg.norm(d,axis=1)))
# residual by region (board 100dpi px)
for yb in range(300,2600,400):
  for xb in range(0,2025,500):
    sel=(dst[inl][:,0]>=xb)&(dst[inl][:,0]<xb+500)&(dst[inl][:,1]>=yb)&(dst[inl][:,1]<yb+400)
    if sel.sum()>5: print(yb,xb,sel.sum(),np.median(d[sel],0).round(2))
np.save('rsrc.npy',src[inl]); np.save('rdst.npy',dst[inl]); json.dump(H.tolist(),open('rH.json','w'))
