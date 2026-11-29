# Fit D's clean "1" onto C's worn "1" (similarity search, best IoU); writes C_one_from_D.npy used by build.py.
import numpy as np, cv2
ell=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def one_seed(npz, mirror):
    z=np.load(npz); g=z['green'].astype(np.uint8)
    if mirror: g=np.ascontiguousarray(g[:,::-1])
    g=cv2.morphologyEx(g,cv2.MORPH_CLOSE,ell(4))
    n,lab,st,cen=cv2.connectedComponentsWithStats(g)
    idx=sorted(range(1,n),key=lambda i:-st[i,4])[:3]
    idx=sorted(idx[1:],key=lambda i:cen[i][0])
    m=(lab==idx[0]).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,ell(11)); return (cv2.GaussianBlur(m.astype(np.float32),(0,0),4)>0.5).astype(np.uint8)
C1=one_seed('seg_C.npz',False); D1=one_seed('seg_Dm.npz',True)
c=lambda m:np.array([np.nonzero(m)[1].mean(),np.nonzero(m)[0].mean()])
cC,cD=c(C1),c(D1); best=None
for ang in np.arange(-15,15.1,1):
  for sc in np.arange(0.9,1.13,0.02):
    M=cv2.getRotationMatrix2D(tuple(cD),ang,sc); M[:,2]+=cC-cD; w=cv2.warpAffine(D1,M,(1300,1640))
    for dx in range(-6,7,3):
      for dy in range(-6,7,3):
        ww=np.roll(np.roll(w,dy,0),dx,1); iou=(ww&C1).sum()/((ww|C1).sum())
        if best is None or iou>best[0]: best=(iou,ang,sc,dx,dy)
iou,ang,sc,dx,dy=best; M=cv2.getRotationMatrix2D(tuple(cD),ang,sc); M[:,2]+=cC-cD+[dx,dy]
np.save('C_one_from_D.npy',cv2.warpAffine(D1,M,(1300,1640)).astype(bool)); print(best)
