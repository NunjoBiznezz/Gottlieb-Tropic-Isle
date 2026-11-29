import cv2,numpy as np,sys
from scipy import ndimage as ndi
side=sys.argv[1]
ph=cv2.imread(side+'_ph.png'); G=cv2.GaussianBlur(ph[:,:,1],(0,0),1.2)
S=np.load(side+'_seg.npz'); red=S['red']; dark0=S['dark']
ad=cv2.adaptiveThreshold(G,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,201,30)>0
valid=(np.abs(ph.astype(int)-[255,0,255]).sum(2)>40); valid=cv2.erode(valid.astype(np.uint8),np.ones((41,41)))>0
dark=(ad|dark0)&valid&~red
BOX={'LL':(860,470,1400,830),'LR':(680,420,1200,780)}[side]
x0,y0,x1,y1=BOX
m=np.zeros_like(dark); m[y0:y1,x0:x1]=dark[y0:y1,x0:x1]
lab,k=ndi.label(m); keep=np.zeros_like(m)
for i,sl in enumerate(ndi.find_objects(lab)):
  c=lab[sl]==i+1; n=c.sum()
  hgt=sl[0].stop-sl[0].start; w=sl[1].stop-sl[1].start
  if n<60: continue
  # keyline: long and thin
  ys,xs=np.nonzero(c)
  if len(xs)>50:
    cov=np.cov(np.vstack([xs,ys])); ev=np.linalg.eigvalsh(cov)
    if ev[1]>40*max(ev[0],1) and max(w,hgt)>150: continue
  keep[sl]|=c
np.save(side+'_pts_raw.npy',keep)
vis=ph.copy(); vis[keep]=(255,0,0)
cv2.imwrite(side+'_pts.jpg',vis[y0-20:y1+20,x0-20:x1+20])
