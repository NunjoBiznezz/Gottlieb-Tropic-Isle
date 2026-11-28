import cv2,numpy as np
from scipy import ndimage as ndi
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
A=dict(np.load('layers.npz')); fig=np.load('fig.npy'); h,w=fig.shape
black=A['black']; cols=['skin','white','yellow','red','blue']
lab=np.full((h,w),-1,np.int8)
for i,k in enumerate(cols): lab[A[k]&~black]=i
u8=lambda m:m.astype(np.uint8)
# 1. hair: close notches in the back of the hair, new area is blue sheen
HZ=np.zeros((h,w),np.uint8); cv2.fillPoly(HZ,[np.int32([(150,60),(760,60),(760,330),(560,420),(560,640),(150,640)])],1)
fc=cv2.morphologyEx(u8(fig),cv2.MORPH_CLOSE,disk(18)).astype(bool)
add=fc&~fig&(HZ>0)
fig=fig|add; lab[add]=4
# 2. smooth silhouette: arms strongly, rest lightly (not skirt tips, not the hand cut)
def zone(pts): m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.int32(pts)],1); return m>0
ARMS=zone([(0,560),(470,560),(470,1040),(380,1060),(380,1350),(0,1350)])|zone([(780,430),(1090,430),(1090,1060),(780,1060)])
SKIRT=zone([(300,1040),(1160,1040),(1160,1800),(300,1800)])
HANDC=zone([(1700,1200),(2010,1200),(2010,1800),(1700,1800)])
fa=cv2.morphologyEx(cv2.morphologyEx(u8(fig),cv2.MORPH_CLOSE,disk(8)),cv2.MORPH_OPEN,disk(14))
fa=cv2.GaussianBlur(fa.astype(np.float32),(0,0),4)>0.5
fl=cv2.morphologyEx(u8(fig),cv2.MORPH_OPEN,disk(4))
fl=cv2.GaussianBlur(fl.astype(np.float32),(0,0),2.5)>0.5
new=np.where(ARMS,fa,np.where(SKIRT|HANDC,fig,fl))
l,n=ndi.label(new); new=(l==l[1000,700])
fig=new
# 3. outline: constant width band + interior linework
W=6
inner=cv2.erode(u8(fig),disk(12)).astype(bool)
bint=black&inner
conn=black&fig&~inner&cv2.dilate(u8(bint),disk(7)).astype(bool)
band=fig&~cv2.erode(u8(fig),disk(W)).astype(bool)
nb=band|bint|conn
nb=cv2.morphologyEx(u8(nb),cv2.MORPH_OPEN,disk(1)).astype(bool)&fig
# 4. colour everything else in fig from the nearest coloured pixel
known=(lab>=0)&fig&~nb
_,idx=ndi.distance_transform_edt(~known,return_indices=True)
L2=lab[idx[0],idx[1]]
out={}
for i,k in enumerate(cols):
  m=(L2==i)&fig&~nb
  lm,nm=ndi.label(m); sz=ndi.sum(m,lm,range(1,nm+1)); m=np.r_[False,sz>=25][lm]
  out[k]=(m|(cv2.dilate(u8(m),disk(4)).astype(bool)&nb))&fig
out['black']=nb
np.save('fig.npy',fig); np.savez_compressed('layers.npz',**out)
