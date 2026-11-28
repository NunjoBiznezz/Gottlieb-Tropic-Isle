import cv2,numpy as np
from scipy import ndimage as ndi
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
L=np.load('L.npy'); fig=np.load('fig.npy'); h,w=fig.shape
names=['white','skin','red','green','yellow','black','blue','wood']; I={n:i for i,n in enumerate(names)}
sand=(L==I['yellow'])&fig; sand[:1100]=False
sand=cv2.morphologyEx(u8(sand),cv2.MORPH_OPEN,disk(3)).astype(bool)
sandd=cv2.dilate(u8(sand),disk(2)).astype(bool)
fig&=~sandd
# light smoothing of silhouette
fig=cv2.GaussianBlur(u8(cv2.morphologyEx(u8(fig),cv2.MORPH_OPEN,disk(3))).astype(np.float32),(0,0),2.0)>0.5
l,n=ndi.label(fig); fig=(l==l[1150,1840])
hl,hn=ndi.label(~fig); hs=ndi.sum(~fig,hl,range(1,hn+1)); fig|=np.r_[False,hs<8000][hl]
fig&=~sandd
l,n=ndi.label(fig); fig=(l==l[1150,1840])
cols=['skin','white','yellow','red','blue']
lab=np.full((h,w),-1,np.int8)
for i,k in enumerate(cols): lab[(L==I[k])&fig]=i
lab[np.isin(L,[I['green'],I['wood']])&fig]=1-1  # stray -> skin
rl=cv2.cvtColor(cv2.imread('rend.png'),cv2.COLOR_BGR2LAB)[:,:,0]
black=((L==I['black'])|(rl<100))&fig
# constant outline + interior linework
W=6
inner=cv2.erode(u8(fig),disk(12)).astype(bool)
bint=black&inner
conn=black&~inner&cv2.dilate(u8(bint),disk(7)).astype(bool)
band=fig&~cv2.erode(u8(fig),disk(W)).astype(bool)
nb=(band|bint|conn)&fig
lb,n=ndi.label(nb); sz=ndi.sum(nb,lb,range(1,n+1)); nb=np.r_[False,sz>=15][lb]
known=(lab>=0)&~nb&fig
_,idx=ndi.distance_transform_edt(~known,return_indices=True)
L2=lab[idx[0],idx[1]]
out={}
for i,k in enumerate(cols):
  m=(L2==i)&fig&~nb
  m=cv2.GaussianBlur(m.astype(np.float32),(0,0),0.8)>0.5
  lm,nm=ndi.label(m); sz=ndi.sum(m,lm,range(1,nm+1)); m=np.r_[False,sz>=25][lm]
  out[k]=(m|(cv2.dilate(u8(m),disk(4)).astype(bool)&nb))&fig
# cream = pattern inside the red top/skirt (pale lines on the board), white = lei + skin highlights
wm=out['white']&~nb; lw,n=ndi.label(wm)
ring=cv2.dilate(u8(wm),disk(4)).astype(bool)&~wm
lr=lw[idx[0],idx[1]]  # unused
cream=np.zeros_like(wm)
LEIZ=np.zeros((h,w),bool); LEIZ[560:1520,1560:2110]=True
redm=(L2==3)
for i,sl in enumerate(ndi.find_objects(lw)):
  if sl is None: continue
  y0,y1=max(sl[0].start-6,0),sl[0].stop+6; x0,x1=max(sl[1].start-6,0),sl[1].stop+6
  comp=(lw[y0:y1,x0:x1]==i+1)
  rg_=cv2.dilate(u8(comp),disk(4)).astype(bool)&~comp
  rg2=cv2.dilate(u8(comp),disk(8)).astype(bool)&~comp
  inlei=(L2[y0:y1,x0:x1]==4)[rg2].mean()>0.1 or (nb[y0:y1,x0:x1][rg2].mean()>0.5 and LEIZ[y0:y1,x0:x1][comp].mean()>0.5 and (L2[y0:y1,x0:x1]==3)[rg2].mean()<0.2)
  skinr=(L2[y0:y1,x0:x1]==0)[rg_].mean() if rg_.sum() else 0
  redr=(L2[y0:y1,x0:x1]==3)[rg_].mean() if rg_.sum() else 0
  if rg_.sum() and ((not inlei and skinr<0.5) or redr>0.25): cream[y0:y1,x0:x1]|=comp
cr=cream|(cv2.dilate(u8(cream),disk(4)).astype(bool)&nb)
out['cream']=cr&fig; out['white']&=~cream
out['white']=out['white']&~(cr&~nb)
out['black']=nb
np.save('fig.npy',fig); np.savez_compressed('layers.npz',**out)
