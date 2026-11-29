import sys,cv2,numpy as np
sys.path.insert(0,'s')
from smooth import *
import importlib
SIL=(22,3,9)   # silhouette smoothing sigma per zone value (2x px): strong, mild, medium[, extra]
# usage: python3 rebuild.py [zones_module]   (default: smooth.py's own zones = CL dark haired girl)
if len(sys.argv)>1:
  zm=importlib.import_module(sys.argv[1]); mild_mask=zm.mild_mask; limb_mask=zm.limb_mask; SIL=getattr(zm,'SIGS',SIL)
else:
  def limb_mask(h,w,zone):  # dark haired girl: legs / left arm (2x px)
    m=np.zeros((h,w),bool); m[:,:520]=True; m[:,1760:]=True; return m&(zone!=1)
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
u8=lambda m:m.astype(np.uint8)
Z=dict(np.load('old.npz')); fig=Z['fig']; h,w=fig.shape
zone=mild_mask(h,w)
LIMB=limb_mask(h,w,zone)
cols=[k for k in Z if k not in ('fig','black')]
# --- 1. new silhouette
cs,hi=cv2.findContours(u8(fig),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
nf=np.zeros((h,w),np.uint8); holes=[]; SLIV=[]
for i,c in enumerate(cs):
  par=hi[0][i][3]
  if par==-1: P,_=smooth_contour(c,zone,SIGS=SIL); cv2.fillPoly(nf,[np.int32(np.round(P*8))],1,shift=3)
  elif len(c)>600: P,_=smooth_contour(c,zone,SIGS=SIL); holes.append(P)
  else:
    # cream openings: keep, except thin slivers / specks (trace artefacts)
    x,y,bw,bh=cv2.boundingRect(c)
    m=np.zeros((bh+4,bw+4),np.uint8); cv2.fillPoly(m,[c-[x-2,y-2]],1)
    r=cv2.distanceTransform(m,cv2.DIST_L2,5).max()
    cx,cy=x+bw//2,y+bh//2
    limb=LIMB[min(cy,h-1),min(cx,w-1)]
    if limb and (r<3.5 or m.sum()<300): SLIV.append(c); continue
    holes.append(c.reshape(-1,2).astype(float))
for P in holes: cv2.fillPoly(nf,[np.int32(np.round(P*8))],0,shift=3)
nf=nf>0
# --- 2. black: constant outline band + old interior linework
W=12  # 6 units = 0.020in
band=nf&~cv2.erode(u8(nf),disk(W)).astype(bool)
# band only on the outer contour + the big background holes (cream openings keep old lines)
small=np.zeros((h,w),np.uint8)
for i,c in enumerate(cs):
  if hi[0][i][3]!=-1 and len(c)<=600 and not any(c is q for q in SLIV): cv2.fillPoly(small,[c],1)
smallz=cv2.dilate(small,disk(W+4)).astype(bool)
band&=~smallz
black=Z['black']
inner=cv2.erode(u8(fig),disk(16)).astype(bool)
bint=black&(inner|smallz)
conn=black&fig&~inner&cv2.dilate(u8(bint),disk(9)).astype(bool)
lines=(bint|conn)&nf
# smooth interior line edges (contour smoothing, corners kept)
cs2,hi2=cv2.findContours(u8(lines),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
L2=np.zeros((h,w),np.uint8)
for i,c in enumerate(cs2):
  if len(c)<12: 
    if hi2[0][i][3]==-1: cv2.fillPoly(L2,[c],1)
    continue
  P,_=smooth_contour(c,zone,SIGS=(7,1.5,4,5),K=6,CORNER=60)
  cv2.fillPoly(L2,[np.int32(np.round(P*8))],1 if hi2[0][i][3]==-1 else 0,shift=3)
# holes in lines must be cut after all outers drawn
L2b=np.zeros((h,w),np.uint8)
for i,c in enumerate(cs2):
  if hi2[0][i][3]==-1:
    if len(c)<12: cv2.fillPoly(L2b,[c],1); continue
    P,_=smooth_contour(c,zone,SIGS=(7,1.5,4,5),K=6,CORNER=60); cv2.fillPoly(L2b,[np.int32(np.round(P*8))],1,shift=3)
for i,c in enumerate(cs2):
  if hi2[0][i][3]!=-1 and len(c)>=12:
    P,_=smooth_contour(c,zone,SIGS=(7,1.5,4,5),K=6,CORNER=60); cv2.fillPoly(L2b,[np.int32(np.round(P*8))],0,shift=3)
  elif hi2[0][i][3]!=-1: cv2.fillPoly(L2b,[c],0)
nb=(band|(L2b>0))&nf
# --- 3. colours: old colour where it was visible, nearest colour elsewhere
lab=np.full((h,w),-1,np.int8)
for i,k in enumerate(cols): lab[Z[k]&~black]=i
known=(lab>=0)&nf&~nb
_,idx=ndi.distance_transform_edt(~known,return_indices=True)
LL=lab[idx[0],idx[1]]
# light smoothing of colour boundaries (majority by blurred one-hot)
smoothz=(zone==0)
acc=np.stack([cv2.GaussianBlur(((LL==i)&nf).astype(np.float32),(0,0),4 ) for i in range(len(cols))])
LS=np.argmax(acc,0)
LL=np.where(smoothz,LS,LL)
# small colour specks on the arms/legs (trace noise) become skin
for i in range(1,len(cols)):
  if cols[i]=='white': continue   # skin highlight streaks are real art
  m=(LL==i)&nf
  lm,nm=ndi.label(m); sz=ndi.sum(m,lm,range(1,nm+1)); lim=ndi.mean(LIMB,lm,range(1,nm+1))
  bad=np.r_[False,(sz<1500)&(lim>0.5)][lm]; LL[bad]=0
out={}
T=8  # 0.013in under black
for i,k in enumerate(cols):
  m=(LL==i)&nf&~nb
  lm,nm=ndi.label(m); sz=ndi.sum(m,lm,range(1,nm+1)); m=np.r_[False,sz>=60][lm]
  out[k]=(m|(cv2.dilate(u8(m),disk(T)).astype(bool)&nb))&nf
out['black']=nb
np.savez_compressed('new.npz',fig=nf,**out)
pal={'cream':(200,235,245),'skin':(126,180,227),'white':(255,255,255),'yellow':(44,172,226),'red':(30,40,184),'blue':(153,130,47),'black':(20,23,26)}
vis=np.full((h,w,3),255,np.uint8)
for k in cols+['black']: vis[out[k]]=pal[k]
cv2.imwrite('new_vis.png',vis)
