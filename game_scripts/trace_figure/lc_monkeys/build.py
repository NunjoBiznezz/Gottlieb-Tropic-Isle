import cv2,numpy as np,json
from scipy import ndimage as ndi
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
dil=lambda m,k:cv2.dilate(u8(m),disk(k)).astype(bool)
ero=lambda m,k:cv2.erode(u8(m),disk(k)).astype(bool)
sm=lambda m,s=0.9:cv2.GaussianBlur(u8(m).astype(np.float32),(0,0),s)>0.5
def dropsmall(m,t):
  l,n=ndi.label(m); s=ndi.sum(m,l,range(1,n+1)); return np.r_[False,s>=t][l]
names=json.load(open('names.json')); I={n:i for i,n in enumerate(names)}
L=np.load('RL.npy'); h,w=L.shape; is_=lambda k:L==I[k]
yy,xx=np.mgrid[0:h,0:w]
F=np.load('mfig.npz'); A=np.load('arcs.npz'); VX=float(A['VX'])
COL=['skin','yellow','red','green','black','white']
EL={}   # element -> {colour: mask}
SIL={}
# ---------------- monkeys ----------------
for n in ['green','red']:
  fig=sm(F[n],1.6)
  fig=dropsmall(fig,300)
  fig=ndi.binary_fill_holes(fig)
  okc={'green':['green','yellow','skin','red','white'],'red':['red','yellow','skin','white']}[n]
  lab=np.full((h,w),-1,np.int8)
  for k in okc: lab[is_(k)&fig]=COL.index(k)
  lab[is_('wood')&fig]=COL.index('skin')   # pale hands read as wood in the rendition
  rblack=is_('black')&fig; W=6
  inner=ero(fig,10)
  bint=cv2.morphologyEx(u8(rblack&inner),cv2.MORPH_OPEN,disk(1)).astype(bool)
  conn=rblack&~inner&dil(bint,6)
  nb=((fig&~ero(fig,W))|bint|conn)&fig
  nb=dropsmall(nb,12)
  known=(lab>=0)&~nb
  _,idx=ndi.distance_transform_edt(~known,return_indices=True); L2=lab[idx[0],idx[1]]
  # tiny islands of a colour -> nearest other colour
  for k in okc:
    pi=COL.index(k); pm=(L2==pi)&fig; lp,np_=ndi.label(pm)
    if np_==0: continue
    sp=ndi.sum(pm,lp,range(1,np_+1)); small=np.r_[False,sp<60][lp]
    if small.any():
      kn=fig&~small&(L2>=0); _,ix=ndi.distance_transform_edt(~kn,return_indices=True); L2=np.where(small,L2[ix[0],ix[1]],L2)
  out={}
  for k in okc:
    if k=='white': continue
    m=(L2==COL.index(k))&fig&~nb
    m=sm(m,0.8); m=dropsmall(m,25)
    out[k]=(m|(dil(m,4)&nb))&fig
  marks=sm(dil(F[n+'_marks'],1)&~fig,0.8)
  out['black']=nb|marks
  out['white']=ero(fig,2)
  EL[f'{n} monkey']=out; SIL[n]=fig
# ---------------- arrows ----------------
def head(box):
  x0,y0,x1,y1=box; m=np.zeros((h,w),bool); m[y0:y1,x0:x1]=True
  rd=is_('red')&m; rb=(rd|(is_('black')&dil(rd,14)))&m
  l,n=ndi.label(rb); keep=np.zeros((h,w),bool)
  for i,sl in enumerate(ndi.find_objects(l)):
    if (l[sl]==i+1).sum()>300 and sl[0].start>y0 and sl[0].stop<y1: keep|=l==i+1
  return keep
monk=SIL['green']|SIL['red']; cover=ero(monk,4)
for side,d,box,clip in [('left',A['dL'],(50,880,340,1140),xx<=VX),('right',A['dR'],(2560,890,2880,1130),xx>=VX)]:
  hs=head(box); hs=cv2.morphologyEx(u8(hs),cv2.MORPH_CLOSE,disk(2)).astype(bool)
  hred=is_('red')&hs; hred=cv2.morphologyEx(u8(hred),cv2.MORPH_OPEN,disk(1)).astype(bool)
  shaft=(d<=23.5)&clip; sred=(d<=13.5)&clip
  if side=='left': shaft&=xx>=200; sred&=xx>=200
  else: shaft&=xx<=2700; sred&=xx<=2700
  S=sm(shaft|hs,1.0)
  vis_red=sm(sred|hred,0.8)&S
  red_paint=(dil(vis_red,4)&S)
  black=S&~vis_red
  EL[f'{side} arrow']={'red':red_paint&~cover,'black':black&~cover}
  SIL[side+' arrow']=S
# ---------------- lettering ----------------
def letters(box,kinds):
  x0,y0,x1,y1=box; m=np.zeros((h,w),bool); m[y0:y1,x0:x1]=True
  sel=np.zeros((h,w),bool)
  for k in kinds: sel|=is_(k)
  sel&=m; l,n=ndi.label(sel); keep=np.zeros((h,w),bool)
  for i,sl in enumerate(ndi.find_objects(l)):
    if (l[sl]==i+1).sum()>80 and sl[0].start>y0 and sl[1].start>x0 and sl[0].stop<y1 and sl[1].stop<x1: keep|=l==i+1
  return keep
for side,b10,bwl in [('left',(100,1150,860,1380),(850,1140,1160,1370)),('right',(1660,1150,2410,1395),(2395,1100,2730,1360))]:
  S=letters(b10,['red','black'])
  S=cv2.morphologyEx(cv2.morphologyEx(u8(S),cv2.MORPH_OPEN,disk(2)),cv2.MORPH_CLOSE,disk(2)).astype(bool); S=sm(S,1.0)
  r=cv2.morphologyEx(u8(is_('red')&S),cv2.MORPH_OPEN,disk(2)).astype(bool); r=sm(r,1.0)&S
  EL[f'{side} 10 points']={'red':dil(r,4)&S,'black':S&~r}
  WL=letters(bwl,['black']); WL=cv2.morphologyEx(cv2.morphologyEx(u8(WL),cv2.MORPH_OPEN,disk(2)),cv2.MORPH_CLOSE,disk(2)).astype(bool)
  EL[f'{side} when lit']={'black':sm(WL,1.0)}
np.savez_compressed('elements.npz',**{f'{e}|{k}':v for e,d in EL.items() for k,v in d.items()})
pal={'white':(224,235,242),'red':(30,40,184),'yellow':(44,172,226),'skin':(126,180,227),'green':(74,107,31),'black':(20,23,26)}
ph=cv2.imread('comp.png'); vis=np.full_like(ph,200); vis2=ph.copy()
for k in ['white','skin','yellow','red','green','black']:
  for e,d in EL.items():
    if k in d: vis[d[k]]=pal[k]; vis2[d[k]]=pal[k]
cv2.imwrite('build_vis.png',vis); cv2.imwrite('build_vis_s.jpg',cv2.resize(vis,None,fx=0.35,fy=0.35,interpolation=cv2.INTER_AREA))
cv2.imwrite('build_on.jpg',cv2.resize(cv2.addWeighted(ph,0.35,vis2,0.65,0),None,fx=0.35,fy=0.35,interpolation=cv2.INTER_AREA))
