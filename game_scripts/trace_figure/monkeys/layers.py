import cv2,numpy as np,json
from scipy import ndimage as ndi
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
dil=lambda m,k:cv2.dilate(u8(m),disk(k)).astype(bool)
ero=lambda m,k:cv2.erode(u8(m),disk(k)).astype(bool)
names=json.load(open('names.json')); I={n:i for i,n in enumerate(names)}
RL=np.load('RL.npy'); h,w=RL.shape
CX,CY,RO=1089,1743,966
yy,xx=np.mgrid[0:h,0:w]; rr=np.hypot(xx-CX,yy-CY)
CUT=rr<RO-15          # monkeys run under the ring's outer black line (0.05in wide)
ring=rr<RO+3
rfig=~np.isin(RL,[I['wood'],I['white']])&~ring
lr,_=ndi.label(rfig)
def comp_at(sx,sy):
  win=lr[sy-30:sy+30,sx-30:sx+30]; v=np.bincount(win[win>0]).argmax(); return lr==v
seeds={'red':[(300,800)],'blue':[(1000,560),(830,680)],'green':[(1850,800)]}
heads={'red':(300,520,420,640),'blue':(800,20,1250,320),'green':(1640,520,1800,600)}
RLL=cv2.cvtColor(cv2.imread('rendL.png'),cv2.COLOR_BGR2LAB)[:,:,0]
blk=((RL==I['black'])|(RLL<110))&~ring; lb,nb=ndi.label(blk); objs=ndi.find_objects(lb)
COL=['red','yellow','cream','skin','blue','green']
out={k:np.zeros((h,w),bool) for k in COL+['black','white']}
FIG=np.zeros((h,w),bool)
OWN={}
PL=cv2.GaussianBlur(cv2.cvtColor(cv2.imread('comp.png'),cv2.COLOR_BGR2LAB)[:,:,0],(0,0),2)
for n in seeds:
  z=np.zeros((h,w),bool)
  for s in seeds[n]: z|=comp_at(*s)
  for _ in range(2):   # pick up parts split off by thin halo gaps (e.g. red monkey's hands)
    near=np.unique(lr[dil(z,10)&(lr>0)&~z])
    for v in near:
      cm=lr==v
      if cm.sum()<20000 and (RL[cm]==I['black']).mean()<0.6: z|=cm
  a,b,c,d=heads[n]; mk=np.zeros((h,w),bool)
  for i,sl in enumerate(objs):
    cy=(sl[0].start+sl[0].stop)/2; cx=(sl[1].start+sl[1].stop)/2
    if a<=cx<=c and b<=cy<=d and (sl[0].stop-sl[0].start)*(sl[1].stop-sl[1].start)<30000 and not (z&(lb==i+1)).any():
      mk|=(lb==i+1)
  zone=dil(z,6)
  if n=='red': z[1225:]=False; z[1200:,:246]=False   # stop at the hind foot (black line below is not monkey)
  # rendition parts reaching into the ring band (feet/hands) - re-add pixels up to CUT
  fig=z.copy()
  fig=cv2.morphologyEx(u8(fig),cv2.MORPH_CLOSE,disk(3)).astype(bool)
  holes=ndi.binary_fill_holes(fig)&~fig; lh,nh=ndi.label(holes); sz=ndi.sum(holes,lh,range(1,nh+1))
  fig|=np.r_[False,sz<1500][lh]
  fig=cv2.GaussianBlur(u8(fig).astype(np.float32),(0,0),1.6)>0.5
  # run into the ring's black line where the monkey touches it (hands/feet)
  fig|=dil(fig,12)&(rr>RO-6)&(rr<RO+4)&dil(fig&(rr<RO+8),12)
  fig&=~(rr<RO-6)
  l2,_=ndi.label(fig); keep=np.unique(l2[z&fig]); keep=keep[keep>0]; fig=np.isin(l2,keep)
  # colour labels from rendition
  cmap={'red':'red','yellow':'yellow','skin':'cream' if n=='red' else 'skin','blue':'blue','green':'green'}
  lab=np.full((h,w),-1,np.int8)
  for k,v in cmap.items(): lab[(RL==I[k])&fig]=COL.index(v)
  okc={'red':['red','yellow','cream'],'blue':['blue','yellow','skin','red'],'green':['green','yellow','skin','red']}[n]
  for i,k in enumerate(COL):
    if k not in okc: lab[lab==i]=-1
  if n=='red':   # pale interior patches (belly, ear) read cream on the board
    wm=(RL==I['white'])&ero(fig,1); lw_,nw=ndi.label(wm); sw=ndi.sum(wm,lw_,range(1,nw+1))
    lab[np.r_[False,sw>=600][lw_]&ero(wm,1)]=COL.index('cream')
  rblack=((RL==I['black'])&fig)
  W=6
  inner=ero(fig,10)
  bint=rblack&inner
  bint=cv2.morphologyEx(u8(bint),cv2.MORPH_OPEN,disk(1)).astype(bool)
  conn=rblack&~inner&dil(bint,6)
  oband=fig&~ero(fig,W)
  nb_=(oband|bint|conn)&fig
  lbb,nbb=ndi.label(nb_); s2=ndi.sum(nb_,lbb,range(1,nbb+1)); nb_=np.r_[False,s2>=12][lbb]
  known=(lab>=0)&~nb_&fig
  _,idx=ndi.distance_transform_edt(~known,return_indices=True)
  L2=lab[idx[0],idx[1]]
  if n!='red':   # rendition halo read as skin where the board is dark (green/blue fur or worn wood)
    bad=(lab==COL.index('skin'))&(PL<135)
    bad=cv2.morphologyEx(u8(bad),cv2.MORPH_OPEN,disk(2)).astype(bool)
    if n=='green':   # damaged/haloed areas: skin only on the hands and foot
      okb=np.zeros((h,w),bool)
      for (a1,b1,c1,d1) in [(1700,540,1900,660),(1880,1050,2020,1180),(1540,885,1650,960),(1940,1290,2130,1450)]: okb[b1:d1,a1:c1]=True
      bad|=(lab==COL.index('skin'))&~okb
    lab[bad]=-1
    known=(lab>=0)&~nb_&fig
    _,idx=ndi.distance_transform_edt(~known,return_indices=True)
    L2=lab[idx[0],idx[1]]
  # tiny pale islands (halo anti-aliasing in the rendition) -> nearest other colour
  for pk in ('skin','cream'):
    pi=COL.index(pk); pm=(L2==pi)&fig; lp,np_=ndi.label(pm); sp=ndi.sum(pm,lp,range(1,np_+1)); thick=ndi.sum(ero(pm,6),lp,range(1,np_+1))
    sm=np.r_[False,(sp<400)|(thick<0.08*sp)][lp]
    if sm.any():
      kn=fig&~sm&(L2>=0); _,ix=ndi.distance_transform_edt(~kn,return_indices=True); L2=np.where(sm,L2[ix[0],ix[1]],L2)
  for i,k in enumerate(COL):
    m=(L2==i)&fig&~nb_
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),0.8)>0.5
    lm,nm=ndi.label(m); s3=ndi.sum(m,lm,range(1,nm+1)); m=np.r_[False,s3>=25][lm]
    out[k]|=(m|(dil(m,4)&nb_))&fig
  cov=np.zeros((h,w),bool)
  for k in COL: cov|=out[k]&fig
  unc=fig&~cov&~nb_
  for i,k in enumerate(COL): out[k]|=unc&(L2==i)
  lm_,nm_=ndi.label(mk); smk=ndi.sum(mk,lm_,range(1,nm_+1)); mk=np.r_[False,smk>=40][lm_]
  marks=cv2.GaussianBlur(u8(dil(mk,1)&~fig).astype(np.float32),(0,0),0.8)>0.5
  out['black']|=nb_|marks
  out['white']|=ero(fig,2)
  FIG|=fig
  OWN[n]=fig|marks
  print(n,'fig px',fig.sum(),'marks',ndi.label(mk)[1])
c=out['cream']; lc,nc=ndi.label(c); sc=ndi.sum(c,lc,range(1,nc+1)); small=np.r_[False,sc<500][lc]
out['red']|=small&~out['black']; out['cream']&=~small
np.savez_compressed('layers.npz',**out); np.save('fig.npy',FIG); np.savez_compressed('owner.npz',**OWN)
pal={'white':(224,235,242),'red':(30,40,184),'yellow':(44,172,226),'cream':(139,201,240),'skin':(126,180,227),'blue':(153,130,47),'green':(74,107,31),'black':(20,23,26)}
ph=cv2.imread('comp.png'); vis=ph.copy()
for k in ['white','cream','skin','yellow','red','blue','green','black']: vis[out[k]]=pal[k]
cv2.imwrite('lay_vis.png',vis); cv2.imwrite('lay_vis_s.jpg',cv2.resize(vis,None,fx=0.4,fy=0.4))
