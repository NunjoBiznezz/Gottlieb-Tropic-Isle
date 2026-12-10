"""Step 2: new hand/foot masks (2x) from the board photo or the flat rendition -> new.npz.
Run in a scratch folder: python3 hands_build.py <game folder>  (needs old.npz from hands_raster.py, flatL.npy from hands_flat.py)"""
import cv2,numpy as np,json,sys,os
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=sys.argv[1]
from scipy import ndimage as ndi
from sklearn.neighbors import KNeighborsClassifier
S=2
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
dil=lambda m,k:cv2.dilate(u8(m),disk(k)).astype(bool)
ero=lambda m,k:cv2.erode(u8(m),disk(k)).astype(bool)
up=lambda m:cv2.resize(u8(m),None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST).astype(bool)
M0=dict(np.load('old.npz')); M={k:up(v) for k,v in M0.items()}; h,w=M['black-red-monkey'].shape
photo=cv2.resize(cv2.imread(os.path.join(ROOT,'images','CC monkeys.jpg')),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
LAB=cv2.cvtColor(cv2.GaussianBlur(photo,(0,0),1.2),cv2.COLOR_BGR2LAB).astype(np.float32)
FL=cv2.resize(np.load('flatL.npy'),None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST)  # 0 wood 1 white 2 tan 3 red 4 green 5 yellow 6 black 7 blue
CX,CY,RO=1035*S,1743*S,966*S
yy,xx=np.mgrid[0:h,0:w]; rr=np.hypot(xx-CX,yy-CY)
SKIN={'red':'yellow','blue':'tan','green':'tan'}; BODY={'red':'red','blue':'blue','green':'green'}
FLSKIN={'red':[5],'blue':[2],'green':[2]}; FLBODY={'red':[3],'blue':[7],'green':[4]}
EXT=json.load(open(os.path.join(HERE,'hands.json')))
OUT={}
Lc=LAB[:,:,0]; ch=np.hypot(LAB[:,:,1]-128,LAB[:,:,2]-128)
for mn,cfg in EXT.items():
  src=cfg['src']
  sk=M[f'{SKIN[mn]}-{mn}-monkey']; bd=M[f'{BODY[mn]}-{mn}-monkey']; bk=M[f'black-{mn}-monkey']; wh=M[f'white-{mn}-monkey']
  sil=wh|bk|sk|bd
  l,_=ndi.label(sk); comp=np.isin(l,[e[0] for e in cfg['parts']])
  if src=='photo':
    band=dil(comp,45*S)
    T=np.full((h,w),-1,np.int8)
    T[band&~dil(sil,8*S)&(rr>RO+8*S)]=0; T[band&ero(sk&~bk,5*S)]=2; T[band&ero(bd&~bk,5*S)]=3
    rng=np.random.default_rng(0); X=[];Y=[]
    for c in [0,2,3]:
      ii=np.flatnonzero(T==c); ii=rng.choice(ii,min(5000,len(ii)),replace=False); X.append(LAB.reshape(-1,3)[ii]); Y+=[c]*len(ii)
    knn=KNeighborsClassifier(25).fit(np.vstack(X),Y)
    sel=dil(comp,60*S); idx=np.flatnonzero(sel)
    P=np.zeros((4,h,w),np.float32); pr=knn.predict_proba(LAB.reshape(-1,3)[idx])
    for j,c in enumerate([0,2,3]): P[c].flat[idx]=pr[:,j]
    P=np.array([cv2.GaussianBlur(p,(0,0),1.5) for p in P])
    Bp=np.clip((cfg.get('bl',70)-Lc)/16,0,1); Bp=np.maximum(Bp,((Lc<cfg.get('bl',70)+12)&(ch<17)).astype(np.float32))
    Bp=cv2.GaussianBlur(Bp,(0,0),1.0)
    black=(Bp>0.5)&sel
    C=P.argmax(0); skinp=(C==2)&sel; bodyp=(C==3)&sel; woodp=(C==0)&sel
  for (x0,y0,x1,y1) in cfg.get('flatbox',[]):
    fb=np.zeros((h,w),bool); fb[y0*S:y1*S,x0*S:x1*S]=True; fb&=sel
    black[fb]=(FL==6)[fb]; skinp[fb]=np.isin(FL,FLSKIN[mn])[fb]; bodyp[fb]=np.isin(FL,FLBODY[mn])[fb]; woodp[fb]=np.isin(FL,[0,1])[fb]
    Lc=Lc.copy(); ch=ch.copy(); ch[fb]=99
  if src!='photo':
    sel=dil(comp,60*S)
    black=(FL==6)&sel; skinp=np.isin(FL,FLSKIN[mn])&sel; bodyp=np.isin(FL,FLBODY[mn])&sel; woodp=np.isin(FL,[0,1])&sel
  # remove specks
  def clean(m,a):
    lb,n=ndi.label(m); sz=ndi.sum(m,lb,range(1,n+1)); return np.r_[False,sz>=a][lb]
  black=clean(black,30*S*S)
  if src=='photo':
    bad=np.zeros((h,w),bool); bad[:, :641*S]=True
    for (x0,y0,x1,y1) in cfg.get('flatbox',[]): bad[y0*S:y1*S,x0*S:x1*S]=False
    skinp&=(ch>cfg.get('chroma',20))&~bad; black&=~bad
  Z=dil(comp,16*S)
  ls,_=ndi.label(skinp&dil(comp,40*S)); keep=np.unique(ls[Z&skinp]); Z|=dil(np.isin(ls,keep[keep>0]),10*S)
  for (x0,y0,x1,y1) in cfg.get('notzone',[]): Z[y0*S:y1*S,x0*S:x1*S]=False
  # keep other parts (face, coconuts, patches...) as they are: the zone stays clear of them
  prot=sk&~comp
  for k in M:
    if k.endswith(f'-{mn}-monkey') and k.split('-')[0] not in ('black','white',SKIN[mn],BODY[mn]): prot|=M[k]
  # loose black marks (scratch lines, speed lines...) stay as they are
  lbk,_=ndi.label(bk); fillm=(sk|bd|wh)&~bk
  touch=np.unique(lbk[dil(fillm,2*S)&bk]); marks=bk&~np.isin(lbk,touch)
  Z&=~dil(prot,9*S)&~dil(marks,4*S)
  # skin core: photo skin connected to the old extremity, small holes (wear, finger lines) filled later
  Sk=cv2.morphologyEx(u8(skinp&Z),cv2.MORPH_OPEN,disk(S)).astype(bool)
  Sk=clean(Sk,40*S*S); li,_=ndi.label(Sk); kk=np.unique(li[Sk&dil(comp,2*S)]); Sk=np.isin(li,kk[kk>0])
  Bd=bodyp&Z&dil(bd,3*S)
  core=Sk|Bd
  black=black&Z&dil(core,7*S); black=clean(black,(25 if src=='photo' else 6)*S*S)
  fig=core|black
  fig=cv2.morphologyEx(u8(fig),cv2.MORPH_CLOSE,disk(cfg.get('close',1)*S)).astype(bool)&Z
  if src=='photo': fig&=~(ero(woodp,1*S)&~black)
  holes=ndi.binary_fill_holes(fig)&~fig; lh,nh=ndi.label(holes); hs=ndi.sum(holes,lh,range(1,nh+1)); fig|=np.r_[False,hs<cfg.get('hole',600)*S*S][lh]
  thin=Z&~fig&~cv2.morphologyEx(u8(~fig),cv2.MORPH_OPEN,disk(S)).astype(bool); fig|=thin
  holes=ndi.binary_fill_holes(fig)&~fig; lh,nh=ndi.label(holes); hs=ndi.sum(holes,lh,range(1,nh+1)); fig|=np.r_[False,hs<600*S*S][lh]
  # constant-ish outline where the figure meets the wood inside the zone
  outz=Z&~fig&~dil(~Z,2*S)
  black|=fig&dil(outz,cfg.get('ol',4)*S)
  black&=fig
  inside=fig&~black
  body=inside&bodyp
  body=cv2.morphologyEx(u8(body),cv2.MORPH_OPEN,disk(2*S)).astype(bool)
  lb_,_=ndi.label(body); kk=np.unique(lb_[body&dil(~Z,3*S)]); body=np.isin(lb_,kk[kk>0])
  body=cv2.morphologyEx(u8(body),cv2.MORPH_CLOSE,disk(3*S)).astype(bool)&inside
  skin=inside&~body
  # pure white in the artwork stays open
  wa=(FL==1)&dil(comp,4*S); wa=ero(wa,2*S); wa=clean(wa,40*S*S); wa=dil(wa,2*S)&skin
  skin&=~wa
  # 50-points circle: stop 0.02in inside its outer edge
  near=dil(fig&(rr<RO+8*S),12*S)
  for m in (skin,body,black): m&=~(rr<RO-6*S)
  OUT[mn]=dict(Z=Z,black=black&Z,skin=skin,body=body,wa=wa)
  print(mn,'done')
np.savez_compressed('new.npz',**{f'{k}_{mn}':v for mn,d in OUT.items() for k,v in d.items()})
