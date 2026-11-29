# usage: build2.py LL|LR -> <side>_parts.pkl
# Shapes from the internet rendition (clean art), each glyph fitted (ECC affine) onto where it is printed in the photo.
import cv2,numpy as np,json,potrace,sys,pickle
from scipy import ndimage as ndi
from fit import simplify_d
side=sys.argv[1]; root=sys.argv[2] if len(sys.argv)>2 else '..'
S=4; WOUT=6.0; UNDER=2.1
WIN={'LL':(230,100,1570,830),'LR':(140,160,1420,940)}[side]
X0P,Y0P,X1P,Y1P=WIN; PW,PH=X1P-X0P,Y1P-Y0P
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
R=cv2.imread(root+'/Playfield Tropic Isle.jpg')
A=np.vstack([np.load(side+'_rendA.npy'),[0,0,1]])       # rendition px -> page px
ph=cv2.imread(side+'_ph.png'); H,W=ph.shape[:2]
rc=cv2.imread(side+'_rc.png')
hsv=cv2.cvtColor(rc,cv2.COLOR_BGR2HSV); h,s_,v=[x.astype(int) for x in cv2.split(hsv)]
rred=((h<10)|(h>165))&(s_>100)&(v>70); rblk=(v<80)&~rred
G=pickle.load(open(side+'_geoms.pkl','rb'))
def raster(g):
  m=np.zeros((H,W),np.uint8)
  for p in (list(g.geoms) if hasattr(g,'geoms') else [g]):
    cv2.fillPoly(m,[np.round(np.array(p.exterior.coords)).astype(np.int32)],1)
    for i in p.interiors: cv2.fillPoly(m,[np.round(np.array(i.coords)).astype(np.int32)],0)
  return m>0
T={k:raster(g) for k,g in G.items()}
pred=np.load(side+'_seg.npz')['red']
pl,pk=ndi.label(cv2.morphologyEx(pred.astype(np.uint8),cv2.MORPH_CLOSE,K(3))>0)
for nm in ['5','0','arrow']:
  ids=np.unique(pl[T[nm]&(pl>0)]); r=np.isin(pl,ids)
  r=cv2.morphologyEx(r.astype(np.uint8),cv2.MORPH_CLOSE,K(4))
  T[nm]=cv2.dilate(r,K(6))>0
# rendition glyphs (page coords, 300dpi) -------------------------------------------------
lab,k=ndi.label(cv2.morphologyEx(rred.astype(np.uint8),cv2.MORPH_CLOSE,K(2))>0)
objs=ndi.find_objects(lab); sz=ndi.sum(np.ones_like(lab),lab,range(1,k+1))
cand=[i for i in range(k) if sz[i]>400]
def ov(i,m): return (lab==i+1)[m].sum() if True else 0
glyph={}
for name in ['5','0','arrow']:
  tm=cv2.dilate(T[name].astype(np.uint8),K(15))>0
  i=max(cand,key=lambda i:((lab==i+1)&tm).sum())
  r=lab==i+1
  near=cv2.dilate(r.astype(np.uint8),K(9))>0
  sil=r|(rblk&near)
  sil=cv2.morphologyEx(sil.astype(np.uint8),cv2.MORPH_CLOSE,K(2))>0
  hl,hk=ndi.label(~sil); hs=ndi.sum(np.ones_like(hl),hl,range(1,hk+1))
  for j,q in enumerate(hs):
    if q<800: sil[hl==j+1]=True
  glyph[name]=sil
# POINTS letters: black components of the rendition near the photo's POINTS
tm=cv2.dilate(T['POINTS'].astype(np.uint8),K(20))>0
bl,bk=ndi.label(rblk&tm); bs=ndi.sum(np.ones_like(bl),bl,range(1,bk+1)); bo=ndi.find_objects(bl)
letters=[i for i in range(bk) if bs[i]>300]
letters=sorted(letters,key=lambda i:bo[i][1].start)
for n,i in zip('POINTS',letters): glyph['POINTS '+n]=bl==i+1
print(side,'letters found',len(letters))
# per-glyph ECC fit onto the photo --------------------------------------------------------
f=lambda m:cv2.GaussianBlur(m.astype(np.float32),(0,0),4)
crit=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6)
def ecc(src,tgt,mode,init=None):
  reg=cv2.dilate(src.astype(np.uint8),K(25))>0
  ys,xs=np.nonzero(reg); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
  Sh=np.array([[1,0,x0],[0,1,y0],[0,0,1]],float)
  w0=np.eye(3) if init is None else np.linalg.inv(Sh)@np.linalg.inv(init)@Sh   # ECC warp: tgt->src
  warp=w0[:2].astype(np.float32)
  cc,warp=cv2.findTransformECC(f((tgt&reg)[y0:y1,x0:x1]),f(src[y0:y1,x0:x1]),warp,mode,crit,None,5)
  return cc,Sh@np.linalg.inv(np.vstack([warp,[0,0,1]]))@np.linalg.inv(Sh)
def desc(M): return 'scale %.3f rot %+.2f'%(np.sqrt(abs(np.linalg.det(M[:2,:2]))),np.degrees(np.arctan2(M[1,0],M[0,0])))
fits={}
for name in ['5','0']:
  cc,M=ecc(glyph[name],T[name],cv2.MOTION_AFFINE); fits[name]=M; print(f'  {name:9s} cc {cc:.3f}',desc(M))
word=np.zeros_like(glyph['5'])
for n in 'POINTS': word|=glyph['POINTS '+n]
cc,MW=ecc(word,T['POINTS'],cv2.MOTION_AFFINE); print('  POINTS word cc %.3f'%cc,desc(MW))
for n in 'POINTS':
  try:
    cc,M=ecc(glyph['POINTS '+n],T['POINTS'],cv2.MOTION_EUCLIDEAN,MW)
    d=M@np.linalg.inv(MW); rot=np.degrees(np.arctan2(d[1,0],d[0,0])); sh=np.hypot(*(M[:2,2]-MW[:2,2]+0))
    c=np.array([*np.argwhere(glyph['POINTS '+n]).mean(0)[::-1],1]); mv=np.linalg.norm((M@c-MW@c)[:2])
    ok=abs(rot)<4 and mv<12
  except cv2.error: ok=False; cc=-1; rot=0; mv=0
  fits['POINTS '+n]=M if ok else MW
  print(f'  letter {n} cc {cc:.3f} extra rot {rot:+.2f} move {mv:.1f}px', 'ok' if ok else '-> word fit')
# high-res masks: rendition -> 4x page window ---------------------------------------------
def hires(name):
  # mask in rendition-page coords at 300dpi -> 4x page window via fit
  Sc=np.array([[S,0,-X0P*S],[0,S,-Y0P*S],[0,0,1]])
  M=(Sc@fits[name])[:2].astype(np.float32)
  big=cv2.warpAffine(cv2.GaussianBlur(glyph[name].astype(np.float32),(0,0),0.8),M,(PW*S,PH*S),flags=cv2.INTER_CUBIC)
  return cv2.GaussianBlur(big,(0,0),5)>0.5
def trace(mask,E=1.0):
  pl=potrace.Bitmap(~mask).trace(turdsize=200,alphamax=1.0,opticurve=True,opttolerance=0.4)
  fm=lambda p:'%.2f %.2f'%(p.x/S,p.y/S); d=[]
  for c in pl:
    s='M '+fm(c.start_point)
    for sg in c.segments:
      s+=(' L '+fm(sg.c)+' L '+fm(sg.end_point)) if sg.is_corner else (' C '+fm(sg.c1)+' '+fm(sg.c2)+' '+fm(sg.end_point))
    d.append(s+' Z')
  return simplify_d(' '.join(d),E=E)
def inset(m,d):
  dt=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); return dt>d*S
parts={}
for name in ['5','0']:
  sil=hires(name)
  parts[('black',name)]=trace(sil&~inset(sil,WOUT))
  parts[('red',name)]=trace(inset(sil,UNDER))
# --- arrow: from the photo (the rendition's arrows are drawn differently)
from shapely.geometry import Polygon
from geom import geom_d
if side=='LL':   # straight barbed arrow: 7-point polygon, constant 0.020in outline, mitred corners
  P=Polygon(json.load(open('LL_arrow_poly.json'))).buffer(0)
  mit=lambda g,d:g.buffer(d,join_style=2,mitre_limit=10)
  parts[('black','arrow')]=geom_d(P.difference(mit(P,-WOUT)),0,0,X0P,Y0P)
  parts[('red','arrow')]=geom_d(mit(P,-UNDER),0,0,X0P,Y0P)
else:            # brush-drawn curved arrow with a heavy shadow: black = silhouette, red = the printed red
  def win(m,sig):
    f=cv2.resize(m[Y0P:Y1P,X0P:X1P].astype(np.float32),(PW*S,PH*S),interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(f,(0,0),sig*S)>0.5
  sil=win(np.load('LR_arrow_sil.npy'),1.5)
  rv=np.load(side+'_seg.npz')['red']&np.load('LR_arrow_sil.npy')
  rv=cv2.morphologyEx(rv.astype(np.uint8),cv2.MORPH_CLOSE,K(3))>0
  rv=win(rv,2.5)&inset(sil,WOUT*0.6)
  dt=cv2.distanceTransform((~rv).astype(np.uint8),cv2.DIST_L2,5)
  parts[('black','arrow')]=trace(sil&~rv)
  parts[('red','arrow')]=trace((dt<=(WOUT-UNDER)*S)&inset(sil,1.0))
pts=np.zeros((PH*S,PW*S),bool)
for n in 'POINTS': pts|=hires('POINTS '+n)
parts[('black','POINTS')]=trace(pts)
pickle.dump(dict(parts=parts,X0P=X0P,Y0P=Y0P,PW=PW,PH=PH),open(side+'_parts.pkl','wb'))
print(side,' '.join(f'{c}/{n}:{v[1]}' for (c,n),v in parts.items()))
