import cv2,numpy as np,json,potrace
from scipy import ndimage as ndi
from fit import simplify_d
from shapely.geometry import Polygon
pal=json.load(open('palette.json'))['colors']; info=json.load(open('info.json'))
S=4; WOUT=6.0; UNDER=2.1        # outline 0.020in, colour edge 0.007in inside silhouette (runs 0.013in under black)
X0P,Y0P,X1P,Y1P=255,246,1695,1080   # page window in ph coords (300 dpi)
PW,PH=X1P-X0P,Y1P-Y0P
H,W=np.load('S200.npy').shape
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def up(m):   # 300dpi bool page mask -> 4x window, smoothed
  f=cv2.resize(m[Y0P:Y1P,X0P:X1P].astype(np.float32),(PW*S,PH*S),interpolation=cv2.INTER_LINEAR)
  return cv2.GaussianBlur(f,(0,0),3)>0.5
def smooth(m,r=10):
  m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,K(r)); return cv2.morphologyEx(m,cv2.MORPH_CLOSE,K(r))>0
def trace(mask,E=1.0):
  pl=potrace.Bitmap(~mask).trace(turdsize=100,alphamax=1.0,opticurve=True,opttolerance=0.4)
  f=lambda p:'%.2f %.2f'%(p.x/S,p.y/S); d=[]
  for c in pl:
    s='M '+f(c.start_point)
    for sg in c.segments:
      s+=(' L '+f(sg.c)+' L '+f(sg.end_point)) if sg.is_corner else (' C '+f(sg.c1)+' '+f(sg.c2)+' '+f(sg.end_point))
    d.append(s+' Z')
  return simplify_d(' '.join(d),E=E)
def inset(m,dist):  # m at 4x; keep pixels deeper than dist (page units)
  dt=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); return dt>dist*S
def ell(cx,cy,a,b,ang,rev=False):
  k=0.5523; t=np.radians(ang); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
  P=[(a,0),(a,k*b),(k*a,b),(0,b),(-k*a,b),(-a,k*b),(-a,0),(-a,-k*b),(-k*a,-b),(0,-b),(k*a,-b),(a,-k*b),(a,0)]
  P=[R@np.array(p)+[cx-X0P,cy-Y0P] for p in P]
  if rev: P=P[::-1]
  s='M %.2f %.2f'%tuple(P[0])
  for i in range(1,13,3): s+=' C %.2f %.2f %.2f %.2f %.2f %.2f'%(*P[i],*P[i+1],*P[i+2])
  return s+' Z'
def poly(P): return 'M '+' L '.join('%.2f %.2f'%(x-X0P,y-Y0P) for x,y in P)+' Z'
parts={}   # (colour, part) -> (d, segments)
def add(col,part,d,n): parts[(col,part)]=(d,n)
def outlined(part,Sil,col):   # Sil at 4x
  add('black',part,*trace(Sil&~inset(Sil,WOUT)))
  c=trace(inset(Sil,UNDER)); add(col,part,*c)
  if col in ('green','red') and part!='arrow': add('white',part,*c)   # underbase
def outlined_0(part,e,cn,col):
  ew,eu=dict(e),dict(e); ew['a']-=WOUT; ew['b']-=WOUT; eu['a']-=UNDER; eu['b']-=UNDER
  cw,cu=dict(cn),dict(cn); cw['a']+=WOUT; cw['b']+=WOUT; cu['a']+=UNDER; cu['b']+=UNDER
  E=lambda q,rev=False: ell(q['cx'],q['cy'],q['a'],q['b'],q['ang'],rev)
  add('black',part,E(e)+' '+E(ew,True)+' '+E(cw)+' '+E(cn,True),16)
  add(col,part,E(eu)+' '+E(cu,True),8)
  add('white',part,E(eu)+' '+E(cu,True),8)
# --- 200 (photo)
ell2=json.load(open('ell200.json'))
m2=smooth(up(np.load('S200_2.npy')),16); m2=cv2.GaussianBlur(m2.astype(np.float32),(0,0),22)>0.5
outlined('200 - 2',m2,'red')
for k in ['200 01','200 02']:
  e,cn=ell2[k]; outlined_0('200 - 0'+k[-1],e,cn,'red')
# --- arrow (photo, rebuilt as a symmetric 7-point polygon round a vertical axis)
P=np.load('arrow_red.npy').astype(float)   # visible red: lhead, tip, rhead, rshaft-in, rshaft-top, lshaft-top, lshaft-in
ax=(P[1,0]+(P[0,0]+P[2,0])/2+(P[3,0]+P[6,0])/2+(P[4,0]+P[5,0])/2)/4
hw=((P[2,0]-P[0,0])/2); sw=((P[3,0]-P[6,0])+(P[4,0]-P[5,0]))/4
yh=(P[0,1]+P[2,1]+P[3,1]+P[6,1])/4; yt=(P[4,1]+P[5,1])/2; tip=P[1,1]
red=Polygon([(ax-hw,yh),(ax,tip),(ax+hw,yh),(ax+sw,yh),(ax+sw,yt),(ax-sw,yt),(ax-sw,yh)])
sil=red.buffer(WOUT-UNDER*0+0.0,join_style=2) if False else red.buffer(WOUT-UNDER,join_style=2,mitre_limit=10).buffer(UNDER,join_style=2,mitre_limit=10)
# visible red edge = silhouette - WOUT, so silhouette = red grown by WOUT
sil=red.buffer(WOUT,join_style=2,mitre_limit=10); inner=sil.buffer(-WOUT,join_style=2,mitre_limit=10); col=sil.buffer(-UNDER,join_style=2,mitre_limit=10)
cs=lambda g: list(g.exterior.coords)[:-1]
add('black','arrow',poly(cs(sil))+' '+poly(cs(inner)[::-1]),len(cs(sil))+len(cs(inner)))
add('red','arrow',poly(cs(col)),len(cs(col)))
print('arrow: head %.3fin wide, shaft %.3fin, overall %.3fin tall (silhouette)'%(2*hw/300+2*WOUT/300*1.0,2*sw/300,(tip-yt)/300))
# --- rendition words
rc=cv2.imread('rc.png'); hsv=cv2.cvtColor(rc,cv2.COLOR_BGR2HSV); h,s,v=[x.astype(int) for x in cv2.split(hsv)]
rblack=(v<70); rgreen=(h>50)&(h<95)&(s>80)&(v>50)
exec(open('rfit.py').read().split('rsrc=')[0].split("RB=")[1].join(['RB=',''])) if False else None
RB={'20':(1270,520,1575,712),'points':(1205,705,1645,805),'except':(1190,812,1630,925),'when':(1590,935,1980,1050),'lit':(1650,1045,1895,1160)}
WA=json.load(open('wordA.json'))
L=json.load(open('letters.json')); WA['points']=[x for x in L if x['word']=='points' and x['cc']<0][0]['A']
hole_r=(1390,1050)
def rmask(n,src):
  x0,y0,x1,y1=RB[n]; m=np.zeros(rc.shape[:2],np.uint8); m[y0:y1,x0:x1]=src[y0:y1,x0:x1]
  m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
  lab,k=ndi.label(m); keep=np.zeros_like(m,bool)
  for i,sl in enumerate(ndi.find_objects(lab)):
    comp=lab[sl]==i+1
    if comp.sum()<150: continue
    w=sl[1].stop-sl[1].start
    yy,xx=np.nonzero(comp); yy=yy+sl[0].start; xx=xx+sl[1].start
    if np.mean(np.hypot(xx-1400,yy-1060)<165)>0.3: continue   # rendition's black insert hole edge
    keep[sl]|=comp
  A=np.array(WA[n],float); A4=A*S; A4[:,2]-=[X0P*S,Y0P*S]
  f=cv2.warpAffine(keep.astype(np.float32),A4,(PW*S,PH*S),flags=cv2.INTER_LINEAR)
  return cv2.GaussianBlur(f,(0,0),7)>0.5
for n,lab_ in [('points','POINTS'),('except','EXCEPT'),('when','WHEN'),('lit','LIT')]:
  add('black',lab_,*trace(smooth(rmask(n,rblack),8)))
# 20: silhouette = black + green from the rendition; the 0 as ellipses
S20=smooth(rmask("20",rblack|rgreen),8)
lab,k=ndi.label(S20); objs=ndi.find_objects(lab); order=sorted(range(k),key=lambda i:objs[i][1].start)
two=lab==order[0]+1; zero=lab==order[1]+1
# the rendition 0 has its counter; refill counter from the rendition hole
outlined('20 - 2',two,'green')
def efit4(m):
  c,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=max(c,key=cv2.contourArea)
  (cx,cy),(MA,ma),ang=cv2.fitEllipse(c); return dict(cx=cx/S+X0P,cy=cy/S+Y0P,a=MA/2/S,b=ma/2/S,ang=ang)
zf=ndi.binary_fill_holes(zero); cnt=zf&~zero; cl,ck=ndi.label(cnt); cs_=ndi.sum(cnt,cl,range(1,ck+1)); cnt=cl==1+np.argmax(cs_)
e0=efit4(zf); c0=efit4(cnt); print('20 0 outer',{k:round(v,2) for k,v in e0.items()},'counter',{k:round(v,2) for k,v in c0.items()})
outlined_0('20 - 0',e0,c0,'green')
json.dump({k:[v[1]] for k,v in {f'{a}|{b}':c for (a,b),c in parts.items()}.items()},open('counts.json','w'))
# --- hole
HC=(1058.4,776.8,156.75)
pickle=dict(parts=parts,HC=HC,X0P=X0P,Y0P=Y0P,PW=PW,PH=PH)
import pickle as pk; pk.dump(pickle,open('parts.pkl','wb'))
for (c,p),(d,n) in parts.items(): print(c,p,n)
