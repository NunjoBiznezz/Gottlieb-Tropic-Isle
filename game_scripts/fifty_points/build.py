# usage: build.py LL|LR -> <side>_parts.pkl.  Glyphs rebuilt as rounded polygons from the photo.
import cv2,numpy as np,json,sys,pickle
from scipy import ndimage as ndi
from geom import poly_from_mask,to_shapely,geom_d
from shapely.ops import unary_union
side=sys.argv[1]
WOUT=6.0; UNDER=2.1        # outline 0.020in; colour runs 0.013in under it
EPS=2.2                    # polygon tolerance, px (0.007in)
RD,RDC=9.0,3.0             # digit silhouette corner radii convex/concave (px)
RP,RPC=2.5,1.5             # POINTS corner radii
WIN={'LL':(230,100,1570,830),'LR':(140,160,1420,940)}[side]
X0P,Y0P,X1P,Y1P=WIN; PW,PH=X1P-X0P,Y1P-Y0P
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
ph=cv2.imread(side+'_ph.png'); G=cv2.GaussianBlur(ph[:,:,1],(0,0),1.2)
seg=np.load(side+'_seg.npz'); red=seg['red']
ad=cv2.adaptiveThreshold(G,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,201,22)>0
dark=(ad|seg['dark'])&~red
parts={}
def add(col,part,dn): parts[(col,part)]=dn
def mitre(g,d): return g.buffer(d,join_style=2,mitre_limit=5)
lab,k=ndi.label(cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_CLOSE,K(3))>0)
sizes=ndi.sum(np.ones_like(lab),lab,range(1,k+1)); objs=ndi.find_objects(lab)
big=list(np.argsort(-sizes)[:3]); cx={i:(objs[i][1].start+objs[i][1].stop)/2 for i in big}
ar=min(big,key=lambda i:sizes[i]); dg=sorted([i for i in big if i!=ar],key=lambda i:cx[i])
geoms={}
for name,i in [('5',dg[0]),('0',dg[1]),('arrow',ar)]:
  r=(lab==i+1)
  near=cv2.dilate(r.astype(np.uint8),K(9 if name!='arrow' else 8))>0
  m=(r|(dark&near))
  m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,K(4))>0
  # fill small holes only (keep the 0's counter)
  hl,hk=ndi.label(~m); hs=ndi.sum(np.ones_like(hl),hl,range(1,hk+1))
  for j,s_ in enumerate(hs):
    if s_<2500: m[hl==j+1]=True
  m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,K(4))>0
  m=cv2.GaussianBlur(m.astype(np.float32),(0,0),3 if name=='arrow' else 4)>0.5
  g=unary_union(to_shapely(poly_from_mask(m,EPS if name!='arrow' else 1.6)))
  geoms[name]=g
  if name=='arrow':
    sil=g; inner=mitre(sil,-WOUT); col=mitre(sil,-UNDER)
    bl=sil.difference(inner)
    add('black',name,geom_d(bl,0,0,X0P,Y0P)); add('red',name,geom_d(col,0,0,X0P,Y0P))
  else:
    inner=mitre(g,-WOUT); col=mitre(g,-UNDER)
    d1,n1=geom_d(g,RD,RDC,X0P,Y0P); d2,n2=geom_d(inner,max(RD-WOUT,1.5),RDC+WOUT,X0P,Y0P)
    add('black',name,(d1+' '+d2,n1+n2))
    add('red',name,geom_d(col,max(RD-UNDER,1.5),RDC+UNDER,X0P,Y0P))
# POINTS
p=np.load(side+'_pts_raw.npy')
p=cv2.morphologyEx(p.astype(np.uint8),cv2.MORPH_CLOSE,K(4 if side=='LL' else 2))>0
hl,hk=ndi.label(~p); hs=ndi.sum(np.ones_like(hl),hl,range(1,hk+1))
for j,s_ in enumerate(hs):
  if s_<150: p[hl==j+1]=True
p=cv2.morphologyEx(p.astype(np.uint8),cv2.MORPH_OPEN,K(3))>0
p=cv2.GaussianBlur(p.astype(np.float32),(0,0),2.5)>0.5
g=unary_union(to_shapely(poly_from_mask(p,EPS)))
geoms['POINTS']=g
add('black','POINTS',geom_d(g,RP,RPC,X0P,Y0P))
pickle.dump(dict(parts=parts,X0P=X0P,Y0P=Y0P,PW=PW,PH=PH),open(side+'_parts.pkl','wb'))
pickle.dump(geoms,open(side+'_geoms.pkl','wb'))
print(side,' '.join(f'{c}/{n}:{v[1]}' for (c,n),v in parts.items()))
