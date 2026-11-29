# Build "LC Gottlieb logo.svg": banner geometry (geom.py) + traced lettering (letters.npz)
import numpy as np,cv2,json,potrace
from shapely.geometry import Polygon,MultiPolygon
from shapely.ops import unary_union
from svgpathtools import parse_path
from fit import simplify_d
from geom import *
S=4; Z=np.load('letters.npz'); pal=json.load(open('palette.json'))['colors']
info=json.load(open('info.json'))
BORDER=0.020*300
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def smooth(m,r):
  m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,disk(r)); return cv2.morphologyEx(m,cv2.MORPH_OPEN,disk(r))
def trace(mask,turd=400):
  pl=potrace.Bitmap(~(mask>0)).trace(turdsize=turd,alphamax=1.0,opticurve=True,opttolerance=0.4)
  f=lambda p:'%.2f %.2f'%(p.x/S,p.y/S); d=[]
  for c in pl:
    s='M '+f(c.start_point)
    for sg in c.segments:
      s+=(' L '+f(sg.c)+' L '+f(sg.end_point)) if sg.is_corner else (' C '+f(sg.c1)+' '+f(sg.c2)+' '+f(sg.end_point))
    d.append(s+' Z')
  return ' '.join(d)
def d2poly(d,step=0.5):
  polys=[]
  for sub in parse_path(d).continuous_subpaths():
    n=max(8,int(sub.length()/step)); pts=[sub.point(t) for t in np.linspace(0,1,n,endpoint=False)]
    polys.append(Polygon([(p.real,p.imag) for p in pts]).buffer(0))
  # even-odd: XOR of all rings
  g=polys[0]
  for p in polys[1:]: g=g.symmetric_difference(p)
  return g
def poly2d(g):
  out=[]
  for p in getattr(g,'geoms',[g]):
    for ring in [p.exterior,*p.interiors]:
      c=np.array(ring.coords)[:-1]; out.append('M '+' L '.join('%.2f %.2f'%tuple(x) for x in c)+' Z')
  return ' '.join(out)
def exact(g):  # straight-edged polygon, written as is
  return poly2d(g)
# ---- lettering
r_sc=int(round(0.008*300*S)); r_sm=int(round(0.004*300*S))
script=smooth(Z['script'],r_sc)
sil=cv2.dilate(script,disk(int(round(BORDER*S))))
sil=smooth(sil,r_sc)
paths={}
def add(layer,pid,label,d,E=0.8):
  d2,n=simplify_d(d,E=E); paths.setdefault(layer,[]).append((pid,label,d2,n)); return d2
d_sil=add('red','red-lettering-border','D. Gottlieb &amp; Co. border - red',trace(sil))
add('black','black-lettering','D. Gottlieb &amp; Co. - black',trace(script))
for k,lbl in [('a_product_of','A PRODUCT OF'),('mfrs','MFRS.'),('chicago','CHICAGO 51, ILL.'),('tropic_isle','TROPIC ISLE')]:
  add('black','black-'+k.replace('_','-'),lbl+' - black',trace(smooth(Z[k],r_sm),turd=20),E=0.6)
# ---- banner
FL=fills()
paths.setdefault('white',[]).insert(0,('white-band','band - white',exact(FL['white']),4))
for k in ['red bottom','red top']: paths['red'].insert(0,('red-'+k.split()[1],k.split()[1]+' band - red',exact(FL[k]),3))
paths['yellow']=[('yellow-fold','fold - yellow',exact(FL['yellow fold']),3),('yellow-tab','tab - yellow',exact(FL['yellow tab']),3)]
silp=d2poly(d_sil)
fr=frame().difference(silp)
dfr,nfr=simplify_d(poly2d(fr.simplify(0.15)),E=0.5)
paths['black'].insert(0,('black-banner','banner outline - black',dfr,nfr))
# ---- registration: the two round insert holes left and right below the logo (measured on playfield-rectified.png)
HOLES=[('hole-1','hole 1 (left insert, 0.474in)',6.103,33.451,0.474),('hole-2','hole 2 (right insert, 0.476in)',12.137,33.432,0.476)]
HP=[((bx-info['X0'])*300,(by-info['Y0'])*300,dia*150) for _,_,bx,by,dia in HOLES]
from shapely.geometry import Point
# ---- page
allg=unary_union([frame(),silp]+[Point(x,y).buffer(r) for x,y,r in HP]+[d2poly(p[2]) for p in paths['black'][1:]])
x0,y0,x1,y1=allg.bounds; m=30
x0=int((x0-m)//3*3); y0=int((y0-m)//3*3); W=int(np.ceil(x1+m-x0)); H=int(np.ceil(y1+m-y0))
from svgpathtools import parse_path as pp
import re
def shift(d):
  d=pp(d).translated(complex(-x0,-y0)).d()
  return re.sub(r'-?\d+\.\d+',lambda m:'%.2f'%float(m.group()),d).replace(',',' ')
ox,oy=info['X0']+x0/300,info['Y0']+y0/300
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<!-- LC Gottlieb logo: page origin on the board x {ox:.2f}in, y {oy:.2f}in. 300 units = 1 in. -->',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W} {H}">']
cnt={}
for col in ['white','yellow','red','black']:
  out.append(f'<g inkscape:groupmode="layer" id="{col}" inkscape:label="{col}">')
  for pid,lbl,d,n in paths[col]:
    out.append(f'<path id="{pid}" inkscape:label="{lbl}" fill="{pal[col]["hex"]}" fill-rule="evenodd" d="{shift(d)}"/>'); cnt[pid]=n
  out.append('</g>')
# centre lines of the banner keylines (reference, not cut)
cl=[(TL,TR),(TR,BR),(BR,BL),(BL,TL),(PL,TR),(BL,PR),(BL,F),(F,FV),(T,TR),(T,TV)]
dcl=' '.join('M %.2f %.2f L %.2f %.2f'%(a[0]-x0,a[1]-y0,b[0]-x0,b[1]-y0) for a,b in cl)
out.append('<g inkscape:groupmode="layer" id="centerline" inkscape:label="centerline" style="display:none">')
out.append(f'<path id="centerline-banner" inkscape:label="banner keyline centre lines (frame 0.030in, dividers 0.020in)" data-width="0.030in" fill="none" stroke="#ff00ff" stroke-width="1" d="{dcl}"/>')
out.append('</g>')
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
for (hid,lbl,*_),(x,y,r) in zip(HOLES,HP):
  out.append(f'<path id="{hid}" inkscape:label="{lbl}" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(x-x0,y-y0,r)}"/>')
out.append('</g>')
out.append('</svg>')
open('LC Gottlieb logo.svg','w').write('\n'.join(out))
print('page %.3f x %.3f in, origin x %.2f y %.2f'%(W/300,H/300,ox,oy)); print(cnt)
json.dump(dict(x0=x0,y0=y0,W=W,H=H),open('page.json','w'))
