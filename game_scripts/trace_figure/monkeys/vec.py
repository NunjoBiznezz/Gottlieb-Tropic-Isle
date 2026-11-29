import cv2,numpy as np,json,sys,potrace  # potrace = pip package "potracer"
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','smooth'))
from fit import simplify_d
Z=np.load('layers.npz'); pal=json.load(open(sys.argv[1]))['colors']
X0B,Y0B=5.5,12.5
post1=((9.13-3.3+990.80/300-X0B)*300,(18.31-3.3+128.00/300-Y0B)*300)
hole3=((9.13-3.3+990.00/300-X0B)*300,(18.31-3.3+276.00/300-Y0B)*300)
allm=np.zeros_like(Z['black'])
for k in Z.files: allm|=Z[k]
ys,xs=np.where(allm); m=30
x0=int(min(xs.min(),post1[0]-60)-m); y0=int(min(ys.min(),post1[1]-60)-m)
x1=int(max(xs.max(),hole3[0]+60)+m); y1=int(max(ys.max(),hole3[1]+60)+m)
x0=max(0,(x0//3)*3); y0=max(0,(y0//3)*3); W=x1-x0; H=y1-y0
def trace(mask):
  up=cv2.resize(mask[y0:y1,x0:x1].astype(np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR)
  up=cv2.GaussianBlur(up,(0,0),1.2)>0.5
  bm=potrace.Bitmap(~up)
  pl=bm.trace(turdsize=20,alphamax=1.0,opticurve=True,opttolerance=0.4)
  d=[]
  f=lambda p:'%.2f %.2f'%(p.x/2,p.y/2)
  for c in pl:
    s='M '+f(c.start_point)
    for seg in c.segments:
      if seg.is_corner: s+=' L '+f(seg.c)+' L '+f(seg.end_point)
      else: s+=' C '+f(seg.c1)+' '+f(seg.c2)+' '+f(seg.end_point)
    d.append(s+' Z')
  return ' '.join(d)
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W:.1f} {H:.1f}">']
tot={}
from scipy import ndimage as ndi
OW=np.load('owner.npz'); MON=['red','blue','green']
lbl=np.zeros(Z['black'].shape,np.int8)-1
for i,mn in enumerate(MON): lbl[OW[mn]]=i
_,ix=ndi.distance_transform_edt(lbl<0,return_indices=True); OWNER=lbl[ix[0],ix[1]]
for k in ['white','cream','skin','yellow','red','blue','green','black']:
  if k not in Z.files or not Z[k].any(): continue
  out.append(f'<g inkscape:groupmode="layer" id="{k}" inkscape:label="{k}">')
  tot[k]={}
  for mn in ['red','blue','green']:
    mm=Z[k]&(OWNER==MON.index(mn))
    if not mm.any(): continue
    d=trace(mm); d2,n=simplify_d(d,E=2.0 if k=='white' else 1.0); tot[k][mn]=n
    out.append(f'<path id="{k}-{mn}-monkey" inkscape:label="{mn} monkey - {k}" fill="{pal[k]["hex"]}" fill-rule="evenodd" d="{d2}"/>')
  out.append('</g>')
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
px,py=post1[0]-x0,post1[1]-y0
out.append('<g id="post-1" inkscape:label="50 points post 1 (top)">')
out.append(f'<path id="post-1-outline" inkscape:label="post 1 outline" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(px,py,51.56)}"/>')
out.append(f'<path id="post-1-screw" inkscape:label="post 1 screw" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(px,py,10.5)}"/>')
out.append('</g>')
hx,hy=hole3[0]-x0,hole3[1]-y0
out.append(f'<path id="hole-3" inkscape:label="50 points hole 3 (top)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(hx,hy,53.55)}"/>')
out.append('</g></svg>')
open('CC monkeys.svg','w').write('\n'.join(out))
print('page in',W/300,H/300,'origin on board',x0/300+X0B,y0/300+Y0B,'nodes',tot)
json.dump({'x0':x0,'y0':y0,'W':W,'H':H},open('page.json','w'))
