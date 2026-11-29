import cv2,numpy as np,json,sys,potrace
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','smooth'))
from fit import simplify_d
E_=np.load('elements.npz'); pal=json.load(open('palette.json'))['colors']
holes=json.load(open('holes.json'))
X0B,Y0B=4.3,26.3
EL={}
for k in E_.files:
  e,c=k.split('|'); EL.setdefault(e,{})[c]=E_[k]
allm=np.zeros_like(next(iter(E_.values())))
for k in E_.files: allm|=E_[k]
ys,xs=np.where(allm); m=30
hx=[v[0] for v in holes.values()]; hy=[v[1] for v in holes.values()]; hr=max(v[2] for v in holes.values())
x0=int(min(xs.min(),min(hx)-hr)-m); y0=int(min(ys.min(),min(hy)-hr)-m)
x1=int(max(xs.max(),max(hx)+hr)+m); y1=int(max(ys.max(),max(hy)+hr)+m)
x0=max(0,(x0//3)*3); y0=max(0,(y0//3)*3); x1=min(allm.shape[1],x1); y1=min(allm.shape[0],y1)
W=x1-x0; H=y1-y0
def trace(mask):
  up=cv2.resize(mask[y0:y1,x0:x1].astype(np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR)
  up=cv2.GaussianBlur(up,(0,0),1.2)>0.5
  pl=potrace.Bitmap(~up).trace(turdsize=20,alphamax=1.0,opticurve=True,opttolerance=0.4)
  f=lambda p:'%.2f %.2f'%(p.x/2,p.y/2); d=[]
  for c in pl:
    s='M '+f(c.start_point)
    for seg in c.segments:
      s+=(' L '+f(seg.c)+' L '+f(seg.end_point)) if seg.is_corner else (' C '+f(seg.c1)+' '+f(seg.c2)+' '+f(seg.end_point))
    d.append(s+' Z')
  return ' '.join(d)
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
ORDER=['green monkey','red monkey','left arrow','right arrow','left 10 points','right 10 points','left when lit','right when lit']
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<!-- LC monkeys: page origin on the board x {x0/300+X0B:.2f}in, y {y0/300+Y0B:.2f}in. 300 units = 1 in. -->',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W:.1f} {H:.1f}">']
tot={}
for k in ['white','skin','yellow','red','green','black']:
  items=[e for e in ORDER if k in EL[e] and EL[e][k][y0:y1,x0:x1].any()]
  if not items: continue
  out.append(f'<g inkscape:groupmode="layer" id="{k}" inkscape:label="{k}">')
  for e in items:
    d=trace(EL[e][k]); d2,n=simplify_d(d,E=2.0 if (k=='white' or 'arrow' in e) else 1.0); tot[f'{e} - {k}']=n
    out.append(f'<path id="{k}-{e.replace(" ","-")}" inkscape:label="{e} - {k}" fill="{pal[k]["hex"]}" fill-rule="evenodd" d="{d2}"/>')
  out.append('</g>')
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
for i,(nm,(cx,cy,r)) in enumerate([('left',holes['left']),('right',holes['right'])]):
  out.append(f'<path id="hole-{i+1}" inkscape:label="hole {i+1} ({nm} insert hole, {2*r/300:.3f}in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(cx-x0,cy-y0,r)}"/>')
out.append('</g></svg>')
open('LC monkeys.svg','w').write('\n'.join(out))
print('page in',round(W/300,3),round(H/300,3),'origin on board',round(x0/300+X0B,3),round(y0/300+Y0B,3))
for k,v in tot.items(): print(k,v)
json.dump({'x0':x0,'y0':y0,'W':W,'H':H},open('page.json','w'))
