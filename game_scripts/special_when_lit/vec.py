import cv2,numpy as np,json,potrace
from fit import simplify_d
S=4; pal=json.load(open('palette.json'))['colors']
TITLE={'LL':'LL special when lit','LR':'LR special when lit'}
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
for n in ['LL','LR']:
  L=np.load(f'L_{n}.npz'); h=json.load(open(f'holes_{n}.json'))
  allm=np.zeros_like(L[L.files[0]])
  for k in L.files: allm|=L[k]
  ys,xs=np.where(allm); cx,cy,r=h['insert']; sx,sy=h['screws'][0]; pr=11/32*150
  m=30
  x0=min(xs.min()/S,sx-pr)-m; y0=min(ys.min()/S,sy-pr)-m; x1=max(xs.max()/S,sx+pr)+m; y1=ys.max()/S+m
  x0=max(0,int(x0//3*3)); y0=max(0,int(y0//3*3)); W=int(np.ceil(x1-x0)); H=int(np.ceil(y1-y0))
  def trace(mask):
    pl=potrace.Bitmap(~mask).trace(turdsize=200,alphamax=1.0,opticurve=True,opttolerance=0.4)
    f=lambda p:'%.2f %.2f'%(p.x/S-x0,p.y/S-y0); d=[]
    for c in pl:
      s='M '+f(c.start_point)
      for sg in c.segments:
        s+=(' L '+f(sg.c)+' L '+f(sg.end_point)) if sg.is_corner else (' C '+f(sg.c1)+' '+f(sg.c2)+' '+f(sg.end_point))
      d.append(s+' Z')
    return ' '.join(d)
  ox,oy=h['X0']+x0/300,h['Y0']+y0/300
  out=['<?xml version="1.0" encoding="UTF-8"?>',
  f'<!-- {TITLE[n]}: page origin on the board x {ox:.2f}in, y {oy:.2f}in. 300 units = 1 in. -->',
  f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W} {H}">']
  cnt={}
  for col in ['white','red','black']:
    out.append(f'<g inkscape:groupmode="layer" id="{col}" inkscape:label="{col}">')
    for k in L.files:
      c,part=k.split('|')
      if c!=col: continue
      d=trace(L[k]); d2,nn=simplify_d(d,E=1.0); cnt[k]=nn
      out.append(f'<path id="{col}-{part.replace(" ","-").lower()}" inkscape:label="{part} - {col}" fill="{pal[col]["hex"]}" fill-rule="evenodd" d="{d2}"/>')
    out.append('</g>')
  out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
  out.append(f'<path id="hole-1" inkscape:label="hole 1 (insert, {2*r/300:.3f}in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(cx-x0,cy-y0,r)}"/>')
  out.append(f'<g id="post-1" inkscape:label="post 1"><path id="post-1-outline" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(sx-x0,sy-y0,pr)}"/><path id="post-1-screw" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(sx-x0,sy-y0,10.5)}"/></g>')
  s2x,s2y=h['screws'][1]
  out.append(f'<path id="hole-2" inkscape:label="hole 2 (screw below post 1)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(s2x-x0,s2y-y0,10.5)}"/>')
  out.append('</g></svg>')
  open(f'{TITLE[n]}.svg','w').write('\n'.join(out))
  print(n,'page',round(W/300,3),'x',round(H/300,3),'in, origin',round(ox,2),round(oy,2),cnt)
  json.dump({'x0':x0,'y0':y0},open(f'page_{n}.json','w'))
