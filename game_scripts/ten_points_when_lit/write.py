import pickle,json,re,numpy as np
from shapely.geometry import Polygon
from svgpathtools import parse_path
from fit import simplify_d
from geo import paths,OX,OY,ROOT
S=300
F=pickle.load(open('field.pkl','rb')); P=paths()
pal={'red':{'hex':'#b8281e'},'yellow':{'hex':'#e2ac2c'},'black':{'hex':'#1a1714'}}
num=re.compile(r'-?\d+\.?\d*(?:e-?\d+)?')
def shift(d,dx,dy):
  toks=re.split(r'([MLCZmlcz])',d); out=[]
  for t in toks:
    if t in ('M','L','C','Z') or not t.strip(): out.append(t); continue
    if t in 'mlcz': raise SystemExit('relative path')
    v=[float(x) for x in num.findall(t)]
    out.append(' '+' '.join('%.2f %.2f'%(v[i]+dx,v[i+1]+dy) for i in range(0,len(v),2))+' ')
  return re.sub(r'\s+',' ',''.join(out)).strip()
items=[]  # layer,id,label,d(board units),nseg
for side,g in F['fields'].items():
  g=Polygon(g.exterior)   # drop zero-area slivers
  g=g.simplify(0.15)      # remove collinear sample points (0.0005in)
  ring=np.array(g.exterior.coords)[:-1]
  d='M '+' L '.join('%.3f %.3f'%tuple(p) for p in ring)+' Z'
  ds,n=simplify_d(d,E=0.8,step=1.0,CORN=35)
  items.append(('yellow',f'yellow-{side}-field',f'{side} field - yellow',ds,n))
for side in ('left','right'):
  for col,part in (('red','10-points'),('black','10-points'),('black','when-lit')):
    d=P[f'{col}-{side}-{part}']
    items.append((col,f'{col}-{side}-{part}',f'{side} {part.replace("-"," ")} - {col}',shift(d,OX,OY),len(parse_path(d))))
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
import xml.etree.ElementTree as ET
r=ET.parse(ROOT+'/stencils/LC monkeys.svg').getroot()
marks=[]
for p in r.iter('{http://www.w3.org/2000/svg}path'):
  if p.get('id','').startswith('hole-'):
    lab=p.get('{http://www.inkscape.org/namespaces/inkscape}label') or p.get('id')
    marks.append((p.get('id'),lab,shift(p.get('d'),OX,OY)))
xs=[];ys=[]
for *_,d,n in items+[(None,None,None,m[2],0) for m in marks]:
  b=parse_path(d).bbox(); xs+=[b[0],b[1]]; ys+=[b[2],b[3]]
M=30; X0=np.floor(min(xs)-M); Y0=np.floor(min(ys)-M); W=np.ceil(max(xs)+M-X0); H=np.ceil(max(ys)+M-Y0)
name='LC 10 points when lit'
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<!-- {name}: the two "10 POINTS WHEN LIT" captions under the green (left) and red (right) monkeys, with the yellow field each one sits on. Page origin on the board x {X0/S:.3f}in, y {Y0/S:.3f}in. 300 units = 1 in. -->',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" width="{W/S:.3f}in" height="{H/S:.3f}in" viewBox="0 0 {W:.0f} {H:.0f}">',
'<sodipodi:namedview id="nv" inkscape:document-units="in"/>']
for col in ['yellow','red','black']:
  out.append(f'<g inkscape:groupmode="layer" id="{col}" inkscape:label="{col}">')
  for c,i,lab,d,n in items:
    if c==col: out.append(f'<path id="{i}" inkscape:label="{lab}" fill="{pal[col]["hex"]}" fill-rule="evenodd" d="{shift(d,-X0,-Y0)}"/>')
  out.append('</g>')
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
for i,lab,d in marks: out.append(f'<path id="{i}" inkscape:label="{lab}" fill="none" stroke="#0077ff" stroke-width="1.5" d="{shift(d,-X0,-Y0)}"/>')
out.append('</g></svg>')
open(name+'.svg','w').write('\n'.join(out))
for c,i,lab,d,n in items: print(i,n)
print(name,'page %.3f x %.3f in, origin board x %.3f y %.3f'%(W/S,H/S,X0/S,Y0/S))
