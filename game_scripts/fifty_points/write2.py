# usage: write2.py LL|LR -> "<side> 50 points.svg"  (yellow band + 50 POINTS + arrow, page sized to fit)
import pickle,json,sys,re,numpy as np
from svgpathtools import parse_path
side=sys.argv[1]
D=pickle.load(open(side+'_parts.pkl','rb')); parts=D['parts']
info=json.load(open(side+'_info.json')); REG=json.load(open(side+'_reg.json')); band=json.load(open(side+'_band.json'))
pal=json.load(open('palette.json'))['colors']
ax,ay=info['X0']*300+D['X0P'],info['Y0']*300+D['Y0P']        # art window -> board units
px,py=info['X0']*300,info['Y0']*300                           # photo page -> board units
num=re.compile(r'-?\d+\.?\d*')
def shift(d,dx,dy):
  toks=re.split(r'([MLCZ])',d); out=[]
  for t in toks:
    if t in ('M','L','C','Z') or not t.strip(): out.append(t); continue
    v=[float(x) for x in num.findall(t)]
    out.append(' '+' '.join('%.2f %.2f'%(v[i]+dx,v[i+1]+dy) for i in range(0,len(v),2))+' ')
  return re.sub(r'\s+',' ',''.join(out)).strip()
items=[]   # (layer, id, label, d, kind)
items.append(('yellow','yellow-band','band - yellow',band['d'],'fill'))
for (c,p),(d,n) in parts.items(): items.append((c,f'{c}-{p.lower()}',f'{p} - {c}',shift(d,ax,ay),'fill'))
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
marks=[]
for nm,(cx,cy,dia) in REG['holes'].items(): marks.append((nm,f'{nm} ({dia:.3f}in)',circ(cx+px,cy+py,dia*150),None))
for nm,(cx,cy) in REG['posts'].items(): marks.append((nm,nm,circ(cx+px,cy+py,300*11/64),circ(cx+px,cy+py,300*0.035)))
# page = bounding box + 0.10in
xs=[];ys=[]
for *_,d,_k in items:
  b=parse_path(d).bbox(); xs+=[b[0],b[1]]; ys+=[b[2],b[3]]
for m in marks:
  b=parse_path(m[2]).bbox(); xs+=[b[0],b[1]]; ys+=[b[2],b[3]]
M=30; X0=np.floor(min(xs)-M); Y0=np.floor(min(ys)-M); W=np.ceil(max(xs)+M-X0); H=np.ceil(max(ys)+M-Y0)
name=f'{side} 50 points'
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<!-- {name}: yellow band below the sling with the red "50", black POINTS and the red arrow. Page origin on the board x {X0/300:.3f}in, y {Y0/300:.3f}in. 300 units = 1 in. -->',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W:.0f} {H:.0f}">',
'<sodipodi:namedview id="nv" inkscape:document-units="in"/>']
for col in ['yellow','red','black']:
  out.append(f'<g inkscape:groupmode="layer" id="{col}" inkscape:label="{col}">')
  for c,i,lab,d,k in items:
    if c==col: out.append(f'<path id="{i}" inkscape:label="{lab}" fill="{pal[col]["hex"]}" fill-rule="evenodd" d="{shift(d,-X0,-Y0)}"/>')
  out.append('</g>')
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
for nm,lab,d1,d2 in marks:
  i=nm.replace(' ','-')
  if d2 is None: out.append(f'<path id="{i}" inkscape:label="{lab}" fill="none" stroke="#0077ff" stroke-width="1.5" d="{shift(d1,-X0,-Y0)}"/>')
  else: out.append(f'<g id="{i}" inkscape:label="{nm}"><path id="{i}-outline" inkscape:label="{nm} outline (11/32in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{shift(d1,-X0,-Y0)}"/><path id="{i}-screw" inkscape:label="{nm} screw (0.070in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{shift(d2,-X0,-Y0)}"/></g>')
out.append('</g></svg>')
open(name+'.svg','w').write('\n'.join(out))
json.dump(dict(X0=X0,Y0=Y0,W=W,H=H),open(side+'_page.json','w'))
print(name,'page %.3f x %.3f in, origin board x %.3f y %.3f'%(W/300,H/300,X0/300,Y0/300))
