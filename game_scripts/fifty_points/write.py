# usage: write.py LL|LR -> "<side> 50 points.svg"
import pickle,json,sys
side=sys.argv[1]
D=pickle.load(open(side+'_parts.pkl','rb')); parts=D['parts']; X0P,Y0P,PW,PH=D['X0P'],D['Y0P'],D['PW'],D['PH']
pal=json.load(open('palette.json'))['colors']; info=json.load(open(side+'_info.json'))
REG=json.load(open(side+'_reg.json')) if __import__('os').path.exists(side+'_reg.json') else {}
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
ox,oy=info['X0']+X0P/300,info['Y0']+Y0P/300
name=f'{side} 50 points'
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<!-- {name}: red "50" + black POINTS + red arrow on the bottom yellow band. Page origin on the board x {ox:.2f}in, y {oy:.2f}in. 300 units = 1 in. -->',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" width="{PW/300:.3f}in" height="{PH/300:.3f}in" viewBox="0 0 {PW} {PH}">',
f'<sodipodi:namedview id="nv" inkscape:document-units="in"/>']
for col in ['red','black']:
  out.append(f'<g inkscape:groupmode="layer" id="{col}" inkscape:label="{col}">')
  for (c,p),(d,n) in parts.items():
    if c!=col: continue
    out.append(f'<path id="{col}-{p.lower()}" inkscape:label="{p} - {col}" fill="{pal[col]["hex"]}" fill-rule="evenodd" d="{d}"/>')
  out.append('</g>')
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
for nm,(cx,cy,dia) in REG.get('holes',{}).items():
  out.append(f'<path id="{nm.replace(" ","-")}" inkscape:label="{nm} ({dia:.3f}in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(cx-X0P,cy-Y0P,dia*150)}"/>')
for nm,(cx,cy) in REG.get('posts',{}).items():
  i=nm.replace(" ","-")
  out.append(f'<g id="{i}" inkscape:label="{nm}"><path id="{i}-outline" inkscape:label="{nm} outline (11/32in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(cx-X0P,cy-Y0P,300*11/64)}"/>'
             f'<path id="{i}-screw" inkscape:label="{nm} screw (0.070in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(cx-X0P,cy-Y0P,300*0.035)}"/></g>')
out.append('</g></svg>')
open(name+'.svg','w').write('\n'.join(out))
print(name,'page %.3f x %.3f in, origin board x %.2f y %.2f'%(PW/300,PH/300,ox,oy))
