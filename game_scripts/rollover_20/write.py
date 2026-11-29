import pickle,json,numpy as np
D=pickle.load(open('parts.pkl','rb')); parts=D['parts']; X0P,Y0P,PW,PH=D['X0P'],D['Y0P'],D['PW'],D['PH']
pal=json.load(open('palette.json'))['colors']; info=json.load(open('info.json'))
cx,cy,r=D['HC']
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
NAME={'200 - 01':'200 - middle 0','200 - 02':'200 - right 0','20 - 2':'20 - 2','20 - 0':'20 - 0','200 - 2':'200 - 2'}
ox,oy=info['X0']+X0P/300,info['Y0']+Y0P/300
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<!-- LC 20 points except 200 when lit: bottom-centre rollover. Page origin on the board x {ox:.2f}in, y {oy:.2f}in. 300 units = 1 in. -->',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{PW/300:.3f}in" height="{PH/300:.3f}in" viewBox="0 0 {PW} {PH}">']
for col in ['white','green','red','black']:
  out.append(f'<g inkscape:groupmode="layer" id="{col}" inkscape:label="{col}">')
  for (c,p),(d,n) in parts.items():
    if c!=col: continue
    nm=NAME.get(p,p)
    pid=f'{col}-'+nm.replace(' - ','-').replace(' ','-').lower()
    out.append(f'<path id="{pid}" inkscape:label="{nm} - {col}" fill="{pal[col]["hex"]}" fill-rule="evenodd" d="{d}"/>')
  out.append('</g>')
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
out.append(f'<path id="hole-1" inkscape:label="hole 1 (rollover, {2*r/300:.3f}in)" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(cx-X0P,cy-Y0P,r)}"/>')
out.append('</g></svg>')
open('LC 20 points except 200 when lit.svg','w').write('\n'.join(out))
print('page %.3f x %.3f in, origin board x %.2f y %.2f'%(PW/300,PH/300,ox,oy))
