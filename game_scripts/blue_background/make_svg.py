import cv2, numpy as np, json
from vec import trace
D=300; X0,Y0=0.0,5.0
blue=cv2.imread('m_blue.png',0); cream=cv2.imread('m_cream.png',0); Fg=cv2.dilate(cv2.imread('Ffinal.png',0),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
pal=json.load(open('palette.json'))['colors']
holes=json.load(open('holes.json'))
n,lab,st,cen=cv2.connectedComponentsWithStats(Fg,8)
def circ(cx,cy,r):
    k=0.5523*r
    return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
        cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
report={}
for side,cond,name in [('L',lambda x:x<9.1*D,'CL blue background'),('R',lambda x:x>=9.1*D,'CR blue background')]:
    sel=np.zeros_like(Fg)
    for i in range(1,n):
        if st[i,4]>0.3*D*D and cond(cen[i][0]): sel[lab==i]=255
    ys,xs=np.where(sel>0)
    pad=0.1*D
    ox=max(0,np.floor((xs.min()-pad)/D*20)/20*D); oy=np.floor((ys.min()-pad)/D*20)/20*D
    wpx=np.ceil((xs.max()+pad-ox)/D*20)/20*D; hpx=np.ceil((ys.max()+pad-oy)/D*20)/20*D
    sx,sy=int(ox),int(oy)
    def sub(m): 
        mm=cv2.bitwise_and(m,sel)[sy:sy+int(hpx),sx:sx+int(wpx)]
        return np.ascontiguousarray(mm)
    bd,bn=trace(sub(blue),sig=2.0,Etol=1.4)
    cd,cn=trace(sub(cream),sig=1.5,Etol=1.0)
    hl=[h for h in holes if (h[0]<9.1)==(side=='L')]
    hp=[]
    for k,(hx,hy,dd,_) in enumerate(hl,1):
        cx=(hx-X0)*D-ox; cy=(hy-Y0)*D-oy
        hp.append(f'<path id="hole-{k}" inkscape:label="hole {k}" fill="none" stroke="#ff00ff" stroke-width="2" d="{circ(cx,cy,dd*D/2)}"/>')
    bx,by=X0+ox/D,Y0+oy/D
    svg=f'''<?xml version="1.0" encoding="UTF-8"?>
<!-- Tropic Isle {name}. True scale 300 units = 1in. Page origin x {bx:.2f}in, y {by:.2f}in on the board (playfield-rectified.png). -->
<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{wpx/D:.3f}in" height="{hpx/D:.3f}in" viewBox="0 0 {wpx:.1f} {hpx:.1f}">
<g inkscape:groupmode="layer" id="cream" inkscape:label="cream">
<path id="cream-clouds-waves" inkscape:label="clouds, horizon and waves - cream" fill="{pal['cream']['hex']}" fill-rule="evenodd" d="{cd}"/>
</g>
<g inkscape:groupmode="layer" id="blue" inkscape:label="blue">
<path id="blue-background" inkscape:label="sky and sea - blue" fill="{pal['blue']['hex']}" fill-rule="evenodd" d="{bd}"/>
</g>
<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">
{chr(10).join(hp)}
</g>
</svg>
'''
    open(f'{name}.svg','w').write(svg)
    report[name]=dict(origin=(round(bx,2),round(by,2)),size=(round(wpx/D,3),round(hpx/D,3)),blue_segs=bn,cream_segs=cn,holes=len(hl))
print(json.dumps(report,indent=1))
