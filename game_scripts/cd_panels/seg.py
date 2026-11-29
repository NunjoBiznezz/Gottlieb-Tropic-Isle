import cv2, numpy as np, subprocess, sys
sys.argv=[sys.argv[0]]
from geom import path
W,H=1300,1640
def raster(d,fill='black'):
    open('_r.svg','w').write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="white"/><path d="{d}" fill="black" fill-rule="evenodd"/></svg>')
    subprocess.run(['rsvg-convert','_r.svg','-o','_r.png']); return cv2.imread('_r.png',0)<128
inner=raster(path(-6)[0])        # inside the keyline
kdist=cv2.distanceTransform((~raster(path(0)[0]+' '+path(-1,reverse=True)[0])).astype(np.uint8),cv2.DIST_L2,5)
import re
s=open('UL A 10 points.svg').read()
ring=re.search(r'id="saucer-ring"[^>]*d="([^"]+)"',s).group(1)
M=np.load('saucerM.npy')
def tf(d):
    def rep(m):
        x,y=float(m.group(1)),float(m.group(2)); X=M@[x,y,1]; return f'{X[0]:.2f} {X[1]:.2f}'
    return re.sub(r'(-?[\d.]+) (-?[\d.]+)',rep,d)
sauc=raster(tf(ring).replace(' Z M',' Z M'))  # ring band; fill whole saucer
ys,xs=np.nonzero(sauc); 
sauc_full=np.zeros_like(sauc); cnts,_=cv2.findContours(sauc.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
cv2.drawContours(sauc_full.view(np.uint8),cnts,-1,1,-1)
sauc_full=cv2.dilate(sauc_full.astype(np.uint8),np.ones((41,41),np.uint8))>0
def segment(img,name,zone):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); h,s,v=[hsv[...,i].astype(int) for i in range(3)]
    ok=inner & ~sauc_full & zone
    red=((h<12)|(h>165))&(s>110)&(v>70)&ok
    green=(h>=38)&(h<=100)&(s>55)&(v>32)&ok
    black=(v<80)&ok&~green
    cream=(v>140)&(s<140)
    out={}
    for nm,m,area,cl in [('red',red,300,5),('green',green,300,9),('black',black,40,5)]:
        m=m.astype(np.uint8)
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(cl,cl)))
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        n,lab,st,_=cv2.connectedComponentsWithStats(m)
        keep=np.isin(lab,[i for i in range(1,n) if st[i,4]>=area]); out[nm]=keep
    # fill non-cream holes inside colour shapes (wear, shading)
    for nm in ['red','green']:
        m=out[nm].astype(np.uint8); inv=(1-m)
        n,lab,st,_=cv2.connectedComponentsWithStats(inv,connectivity=4)
        for i in range(1,n):
            if lab[0,0]==i: continue
            reg=lab==i
            if cream[reg].sum()<150 or st[i,4]<120: m[reg]=1
        out[nm]=m>0
        out['black']&=~out[nm]
    # drop black pieces that touch the edge of the lettering zone (keyline, saucer ring)
    okc=cv2.erode(ok.astype(np.uint8),np.ones((7,7),np.uint8))>0
    n,lab,st,_=cv2.connectedComponentsWithStats(out['black'].astype(np.uint8))
    bad=[i for i in range(1,n) if (kdist[lab==i]<30).mean()>0.6]
    out['black'][np.isin(lab,bad)]=False
    viz=np.full(img.shape,255,np.uint8); viz[out['red']]=(40,40,200); viz[out['green']]=(60,120,30); viz[out['black']]=(0,0,0)
    viz[~ok]=(viz[~ok]*0.85).astype(np.uint8)
    cv2.imwrite(f'seg_{name}.png',viz)
    out['cream']=cream&ok; np.savez_compressed(f'seg_{name}.npz',**out)
zone=np.zeros((H,W),bool); zone[950:1640,380:1300]=True
segment(cv2.imread('C_page.png'),'C',zone)
dimg=cv2.flip(cv2.imread('D_page.png'),1)   # segment in mirrored frame (same masks), flip back later
segment(dimg,'Dm',zone)
