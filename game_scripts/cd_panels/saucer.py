import cv2, numpy as np, re, subprocess
s=open('UL A 10 points.svg').read()
ring=re.search(r'id="saucer-ring"[^>]*d="([^"]+)"',s).group(1)
svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="1640" viewBox="0 0 1300 1640"><rect width="1300" height="1640" fill="white"/><path fill="black" fill-rule="evenodd" d="{ring}"/></svg>'
open('ringA.svg','w').write(svg); subprocess.run(['rsvg-convert','ringA.svg','-o','ringA.png'])
R=(cv2.imread('ringA.png',0)<128).astype(np.float32)
c=cv2.imread('C_page.png'); v=cv2.cvtColor(c,cv2.COLOR_BGR2HSV)[...,2]
D=(v<80).astype(np.float32)
D=cv2.GaussianBlur(D,(0,0),2); Rb=cv2.GaussianBlur(R,(0,0),2)
ys,xs=np.nonzero(R); cx,cy=xs.mean(),ys.mean(); print('A ring centroid',cx,cy)
best=None
for ang in np.arange(-6,6.01,0.5):
    M=cv2.getRotationMatrix2D((cx,cy),ang,1.0)
    Rr=cv2.warpAffine(Rb,M,(1300,1640))
    y0,y1,x0,x1=680,1420,90,780
    T=Rr[y0:y1,x0:x1]
    pad=60
    I=D[y0-pad:y1+pad,x0-pad:x1+pad]
    r=cv2.matchTemplate(I,T,cv2.TM_CCORR_NORMED); _,mv,_,ml=cv2.minMaxLoc(r)
    if best is None or mv>best[0]: best=(mv,ang,ml[0]-pad,ml[1]-pad)
print(best)
mv,ang,dx,dy=best
M=cv2.getRotationMatrix2D((cx,cy),ang,1.0); M[:,2]+=[dx,dy]
np.save('saucerM.npy',M)
Rr=cv2.warpAffine(R,M,(1300,1640))
o=c.copy(); o[Rr>0.5]=(o[Rr>0.5]*0.3+np.array([255,0,255])*0.7).astype(np.uint8)
cv2.imwrite('saucer_fit.jpg',o[650:1450,40:800])
