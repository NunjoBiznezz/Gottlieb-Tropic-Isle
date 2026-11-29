import cv2, numpy as np
c=cv2.imread('comp300.png'); pb=cv2.imread('photo_blue.png',0); rf=cv2.imread('rend_fill.png',0)
D=300; X0,Y0=0.0,5.0
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
near=cv2.dilate(rf,E(30))
M=((pb>0)&(near>0)).astype(np.uint8)*255
M=cv2.morphologyEx(M,cv2.MORPH_OPEN,E(2))
n,lab,st,cen=cv2.connectedComponentsWithStats(M,8)
keep=np.zeros_like(M)
for i in range(1,n):
    a=st[i,4]/D/D; cx,cy=cen[i][0]/D+X0,cen[i][1]/D+Y0
    inmonk= 5.68<cx<12.57 and 12.5<cy<17.3
    if a>0.5 and not (inmonk and a<4):
        keep[lab==i]=255; print('comp',i,round(a,2),round(cx,2),round(cy,2), st[i][:4]/D)
M=keep
# fill: close small gaps (lines), fill holes < 1.5 sq in
F=cv2.morphologyEx(M,cv2.MORPH_CLOSE,E(12))
inv=255-F
n,lab,st,_=cv2.connectedComponentsWithStats(inv,4)
for i in range(1,n):
    x,y,w,h,a=st[i]
    if a<1.5*D*D and x>0 and y>0 and x+w<F.shape[1] and y+h<F.shape[0]: F[lab==i]=255
cv2.imwrite('M.png',M); cv2.imwrite('F.png',F)
vis=c.copy(); vis[F>0]=(0.4*vis[F>0]+0.6*np.array([0,0,255])).astype(np.uint8)
cv2.imwrite('F_vis.jpg',cv2.resize(vis,(930,900),interpolation=cv2.INTER_AREA))
