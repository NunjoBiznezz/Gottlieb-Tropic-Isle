import cv2, numpy as np
c=cv2.imread('comp300.png')
c2=cv2.GaussianBlur(c,(5,5),0)
L,a,b=[x.astype(int) for x in cv2.split(cv2.cvtColor(c2,cv2.COLOR_BGR2LAB))]
blue=((b<134)&(a>100)&(a<127)&(L>30)&(b<a+14)).astype(np.uint8)*255
blue=cv2.morphologyEx(blue,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
n,lab,st,_=cv2.connectedComponentsWithStats(blue,8)
keep=np.zeros_like(blue)
for i in range(1,n):
    if st[i,4]>15000: keep[lab==i]=255
cv2.imwrite('blue_raw.png',keep)
vis=c.copy(); vis[keep>0]=(0,0,255)
cv2.imwrite('blue_vis.jpg',cv2.resize(vis,(930,900),interpolation=cv2.INTER_AREA))
