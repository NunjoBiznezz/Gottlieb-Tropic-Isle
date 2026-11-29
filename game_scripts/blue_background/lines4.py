import cv2, numpy as np
D=300
c=cv2.imread('comp300.png'); F=cv2.imread('Ffinal.png',0)
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
V=np.load('votes.npy').astype(float); C=np.load('cover.npy').astype(float)
fr=np.where(C>0,V/np.maximum(C,1),0)
inner=cv2.erode(F,E(9))
m=((V>=1)&(fr>=0.34)).astype(np.uint8)*255
m=cv2.bitwise_and(m,inner)
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,E(1)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,E(3))
thick=cv2.dilate(cv2.morphologyEx(m,cv2.MORPH_OPEN,E(22)),E(6)); m[thick>0]=0
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,E(2))
cv2.imwrite('cream4.png',m)
v=(c*0.6).astype(np.uint8); v[m>0]=(255,0,255)
cv2.imwrite('cl_left.jpg',cv2.resize(v[2000:4800,0:2100],(788,1050),interpolation=cv2.INTER_AREA))
cv2.imwrite('cl_right.jpg',cv2.resize(v[1700:4800,3900:5580],(630,1162),interpolation=cv2.INTER_AREA))
