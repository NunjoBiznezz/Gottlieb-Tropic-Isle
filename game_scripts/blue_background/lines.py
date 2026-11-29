import cv2, numpy as np
D=300; X0,Y0=0.0,5.0
c=cv2.imread('comp300.png'); S=cv2.imread('S.png',0)
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
cb=cv2.GaussianBlur(c,(3,3),0)
L,a,b=[x.astype(int) for x in cv2.split(cv2.cvtColor(cb,cv2.COLOR_BGR2LAB))]
simple=((b<127)&(a<126)&(a>104)&(L>40)).astype(np.uint8)*255
green=((a<106)&(b>=124)).astype(np.uint8)*255
green=cv2.morphologyEx(green,cv2.MORPH_OPEN,E(3))
n,lab,st,_=cv2.connectedComponentsWithStats(green,8)
g2=np.zeros_like(green)
for i in range(1,n):
    if st[i,4]>0.05*D*D: g2[lab==i]=255
S[cv2.dilate(g2,E(2))>0]=0
# left edge strip
strip=np.zeros_like(S); strip[int((6.9-Y0)*D):int((21.5-Y0)*D),0:int(0.45*D)]=255
add=cv2.morphologyEx(cv2.bitwise_and(simple,strip),cv2.MORPH_CLOSE,E(6))
add=cv2.morphologyEx(add,cv2.MORPH_OPEN,E(4))
S2=cv2.bitwise_or(S,add)
S2=cv2.morphologyEx(S2,cv2.MORPH_CLOSE,E(4)); S2=cv2.morphologyEx(S2,cv2.MORPH_OPEN,E(6))
# fill holes (playfield holes) < 0.5 sq in
inv=255-S2; n,lab,st,_=cv2.connectedComponentsWithStats(inv,4)
for i in range(1,n):
    x,y,w,h,ar=st[i]
    if ar<0.5*D*D and x>0 and y>0 and x+w<S2.shape[1] and y+h<S2.shape[0]: S2[lab==i]=255
n,lab,st,_=cv2.connectedComponentsWithStats(S2,8)
F=np.zeros_like(S2)
for i in range(1,n):
    if st[i,4]>0.3*D*D: F[lab==i]=255
cv2.imwrite('Ffinal.png',F)
# cream lines
inner=cv2.erode(F,E(9))
cream=((b>132)&(L>90)&(a<150)).astype(np.uint8)*255
cream=cv2.bitwise_and(cream,inner)
cream=cv2.morphologyEx(cream,cv2.MORPH_OPEN,E(1)); cream=cv2.morphologyEx(cream,cv2.MORPH_CLOSE,E(3))
cv2.imwrite('cream_raw.png',cream)
v=c.copy(); v[cream>0]=(255,0,255)
cnt,_=cv2.findContours(F,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,cnt,-1,(0,0,255),4)
cv2.imwrite('L_full.png',v)
cv2.imwrite('L_left.jpg',cv2.resize(v[500:5000,0:2200],(660,1350),interpolation=cv2.INTER_AREA))
cv2.imwrite('L_right.jpg',cv2.resize(v[500:5000,3800:5580],(534,1350),interpolation=cv2.INTER_AREA))
