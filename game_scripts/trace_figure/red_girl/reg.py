import cv2,numpy as np,json,sys
root=sys.argv[1]
board=cv2.imread(root+'/playfield-rectified.png')
X0,Y0,X1,Y1=6.8,18.0,15.2,30.0
DPI=300
im=cv2.imread(root+'/images/CR red girl.jpg')
s=0.16
sm=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
bx0,by0,bx1,by1=650,1650,1650,3150
bc=board[by0:by1,bx0:bx1]; bs=1.0
sift=cv2.SIFT_create(10000)
cl=cv2.createCLAHE(2.0,(8,8))
g1=cl.apply(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)); g2=cl.apply(cv2.cvtColor(bc,cv2.COLOR_BGR2GRAY))
k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
m=cv2.BFMatcher().knnMatch(d1,d2,k=2)
good=[a for a,b in m if a.distance<0.75*b.distance]
p1=np.float32([k1[a.queryIdx].pt for a in good]); p2=np.float32([k2[a.trainIdx].pt for a in good])
H,mask=cv2.findHomography(p1,p2,cv2.RANSAC,3.0)
print(len(good),int(mask.sum()))
S1=np.diag([s,s,1]); S2=np.array([[1/bs,0,bx0],[0,1/bs,by0],[0,0,1]])
Hf=S2@H@S1
O=np.array([[DPI/100,0,-X0*DPI],[0,DPI/100,-Y0*DPI],[0,0,1]])
Ho=O@Hf
W=int((X1-X0)*DPI); Hh=int((Y1-Y0)*DPI)
out=cv2.warpPerspective(im,Ho,(W,Hh),flags=cv2.INTER_AREA,borderValue=(255,0,255))
cv2.imwrite('rg.png',out)
b=cv2.resize(board[int(Y0*100):int(Y1*100),int(X0*100):int(X1*100)],(W,Hh),interpolation=cv2.INTER_CUBIC)
cv2.imwrite('board.png',b)
cv2.imwrite('ov.jpg',cv2.resize(np.hstack([out,cv2.addWeighted(out,0.5,b,0.5,0)]),None,fx=0.25,fy=0.25))
