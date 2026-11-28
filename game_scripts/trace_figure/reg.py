import cv2, numpy as np, json, sys
P="/Users/x"
root=sys.argv[1]
board=cv2.imread(root+'/playfield-rectified.png')  # 100 dpi
X0,Y0,X1,Y1=2.9,17.9,9.6,23.9   # inches on board
DPI=300
def reg(photo, name, s=0.22):
    im=cv2.imread(photo)
    sm=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    # board crop, upscale to ~ similar res (x1.4)
    bx0,by0,bx1,by1=150,1650,1150,2500
    bc=board[by0:by1,bx0:bx1]
    bs=1.3
    bcu=cv2.resize(bc,None,fx=bs,fy=bs,interpolation=cv2.INTER_CUBIC)
    sift=cv2.SIFT_create(8000)
    g1=cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY); g2=cv2.cvtColor(bcu,cv2.COLOR_BGR2GRAY)
    cl=cv2.createCLAHE(2.0,(8,8)); g1=cl.apply(g1); g2=cl.apply(g2)
    k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
    m=cv2.BFMatcher().knnMatch(d1,d2,k=2)
    good=[a for a,b in m if a.distance<0.75*b.distance]
    p1=np.float32([k1[a.queryIdx].pt for a in good]); p2=np.float32([k2[a.trainIdx].pt for a in good])
    H,mask=cv2.findHomography(p1,p2,cv2.RANSAC,4.0)
    print(name,len(good),int(mask.sum()))
    # photo full-res px -> board px(100dpi): scale chain
    S1=np.diag([s,s,1]); S2=np.array([[1/bs,0,bx0],[0,1/bs,by0],[0,0,1]])
    Hf=S2@H@S1
    # board px -> output px
    O=np.array([[DPI/100,0,-X0*DPI],[0,DPI/100,-Y0*DPI],[0,0,1]])
    Ho=O@Hf
    W=int((X1-X0)*DPI); Hh=int((Y1-Y0)*DPI)
    out=cv2.warpPerspective(im,Ho,(W,Hh),flags=cv2.INTER_AREA,borderValue=(255,0,255))
    cv2.imwrite(f'{name}.png',out)
    return Ho
H1=reg(root+'/images/CL dark haired girl.jpg','dg')
H2=reg(root+'/images/CR red girl.jpg','rg',0.18)
b=cv2.resize(board[int(Y0*100):int(Y1*100),int(X0*100):int(X1*100)],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
cv2.imwrite('board.png',b)
json.dump({'dg':H1.tolist(),'rg':H2.tolist()},open('H.json','w'))
