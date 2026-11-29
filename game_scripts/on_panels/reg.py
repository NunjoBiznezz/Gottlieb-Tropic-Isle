import cv2, numpy as np
board=cv2.imread('board.png')
def reg(photo,x0,y0,x1,y1,out):
    crop=board[int(y0*100):int(y1*100),int(x0*100):int(x1*100)]
    crop=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    p=cv2.imread(photo); s=0.5
    ps=cv2.resize(p,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    sift=cv2.SIFT_create(8000)
    k1,d1=sift.detectAndCompute(cv2.cvtColor(ps,cv2.COLOR_BGR2GRAY),None)
    k2,d2=sift.detectAndCompute(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),None)
    m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a for a,b in m if a.distance<0.75*b.distance]
    src=np.float32([k1[a.queryIdx].pt for a in good])/s; dst=np.float32([k2[a.trainIdx].pt for a in good])
    H,mask=cv2.findHomography(src,dst,cv2.RANSAC,6.0)
    print(photo,len(good),int(mask.sum()))
    c=np.float32([[[1000,800]],[[1100,800]],[[1000,900]]]); t=cv2.perspectiveTransform(c,H)[:,0]
    print(' scale',np.linalg.norm(t[1]-t[0])/100,np.linalg.norm(t[2]-t[0])/100)
    w=cv2.warpPerspective(p,H,(crop.shape[1],crop.shape[0]))
    cv2.imwrite(out,w); cv2.imwrite(out.replace('.png','_board.png'),crop); np.save(out.replace('.png','_H.npy'),H)
reg('purple.jpg',3.5,23.0,9.5,28.5,'P_reg.png')
reg('green.jpg',10.0,23.0,16.0,28.5,'G_reg.png')
