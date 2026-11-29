import cv2, numpy as np, sys
board=cv2.imread('board.png')
def reg(photo, x0,y0,x1,y1, out):
    crop=board[int(y0*100):int(y1*100), int(x0*100):int(x1*100)]
    crop=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)  # 300dpi
    p=cv2.imread(photo)
    s=0.5
    ps=cv2.resize(p,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    sift=cv2.SIFT_create(8000)
    g1=cv2.cvtColor(ps,cv2.COLOR_BGR2GRAY); g2=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
    m=cv2.BFMatcher().knnMatch(d1,d2,k=2)
    good=[a for a,b in m if a.distance<0.75*b.distance]
    src=np.float32([k1[a.queryIdx].pt for a in good])/s; dst=np.float32([k2[a.trainIdx].pt for a in good])
    H,mask=cv2.findHomography(src,dst,cv2.RANSAC,6.0)
    print(photo,len(good),int(mask.sum()))
    w=cv2.warpPerspective(p,H,(crop.shape[1],crop.shape[0]))
    cv2.imwrite(out,w); cv2.imwrite(out.replace('.jpg','_board.jpg'),crop)
    np.save(out.replace('.jpg','_H.npy'),H)
    # scale of H at centre
    c=np.float32([[[1240,1600]],[[1340,1600]],[[1240,1700]]]); t=cv2.perspectiveTransform(c,H)[:,0]
    print('scale x',np.linalg.norm(t[1]-t[0])/100,'scale y',np.linalg.norm(t[2]-t[0])/100)
reg('CL C 10 points.jpg',0,17.5,6.5,26.5,'C_reg.jpg')
reg('CR D 10 points.jpg',13.7,17.5,20.19,26.5,'D_reg.jpg')
