# Register the internet rendition onto the C/D page frames (SIFT on the lettering zone, similarity fit).
# Writes C_rend.png / D_rend.png used by build2.py.
import cv2, numpy as np
r=cv2.imread('rend.jpg'); sift=cv2.SIFT_create(20000); s=r.shape[1]/20.25
OXc,OYc,OXd,OYd=map(float,open('origins.txt').read().split())
for name,ox,oy,zx in [('C',OXc,OYc,(380,1300)),('D',OXd,OYd,(0,920))]:
    page=cv2.imread(f'{name}_page.png')
    x0,y0=max(0,int((ox-1)*s)),max(0,int((oy-1)*s)); crop=r[y0:int((oy+7)*s),x0:int((ox+5.5)*s)]
    f=300/s; cs=cv2.resize(crop,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    k1,d1=sift.detectAndCompute(cv2.cvtColor(cs,cv2.COLOR_BGR2GRAY),None)
    mask=np.zeros(page.shape[:2],np.uint8); mask[900:1640,zx[0]:zx[1]]=255
    k2,d2=sift.detectAndCompute(cv2.cvtColor(page,cv2.COLOR_BGR2GRAY),mask)
    m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a for a,b in m if a.distance<0.8*b.distance]
    A,_=cv2.estimateAffinePartial2D(np.float32([k1[a.queryIdx].pt for a in good]),np.float32([k2[a.trainIdx].pt for a in good]),method=cv2.RANSAC,ransacReprojThreshold=6)
    cv2.imwrite(f'{name}_rend.png',cv2.warpAffine(cs,A,(1300,1640),flags=cv2.INTER_CUBIC))
