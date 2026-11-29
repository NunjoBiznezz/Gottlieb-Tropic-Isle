import cv2, numpy as np, json
R=cv2.imread('Playfield Tropic Isle.jpg')
h,w=R.shape[:2]; sx,sy=w/20.25,h/42
for n,org in [('P',(3.5,23.0)),('G',(10.0,23.0))]:
    p=json.load(open(n+'_page.json'))
    page=cv2.imread(n+'_reg.png')[p['y0']:p['y0']+p['H'],p['x0']:p['x0']+p['W']]
    bx,by=p['bx'],p['by']
    x0,y0=bx-0.4,by-0.4; x1,y1=bx+p['W']/300+0.4,by+p['H']/300+0.4
    c=R[int(y0*sy):int(y1*sy),int(x0*sx):int(x1*sx)]
    c=cv2.resize(c,None,fx=300/sx,fy=300/sy,interpolation=cv2.INTER_CUBIC)
    sift=cv2.SIFT_create(6000)
    g1=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY); g2=cv2.cvtColor(page,cv2.COLOR_BGR2GRAY)
    k1,d1=sift.detectAndCompute(g1,None); k2,d2=sift.detectAndCompute(g2,None)
    m=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[a for a,b in m if a.distance<0.8*b.distance]
    src=np.float32([k1[a.queryIdx].pt for a in good]); dst=np.float32([k2[a.trainIdx].pt for a in good])
    # start with a pure offset guess, refine with similarity via ECC on edges
    M0=np.float32([[1,0,-120],[0,1,-120]])
    A,inl=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=8)
    print(n,len(good),None if inl is None else int(inl.sum()),A)
    if A is None or inl.sum()<12: A=M0
    # refine with ECC on edge maps
    e1=cv2.GaussianBlur(cv2.Canny(g1,50,150).astype(np.float32),(0,0),3); e2=cv2.GaussianBlur(cv2.Canny(g2,50,150).astype(np.float32),(0,0),3)
    try:
        _,A2=cv2.findTransformECC(e2,e1,np.vstack([A,[0,0,1]]).astype(np.float32)[:2] if False else A.astype(np.float32),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-6),None,5)
        print(' ecc',A2)
    except Exception as ex: print(' ecc fail',ex); A2=A.astype(np.float32)
    # A maps rendition->page? findTransformECC(template=e2(page), input=e1) gives warp such that input warped ~ template
    wr=cv2.warpAffine(c,A2,(p['W'],p['H']),flags=cv2.INTER_CUBIC)
    cv2.imwrite(n+'_rend.png',wr)
    o=cv2.addWeighted(wr,0.5,page,0.5,0); cv2.imwrite(n+'_rend_ov.jpg',o)
