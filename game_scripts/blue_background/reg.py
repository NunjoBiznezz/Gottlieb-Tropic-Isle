import cv2, numpy as np, json, sys, glob, os
R=sys.argv[1]
board=cv2.imread(f'{R}/playfield-rectified.png',cv2.IMREAD_GRAYSCALE)
sift=cv2.SIFT_create(nfeatures=40000)
# board features only in central band y 3..24in
mask=np.zeros_like(board); mask[300:2450,:]=255
kb,db=sift.detectAndCompute(board,mask)
print('board kp',len(kb),flush=True)
fl=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64))
out={}
names=sys.argv[2:]
for n in names:
    f=f'{R}/images/IMG_{n}.png'
    im=cv2.imread(f,cv2.IMREAD_GRAYSCALE)
    s=1600/max(im.shape)
    sm=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    ki,di=sift.detectAndCompute(sm,None)
    m=fl.knnMatch(di,db,k=2)
    g=[a for a,b in m if a.distance<0.75*b.distance]
    if len(g)<15: print(n,'few',len(g),flush=True); continue
    src=np.float32([ki[a.queryIdx].pt for a in g])/s
    dst=np.float32([kb[a.trainIdx].pt for a in g])
    H,inl=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
    ni=int(inl.sum())
    # footprint on board
    h,w=im.shape
    c=cv2.perspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2),H).reshape(-1,2)
    res=np.linalg.norm(cv2.perspectiveTransform(src[inl.ravel()==1].reshape(-1,1,2),H).reshape(-1,2)-dst[inl.ravel()==1],axis=1)
    print(n,len(g),ni,'res %.2f'%np.median(res),'box',c.min(0).round()/100,c.max(0).round()/100,flush=True)
    out[n]=dict(H=H.tolist(),inl=ni,res=float(np.median(res)))
json.dump(out,open('reg.json','w'))
