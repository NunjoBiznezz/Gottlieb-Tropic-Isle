import cv2, numpy as np
rw=cv2.imread('rend300.png'); c=cv2.imread('comp300.png'); src=np.load('src.npy')
rl=cv2.cvtColor(rw,cv2.COLOR_BGR2LAB).astype(np.float32)
ref=np.median(rl[2600:2700,300:400].reshape(-1,3),0); print('rend blue lab',ref)
dist=np.linalg.norm(rl-ref,axis=2)
rb=(dist<25).astype(np.uint8)*255
rb=cv2.morphologyEx(rb,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
# keep big comps
n,lab,st,_=cv2.connectedComponentsWithStats(rb,8)
k=np.zeros_like(rb)
for i in range(1,n):
    if st[i,4]>20000: k[lab==i]=255
# fill white lines: close
rfill=cv2.morphologyEx(k,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
cv2.imwrite('rend_blue.png',k); cv2.imwrite('rend_fill.png',rfill)
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41))
pos=cv2.erode(k,K)>0
neg=cv2.erode(255-rfill,K)>0
L=cv2.cvtColor(cv2.GaussianBlur(c,(5,5),0),cv2.COLOR_BGR2LAB).astype(np.float32)
feat=np.dstack([L[...,0]*0.4,L[...,1],L[...,2]])
out=np.zeros(src.shape,np.uint8)
rng=np.random.default_rng(0)
for s in np.unique(src):
    m=src==s
    P=np.argwhere(m&pos); N=np.argwhere(m&neg)
    if len(P)<200: 
        print('src',s,'few pos',len(P)); continue
    P=P[rng.choice(len(P),min(len(P),4000),replace=False)]
    N=N[rng.choice(len(N),min(len(N),8000),replace=False)] if len(N) else N
    X=np.vstack([feat[P[:,0],P[:,1]],feat[N[:,0],N[:,1]]]).astype(np.float32)
    y=np.r_[np.ones(len(P)),np.zeros(len(N))].astype(np.float32)
    knn=cv2.ml.KNearest_create(); knn.train(X,cv2.ml.ROW_SAMPLE,y)
    idx=np.argwhere(m)
    Q=feat[idx[:,0],idx[:,1]].astype(np.float32)
    res=np.zeros(len(Q),np.float32)
    for i in range(0,len(Q),400000):
        _,r,_,_=knn.findNearest(Q[i:i+400000],15); res[i:i+400000]=r.ravel()
    out[idx[:,0],idx[:,1]]=(res>0.5)*255
    print('src',s,len(P),len(N),flush=True)
cv2.imwrite('photo_blue.png',out)
vis=c.copy(); vis[out>0]=(0,0,255)
cv2.imwrite('pb_vis.jpg',cv2.resize(vis,(930,900),interpolation=cv2.INTER_AREA))
