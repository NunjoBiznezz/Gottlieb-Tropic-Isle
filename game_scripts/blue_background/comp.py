import cv2, numpy as np, json, sys
R=sys.argv[1]
reg=json.load(open('reg.json'))
X0,Y0,X1,Y1=0.0,5.0,18.6,23.0
D=300
W,H=int((X1-X0)*D),int((Y1-Y0)*D)
comp=np.zeros((H,W,3),np.uint8); best=np.zeros((H,W),np.float32); src=np.full((H,W),-1,np.int16)
# board->canvas: canvas = S*(board100 - off)
S=np.array([[3,0,-X0*D],[0,3,-Y0*D],[0,0,1]],float)
order=list(reg.keys())
for i,n in enumerate(order):
    Hm=S@np.array(reg[n]['H'])
    im=cv2.imread(f'{R}/images/IMG_{n}.png')
    h,w=im.shape[:2]
    # edge-distance score in source coords (normalized), warped
    yy,xx=np.mgrid[0:h:8,0:w:8]
    sc=np.minimum(np.minimum(xx,w-xx)/w,np.minimum(yy,h-yy)/h).astype(np.float32)
    sc=cv2.resize(sc,(w,h))+0.001
    wsc=cv2.warpPerspective(sc,Hm,(W,H),flags=cv2.INTER_LINEAR)
    wim=cv2.warpPerspective(im,Hm,(W,H),flags=cv2.INTER_CUBIC)
    m=wsc>best
    comp[m]=wim[m]; best[m]=wsc[m]; src[m]=i
    print(n,int(m.sum()),flush=True)
    del im,wim,wsc,sc
# fill holes with upsampled board
b=cv2.imread(f'{R}/playfield-rectified.png')
bw=cv2.warpAffine(b,S[:2],(W,H),flags=cv2.INTER_CUBIC)
comp[src<0]=bw[src<0]
cv2.imwrite('comp300.png',comp); np.save('src.npy',src)
cv2.imwrite('comp_small.jpg',cv2.resize(comp,(W//6,H//6),interpolation=cv2.INTER_AREA))
print(order)
