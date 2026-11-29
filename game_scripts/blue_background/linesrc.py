import cv2, numpy as np, json, sys
R=sys.argv[1]; reg=json.load(open('reg.json'))
X0,Y0,D=0.0,5.0,300
CW,CH=5580,5400
regions={'UL':(0.2,12.2,3.8,16.6),'L':(0.2,16.0,6.9,20.6),'UR':(13.6,11.0,18.4,16.4),'R':(12.9,16.0,18.4,20.6)}
votes=np.zeros((CH,CW),np.uint8); cover=np.zeros((CH,CW),np.uint8)
for n,v in reg.items():
    im=None
    for rn,(x0,y0,x1,y1) in regions.items():
        Hb=np.array(v['H'])
        h,w=(4500,7500)
        # quick footprint test
        W_,H_=int((x1-x0)*D),int((y1-y0)*D)
        S=np.array([[3,0,-x0*D],[0,3,-y0*D],[0,0,1]],float)
        M=S@Hb
        if im is None: im=cv2.imread(f'{R}/images/IMG_{n}.png')
        ih,iw=im.shape[:2]
        ones=cv2.warpPerspective(np.full((ih//8,iw//8),255,np.uint8),M@np.diag([8,8,1]),(W_,H_))
        ones=cv2.erode(ones,np.ones((40,40),np.uint8))
        if (ones>0).mean()<0.05: continue
        wimg=cv2.warpPerspective(im,M,(W_,H_),flags=cv2.INTER_CUBIC)
        lab=cv2.cvtColor(cv2.GaussianBlur(wimg,(3,3),0),cv2.COLOR_BGR2LAB)
        L,a,b=[x.astype(np.int16) for x in cv2.split(lab)]
        sm=lambda x:cv2.resize(cv2.medianBlur(cv2.resize(x.astype(np.uint8),None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA),21),(W_,H_)).astype(np.int16)
        db=b-sm(b); dl=L-sm(L)
        m=((db>14)&(dl>-5)&(b>128)&(ones>0)).astype(np.uint8)
        ox,oy=int((x0-X0)*D),int((y0-Y0)*D)
        votes[oy:oy+H_,ox:ox+W_]+=m; cover[oy:oy+H_,ox:ox+W_]+=(ones>0)
        print(n,rn,round(float((ones>0).mean()),2),flush=True)
    del im
np.save('votes.npy',votes); np.save('cover.npy',cover)
