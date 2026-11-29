import cv2, numpy as np, json
from scipy import ndimage as ndi
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def fitc(pts):
    x,y=pts[:,0].astype(float),pts[:,1].astype(float); A=np.c_[2*x,2*y,np.ones(len(x))]; s=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0]
    return s[:2], np.sqrt(s[2]+s[0]**2+s[1]**2)
info={}
for n,hue in [('P',(80,115)),('G',(42,92))]:
    im=cv2.imread(n+'_reg.png'); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    h,s,v=[hsv[...,i].astype(int) for i in range(3)]
    inner=np.load(n+'_inner.npy')
    cream=(s<158)&(v>140)&(h>=8)&(h<=40)
    black=v<100
    # keyline width: black in a band just outside inner
    dout=cv2.distanceTransform((~inner).astype(np.uint8),cv2.DIST_L2,5)
    perim=cv2.findContours(inner.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    per=max(cv2.arcLength(c,True) for c in perim)
    band=(dout>0)&(dout<25)
    wk=(black&band).sum()/per
    # hole: non-cream big blob inside
    din=cv2.distanceTransform(inner.astype(np.uint8),cv2.DIST_L2,5)
    nc=inner&~cream&(din>8)
    nc=cv2.morphologyEx(nc.astype(np.uint8),cv2.MORPH_OPEN,E(4))
    lab,nl=ndi.label(nc); sz=ndi.sum(nc,lab,range(1,nl+1)); k=np.argmax(sz)+1
    hole=ndi.binary_fill_holes(lab==k)
    cnt=max(cv2.findContours(hole.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0]
    c,r=fitc(cnt)
    for it in range(3):
        d=np.abs(np.linalg.norm(cnt-c,axis=1)-r); c,r=fitc(cnt[d<6])
    print(n,'keyline width px',round(wk,1),'in',round(wk/300,3),' hole c',np.round(c,1),'d in',round(2*r/300,3), 'resid',round(d.mean(),2))
    holez=np.linalg.norm(np.indices(inner.shape)[::-1].transpose(1,2,0)-c,axis=2)<r+12
    zone=inner&(din>14)&~holez
    col=(h>=hue[0])&(h<=hue[1])&(s>55)&(v>45)&zone
    col=cv2.morphologyEx(col.astype(np.uint8),cv2.MORPH_CLOSE,E(3))
    col=cv2.morphologyEx(col,cv2.MORPH_OPEN,E(2))
    lab,nl=ndi.label(col); sz=ndi.sum(col,lab,range(1,nl+1)); col=np.isin(lab,[i+1 for i in range(nl) if sz[i]>400])
    blk=black&zone&~col
    blk=cv2.morphologyEx(blk.astype(np.uint8),cv2.MORPH_OPEN,E(1))>0
    lab,nl=ndi.label(blk); sz=ndi.sum(blk,lab,range(1,nl+1)); blk=np.isin(lab,[i+1 for i in range(nl) if sz[i]>60])
    # outline width of coloured letters
    dcol=cv2.distanceTransform((~col).astype(np.uint8),cv2.DIST_L2,5)
    ring=blk&(dcol<20)
    bdr=cv2.findContours(col.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    pl=sum(cv2.arcLength(c_,True) for c_ in bdr)
    print('  colour outline width px',round(ring.sum()/pl,1))
    np.savez_compressed(n+'_seg.npz',inner=inner,col=col,blk=blk,cream=cream,hole=hole)
    info[n]=dict(kw=float(wk),hc=c.tolist(),hr=float(r))
    viz=np.full(im.shape,255,np.uint8); viz[inner]=(200,230,240); viz[col]=(180,120,30) if n=='P' else (60,120,30); viz[blk]=0
    cv2.circle(viz,tuple(int(q) for q in c),int(r),(0,0,255),2)
    cv2.imwrite(n+'_seg.jpg',cv2.resize(viz,None,fx=0.4,fy=0.4))
json.dump(info,open('info.json','w'))
