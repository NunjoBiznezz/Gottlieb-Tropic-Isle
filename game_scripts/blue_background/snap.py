import cv2, numpy as np, json
from scipy.ndimage import median_filter, gaussian_filter1d, map_coordinates
D=300; X0,Y0=0.0,5.0
c=cv2.imread('comp300.png'); M=cv2.imread('M.png',0); R=cv2.imread('R.png',0)
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
cb=cv2.GaussianBlur(c,(5,5),0)
L,a,b=[x.astype(int) for x in cv2.split(cv2.cvtColor(cb,cv2.COLOR_BGR2LAB))]
simple=(b<127)&(a<126)&(a>104)&(L>40)
green=(a<106)&(b>=124)
P=(((M>0)|simple)&~green).astype(np.float32)
P=cv2.GaussianBlur(P,(0,0),2)
R[:int((6.85-Y0)*D)]=0
R=cv2.morphologyEx(R,cv2.MORPH_OPEN,E(6))
cnts,hier=cv2.findContours(R,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
out=np.zeros_like(R)
polys=[]
for ci,cn in enumerate(cnts):
    if cv2.contourArea(cn)<0.3*D*D and hier[0][ci][3]<0: continue
    if abs(cv2.contourArea(cn))<0.05*D*D: continue
    p=cn[:,0,:].astype(float)
    # resample every 3px
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([p,p[:1]]),axis=0),axis=1))]
    s=np.arange(0,d[-1],3.0)
    pp=np.c_[np.interp(s,d,np.r_[p[:,0],p[0,0]]),np.interp(s,d,np.r_[p[:,1],p[0,1]])]
    n=len(pp)
    t=np.roll(pp,-2,0)-np.roll(pp,2,0); t/=np.linalg.norm(t,axis=1)[:,None]+1e-9
    nrm=np.c_[t[:,1],-t[:,0]]
    # ensure normal points outward of R: test
    test=pp+nrm*6
    inside=R[np.clip(test[:,1].astype(int),0,R.shape[0]-1),np.clip(test[:,0].astype(int),0,R.shape[1]-1)]>0
    if inside.mean()>0.5: nrm=-nrm
    offs=np.arange(-20,21)
    xs=pp[:,0][:,None]+nrm[:,0][:,None]*offs; ys=pp[:,1][:,None]+nrm[:,1][:,None]*offs
    v=map_coordinates(P,[ys.ravel(),xs.ravel()],order=1,mode='nearest').reshape(n,-1)
    # find crossing of 0.5 going outward (inside->outside) closest to 0
    o=np.full(n,np.nan)
    for i in range(n):
        cr=np.where((v[i,:-1]>=0.5)&(v[i,1:]<0.5))[0]
        if len(cr):
            k=cr[np.argmin(np.abs(offs[cr]))]
            f=(v[i,k]-0.5)/(v[i,k]-v[i,k+1]+1e-9); o[i]=offs[k]+f
    good=~np.isnan(o)
    if good.sum()<5: o[:]=0
    else:
        idx=np.arange(n); o=np.interp(idx,idx[good],o[good],period=n)
    o=median_filter(o,size=81,mode='wrap')   # ~0.8in
    o=gaussian_filter1d(o,8,mode='wrap')
    q=pp+nrm*o[:,None]
    polys.append((q,hier[0][ci][3]>=0))
for q,hole in polys:
    cv2.fillPoly(out,[np.round(q*4).astype(np.int32)],0 if hole else 255,shift=2) if not hole else None
for q,hole in polys:
    if hole: cv2.fillPoly(out,[np.round(q*4).astype(np.int32)],0,shift=2)
cv2.imwrite('S.png',out)
v=c.copy(); cnt,_=cv2.findContours(out,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,cnt,-1,(0,0,255),4)
cv2.imwrite('S_full.png',v)
crops={'tl':(0,300,1300,1500),'tr':(4300,0,5580,1300),'hl':(0,3800,1500,4900),'hr':(4100,3700,5580,5000),'mid_l':(1300,3500,2200,4900),'rmid':(4600,1500,5580,2900)}
ims=[]
for k,(x0,y0,x1,y1) in crops.items():
  q=v[y0:y1,x0:x1]; s=600/max(q.shape[:2]); q=cv2.resize(q,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
  ims.append(cv2.copyMakeBorder(q,0,600-q.shape[0],0,600-q.shape[1],cv2.BORDER_CONSTANT))
cv2.imwrite('grid.jpg',np.vstack([np.hstack(ims[:3]),np.hstack(ims[3:])]))
n,lab,st,cen=cv2.connectedComponentsWithStats(out,8)
for i in range(1,n): print(i,round(st[i,4]/D/D,2),(st[i,:4]/D+[X0,Y0,0,0]).round(2))
