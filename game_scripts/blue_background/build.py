import cv2, numpy as np, json, sys
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,'.'); from fit import fit, unit
D=300; X0,Y0=0.0,5.0
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
c=cv2.imread('comp300.png'); F=cv2.imread('Ffinal.png',0)
cr=cv2.imread('cream4.png',0)
L=cv2.cvtColor(cv2.GaussianBlur(c,(5,5),0),cv2.COLOR_BGR2LAB)[...,0]
H,W=F.shape
# ---- clean lines
dark=cv2.morphologyEx(((L<70)&(F>0)).astype(np.uint8)*255,cv2.MORPH_OPEN,E(5))
nd,ld,sd,_=cv2.connectedComponentsWithStats(dark,8)
for i in range(1,nd):
    x,y,w,h,ar=sd[i]
    if not (0.02*D*D<ar<0.3*D*D and 0.6<w/h<1.6 and ar>0.5*w*h): dark[ld==i]=0
cr[cv2.dilate(dark,E(14))>0]=0
for (wx,wy) in [(267,4167),(5180,4140),(5193,2367)]:
    cv2.circle(cr,(wx,wy),125,0,-1)
# horizon zone: remove detected pixels in band, add geometric band
hz=np.zeros_like(cr)
for name,(xa,xb),wid in [('L',(0,9.1),26),('R',(9.1,18.6),32)]:
    m,b,_,_=np.load(f'hz_{name}.npy')
    xs=np.array([xa*D,xb*D]); yt=m*xs+b
    zone=np.array([[xs[0],yt[0]-8],[xs[1],yt[1]-8],[xs[1],yt[1]+wid+8],[xs[0],yt[0]+wid+8]])
    cv2.fillPoly(cr,[np.round(zone).astype(np.int32)],0)
    band=np.array([[xs[0],yt[0]],[xs[1],yt[1]],[xs[1],yt[1]+wid],[xs[0],yt[0]+wid]])
    cv2.fillPoly(hz,[np.round(band*16).astype(np.int32)],255,shift=4)
n,lab,st,_=cv2.connectedComponentsWithStats(cr,8)
lines=np.zeros_like(cr)
for i in range(1,n):
    if st[i,4]>=150: lines[lab==i]=255
lines=cv2.morphologyEx(lines,cv2.MORPH_CLOSE,E(2))
# drop washer / hole-rim specks (board inches, checked by eye)
DROP=[(17.95,11.18),(17.95,11.40),(1.40,12.55),(16.99,13.11),(1.20,13.17),(17.27,13.24),(1.14,17.96),(17.37,18.46),(17.58,18.61),(16.98,18.61),(16.95,13.18),(0.93,12.92)]
n2,lab2,st2,cen2=cv2.connectedComponentsWithStats(lines,8)
for i in range(1,n2):
    cx,cy=cen2[i][0]/D+X0,cen2[i][1]/D+Y0
    if st2[i,4]<3000 and min((cx-a)**2+(cy-b)**2 for a,b in DROP)<0.05**2: lines[lab2==i]=0
Fg=cv2.dilate(F,E(4))           # blue runs 0.013in under neighbours
hz=cv2.bitwise_and(hz,Fg)
lines=cv2.bitwise_or(lines,hz)
lines=cv2.bitwise_and(lines,Fg)
blue=cv2.bitwise_and(Fg,255-lines)
cream=cv2.bitwise_and(cv2.dilate(lines,E(3)),Fg)
cv2.imwrite('m_blue.png',blue); cv2.imwrite('m_cream.png',cream); cv2.imwrite('m_lines.png',lines)

def trace(mask,sig=2.0,Etol=1.4,corner=55):
    cnts,hier=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
    paths=[];segs=0
    for cn in cnts:
        if len(cn)<12: continue
        p=cn[:,0,:].astype(float)
        p=np.c_[gaussian_filter1d(p[:,0],sig,mode='wrap'),gaussian_filter1d(p[:,1],sig,mode='wrap')]
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([p,p[:1]]),axis=0),axis=1))]
        s=np.arange(0,d[-1],1.0)
        P=np.c_[np.interp(s,d,np.r_[p[:,0],p[0,0]]),np.interp(s,d,np.r_[p[:,1],p[0,1]])]
        n=len(P)
        if n<8: continue
        k=6
        a1=np.arctan2(*(P-np.roll(P,k,0)).T[::-1]); a2=np.arctan2(*(np.roll(P,-k,0)-P).T[::-1])
        turn=np.degrees(np.abs((a2-a1+np.pi)%(2*np.pi)-np.pi))
        cand=[i for i in range(n) if turn[i]>corner and turn[i]==turn[max(0,i-k):i+k+1].max()]
        ci=sorted(set(cand))
        if len(ci)<2:
            ci=[0,n//2]; art=True
        else: art=False
        curves=[]
        for j,a in enumerate(ci):
            b=ci[(j+1)%len(ci)]
            idx=np.r_[np.arange(a,n),np.arange(0,b+1)] if b<=a else np.arange(a,b+1)
            Q=P[idx]
            if len(Q)<2: continue
            if art:
                t1=unit(P[(a+3)%n]-P[(a-3)%n]); t2=-unit(P[(b+3)%n]-P[(b-3)%n])
            else:
                t1=unit(Q[min(3,len(Q)-1)]-Q[0]); t2=unit(Q[max(-4,-len(Q))]-Q[-1])
            dev=np.abs(np.cross(Q-Q[0],unit(Q[-1]-Q[0]))).max() if len(Q)>2 else 0
            if dev<Etol*0.7: curves.append(('L',Q[0],Q[-1])); continue
            out=[]; fit(Q,t1,t2,Etol,out); curves+=[('C',)+tuple(x) for x in out]
        f=lambda q:'%.2f %.2f'%(q[0],q[1])
        sd='M '+f(curves[0][1])
        for cc in curves:
            sd+=' L '+f(cc[2]) if cc[0]=='L' else ' C '+f(cc[2])+' '+f(cc[3])+' '+f(cc[4])
        paths.append(sd+' Z'); segs+=len(curves)
    return ' '.join(paths),segs
json.dump({},open('done.json','w'))
import pickle
pickle.dump(trace,open('/dev/null','wb')) if False else None
np.save('dummy.npy',0)
