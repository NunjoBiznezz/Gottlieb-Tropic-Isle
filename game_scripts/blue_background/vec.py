import cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
from fit import fit, unit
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
            dev=(lambda V,u:np.abs(V[:,0]*u[1]-V[:,1]*u[0]).max())(Q-Q[0],unit(Q[-1]-Q[0])) if len(Q)>2 else 0
            if dev<Etol*0.7: curves.append(('L',Q[0],Q[-1])); continue
            out=[]; fit(Q,t1,t2,Etol,out); curves+=[('C',)+tuple(x) for x in out]
        f=lambda q:'%.2f %.2f'%(q[0],q[1])
        sd='M '+f(curves[0][1])
        for cc in curves:
            sd+=' L '+f(cc[2]) if cc[0]=='L' else ' C '+f(cc[2])+' '+f(cc[3])+' '+f(cc[4])
        paths.append(sd+' Z'); segs+=len(curves)
    return ' '.join(paths),segs
