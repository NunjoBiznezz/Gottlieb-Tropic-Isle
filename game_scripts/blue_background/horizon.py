import cv2, numpy as np
D=300; X0,Y0=0.0,5.0
cr=cv2.imread('cream3.png',0)>0; F=cv2.imread('Ffinal.png',0)>0
# horizon search rows y 18.4..19.2
y0,y1=int((18.4-Y0)*D),int((19.2-Y0)*D)
for name,(xa,xb) in {'L':(0.4,5.0),'R':(13.2,17.9)}.items():
    tops=[];bots=[]
    for x in range(int(xa*D),int(xb*D),3):
        col=cr[y0:y1,x]
        # longest run
        idx=np.where(col)[0]
        if len(idx)<15: continue
        runs=np.split(idx,np.where(np.diff(idx)>2)[0]+1)
        rr=max(runs,key=len)
        if 18<=len(rr)<=45: tops.append((x,y0+rr[0])); bots.append((x,y0+rr[-1]+1))
    tops=np.array(tops,float); bots=np.array(bots,float)
    def rfit(P):
        best=None
        rng=np.random.default_rng(1)
        for _ in range(300):
            i,j=rng.choice(len(P),2,replace=False)
            if P[i,0]==P[j,0]: continue
            m=(P[j,1]-P[i,1])/(P[j,0]-P[i,0]); b=P[i,1]-m*P[i,0]
            inl=np.abs(P[:,1]-(m*P[:,0]+b))<2.5
            if best is None or inl.sum()>best[0]: best=(inl.sum(),inl)
        inl=best[1]; m,b=np.polyfit(P[inl,0],P[inl,1],1); return m,b,inl.mean(),np.std(P[inl,1]-(m*P[inl,0]+b))
    t=rfit(tops); bt=rfit(bots)
    xm=(xa+xb)/2*D
    print(name,len(tops),'top y@mid %.3f in slope %.5f inl %.2f sd %.2f'%(( t[0]*xm+t[1])/D+Y0,t[0],t[2],t[3]),'bot y@mid %.3f slope %.5f inl %.2f'%((bt[0]*xm+bt[1])/D+Y0,bt[0],bt[2]),'width %.3f'%(((bt[0]-t[0])*xm+bt[1]-t[1])/D))
    np.save(f'hz_{name}.npy',np.array([t[0],t[1],bt[0],bt[1]]))
print('---')
for name,(xa,xb) in {'L':(0.4,5.0),'R':(13.2,17.9)}.items():
    m,b,_,_=np.load(f'hz_{name}.npy')
    ws=[]
    for x in range(int(xa*D),int(xb*D),3):
        yt=m*x+b; col=cr[int(yt)-3:int(yt)+50,x]
        idx=np.where(col)[0]
        if len(idx)==0 or idx[0]>6: continue
        k=0
        while k+1<len(idx) and idx[k+1]-idx[k]<=1: k+=1
        ws.append(idx[k]+int(yt)-3+1-yt)
    ws=np.array(ws); print(name,len(ws),np.percentile(ws,[25,50,75]).round(1))
