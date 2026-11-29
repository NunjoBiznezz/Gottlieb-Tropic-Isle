import numpy as np, re
def parse(d):
    toks=re.findall(r'[MCLZ]|-?\d+\.?\d*',d); i=0; subs=[]; cur=None; pos=None
    while i<len(toks):
        t=toks[i]
        if t=='M': pos=np.array([float(toks[i+1]),float(toks[i+2])]); cur={'start':pos,'segs':[]}; subs.append(cur); i+=3
        elif t=='C':
            p=[np.array([float(toks[i+1+2*k]),float(toks[i+2+2*k])]) for k in range(3)]
            cur['segs'].append(('C',pos,p[0],p[1],p[2])); pos=p[2]; i+=7
        elif t=='L':
            p=np.array([float(toks[i+1]),float(toks[i+2])]); cur['segs'].append(('L',pos,p)); pos=p; i+=3
        elif t=='Z': i+=1
        else: i+=1
    return subs
def bez(p0,p1,p2,p3,t):
    t=t[:,None]; u=1-t; return u**3*p0+3*u*u*t*p1+3*u*t*t*p2+t**3*p3
def sample_sub(sub, step=1.0):
    pts=[]; seg_start_idx=[]
    for s in sub['segs']:
        seg_start_idx.append(len(pts))
        if s[0]=='C':
            L=np.linalg.norm(s[2]-s[1])+np.linalg.norm(s[3]-s[2])+np.linalg.norm(s[4]-s[3]); n=max(4,int(L/step))
            pts+=list(bez(s[1],s[2],s[3],s[4],np.linspace(0,1,n,endpoint=False)))
        else:
            L=np.linalg.norm(s[2]-s[1]); n=max(2,int(L/step)); pts+=list(s[1]+(s[2]-s[1])*np.linspace(0,1,n,endpoint=False)[:,None])
    return np.array(pts), seg_start_idx
def seg_tangents(s):
    if s[0]=='C':
        a=s[2]-s[1] if np.linalg.norm(s[2]-s[1])>1e-6 else s[3]-s[1]
        b=s[4]-s[3] if np.linalg.norm(s[4]-s[3])>1e-6 else s[4]-s[2]
    else: a=b=s[2]-s[1]
    return a/ (np.linalg.norm(a)+1e-9), b/(np.linalg.norm(b)+1e-9)
def fit_cubic(P, t0, t1, tol, depth=0):
    # Schneider
    n=len(P)
    if n<=2:
        d=np.linalg.norm(P[-1]-P[0])/3; return [(P[0],P[0]+t0*d,P[-1]-t1*d,P[-1])]
    u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; u=u/u[-1]
    def gen(u):
        A0=t0[None,:]*(3*u*(1-u)**2)[:,None]; A1=t1[None,:]*(3*u*u*(1-u))[:,None]
        C=np.array([[np.sum(A0*A0),np.sum(A0*A1)],[np.sum(A0*A1),np.sum(A1*A1)]])
        tmp=P-bez(P[0],P[0],P[-1],P[-1],u)
        X=np.array([np.sum(A0*tmp),np.sum(A1*tmp)])
        det=C[0,0]*C[1,1]-C[0,1]**2; seg=np.linalg.norm(P[-1]-P[0])
        if abs(det)>1e-9:
            a0=(X[0]*C[1,1]-X[1]*C[0,1])/det; a1=(C[0,0]*X[1]-C[0,1]*X[0])/det
        else: a0=a1=seg/3
        if a0<seg*1e-3 or a1<seg*1e-3 or a0>seg*2 or a1>seg*2: a0=a1=seg/3
        return (P[0],P[0]+t0*a0,P[-1]-t1*a1,P[-1])
    for it in range(6):
        b=gen(u); Q=bez(*b,u); err=np.linalg.norm(P-Q,axis=1)
        if err.max()<tol: return [b]
        # reparameterize (Newton)
        p0,p1,p2,p3=b
        d1=lambda t:(3*(1-t)**2)[:,None]*(p1-p0)+(6*(1-t)*t)[:,None]*(p2-p1)+(3*t*t)[:,None]*(p3-p2)
        d2=lambda t:(6*(1-t))[:,None]*(p2-2*p1+p0)+(6*t)[:,None]*(p3-2*p2+p1)
        D=Q-P; num=np.sum(D*d1(u),1); den=np.sum(d1(u)**2,1)+np.sum(D*d2(u),1)
        u=np.clip(u-np.where(np.abs(den)>1e-9,num/den,0),0,1); u[0]=0; u[-1]=1; u=np.maximum.accumulate(u)
    k=int(np.argmax(err[1:-1]))+1
    tc=P[min(k+1,n-1)]-P[max(k-1,0)]; tc=tc/(np.linalg.norm(tc)+1e-9)
    return fit_cubic(P[:k+1],t0,tc,tol,depth+1)+fit_cubic(P[k:],tc,t1,tol,depth+1)
def refit_d(d, tol=1.2, corner_deg=30):
    out=[]; nseg=0
    for sub in parse(d):
        segs=sub['segs']
        if not segs: continue
        P,idx=sample_sub(sub)
        n=len(segs); corners=[]
        for i in range(n):
            a=seg_tangents(segs[i-1])[1]; b=seg_tangents(segs[i])[0]
            ang=np.degrees(np.arccos(np.clip(a@b,-1,1)))
            if ang>corner_deg or segs[i][0]=='L' or segs[i-1][0]=='L': corners.append(i)
        N=len(P)
        if not corners:
            # smooth closed curve: split at two far-apart points with central tangents
            cuts=[0,N//2]; 
            def tan(k): v=P[(k+1)%N]-P[k-1]; return v/np.linalg.norm(v)
            tins={c:(tan(c),tan(c)) for c in cuts}
        else:
            cuts=[idx[c] for c in corners]
            tins={}
            for c,ci in zip(corners,cuts):
                tins[ci]=(seg_tangents(segs[c-1])[1],seg_tangents(segs[c])[0])
        cuts=sorted(set(cuts)); pieces=[]
        for j,c in enumerate(cuts):
            e=cuts[(j+1)%len(cuts)]
            seq=np.vstack([P[c:e] if e>c else np.vstack([P[c:],P[:e]]),P[e%N][None]])
            t0=tins[c][1]; t1=tins[e][0]
            pieces+=fit_cubic(seq,t0,t1,tol)
        f=lambda q:f'{q[0]:.2f} {q[1]:.2f}'
        s='M '+f(pieces[0][0])
        for b in pieces:
            if np.linalg.norm(b[1]-b[0])+np.linalg.norm(b[2]-b[3])<1e-3 or np.linalg.norm(b[3]-b[0])<2.5 and False: s+=' L '+f(b[3])
            else: s+=' C '+f(b[1])+' '+f(b[2])+' '+f(b[3])
        out.append(s+' Z'); nseg+=len(pieces)
    return ' '.join(out), nseg
if __name__=='__main__':
    import sys
    src,dst,tol=sys.argv[1],sys.argv[2],float(sys.argv[3])
    svg=open(src).read(); skip=('keyline','saucer','post-','hole-','centerline')
    tot0=tot1=0
    def rep(m):
        global tot0,tot1
        pid,d=m.group(1),m.group(3)
        if pid.startswith(skip) or pid in ('keyline',): return m.group(0)
        nd,n=refit_d(d,tol); tot0+=d.count('C ')+d.count('L '); tot1+=n
        return m.group(0).replace(d,nd)
    svg=re.sub(r'<path id="([^"]+)"([^>]*?)d="([^"]+)"',rep,svg)
    open(dst,'w').write(svg); print(src,'traced segs',tot0,'->',tot1)
