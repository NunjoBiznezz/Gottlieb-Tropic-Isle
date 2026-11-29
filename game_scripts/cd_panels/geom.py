import numpy as np, json
g=json.load(open('geo.json'))
def unit(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
# --- centerline primitives (C page px, 300/in) ---
Lp=np.array(g['L_left'][0]); Ld=unit(g['L_left'][1]);  # vertical-ish, pointing down
if Ld[1]<0: Ld=-Ld
Dp=np.array(g['L_diag'][0]); Dd=unit(g['L_diag'][1])
if Dd[1]<0: Dd=-Dd
def nrm(d): return np.array([d[1],-d[0]])   # for downward d: right-hand? choose outward later
nL=-np.array([Ld[1],-Ld[0]]); nL = nL if nL[0]<0 else -nL      # outward = left
nD=np.array([Dd[1],-Dd[0]]); nD = nD if nD[1]<0 else -nD        # outward = up-right
R_TOP=118.0
# top arc centre: distance R from both lines, inside panel
def offline(p,n,d): return p+n*d
def isect_lines(p1,d1,p2,d2):
    A=np.array([d1,-d2]).T; t=np.linalg.solve(A,p2-p1); return p1+t[0]*d1
ctop=isect_lines(offline(Lp,nL,-R_TOP),Ld,offline(Dp,nD,-R_TOP),Dd)
c2=np.array(g['post2arc'][0]); r2=g['post2arc'][1]
cU=np.array(g['upper'][0]); rU=g['upper'][1]
cB=np.array(g['bottom'][0]); rB=g['bottom'][1]
cR0=np.array(g['right'][0]); rR=g['right'][1]
cR=cB+unit(cR0-cB)*(rB-rR)          # make right lobe internally tangent to bottom arc
R_P3=118.0
y3=1405.3; xL=Lp[0]+Ld[0]*(y3-Lp[1])/Ld[1]; c3=np.array([xL+R_P3,y3])
# cusp on bottom arc near x=335 (lower intersection)
xcu=335.0; cusp=np.array([xcu, cB[1]+np.sqrt(rB**2-(xcu-cB[0])**2)])
# line from cusp tangent to post3 arc (lower side: tangent point below/right of c3)
v=cusp-c3; L=np.linalg.norm(v); a=np.arccos(R_P3/L); base=np.arctan2(v[1],v[0])
cands=[c3+R_P3*np.array([np.cos(base+s*a),np.sin(base+s*a)]) for s in (1,-1)]
tp=max(cands,key=lambda p:p[1])
Td=unit(cusp-tp); nT=np.array([Td[1],-Td[0]]); nT = nT if nT[1]>0 else -nT  # outward = down-left
prims=[('arc',ctop,R_TOP),('line',Dp,Dd,nD),('arc',c2,r2),('arc',cU,rU),('arc',cR,rR),('arc',cB,rB),('line',tp,Td,nT),('arc',c3,R_P3),('line',Lp,Ld,nL)]
joins=['tan','x','x','x','tan','x','tan','tan','tan']  # join i is between prim i and prim i+1
def off(p,d):
    if p[0]=='arc': return ('arc',p[1],p[2]+d)
    return ('line',p[1]+p[3]*d,p[2],p[3])
def isect(a,b,near):
    if a[0]=='line' and b[0]=='line': return isect_lines(a[1],a[2],b[1],b[2])
    if a[0]=='line': a,b=b,a
    if b[0]=='line':
        c,r=a[1],a[2]; p,d=b[1],b[2]; f=p+d*((c-p)@d); h=np.linalg.norm(f-c)
        if h>r: return f
        t=np.sqrt(r*r-h*h); pts=[f+d*t,f-d*t]
    else:
        c1,r1,c2_,r2_=a[1],a[2],b[1],b[2]; D=np.linalg.norm(c2_-c1); u=(c2_-c1)/D
        x=(D*D+r1*r1-r2_*r2_)/(2*D); h=np.sqrt(max(r1*r1-x*x,0)); m=c1+u*x; nn=np.array([-u[1],u[0]])
        pts=[m+nn*h,m-nn*h]
    return min(pts,key=lambda q:np.linalg.norm(q-near))
def tanpt(a,b):
    if a[0]=='line' and b[0]=='line': return isect_lines(a[1],a[2],b[1],b[2])
    if a[0]=='line': a,b=b,a
    if b[0]=='line':
        c=a[1]; p,d=b[1],b[2]; return p+d*((c-p)@d)
    big,small=(a,b) if a[2]>b[2] else (b,a)
    return big[1]+unit(small[1]-big[1])*big[2]
def joinpts(d,ref=None):
    P=[off(p,d) for p in prims]; out=[]
    for i,j in enumerate(joins):
        a,b=P[i],P[(i+1)%len(P)]
        out.append(tanpt(a,b) if j=='tan' else isect(a,b,ref[i] if ref is not None else None))
    return P,out
# reference join estimates for d=0
est=[None,(858,770),(880,968),(1145,1162),None,cusp,None,None,None]
P0=[off(p,0) for p in prims]; ref0=[]
for i,j in enumerate(joins):
    a,b=P0[i],P0[(i+1)%len(P0)]
    ref0.append(tanpt(a,b) if j=='tan' else isect(a,b,np.array(est[i],float)))
def arc_cubics(c,r,p0,p1):
    a0=np.arctan2(*(p0-c)[::-1]); a1=np.arctan2(*(p1-c)[::-1])
    while a1<=a0: a1+=2*np.pi           # clockwise on screen = increasing angle
    n=max(1,int(np.ceil((a1-a0)/(np.pi/2)-1e-6))); da=(a1-a0)/n; k=4/3*np.tan(da/4); segs=[]
    for i in range(n):
        t0=a0+i*da; t1=t0+da
        q0=c+r*np.array([np.cos(t0),np.sin(t0)]); q3=c+r*np.array([np.cos(t1),np.sin(t1)])
        q1=q0+k*r*np.array([-np.sin(t0),np.cos(t0)]); q2=q3-k*r*np.array([-np.sin(t1),np.cos(t1)])
        segs.append(('C',q1,q2,q3))
    return segs
def path(d, reverse=False):
    P,J=joinpts(d,ref0)
    # prim i runs from J[i-1] to J[i]
    segs=[]; start=J[-1]
    for i,p in enumerate(P):
        a=J[i-1]; b=J[i]
        if p[0]=='arc': segs+=arc_cubics(p[1],p[2],a,b)
        else: segs.append(('L',b))
    if reverse:
        pts=[start]; 
        for s in segs: pts.append(s[-1])
        rs=[]
        for i in range(len(segs)-1,-1,-1):
            s=segs[i]; end=pts[i]
            rs.append(('C',s[2],s[1],end) if s[0]=='C' else ('L',end))
        segs=rs; start=pts[-1]
    f=lambda q:f'{q[0]:.2f} {q[1]:.2f}'
    d_='M '+f(start)+' '+' '.join(('C '+' '.join(f(q) for q in s[1:])) if s[0]=='C' else 'L '+f(s[1]) for s in segs)+' Z'
    return d_, len(segs)
if __name__=='__main__':
    print('ctop',ctop,'cR',cR,'c3',c3,'cusp',cusp,'tp',tp)
    for i,p in enumerate(ref0): print(i,np.round(p,1))
    print(path(0)[1],'segments')
