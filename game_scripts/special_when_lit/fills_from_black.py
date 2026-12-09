#!/usr/bin/env python3
"""Rebuild the SPECIAL red and white from the black borders (LL/LR special when lit).

Doug edits the black SPECIAL borders by hand; run this afterwards so the fills follow:
  red letter windows = each letter's outer black edge, 0.013in into the black
  white letter fills = the inner (cream-side) black edge, 0.013in into the black
  counters (A, P): red island / white hole from the ring edges the same way.
Offsets keep the black's nodes (a segment is split only if it can't follow within 0.003in).
Also sets fill-rule:evenodd in the red and white styles.

  python3 game_scripts/special_when_lit/fills_from_black.py "stencils/LR special when lit.svg" [out.svg]
Needs numpy and svgpathtools (playfield environment). Writes in place unless out.svg is given.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
try:
    import use_venv  # noqa: F401  (restart in the playfield environment)
except (SystemExit, ImportError):
    pass
import re, sys, numpy as np
from svgpathtools import parse_path, Path, CubicBezier
T=3.9      # 0.013in trap
src=sys.argv[1]; dst=sys.argv[2] if len(sys.argv)>2 else sys.argv[1]
s=open(src).read()
def getd(pid): return re.search(r'id="%s".*?\sd="([^"]+)"'%pid,s,re.S).group(1)
def subs(pid): return parse_path(getd(pid)).continuous_subpaths()
def cub(seg):
    if isinstance(seg,CubicBezier): return seg
    a,b=seg.start,seg.end; return CubicBezier(a,a+(b-a)/3,a+2*(b-a)/3,b)
def area(p):
    z=np.array([p.point(t/2000) for t in range(2000)])
    return 0.5*np.sum(z.real*np.roll(z.imag,-1)-np.roll(z.real,-1)*z.imag)
dot=lambda a,b:a.real*b.real+a.imag*b.imag
def clean(p):
    segs=[cub(sg) for sg in p if abs(sg.end-sg.start)>1e-3]
    n=len(segs); out=[list(c.bpoints()) for c in segs]
    for i in range(n):
        a=segs[i-1]; b=segs[i]
        tin=a.end-a.control2 if abs(a.end-a.control2)>1e-6 else a.end-a.start
        tout=b.control1-b.start
        if abs(tout)>1e-6 and dot(tin,tout)/abs(tin)/abs(tout)<-0.5:   # handle doubles back: a kink
            out[i][1]=b.start+tin/abs(tin)*abs(tout)
    return Path(*[CubicBezier(*q) for q in out])
def offset(p,d):
    """node-preserving offset, d>0 grows"""
    p=clean(p); segs=list(p); n=len(segs)
    o=1 if area(p)>0 else -1
    def nrm(v): v=v/abs(v); return complex(v.imag,-v.real)*o
    disp=[]
    for i in range(n):
        a=segs[i-1]; b=segs[i]
        tin=a.end-a.control2 if abs(a.end-a.control2)>1e-6 else a.end-a.start
        tout=b.control1-b.start if abs(b.control1-b.start)>1e-6 else b.end-b.start
        n1,n2=nrm(tin),nrm(tout); m=n1+n2
        m=m/abs(m) if abs(m)>1e-9 else n1
        disp.append(m*d/max(dot(m,n1),0.3))
    out=[]; ts=np.linspace(0.05,0.95,19)
    B0=(1-ts)**3;B1=3*(1-ts)**2*ts;B2=3*(1-ts)*ts**2;B3=ts**3
    def fit(b,P0,P3,depth=0):
        u0=b.control1-b.start; u1=b.control2-b.end
        if abs(u0)<1e-6: u0=(b.end-b.start)/3
        if abs(u1)<1e-6: u1=(b.start-b.end)/3
        tgt=np.array([b.point(t)+nrm(b.derivative(t))*d for t in ts])
        r=tgt-(B0*P0+B1*P0+B2*P3+B3*P3)
        A=np.stack([B1*u0,B2*u1],1)
        (al,cl),*_=np.linalg.lstsq(np.concatenate([A.real,A.imag]),np.concatenate([r.real,r.imag]),rcond=None)
        c=CubicBezier(P0,P0+max(al,0.05)*u0,P3+max(cl,0.05)*u1,P3)
        # error vs true offset (nearest distance)
        cz=np.array([c.point(t) for t in np.linspace(0,1,200)])
        err=max(np.abs(cz-z).min() for z in tgt)
        if err<1.0 or depth>=3: return [c]
        b1,b2=b.split(0.5); m=b.point(0.5)+nrm(b.derivative(0.5))*d
        return fit(b1,P0,m,depth+1)+fit(b2,m,P3,depth+1)
    for i in range(n):
        b=segs[i]; out+=fit(b,b.start+disp[i],b.end+disp[(i+1)%n])
    q=Path(*out)
    if (abs(area(q))>abs(area(p)))!=(d>0): raise SystemExit('offset went the wrong way - check this outline for loops')
    return q
def fmt(p):
    f=lambda z:'%.2f,%.2f'%(z.real,z.imag); segs=[cub(x) for x in p]
    return 'M '+f(segs[0].start)+' '+' '.join('C '+f(c.control1)+' '+f(c.control2)+' '+f(c.end) for c in segs)+' Z'
B=subs('black-special')
def contains(a,b):  # bbox containment
    ax0,ax1,ay0,ay1=a.bbox(); bx0,bx1,by0,by1=b.bbox()
    return ax0<=bx0 and ax1>=bx1 and ay0<=by0 and ay1>=by1
# nesting depth: 0 outer edge (red side), 1 inner edge (cream side), 2 counter cream-side, 3 counter red-side
depth=[sum(contains(B[j],B[i]) for j in range(len(B)) if j!=i) for i in range(len(B))]
red_new=[]; white_new=[]
for i,p in enumerate(B):
    if depth[i]==0: red_new.append(offset(p,-T))
    elif depth[i]==1: white_new.append(offset(p,+T))
    elif depth[i]==2: white_new.append(offset(p,-T))
    elif depth[i]==3: red_new.append(offset(p,+T))
print('depths',depth)
# red: keep the splash/arrow outer subpath and the lamp hole (not letters); replace letter windows
R=subs('red-splash-and-arrow')
outers=[B[i] for i in range(len(B)) if depth[i]==0]
def inside_letter(r):
    x0,x1,y0,y1=r.bbox()
    for o in outers:
        a0,a1,b0,b1=o.bbox()
        if a0-6<=x0 and x1<=a1+6 and b0-6<=y0 and y1<=b1+6: return True
    return False
keepR=[r for r in R if not inside_letter(r)]
print('red kept',len(keepR),'of',len(R))
dr=' '.join(fmt(x) for x in keepR+red_new)
dw=' '.join(fmt(x) for x in white_new)
def setd(s,pid,d):
    return re.sub(r'(id="%s".*?\sd=")[^"]+(")'%pid,lambda m:m.group(1)+d+m.group(2),s,count=1,flags=re.S)
s=setd(s,'red-splash-and-arrow',dr); s=setd(s,'white-special',dw)
# fill-rule evenodd in style
for pid in ['red-splash-and-arrow','white-special']:
    s=re.sub(r'(id="%s"[^>]*?style=")([^"]*)"'%pid, lambda m:m.group(1)+(m.group(2) if 'fill-rule' in m.group(2) else m.group(2).rstrip(';')+';fill-rule:evenodd')+'"', s,count=1,flags=re.S)
open(dst,'w').write(s)
for nm,L in [('red letters',red_new),('white',white_new)]: print(nm,[len(x) for x in L])
