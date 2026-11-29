# Schneider cubic Bezier fitting + corner-aware simplification of SVG paths
import numpy as np
from svgpathtools import parse_path, Line, CubicBezier
def cr2(a,b): return a[:,0]*b[1]-a[:,1]*b[0]
def q(c,t):
  t=t[:,None]; mt=1-t
  return mt**3*c[0]+3*mt**2*t*c[1]+3*mt*t**2*c[2]+t**3*c[3]
def qp(c,t):
  t=t[:,None]; mt=1-t
  return 3*mt**2*(c[1]-c[0])+6*mt*t*(c[2]-c[1])+3*t**2*(c[3]-c[2])
def qpp(c,t):
  t=t[:,None]; return 6*(1-t)*(c[2]-2*c[1]+c[0])+6*t*(c[3]-2*c[2]+c[1])
def chord(P):
  d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; return d/d[-1] if d[-1]>0 else d
def gen(P,u,t1,t2):
  A1=np.outer(3*(1-u)**2*u,t1); A2=np.outer(3*(1-u)*u**2,t2)
  B0=(1-u)**3; B1=3*(1-u)**2*u; B2=3*(1-u)*u**2; B3=u**3
  C=np.array([[np.sum(A1*A1),np.sum(A1*A2)],[0,np.sum(A2*A2)]]); C[1,0]=C[0,1]
  tmp=P-np.outer(B0+B1,P[0])-np.outer(B2+B3,P[-1])
  X=np.array([np.sum(A1*tmp),np.sum(A2*tmp)])
  det=C[0,0]*C[1,1]-C[0,1]*C[1,0]
  seg=np.linalg.norm(P[-1]-P[0]); eps=1e-6*seg
  if abs(det)>1e-12:
    a1=(X[0]*C[1,1]-X[1]*C[0,1])/det; a2=(C[0,0]*X[1]-C[1,0]*X[0])/det
  else: a1=a2=-1
  if a1<eps or a2<eps: a1=a2=seg/3
  return np.array([P[0],P[0]+t1*a1,P[-1]+t2*a2,P[-1]])
def reparam(c,P,u):
  d=q(c,u)-P; d1=qp(c,u); d2=qpp(c,u)
  num=np.sum(d*d1,1); den=np.sum(d1*d1,1)+np.sum(d*d2,1)
  un=u-np.where(np.abs(den)>1e-12,num/den,0); return np.clip(un,0,1)
def unit(v):
  n=np.linalg.norm(v); return v/n if n>1e-12 else v
def fit(P,t1,t2,E,out):
  if len(P)==2:
    d=np.linalg.norm(P[1]-P[0])/3; out.append(np.array([P[0],P[0]+t1*d,P[1]+t2*d,P[1]])); return
  u=chord(P); c=gen(P,u,t1,t2)
  err=np.sum((q(c,u)-P)**2,1); i=int(np.argmax(err))
  if err[i]<E*E: out.append(c); return
  if err[i]<16*E*E:
    for _ in range(8):
      u=reparam(c,P,u); c=gen(P,u,t1,t2); err=np.sum((q(c,u)-P)**2,1); i=int(np.argmax(err))
      if err[i]<E*E: out.append(c); return
  i=min(max(i,1),len(P)-2)
  tc=unit(P[i-1]-P[i+1])
  fit(P[:i+1],t1,tc,E,out); fit(P[i:],-tc,t2,E,out)
def simplify_d(d,E=0.8,step=1.0,CORN=35):
  path=parse_path(d); res=[]; nodes=0
  for sub in path.continuous_subpaths():
    pts=[];corner=[]
    for k,seg in enumerate(sub):
      n=max(2,int(seg.length()/step)+1)
      t=np.linspace(0,1,n,endpoint=False)
      p=np.array([seg.point(x) for x in t]); pts.append(np.c_[p.real,p.imag])
      corner+= [True]+[False]*(n-1)
      # corner test at segment start
    P=np.vstack(pts); n=len(P)
    # mark corners only where tangent breaks
    segs=list(sub)
    for k,seg in enumerate(segs):
      prev=segs[k-1]
      try:
        a=prev.unit_tangent(1); b=seg.unit_tangent(0)
        ang=np.degrees(np.arccos(np.clip((a.conjugate()*b).real,-1,1)))
      except Exception: ang=180
      idx=sum(len(x) for x in pts[:k]); corner[idx]= ang>CORN
    ci=[i for i in range(n) if corner[i]]
    if not ci: ci=[0]
    if len(ci)<2:
      far=int(np.argmax(np.linalg.norm(P-P[ci[0]],axis=1))); ci=sorted(ci+[far])
      # tangents at these artificial breaks must stay continuous
      art={far} if corner[ci[0]] else set(ci)
    else: art=set()
    closed_smooth=False
    curves=[]
    for j,a in enumerate(ci):
      b=ci[(j+1)%len(ci)]
      idx=np.r_[np.arange(a,n),np.arange(0,b+1)] if b<=a else np.arange(a,b+1)
      Q=P[idx]
      if len(Q)<2: continue
      if closed_smooth:
        t1=unit(P[1]-P[-1]); t2=-t1
      else:
        t1=unit(Q[min(2,len(Q)-1)]-Q[0]); t2=unit(Q[max(-3,-len(Q))]-Q[-1])
        if a in art: t1=unit(P[(a+2)%n]-P[(a-2)%n])
        if b in art: t2=-unit(P[(b+2)%n]-P[(b-2)%n])
      if len(Q)<=3 or np.max(np.abs(cr2(Q-Q[0],unit(Q[-1]-Q[0]))))<E*0.5:
        curves.append(('L',Q[0],Q[-1])); continue
      out=[]; fit(Q,t1,t2,E,out)
      curves+= [('C',)+tuple(c) for c in out]
    s='M %.2f %.2f'%tuple(curves[0][1])
    for c in curves:
      if c[0]=='L': s+=' L %.2f %.2f'%tuple(c[2])
      else: s+=' C %.2f %.2f %.2f %.2f %.2f %.2f'%(*c[2],*c[3],*c[4])
    res.append(s+' Z'); nodes+=len(curves)
  return ' '.join(res),nodes
