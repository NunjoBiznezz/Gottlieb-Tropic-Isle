# Splice a raster mask into an SVG path inside a zone, keeping the original segments outside it.
import sys,re,numpy as np,cv2,potrace
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','smooth'))
from fit import fit,unit,cr2
from svgpathtools import parse_path,CubicBezier,Line,QuadraticBezier,Arc
import shapely
from shapely.geometry import Polygon,MultiPolygon,LinearRing
from shapely.ops import unary_union
from shapely.validation import make_valid
STEP=0.5
def polys(g):
  if g.is_empty: return []
  if g.geom_type=='Polygon': return [g]
  if hasattr(g,'geoms'): return [p for x in g.geoms for p in polys(x)]
  return []
def xor_all(rings):
  G=Polygon()
  for r in rings:
    if len(r)<3: continue
    p=make_valid(Polygon(r)); p=unary_union(polys(p))
    G=G.symmetric_difference(p)
  return unary_union(polys(G))
def sample_sub(sub,sid,lut):
  pts=[]
  for k,seg in enumerate(sub):
    n=max(2,int(seg.length()/STEP)+1)
    for j in range(n):
      z=seg.point(j/n); q=(z.real,z.imag); pts.append(q); lut[q]=(sid,k,j,n)
  return pts
def seg_d(seg,rev):
  pts=[seg.start,seg.end] if isinstance(seg,Line) else [seg.start,seg.control1,seg.control2,seg.end] if isinstance(seg,CubicBezier) else None
  if pts is None:
    if isinstance(seg,QuadraticBezier):
      c1=seg.start+2/3*(seg.control-seg.start); c2=seg.end+2/3*(seg.control-seg.end); pts=[seg.start,c1,c2,seg.end]
    else:  # arc -> sample cubic approx via line
      pts=[seg.start,seg.end]
  if rev: pts=pts[::-1]
  if len(pts)==2: return ('L',pts)
  return ('C',pts)
def fit_poly(Q,E=0.9,CORN=40):
  Q=np.asarray(Q,float)
  if len(Q)<2: return []
  # resample evenly
  d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]
  if d[-1]<1e-6: return []
  n=max(2,int(d[-1]/0.7)+1); t=np.linspace(0,d[-1],n)
  Q=np.c_[np.interp(t,d,Q[:,0]),np.interp(t,d,Q[:,1])]
  # corners: turning angle over +-3 samples
  ci=[0]
  for i in range(3,len(Q)-3):
    a=unit(Q[i]-Q[i-3]); b=unit(Q[i+3]-Q[i])
    ang=np.degrees(np.arccos(np.clip(a@b,-1,1)))
    if ang>CORN and (i-ci[-1])>4: ci.append(i)
  # refine corner positions to local max
  ci.append(len(Q)-1)
  out=[]
  for a,b in zip(ci[:-1],ci[1:]):
    P=Q[a:b+1]
    if len(P)<2: continue
    if len(P)<=3 or np.max(np.abs(cr2(P-P[0],unit(P[-1]-P[0]))))<E*0.5:
      out.append(('L',[complex(*P[0]),complex(*P[-1])])); continue
    t1=unit(P[min(2,len(P)-1)]-P[0]); t2=unit(P[max(-3,-len(P))]-P[-1]); cs=[]
    fit(P,t1,t2,E,cs)
    out+=[('C',[complex(*c[0]),complex(*c[1]),complex(*c[2]),complex(*c[3])]) for c in cs]
  return out
def ring_to_d(coords,lut,subs):
  C=[tuple(c) for c in coords[:-1]]
  n=len(C)
  tags=[lut.get(c) for c in C]
  if all(t is None for t in tags):
    segs=fit_poly(C+[C[0]])
  else:
    # rotate so we start at an original point that starts a run
    st=next(i for i in range(n) if tags[i] is not None and tags[i-1] is None) if any(t is None for t in tags) else 0
    C=C[st:]+C[:st]; tags=tags[st:]+tags[:st]
    segs=[]; i=0
    pend=[]  # points of a non-original stretch
    while i<n:
      if tags[i] is None:
        pend.append(C[i]); i+=1; continue
      # run of original points
      j=i
      while j+1<n and tags[j+1] is not None and tags[j+1][0]==tags[i][0]: j+=1
      run=tags[i:j+1]
      # direction
      sid=run[0][0]; sub=subs[sid]; ns=len(sub)
      lin=[ (t[1]*10000+t[2]) for t in run]
      fwd= len(run)<2 or ((lin[1]-lin[0])%(ns*10000))<(ns*5000)
      # whole segments contained: forward: segment k complete if its j=0 point and the next seg's j=0 are in run consecutively
      emitted=[]; full=[]
      if fwd:
        for a in range(len(run)):
          if run[a][2]==0:
            k=run[a][1]; L=run[a][3]
            b=a+L
            if b<len(run) and run[b][1]==(k+1)%ns and run[b][2]==0: full.append((a,b,k))
      else:
        for a in range(len(run)):
          if run[a][2]==0:
            k=run[a][1]; L=run[a][3]
            # reversed: next seg start (k+1, j=0) comes first, then points of k descending, then (k, j=0)
            b=a-L
            if b>=0 and run[b][1]==(k+1)%ns and run[b][2]==0: full.append((b,a,k))
      full.sort()
      # merge: walk run indices
      pos=0
      for (a,b,k) in full:
        if a<pos: continue
        pend+= [C[i+x] for x in range(pos,a+1)]
        if len(pend)>=2: segs+=fit_poly(pend)
        pend=[]
        segs.append(seg_d(sub[k],not fwd)); pos=b
      pend+= [C[i+x] for x in range(pos,len(run))]
      i=j+1
    if pend:
      pend.append(C[0]); 
      if len(pend)>=2: segs+=fit_poly(pend)
  if not segs: return '',0
  s='M %.2f %.2f'%(segs[0][1][0].real,segs[0][1][0].imag)
  last=segs[0][1][0]
  for t,p in segs:
    if abs(p[0]-last)>0.05: s+=' L %.2f %.2f'%(p[0].real,p[0].imag)
    if t=='L': s+=' L %.2f %.2f'%(p[1].real,p[1].imag)
    else: s+=' C %.2f %.2f %.2f %.2f %.2f %.2f'%(p[1].real,p[1].imag,p[2].real,p[2].imag,p[3].real,p[3].imag)
    last=p[-1]
  return s+' Z',len(segs)
def trace_mask(mask,S=2,blur=1.2):
  up=cv2.GaussianBlur(mask.astype(np.float32),(0,0),blur)>0.5
  bm=potrace.Bitmap(~up)  # same convention as vec.py
  pl=bm.trace(turdsize=20,alphamax=1.0,opticurve=True,opttolerance=0.4)
  rings=[]
  for c in pl:
    d='M %f %f'%(c.start_point.x/S,c.start_point.y/S)
    for seg in c.segments:
      if seg.is_corner: d+=' L %f %f L %f %f'%(seg.c.x/S,seg.c.y/S,seg.end_point.x/S,seg.end_point.y/S)
      else: d+=' C %f %f %f %f %f %f'%(seg.c1.x/S,seg.c1.y/S,seg.c2.x/S,seg.c2.y/S,seg.end_point.x/S,seg.end_point.y/S)
    p=parse_path(d+' Z'); pts=[]
    for seg in p:
      n=max(2,int(seg.length()/STEP)+1)
      pts+=[(seg.point(j/n).real,seg.point(j/n).imag) for j in range(n)]
    rings.append(pts)
  return xor_all(rings)
def splice(d_old,newmask,Zpoly,S=2):
  path=parse_path(d_old); subs=[list(s) for s in path.continuous_subpaths()]
  lut={}; keep=[]; touched=[]
  zb=Zpoly.bounds
  for sid,sub in enumerate(subs):
    pts=sample_sub(sub,sid,lut)
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    if max(xs)<zb[0] or min(xs)>zb[2] or max(ys)<zb[1] or min(ys)>zb[3] or not Polygon(pts).buffer(0).intersects(Zpoly): keep.append(sid)
    else: touched.append((sid,pts))
  if not touched and not newmask.any(): return d_old,None
  Gold=xor_all([p for _,p in touched])
  Gnew=trace_mask(newmask,S) if newmask.any() else Polygon()
  G=unary_union(polys(Gold.difference(Zpoly))+polys(Gnew.intersection(Zpoly.buffer(0.6))))
  G=unary_union(polys(G))
  ds=[]; nn=0
  # keep original subpaths verbatim
  for sid in keep:
    sub=subs[sid]; s='M %.2f %.2f'%(sub[0].start.real,sub[0].start.imag)
    for seg in sub:
      t,p=seg_d(seg,False)
      s+=(' L %.2f %.2f'%(p[1].real,p[1].imag)) if t=='L' else ' C %.2f %.2f %.2f %.2f %.2f %.2f'%(p[1].real,p[1].imag,p[2].real,p[2].imag,p[3].real,p[3].imag)
    ds.append(s+' Z'); nn+=len(sub)
  for pg in polys(G):
    if pg.area<3: continue
    for r in [pg.exterior]+list(pg.interiors):
      if Polygon(r).area<3: continue
      d,k=ring_to_d(list(r.coords),lut,subs); 
      if d: ds.append(d); nn+=k
  return ' '.join(ds),nn
