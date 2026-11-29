# rounded-polygon helpers: straight edges = single lines, each rounded corner = one cubic arc
import numpy as np,cv2
from shapely.geometry import Polygon
def poly_from_mask(m,eps):
  """mask (bool) -> list of (outer, [holes]) vertex arrays, polygonised (approxPolyDP, eps px)"""
  cs,hier=cv2.findContours(m.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
  out=[]
  if hier is None: return out
  hier=hier[0]
  for i,c in enumerate(cs):
    if hier[i][3]!=-1 or cv2.contourArea(c)<300: continue
    outer=cv2.approxPolyDP(c,eps,True)[:,0,:].astype(float)
    holes=[]; j=hier[i][2]
    while j!=-1:
      if cv2.contourArea(cs[j])>300: holes.append(cv2.approxPolyDP(cs[j],eps,True)[:,0,:].astype(float))
      j=hier[j][0]
    out.append((outer,holes))
  return out
def to_shapely(pl):
  return [Polygon(o,h).buffer(0) for o,h in pl]
def rings(g):
  gs=list(g.geoms) if hasattr(g,'geoms') else [g]
  R=[]
  for p in gs:
    if p.is_empty or p.geom_type!='Polygon': continue
    R.append((np.array(p.exterior.coords)[:-1],False))
    R+=[(np.array(i.coords)[:-1],True) for i in p.interiors]
  return R
def clean(P,tol=0.3):
  # drop duplicate / collinear points
  keep=[]
  n=len(P)
  for i in range(n):
    a,b,c=P[i-1],P[i],P[(i+1)%n]
    if np.linalg.norm(b-a)<1e-6: continue
    u=b-a; v=c-b
    if abs(u[0]*v[1]-u[1]*v[0])/max(np.linalg.norm(u)*np.linalg.norm(v),1e-9)<0.004 and np.dot(u,v)>0: continue
    keep.append(b)
  return np.array(keep)
def rounded_d(P,rcvx,rccv,ox=0,oy=0,sharp_deg=0):
  """closed polygon P -> SVG d. Convex corners get radius rcvx, concave rccv (radius capped so
  tangent points stay within 45% of each edge). Corners sharper than sharp_deg stay sharp."""
  P=clean(np.asarray(P,float)); n=len(P)
  area=0.5*np.sum(P[:,0]*np.roll(P[:,1],-1)-np.roll(P[:,0],-1)*P[:,1]); sgn=np.sign(area)
  segs=[]  # per vertex: (tin, ctrl1, ctrl2, tout) or (v,)
  for i in range(n):
    a,b,c=P[i-1],P[i],P[(i+1)%n]
    u=(b-a)/np.linalg.norm(b-a); v=(c-b)/np.linalg.norm(c-b)
    cr=u[0]*v[1]-u[1]*v[0]; turn=np.arccos(np.clip(np.dot(u,v),-1,1))   # turning angle
    interior=180-np.degrees(turn)
    r=rcvx if cr*sgn>0 else rccv
    if r<=0 or turn<1e-3 or interior<sharp_deg: segs.append((b,)); continue
    t=r*np.tan(turn/2)
    tmax=0.45*min(np.linalg.norm(b-a),np.linalg.norm(c-b))
    if t>tmax: t=tmax; r=t/np.tan(turn/2)
    p0=b-u*t; p3=b+v*t
    k=4/3*np.tan(turn/4)*r
    segs.append((p0,p0+u*k,p3-v*k,p3))
  f=lambda p:'%.2f %.2f'%(p[0]-ox,p[1]-oy)
  s=None; nseg=0
  for sg in segs:
    if len(sg)==1:
      s=('M '+f(sg[0])) if s is None else s+' L '+f(sg[0]); nseg+=1
    else:
      s=('M '+f(sg[0])) if s is None else s+' L '+f(sg[0])
      s+=' C '+f(sg[1])+' '+f(sg[2])+' '+f(sg[3]); nseg+=2
  return s+' Z',nseg
def geom_d(g,rcvx,rccv,ox,oy,sharp_deg=0):
  ds=[];N=0
  for R,hole in rings(g):
    a,b=(rccv,rcvx) if hole else (rcvx,rccv)
    d,n=rounded_d(R,a,b,ox,oy,sharp_deg); ds.append(d); N+=n
  return ' '.join(ds),N
