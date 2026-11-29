import cv2,numpy as np
from scipy import ndimage as ndi
S=2  # raster scale (2 px per svg unit)
def poly(pts): return np.int32([(x*S,y*S) for x,y in pts])
MILD=[ # svg units, regions where detail is kept
 [(230,0),(1748,0),(1748,440),(560,440),(560,480),(230,480)],          # head, hair, face
 [(260,1080),(340,1080),(340,1150),(900,1150),(900,1400),(990,1400),(990,1600),(260,1600)], # skirt fringe
 [(1500,1290),(1748,1290),(1748,1600),(1500,1600)],                       # foot / hand cut
 [(700,900),(800,900),(800,1010),(700,1010)],                             # right hand
 [(560,420),(720,420),(720,560),(560,560)],                               # lei at shoulder
]
HAND=[[(0,1060),(240,1060),(240,1600),(0,1600)]]                      # left hand: medium
def mild_mask(h,w):
  m=np.zeros((h,w),np.uint8)
  for p in HAND: cv2.fillPoly(m,[poly(p)],2)
  for p in MILD: cv2.fillPoly(m,[poly(p)],1)
  return m
def resample(c,step=2.0):
  c=np.vstack([c,c[:1]]); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
  n=max(int(d[-1]/step),8); t=np.linspace(0,d[-1],n,endpoint=False)
  return np.c_[np.interp(t,d,c[:,0]),np.interp(t,d,c[:,1])]
def turn(P,k):
  a=P-np.roll(P,k,0); b=np.roll(P,-k,0)-P
  an=np.arctan2(a[:,1],a[:,0]); bn=np.arctan2(b[:,1],b[:,0])
  return np.degrees(np.abs((bn-an+np.pi)%(2*np.pi)-np.pi))
def smooth_seg(Q,sig):
  n=len(Q)
  if n<5 or sig<0.5: return Q
  p=int(min(3*sig,n-1))
  # odd reflection about the end points keeps the ends fixed and straight-through
  pre=2*Q[0]-Q[1:p+1][::-1]; post=2*Q[-1]-Q[-p-1:-1][::-1]
  E=np.vstack([pre,Q,post])
  R=np.c_[ndi.gaussian_filter1d(E[:,0],sig,mode='nearest'),ndi.gaussian_filter1d(E[:,1],sig,mode='nearest')]
  return R[p:p+n]
def smooth_contour(c,mild,SIGS=(22,3,9),K=14,CORNER=55):
  P=resample(c.reshape(-1,2).astype(float))
  n=len(P)
  ix=np.clip(P.astype(int),0,[mild.shape[1]-1,mild.shape[0]-1])
  isM=mild[ix[:,1],ix[:,0]]
  pre=np.c_[ndi.gaussian_filter1d(P[:,0],3,mode='wrap'),ndi.gaussian_filter1d(P[:,1],3,mode='wrap')]
  T=turn(pre,K)
  cor=(T>CORNER)&(T==ndi.maximum_filter1d(T,2*K+1,mode='wrap'))
  # also break where zone changes
  zc=isM!=np.roll(isM,1)
  br=np.where(cor|zc)[0]
  if len(br)==0:
    sig=SIGS[isM[0]]
    E=np.vstack([P,P,P]); R=np.c_[ndi.gaussian_filter1d(E[:,0],sig),ndi.gaussian_filter1d(E[:,1],sig)]
    return R[n:2*n],[]
  out=P.copy()
  for j in range(len(br)):
    a=br[j]; b=br[(j+1)%len(br)]
    idx=np.arange(a,b+1) if b>a else np.r_[np.arange(a,n),np.arange(0,b+1)]
    Q=P[idx]
    sig=SIGS[isM[idx[len(idx)//2]]]
    sig=min(sig,len(Q)/4)
    R=smooth_seg(Q,sig)
    out[idx[1:-1]]=R[1:-1]
  return out,[i for i in br if cor[i]]
