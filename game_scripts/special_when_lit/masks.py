import cv2,numpy as np
from scipy import ndimage as nd
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def u8(m): return m.astype(np.uint8)
def largest(m,k=1):
  n,l,st,_=cv2.connectedComponentsWithStats(u8(m),8)
  idx=np.argsort(-st[1:,4])[:k]+1; return np.isin(l,idx)
for n in ['LL','LR']:
  c=np.load(f'cls_{n}.npz'); red,black,cream,valid=c['red'],c['black'],c['cream'],c['valid']
  r=cv2.morphologyEx(u8(red),cv2.MORPH_OPEN,disk(2)); r=cv2.morphologyEx(r,cv2.MORPH_CLOSE,disk(3)).astype(bool)
  r=largest(r); A=nd.binary_fill_holes(r)
  # cloud: cream components touching dilated red (outside A), not huge
  cr=cv2.morphologyEx(u8(cream&~A),cv2.MORPH_OPEN,disk(2)).astype(bool)
  near=cv2.dilate(u8(A),disk(18)).astype(bool)
  n_,l,st,_=cv2.connectedComponentsWithStats(u8(cr),8)
  ids=[i for i in range(1,n_) if (near&(l==i)).any() and st[i,4]>3000]
  print(n,'cloud comps',[(i,st[i,4],st[i,:4].tolist()) for i in ids])
  np.savez_compressed(f'm_{n}.npz',A=A,red=r,l=l,ids=np.array(ids))
  vis=np.zeros(A.shape+(3,),np.uint8); vis[A]=(40,40,200); 
  for k,i in enumerate(ids): vis[l==i]=((k*80)%255,200,100)
  vis[black&~A]=(0,0,0)
  cv2.imwrite(f'mv_{n}.jpg',cv2.resize(vis,None,fx=0.3,fy=0.3))
