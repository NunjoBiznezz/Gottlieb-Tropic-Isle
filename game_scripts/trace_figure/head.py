import cv2,numpy as np
from scipy import ndimage as ndi
r=cv2.imread('rend.png'); h,w=r.shape[:2]
lab=cv2.cvtColor(cv2.medianBlur(r,3),cv2.COLOR_BGR2LAB).astype(np.float32)
refs={'blue':['3fa6d0','2b6881'],'black':['030303','282828'],'skin':['e3ae8e'],'yellow':['d0c558'],
      'wood':['b56630','60442b'],'red':['ba261f'],'white':['dfe5d9']}
names=list(refs);R=[];C=[]
for i,n in enumerate(names):
  for hx in refs[n]:
    R.append(cv2.cvtColor(np.uint8([[[int(hx[4:6],16),int(hx[2:4],16),int(hx[0:2],16)]]]),cv2.COLOR_BGR2LAB)[0,0].astype(np.float32));C.append(i)
R=np.array(R);C=np.array(C)
d=((lab.reshape(-1,1,3)-R.reshape(1,-1,3))**2).sum(2); L=C[d.argmin(1)].reshape(h,w)
st=np.stack([cv2.blur((L==i).astype(np.float32),(3,3)) for i in range(len(names))]); L=st.argmax(0)
I={n:i for i,n in enumerate(names)}
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
# head zone
Z=np.zeros((h,w),np.uint8)
cv2.fillPoly(Z,[np.int32([(380,60),(1050,60),(1050,465),(560,465),(560,620),(380,620)])],1)
cv2.rectangle(Z,(400,420),(515,640),0,-1)
E=np.zeros((h,w),np.uint8)
cv2.circle(E,(1869,123),978,1,-1)
cv2.fillPoly(E,[np.int32([(300,0),(560,0),(556,128),(530,146),(500,147),(470,160),(300,160)])],1)  # brown pop rim
cv2.fillPoly(E,[np.int32([(0,0),(830,0),(780,72),(700,92),(560,118),(450,140),(350,155),(0,175)])],1)
fg=np.isin(L,[I['black'],I['skin'],I['yellow'],I['red']])&(E==0)
l0,n0=ndi.label(fg); fg=ndi.binary_fill_holes(l0==l0[330,820])
fo=cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_OPEN,disk(6))
fg=fg&cv2.dilate(fo,disk(7)).astype(bool)
# sea white wave lines are not part of her: keep the component holding her face
l,n=ndi.label(fg); fg=(l==l[330,820])
fg=ndi.binary_fill_holes(fg)
fg=cv2.GaussianBlur(fg.astype(np.float32),(0,0),1.5)>0.5
out={}
WB=np.zeros((h,w),bool); WB[250:470,700:960]=True
for k in ['black','skin','yellow','red','white','blue']:
  m=(L==I[k])&fg
  if k=='white': m&=WB
  m=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)>0.5
  out[k]=m
out['skin']|=fg&~(out['black']|out['yellow']|out['red']|out['white']|out['blue'])  # stray (wood specks etc)
np.savez_compressed('head_layers.npz',Z=Z.astype(bool),fg=fg,**out)
