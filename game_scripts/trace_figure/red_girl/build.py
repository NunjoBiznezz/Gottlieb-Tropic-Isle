import cv2,numpy as np
from scipy import ndimage as ndi
r=cv2.imread('rend.png'); h,w=r.shape[:2]
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
refs={'white':['e4e6da','f4f4ee'],'skin':['e3ae8e','ba9983'],'red':['bb281f','721914'],'green':['007a4c','2f3f30'],
 'yellow':['d2c559'],'black':['030303','221d17','5d5b4f'],'blue':['3fa6d0','2b6881'],'wood':['bc6336','897b5f']}
names=list(refs);R=[];C=[]
for i,n in enumerate(names):
  for hx in refs[n]:
    R.append(cv2.cvtColor(np.uint8([[[int(hx[4:6],16),int(hx[2:4],16),int(hx[0:2],16)]]]),cv2.COLOR_BGR2LAB)[0,0].astype(np.float32));C.append(i)
R=np.array(R);C=np.array(C)
lab=cv2.cvtColor(cv2.medianBlur(r,3),cv2.COLOR_BGR2LAB).astype(np.float32)
L=np.zeros((h,w),np.uint8)
for y in range(0,h,200):
  blk=lab[y:y+200].reshape(-1,1,3)
  L[y:y+200]=C[((blk-R.reshape(1,-1,3))**2).sum(2).argmin(1)].reshape(-1,w)
st=np.stack([cv2.blur((L==i).astype(np.float32),(3,3)) for i in range(len(names))]); L=st.argmax(0).astype(np.uint8)
I={n:i for i,n in enumerate(names)}
np.save('L.npy',L)
E=np.zeros((h,w),np.uint8)
DX=240
cv2.circle(E,(716,94),969,1,-1)                                        # 50 points disc
cv2.fillPoly(E,[np.int32([(0,1100),(300+DX,1100),(470+DX,1330),(435+DX,1370),(342+DX,1490),(355+DX,1610),(0,1610)])],1)   # dark girl's foot (same cut as her stencil)
cv2.fillPoly(E,[np.int32([(860+DX,2520),(2600,2520),(2600,3600),(860+DX,3600)])],1)   # monkey / water
E[1900:,2040+DX:]=1
cv2.fillPoly(E,[np.int32([(0,2350+235),(60,2350+228),(110,2350+248),(150,2350+283),(166,2350+320),(176,2350+370),(171,2350+420),(152,2350+462),(120,2350+484),(0,2350+484)])],1)  # green monkey's head over her toes                                                              # palm leaves, right edge
# big white panels (ON GREEN POP BUMPERS, D 10 points) + their outlines
wm=(L==I['white']); lw,n=ndi.label(wm); sz=ndi.sum(wm,lw,range(1,n+1))
big=np.r_[False,sz>60000][lw]
wd=(L==I['wood']); lw2,n2=ndi.label(wd); sz2=ndi.sum(wd,lw2,range(1,n2+1)); big|=np.r_[False,sz2>20000][lw2]
big=cv2.morphologyEx(u8(big),cv2.MORPH_OPEN,disk(12)).astype(bool)
E|=u8(cv2.dilate(u8(big),disk(14))>0)
HAIRZ=np.zeros((h,w),bool); HAIRZ[0:1050,1300+DX:2200+DX]=True
seed=np.isin(L,[I['black'],I['skin'],I['red']])|(HAIRZ&(L==I['yellow']))
LEIZ=np.zeros((h,w),bool); LEIZ[560:1520,1560:2110]=True
seed|=LEIZ&np.isin(L,[I['white'],I['blue']])
seed&=(E==0)
so=cv2.morphologyEx(u8(seed),cv2.MORPH_OPEN,disk(5))
seed&=cv2.dilate(so,disk(6)).astype(bool)
l,n=ndi.label(seed); fig=(l==l[1150,1600+DX])
fig=ndi.binary_fill_holes(fig)
fig=ndi.binary_fill_holes(cv2.morphologyEx(u8(fig),cv2.MORPH_CLOSE,disk(9)).astype(bool))&(E==0)
# holes that are background (sand/grass/water between limbs)
bgc=np.isin(L,[I['yellow'],I['green']])&fig&~HAIRZ
lb,n=ndi.label(bgc); sz=ndi.sum(bgc,lb,range(1,n+1)); bigb=np.r_[False,sz>3000][lb]
bw=(L==I['blue'])&fig; lb2,n2=ndi.label(bw); sz2=ndi.sum(bw,lb2,range(1,n2+1)); bigb|=np.r_[False,sz2>40000][lb2]
fig&=~cv2.dilate(u8(bigb),disk(1)).astype(bool)
fig=cv2.GaussianBlur(fig.astype(np.float32),(0,0),1.5)>0.5
l,n=ndi.label(fig); fig=(l==l[1150,1600+DX])
np.save('fig.npy',fig)
vis=np.full((h,w,3),235,np.uint8); vis[fig]=r[fig]
cv2.imwrite('fig_vis.jpg',cv2.resize(vis,None,fx=0.25,fy=0.25))
