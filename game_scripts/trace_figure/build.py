import cv2,numpy as np
from scipy import ndimage as ndi
L=np.load('cls.npy'); h,w=L.shape
BK,SK,RD,YE,BL,GR,WH=range(7)
a=cv2.imread('dg.png')
lab=cv2.cvtColor(cv2.medianBlur(a,3),cv2.COLOR_BGR2LAB)
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
E=np.zeros((h,w),np.uint8)
cv2.circle(E,(1869,123),978,1,-1)                       # 50 points disc
cv2.circle(E,(0,1250),150,1,-1)                          # white pop
cv2.fillPoly(E,[np.int32([(0,1330),(250,1330),(390,1420),(405,1500),(470,1620),(480,1800),(0,1800)])],1)  # C panel
HAND=np.int32([(1845,1400),(1960,1305),(2010,1270),(2010,1800),(1765,1800),(1765,1640),(1752,1520)])
cv2.fillPoly(E,[HAND],1)
cv2.fillPoly(E,[np.int32([(0,0),(830,0),(780,72),(700,92),(560,118),(450,140),(350,155),(0,175)])],1)  # brown pop                                 # red girl's hand
L=L.copy()
labf=cv2.cvtColor(cv2.GaussianBlur(a,(0,0),2),cv2.COLOR_BGR2LAB).astype(np.float32)
chroma=np.hypot(labf[:,:,1]-128,labf[:,:,2]-128)
HZ=np.zeros((h,w),np.uint8); cv2.rectangle(HZ,(430,60),(1000,720),1,-1)
FACE=np.int32([(p[0]+450,p[1]+100) for p in [(255,105),(340,108),(348,160),(372,200),(402,250),(382,276),(366,292),(372,330),(352,346),(346,372),(320,386),(300,420),(272,462),(200,462),(200,105)]])
FZ=np.zeros((h,w),np.uint8); cv2.fillPoly(FZ,[FACE],1)
HZ[FZ>0]=0
L[(HZ>0)&(L==BL)&(chroma<15)]=BK+100   # hair sheen -> keep as blue-in-hair (marker)
L[(FZ>0)&np.isin(L,[WH,GR])]=SK
TOP=np.zeros((h,w),np.uint8); cv2.fillPoly(TOP,[np.int32([(560,100),(900,100),(900,200),(820,205),(745,212),(700,225),(560,240)])],1)
tsk=(TOP>0)&np.isin(L,[SK,WH])
L[tsk]=BK+100
hairblue=(L==BK+100); L[hairblue]=BL
TOPd=cv2.dilate(TOP,disk(40))>0
hb_dark=hairblue&((labf[:,:,0]<126)|(TOPd&(labf[:,:,0]<140)))
bg=(np.isin(L,[GR,BL,WH,255])&~hairblue)|(E>0)
bgo=cv2.morphologyEx(bg.astype(np.uint8),cv2.MORPH_OPEN,disk(4))
lab_,n=ndi.label(bgo)
border=set(np.unique(np.r_[lab_[0],lab_[-1],lab_[:,0],lab_[:,-1]]))-{0}
outer=np.isin(lab_,list(border))
fig=(~outer)&(E==0)
fig=cv2.morphologyEx(fig.astype(np.uint8),cv2.MORPH_OPEN,disk(3))
l2,n=ndi.label(fig); fig=(l2==l2[1000,700])
fig=ndi.binary_fill_holes(fig)
fo=cv2.morphologyEx(fig.astype(np.uint8),cv2.MORPH_OPEN,disk(9)).astype(bool)
LZ=np.zeros((h,w),bool); LZ[60:720,300:640]=True
fig=np.where(LZ,fo,fig)
l2,n=ndi.label(fig); fig=(l2==l2[1000,700])
fig=cv2.GaussianBlur(fig.astype(np.float32),(0,0),2.0)>0.5
grn=(L==GR)&fig
grn=cv2.morphologyEx(grn.astype(np.uint8),cv2.MORPH_OPEN,disk(2)).astype(bool)
lg,n=ndi.label(grn); sz=ndi.sum(grn,lg,range(1,n+1)); big=np.r_[False,sz>300]
gh=cv2.dilate(big[lg].astype(np.uint8),disk(1)).astype(bool)
fig&=~gh
fig=cv2.GaussianBlur(fig.astype(np.float32),(0,0),1.5)>0.5
np.save('fig.npy',fig)
def clean(m,minarea=40,sig=1.0):
  m=cv2.GaussianBlur(m.astype(np.float32),(0,0),sig)>0.5
  l,n=ndi.label(m); s=ndi.sum(m,l,range(1,n+1)); keep=np.r_[False,s>=minarea]; m=keep[l]
  l,n=ndi.label(~m); s=ndi.sum(~m,l,range(1,n+1)); fillh=np.r_[False,s<minarea]; m=m|fillh[l]
  return m
dark=(lab[:,:,0]<85)
black=(L==BK)|dark|hb_dark
Lc=labf[:,:,0]; loc=cv2.blur(Lc,(31,31))
black|=(FZ>0)&(Lc<loc-30)
black&=fig
key=fig&~cv2.erode(fig.astype(np.uint8),disk(5)).astype(bool)   # outer keyline ~0.017in
black=clean(black|key,30,0.8)
red=clean((L==RD)&fig,40); yel=clean((L==YE)&fig,60); blu=clean(hairblue&~hb_dark&fig,80)
red&=~black; yel&=~black&~red; blu&=~black&~red&~yel
skin=fig&~black&~red&~yel&~blu
skin=clean(skin,60)
ls,n=ndi.label(skin); sz=ndi.sum(skin,ls,range(1,n+1))
HZb=np.zeros((h,w),bool); HZb[60:470,380:760]=True; HZb&=~(FZ>0)
for i in range(n):
  if sz[i]<8000:
    m=ls==i+1
    if (m&HZb).sum()>0.5*sz[i]: skin&=~m; blu|=m
m=skin&(TOP>0); skin&=~m; black|=m&(labf[:,:,0]<125); blu|=m&(labf[:,:,0]>=125)
black=clean(black,30,0.8); blu=blu&~black; blu[480:]=False; blu=clean(blu,150)
T=4  # 0.013in trap under black
out={}
for k,m in [('skin',skin),('yellow',yel),('red',red),('blue',blu)]:
  out[k]=(m|(cv2.dilate(m.astype(np.uint8),disk(T)).astype(bool)&black))&fig
out['black']=black
np.savez_compressed('layers.npz',**out)
pal={'skin':(141,184,230),'yellow':(44,172,226),'red':(30,40,184),'blue':(153,130,47),'black':(20,23,26)}
vis=np.full((h,w,3),200,np.uint8); vis[:]=(170,190,150)
for k in ['skin','yellow','red','blue','black']: vis[out[k]]=pal[k]
cv2.imwrite('layers.png',vis)
cv2.imwrite('layers_small.jpg',cv2.resize(np.hstack([a,vis]),None,fx=0.45,fy=0.45))
