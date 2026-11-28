import cv2,numpy as np
a=cv2.imread('dg.png'); h,w=a.shape[:2]
valid=~((a[:,:,0]==255)&(a[:,:,2]==255)&(a[:,:,1]==0))
b=cv2.bilateralFilter(a,9,25,4)
b=cv2.medianBlur(b,5)
lab=cv2.cvtColor(b,cv2.COLOR_BGR2LAB).astype(np.float32)
refs={'black':['27251b','3a3e38','4f4e46','615d55','2b2920'],
 'skin':['e0bc7e','d2ab71','e8b676','dbae73','d6a565','e6c79a'],
 'red':['c45a4d','a13a2c','b14838','d06450','8f3428'],
 'yellow':['c5a73c','d8bb50','b89a35','e0c860'],
 'blue':['3b778f','5393b7','2f6a80','74b6e0'],
 'green':['136240','46805c','0f5034'],
 'white':['d9d9cc','cfc6ae','aba9a6','918575','eeeadc']}
names=list(refs)
R=[];C=[]
for i,n in enumerate(names):
  for hx in refs[n]:
    rgb=np.uint8([[[int(hx[4:6],16),int(hx[2:4],16),int(hx[0:2],16)]]])
    R.append(cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB)[0,0].astype(np.float32)); C.append(i)
R=np.array(R);C=np.array(C)
wts=np.array([1.0,1.4,1.4],np.float32) # weight L less
d=(((lab.reshape(-1,1,3)-R.reshape(1,-1,3))/wts)**2).sum(2)
L=C[d.argmin(1)].reshape(h,w)
# mode filter
st=np.stack([cv2.blur((L==i).astype(np.float32),(5,5)) for i in range(len(names))])
L=st.argmax(0).astype(np.uint8); L[~valid]=255
np.save('cls.npy',L)
pal={'black':(20,23,26),'skin':(120,175,225),'red':(30,40,184),'yellow':(44,172,226),'blue':(153,130,47),'green':(74,107,31),'white':(240,240,240)}
vis=np.zeros_like(a)
for i,n in enumerate(names): vis[L==i]=pal[n]
vis[L==255]=(255,0,255)
cv2.imwrite('cls.png',vis)
cv2.imwrite('cls_small.jpg',cv2.resize(np.hstack([a,vis]),None,fx=0.45,fy=0.45))
