import cv2,numpy as np
S=4
r=cv2.imread('rend.png')
u=cv2.resize(r,None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC).astype(np.float32)
u=cv2.GaussianBlur(u,(0,0),2)
refs={'black':[(0,0,0),(40,20,15)],'white':[(228,230,217)],'red':[(188,37,30)],'yellow':[(209,193,91)],'wood':[(199,110,52),(173,91,40)]}
names=list(refs); D=[]
for n in names:
  D.append(np.min([np.linalg.norm(u-np.array(c[::-1],np.float32),axis=2) for c in refs[n]],axis=0))
lab=np.argmin(np.array(D),axis=0).astype(np.uint8)
np.save('lab.npy',lab)
col=np.array([(20,20,20),(230,235,240),(30,40,190),(90,195,210),(60,110,200)],np.uint8)
cv2.imwrite('lab.png',cv2.resize(col[lab],None,fx=0.25,fy=0.25,interpolation=cv2.INTER_NEAREST))
print(names,lab.shape)
