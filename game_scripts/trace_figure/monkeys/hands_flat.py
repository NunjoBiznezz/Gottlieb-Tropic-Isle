"""Step 0: palette labels of the sharp rendition -> flatL.npy. python3 hands_flat.py <game folder>"""
import cv2,numpy as np
import sys,os
im=cv2.imread(os.path.join(sys.argv[1],'images','CC monkeys rendition sharp.jpg'))
refs={'wood':['c86a2e','b5551c','d9823f','a64e1e','e08a4a'],'white':['e4e6da','f4f4ee'],'tan':['e8ab8c','f0b898'],'red':['bb281f','d23a2a'],'green':['007a4c','0d6b45'],
 'yellow':['d2c559','dccd5c'],'black':['030303','221d17','3a3028'],'blue':['3fa6d0','2b8ab5']}
names=list(refs)
lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32); h,w=lab.shape[:2]
D=[]
for n in names:
  ds=[]
  for hx in refs[n]:
    c=cv2.cvtColor(np.uint8([[[int(hx[4:6],16),int(hx[2:4],16),int(hx[0:2],16)]]]),cv2.COLOR_BGR2LAB)[0,0].astype(np.float32)
    ds.append(((lab-c)**2).sum(2))
  D.append(np.min(ds,0))
D=np.array(D)
S=np.exp(-D/(2*25.0**2))
S=np.array([cv2.GaussianBlur(x,(0,0),1.2) for x in S])
L=S.argmax(0).astype(np.uint8)
np.save('flatL.npy',L)
col={}
for i,n in enumerate(names):
  m=(L==i)&(S.max(0)>0.5); col[n]=np.median(im[m],0) if m.sum() else (128,128,128)
col['black']=np.array([20,20,20])
vis=np.array([col[n] for n in names],np.uint8)[L]
cv2.imwrite('flat.png',vis); print({n:col[n].astype(int).tolist() for n in names})
