import cv2,numpy as np
for n in ['LL','LR']:
  p=cv2.imread(f'ph_{n}.png'); valid=~((p[:,:,0]==255)&(p[:,:,1]==0)&(p[:,:,2]==255))
  b=cv2.bilateralFilter(p,9,40,5); h,s,v=cv2.split(cv2.cvtColor(b,cv2.COLOR_BGR2HSV)); h=h.astype(int);s=s.astype(int);v=v.astype(int)
  black=(v<95)&valid
  red=((h<10)|(h>165))&(s>110)&(v>=95)&valid
  cream=(h>=8)&(h<=30)&(s<175)&(v>150)&valid
  yel=(h>=15)&(h<=35)&(s>=175)&(v>120)&valid
  lab=np.zeros(p.shape,np.uint8); lab[:]=(128,128,128)
  lab[yel]=(0,200,230); lab[cream]=(200,230,245); lab[red]=(30,30,200); lab[black]=(0,0,0); lab[~valid]=(255,0,255)
  np.savez_compressed(f'cls_{n}.npz',black=black,red=red,cream=cream,yel=yel,valid=valid)
  cv2.imwrite(f'cls_{n}.jpg',cv2.resize(np.hstack([p,lab]),None,fx=0.33,fy=0.33))
