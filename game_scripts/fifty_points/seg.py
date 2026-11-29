import cv2,numpy as np,sys
side=sys.argv[1]
ph=cv2.imread(side+'_ph.png')
valid=(np.abs(ph.astype(int)-[255,0,255]).sum(2)>40)
valid=cv2.erode(valid.astype(np.uint8),np.ones((15,15)))>0
hsv=cv2.cvtColor(ph,cv2.COLOR_BGR2HSV); h,s,v=[x.astype(float) for x in cv2.split(hsv)]
G=ph[:,:,1].astype(float)
sm=cv2.resize(ph[:,:,1],None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA)
bg=cv2.resize(cv2.medianBlur(sm,41),(ph.shape[1],ph.shape[0])).astype(float)
red=(((h<10)|(h>165))&(s>110)&(v>90))&valid
dark=(G<0.62*bg)&valid&~red
vis=np.zeros_like(ph); vis[:]=(200,200,200)
vis[dark]=(0,0,0); vis[red]=(0,0,255)
cv2.imwrite(side+'_seg.png',vis)
np.savez_compressed(side+'_seg.npz',red=red,dark=dark)
cv2.imwrite(side+'_sv.jpg',cv2.resize(np.vstack([ph,vis]),None,fx=0.4,fy=0.4))
