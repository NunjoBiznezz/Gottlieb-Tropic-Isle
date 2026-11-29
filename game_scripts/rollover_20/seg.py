import cv2,numpy as np
ph=cv2.imread('ph.png'); H,W=ph.shape[:2]
valid=(np.abs(ph.astype(int)-[255,0,255]).sum(2)>40)
hsv=cv2.cvtColor(ph,cv2.COLOR_BGR2HSV); h,s,v=[x.astype(float) for x in cv2.split(hsv)]
g=cv2.cvtColor(ph,cv2.COLOR_BGR2GRAY).astype(float)
bg=cv2.medianBlur(g.astype(np.uint8),81).astype(float)
red=(((h<9)|(h>168))&(s>110)&(v>90))&valid
green=((h>40)&(h<95)&(s>50)&(v>60))&valid
dark=((g<0.55*bg)|(g<45))&valid&~red
light=(g>1.22*bg)&valid
vis=np.zeros_like(ph); vis[:]=(200,200,200)
vis[dark]=(0,0,0); vis[red]=(0,0,255); vis[green]=(0,160,0); vis[light&~dark]=(0,230,255)
cv2.imwrite('seg.png',vis)
np.savez_compressed('seg.npz',red=red,green=green,dark=dark,light=light)
