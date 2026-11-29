# rendition -> page: affine from the red blobs (3 digits of 200 + arrow), writes rc.png (rendition crop at 300 dpi) and rend.png
import cv2,numpy as np
R=cv2.imread('Playfield Tropic Isle.jpg'); s=R.shape[1]/20.25
X0,Y0,X1,Y1=5.6,33.2,12.2,37.6
rc=R[int((Y0-1)*s):int((Y1+1)*s),int((X0-1)*s):int((X1+1)*s)]
rc=cv2.resize(rc,None,fx=300/s,fy=300/s,interpolation=cv2.INTER_CUBIC); cv2.imwrite('rc.png',rc)
def blobs(img):
  h,sa,v=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
  red=(((h<8)|(h>170))&(sa>120)&(v>110)).astype(np.uint8); red=cv2.morphologyEx(red,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
  n,l,st,c=cv2.connectedComponentsWithStats(red)
  return sorted([c[i] for i in range(1,n) if 5000<st[i,4]<40000 and c[i][1]>0.4*img.shape[0]],key=lambda p:p[0])
ph=cv2.imread('ph.png'); a=np.float32(blobs(ph)); b=np.float32(blobs(rc)); print(len(a),len(b))
A,_=cv2.estimateAffine2D(b,a,method=cv2.LMEDS); np.save('A_rend.npy',A)
cv2.imwrite('rend.png',cv2.warpAffine(rc,A,(ph.shape[1],ph.shape[0]),flags=cv2.INTER_CUBIC))
