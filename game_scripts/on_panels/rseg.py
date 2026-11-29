import cv2, numpy as np
from scipy import ndimage as ndi
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
for n,hue in [('P',(85,115)),('G',(45,90))]:
    im=cv2.imread(n+'_rend.png'); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); h,s,v=[hsv[...,i].astype(int) for i in range(3)]
    col=(h>=hue[0])&(h<=hue[1])&(s>80)&(v>60)
    blk=v<70
    np.savez_compressed(n+'_rseg.npz',col=col,blk=blk)
    viz=np.full(im.shape,255,np.uint8); viz[col]=(200,120,40); viz[blk]=0
    cv2.imwrite(n+'_rseg.png',viz)
