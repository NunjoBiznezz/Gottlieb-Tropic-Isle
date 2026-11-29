import cv2, numpy as np
from scipy import ndimage as ndi
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
for n in 'PG':
    im=cv2.imread(n+'_reg.png'); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    h,s,v=[hsv[...,i].astype(int) for i in range(3)]
    cream=(s<158)&(v>140)&(h>=8)&(h<=40)
    c=cv2.morphologyEx(cream.astype(np.uint8),cv2.MORPH_OPEN,E(2))
    lab,nl=ndi.label(c); sz=ndi.sum(c,lab,range(1,nl+1)); k=np.argmax(sz)+1
    reg=lab==k
    reg=ndi.binary_fill_holes(cv2.morphologyEx(reg.astype(np.uint8),cv2.MORPH_CLOSE,E(12)))
    np.save(n+'_inner.npy',reg)
    o=im.copy(); o[reg]=(o[reg]*0.5+np.array([255,0,255])*0.5).astype(np.uint8)
    cv2.imwrite(n+'_inner.jpg',cv2.resize(o,None,fx=0.4,fy=0.4))
