import cv2, numpy as np, json
D=300; X0,Y0=0.0,5.0
c=cv2.imread('comp300.png')
L=cv2.cvtColor(c,cv2.COLOR_BGR2LAB)[...,0]
exp=[(0.92,13.83),(0.95,15.84),(0.94,17.83),(17.28,13.83),(17.13,15.82),(17.26,17.80)]
out=[]
for ex,ey in exp:
    cx,cy=int((ex-X0)*D),int((ey-Y0)*D); r=120
    p=L[cy-r:cy+r,cx-r:cx+r]
    p=cv2.GaussianBlur(p,(5,5),0)
    t,m=cv2.threshold(p,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    n,lab,st,ce=cv2.connectedComponentsWithStats(m)
    k=1+int(np.argmin([np.hypot(*(ce[i]-r)) if st[i,4]>500 else 1e9 for i in range(1,n)]))
    cnt,_=cv2.findContours((lab==k).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    (x,y),(w,h),ang=cv2.fitEllipse(cnt[0])
    a=st[k,4]
    out.append(((cx-r+x)/D+X0,(cy-r+y)/D+Y0,(w+h)/2/D,2*np.sqrt(a/np.pi)/D))
    print('%.3f %.3f ell %.3f area %.3f'%out[-1], 'otsu',t)
json.dump(out,open('holes.json','w'))
