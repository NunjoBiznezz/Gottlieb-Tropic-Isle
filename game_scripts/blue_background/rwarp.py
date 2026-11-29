import cv2, numpy as np, json
H=np.array(json.load(open('rH.json'))); Hi=np.linalg.inv(H)
src=np.load('rsrc.npy'); dst=np.load('rdst.npy')
d=cv2.perspectiveTransform(src.reshape(-1,1,2),H).reshape(-1,2)-dst
# robust: drop outlier residuals
keep=np.linalg.norm(d,axis=1)<4; dst=dst[keep]; d=d[keep]
X0,Y0,D=0.0,5.0,300
W,Hh=5580,5400
# coarse grid in board px
gx,gy=np.meshgrid(np.arange(-20,1880+40,20),np.arange(480,2320+40,20))
sig=120.
def field(px,py):
    w=np.exp(-((px[...,None]-dst[:,0])**2+(py[...,None]-dst[:,1])**2)/(2*sig**2))
    ws=w.sum(-1)+1e-3
    return (w*d[:,0]).sum(-1)/ws*(ws/(ws+0.5)), (w*d[:,1]).sum(-1)/ws*(ws/(ws+0.5))
fx,fy=field(gx.astype(float),gy.astype(float))
# full-res maps: canvas pixel -> board px
cx,cy=np.meshgrid(np.arange(W),np.arange(Hh))
bx=cx/3.0+X0*100; by=cy/3.0+Y0*100
# interpolate field
FX=cv2.resize(fx.astype(np.float32),None,fx=60,fy=60,interpolation=cv2.INTER_LINEAR)
FY=cv2.resize(fy.astype(np.float32),None,fx=60,fy=60,interpolation=cv2.INTER_LINEAR)
ix=((bx-(-20))*3).astype(int).clip(0,FX.shape[1]-1); iy=((by-480)*3).astype(int).clip(0,FX.shape[0]-1)
qx=bx+FX[iy,ix]; qy=by+FY[iy,ix]
den=Hi[2,0]*qx+Hi[2,1]*qy+Hi[2,2]
mx=((Hi[0,0]*qx+Hi[0,1]*qy+Hi[0,2])/den).astype(np.float32)
my=((Hi[1,0]*qx+Hi[1,1]*qy+Hi[1,2])/den).astype(np.float32)
r=cv2.imread('/mnt/user-data/uploads/Gottlieb-Tropic-Isle/Playfield Tropic Isle.jpg')
rw=cv2.remap(r,mx,my,cv2.INTER_CUBIC,borderValue=(255,255,255))
cv2.imwrite('rend300.png',rw)
c=cv2.imread('comp300.png')
bl=cv2.addWeighted(c,0.5,rw,0.5,0)
cv2.imwrite('blend_small.jpg',cv2.resize(bl,(930,900),interpolation=cv2.INTER_AREA))
for i,(x,y) in enumerate([(600,2500),(3000,1200),(5000,3200),(2000,4300),(300,1500)]):
    cv2.imwrite(f'bz{i}.jpg',np.hstack([c[y:y+500,x:x+500],rw[y:y+500,x:x+500],bl[y:y+500,x:x+500]]))
