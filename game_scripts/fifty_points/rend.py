import cv2,numpy as np,sys,json,pickle
from shapely.geometry import Polygon
side=sys.argv[1]; root=sys.argv[2] if len(sys.argv)>2 else '..'
info=json.load(open(side+'_info.json')); X0,Y0=info['X0'],info['Y0']
R=cv2.imread(root+'/Playfield Tropic Isle.jpg'); s=R.shape[1]/20.25
ph=cv2.imread(side+'_ph.png'); H,W=ph.shape[:2]
A0=np.array([[300/s,0,-X0*300],[0,300/s,-Y0*300]],np.float32)
rw=cv2.warpAffine(R,A0,(W,H),flags=cv2.INTER_CUBIC)
def artmask(img,photo=False):
  hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); h,s_,v=[x.astype(int) for x in cv2.split(hsv)]
  red=((h<10)|(h>165))&(s_>110)&(v>80)
  return red
# target: photo glyph silhouettes from build geoms
G=pickle.load(open(side+'_geoms.pkl','rb'))
def raster(g):
  m=np.zeros((H,W),np.uint8)
  gs=list(g.geoms) if hasattr(g,'geoms') else [g]
  for p in gs:
    cv2.fillPoly(m,[np.round(np.array(p.exterior.coords)).astype(np.int32)],1)
    for i in p.interiors: cv2.fillPoly(m,[np.round(np.array(i.coords)).astype(np.int32)],0)
  return m>0
tgt=raster(G['5'])|raster(G['0'])|raster(G['arrow'])|raster(G['POINTS'])
hsv=cv2.cvtColor(rw,cv2.COLOR_BGR2HSV); h,s_,v=[x.astype(int) for x in cv2.split(hsv)]
rred=((h<10)|(h>165))&(s_>110)&(v>80); rblk=v<70
src=(rred|rblk)
# only the art area (not the keylines): restrict to a band around the target
near=cv2.dilate(tgt.astype(np.uint8),np.ones((61,61)))>0
src=src&near
f=lambda m:cv2.GaussianBlur(m.astype(np.float32),(0,0),6)
warp=np.eye(2,3,dtype=np.float32)
cc,warp=cv2.findTransformECC(f(tgt),f(src),warp,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6),None,5)
print(side,'ecc',cc,warp.round(3).tolist())
# src->tgt: warp maps tgt coords to src coords (ECC convention); compose
M=np.vstack([A0,[0,0,1]]); Wm=np.vstack([warp,[0,0,1]])
A=np.linalg.inv(Wm)@M
rc=cv2.warpAffine(R,A[:2].astype(np.float32),(W,H),flags=cv2.INTER_CUBIC)
cv2.imwrite(side+'_rc.png',rc); np.save(side+'_rendA.npy',A[:2])
cv2.imwrite(side+'_rc_ov.jpg',cv2.resize(cv2.addWeighted(ph,0.5,rc,0.5,0),None,fx=0.5,fy=0.5))
