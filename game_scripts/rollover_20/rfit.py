import cv2,numpy as np,json
rc=cv2.imread('rc.png'); d=np.load('seg.npz'); red,green,dark,light=d['red'],d['green'],d['dark'],d['light']
H,W=red.shape
hsv=cv2.cvtColor(rc,cv2.COLOR_BGR2HSV); h,s,v=[x.astype(int) for x in cv2.split(hsv)]
rblack=v<70; rred=((h<10)|(h>165))&(s>120)&(v>90); rgreen=(h>50)&(h<95)&(s>80)&(v>50)
RB={'20':(1270,520,1575,712),'points':(1205,705,1645,805),'except':(1190,812,1630,925),
    '200':(615,925,1220,1200),'when':(1590,935,1980,1050),'lit':(1650,1045,1895,1160)}
PB={'20':(935,262,1225,432),'points':(870,428,1305,522),'except':(860,520,1282,640),
    '200':(276,640,865,890),'when':(1262,645,1665,765),'lit':(1328,752,1590,865)}
rsrc={'20':rblack|rgreen,'points':rblack,'except':rblack,'200':rblack|rred,'when':rblack,'lit':rblack}
psrc={'20':dark|green|light,'points':dark,'except':dark,'200':dark|red|light,'when':dark|light,'lit':dark|light}
res={}
for n in RB:
  x0,y0,x1,y1=RB[n]; rm=np.zeros(rc.shape[:2],np.float32); rm[y0:y1,x0:x1]=rsrc[n][y0:y1,x0:x1]
  X0,Y0,X1,Y1=PB[n]; pm=np.zeros((H,W),np.float32); pm[Y0:Y1,X0:X1]=psrc[n][Y0:Y1,X0:X1]
  yr,xr=np.nonzero(rm); yp,xp=np.nonzero(pm)
  # init: match bbox (scale from widths)
  sx=(np.percentile(xp,99)-np.percentile(xp,1))/(np.percentile(xr,99)-np.percentile(xr,1))
  sy=(np.percentile(yp,99)-np.percentile(yp,1))/(np.percentile(yr,99)-np.percentile(yr,1))
  sc=(sx+sy)/2
  A=np.array([[sc,0,xp.mean()-sc*xr.mean()],[0,sc,yp.mean()-sc*yr.mean()]],np.float32)
  T=cv2.GaussianBlur(pm,(0,0),3); I=cv2.GaussianBlur(cv2.warpAffine(rm,A,(W,H)),(0,0),3)
  m0=np.zeros((H,W),np.uint8); m0[max(0,Y0-40):Y1+40,max(0,X0-40):X1+40]=1
  best=None
  for mode in [cv2.MOTION_AFFINE]:
    try:
      cc,D=cv2.findTransformECC(T,I,np.eye(2,3,dtype=np.float32),mode,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6),m0,5)
      Di=cv2.invertAffineTransform(D); A2=(np.vstack([Di,[0,0,1]])@np.vstack([A,[0,0,1]]))[:2].astype(np.float32)
    except cv2.error as e: print(n,'ecc fail',e); A2=A; cc=0
  M=A2[:,:2]; U,S_,Vt=np.linalg.svd(M)
  print(n,'cc %.3f'%cc,'scales',np.round(S_,3),'rot %.2f'%np.degrees(np.arctan2(M[1,0],M[0,0])),'init sc %.3f sx %.3f sy %.3f'%(sc,sx,sy))
  res[n]=A2.tolist()
json.dump(res,open('wordA.json','w'))
