import cv2,numpy as np,json
from scipy import ndimage as ndi
exec(open('rfit.py').read().split('res={}')[0])
WA=json.load(open('wordA.json'))
WA['points']=[[1.0,0,0],[0,1.0,0]]
# better init for POINTS: match bbox
x0,y0,x1,y1=RB['points']; yr,xr=np.nonzero(rblack[y0:y1,x0:x1]); X0,Y0,X1,Y1=PB['points']; yp,xp=np.nonzero(dark[Y0:Y1,X0:X1])
sc=(np.percentile(yp,98)-np.percentile(yp,2))/(np.percentile(yr,98)-np.percentile(yr,2))
sx=(np.percentile(xp,99)-np.percentile(xp,1))/(np.percentile(xr,99)-np.percentile(xr,1))
WA['points']=[[sx,0,X0+np.percentile(xp,1)-sx*(x0+np.percentile(xr,1))],[0,sc,Y0+yp.mean()-sc*(y0+yr.mean())]]
letters=[]
for n in ['points','except','when','lit']:
  x0,y0,x1,y1=RB[n]; rm=np.zeros(rc.shape[:2],np.uint8); rm[y0:y1,x0:x1]=rsrc[n][y0:y1,x0:x1]
  rm=cv2.morphologyEx(rm,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
  lab,k=ndi.label(rm); objs=ndi.find_objects(lab)
  comps=[(objs[i][1].start,i+1) for i in range(k) if (lab==i+1).sum()>150]
  comps.sort()
  A=np.array(WA[n],np.float32)
  T=cv2.GaussianBlur(psrc[n].astype(np.float32),(0,0),2)
  for j,(_,li) in enumerate(comps):
    lm=(lab==li).astype(np.float32)
    w=cv2.warpAffine(lm,A,(W,H)); ys,xs=np.nonzero(w>0.5)
    m0=np.zeros((H,W),np.uint8); m0[ys.min()-14:ys.max()+15,xs.min()-14:xs.max()+15]=1
    I=cv2.GaussianBlur(w,(0,0),2)
    try:
      cc,D=cv2.findTransformECC(T,I,np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-6),m0,3)
      Di=cv2.invertAffineTransform(D); M=Di[:,:2]; S_=np.linalg.svd(M)[1]
      if S_.max()>1.15 or S_.min()<0.85 or abs(D[0,2])>25 or abs(D[1,2])>25: raise cv2.error('implausible')
      A2=(np.vstack([Di,[0,0,1]])@np.vstack([A,[0,0,1]]))[:2]
    except cv2.error as e: cc=-1; A2=A; S_=(1,1)
    letters.append(dict(word=n,i=j,label=int(li),A=np.asarray(A2).tolist(),cc=float(cc)))
    print(n,j,'cc %.3f'%cc,np.round(S_,3))
json.dump(letters,open('letters.json','w'))
ph=cv2.imread('ph.png'); vis=ph.copy()
for L in letters:
  n=L['word']; x0,y0,x1,y1=RB[n]; rm=np.zeros(rc.shape[:2],np.uint8); rm[y0:y1,x0:x1]=rsrc[n][y0:y1,x0:x1]
  rm=cv2.morphologyEx(rm,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); lab,k=ndi.label(rm)
  w=cv2.warpAffine((lab==L['label']).astype(np.uint8),np.array(L['A'],np.float32),(W,H))
  cnts,_=cv2.findContours(w,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(vis,cnts,-1,(255,255,0),2)
cv2.imwrite('lview.png',cv2.resize(vis[400:900,840:1700],None,fx=1.1,fy=1.1,interpolation=cv2.INTER_AREA))
