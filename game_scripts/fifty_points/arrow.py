# arrow from the photo: silhouette (red + its black outline) -> 7-point polygon (tip, barbs, notches, square tail)
import cv2,numpy as np,sys,pickle,json
from scipy import ndimage as ndi
side=sys.argv[1]
K=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
ph=cv2.imread(side+'_ph.png'); seg=np.load(side+'_seg.npz'); red=seg['red']
G=cv2.GaussianBlur(ph[:,:,1],(0,0),1.2)
ad=cv2.adaptiveThreshold(G,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,151,20)>0
geo=pickle.load(open(side+'_geoms.pkl','rb'))['arrow']
c=np.array(geo.centroid.coords[0]).astype(int)
lab,k=ndi.label(cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_CLOSE,K(4))>0)
box=np.zeros_like(red); box[c[1]-150:c[1]+150,c[0]-200:c[0]+200]=1
T=np.zeros_like(red,np.uint8)
for p in (list(geo.geoms) if hasattr(geo,'geoms') else [geo]): cv2.fillPoly(T,[np.round(np.array(p.exterior.coords)).astype(np.int32)],1)
ids=[i for i in np.unique(lab[(T>0)&(lab>0)]) if ((lab==i)&(T>0)).sum()>0.5*(lab==i).sum()]
r=np.isin(lab,ids)
near=cv2.dilate(r.astype(np.uint8),K(40))>0
dk=(G<0.62*cv2.resize(cv2.medianBlur(cv2.resize(ph[:,:,1],None,fx=0.25,fy=0.25),41),(G.shape[1],G.shape[0])))
sil=r|((ad|dk)&near)
sil=cv2.morphologyEx(sil.astype(np.uint8),cv2.MORPH_OPEN,K(2))>0
L0,n0=ndi.label(sil); keep=np.unique(L0[r&(L0>0)]); sil=np.isin(L0,keep[keep>0])
sil=cv2.morphologyEx(sil.astype(np.uint8),cv2.MORPH_CLOSE,K(5))
sil=ndi.binary_fill_holes(sil)
sil=cv2.morphologyEx(sil.astype(np.uint8),cv2.MORPH_OPEN,K(4))>0
L,n=ndi.label(sil); sil=L==1+np.argmax(ndi.sum(sil,L,range(1,n+1)))
cs,_=cv2.findContours(sil.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cnt=max(cs,key=cv2.contourArea)
for eps in np.arange(1,30,0.5):
  P=cv2.approxPolyDP(cnt,eps,True)[:,0,:]
  if len(P)<=7: break
print(side,'eps',eps,'n',len(P)); print(P.tolist())
np.save(side+'_arrow_sil.npy',sil); json.dump(P.tolist(),open(side+'_arrow_poly.json','w'))
vis=ph.copy(); cv2.polylines(vis,[P.reshape(-1,1,2).astype(np.int32)],True,(255,0,0),2)
x,y,w,h=cv2.boundingRect(cnt); cv2.imwrite(side+'_apoly.png',vis[y-30:y+h+30,x-30:x+w+30])
