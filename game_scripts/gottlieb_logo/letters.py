# Lettering masks (4x raster, page = rend.png coords) from the segmented rendition
import numpy as np,cv2,json
from geom import *
S=4; lab=np.load('lab.npy'); H,W=lab.shape
blk=(lab==0).astype(np.uint8); red=(lab==2).astype(np.uint8); wht=(lab==1).astype(np.uint8)
def rast(poly,dil=0):
  m=np.zeros((H,W),np.uint8)
  for g in getattr(poly,'geoms',[poly]):
    cv2.fillPoly(m,[np.round(np.array(g.exterior.coords)*S).astype(np.int32)],1)
    for i in g.interiors: cv2.fillPoly(m,[np.round(np.array(i.coords)*S).astype(np.int32)],0)
  if dil: m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*dil+1,2*dil+1)))
  return m
fr=rast(frame(),5*S)
R=regions(); wband=rast(R['white'].buffer(-WD))
n,cc=cv2.connectedComponents(blk&(1-fr))
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
parts={}
ids_script=set(np.unique(cc[(wband>0)&(cc>0)]))
script=np.isin(cc,list(ids_script)).astype(np.uint8)
# win back letter pixels removed with the frame mask (letters crossing the dividers)
# pieces of letters cut off by the divider lines (e.g. the G's tail below the lower divider)
near=cv2.dilate(script,disk(10*S))
for i in set(np.unique(cc[(near>0)&(cc>0)]))-ids_script:
  if (cc==i).sum()>20*S*S: ids_script.add(i)
script=np.isin(cc,list(ids_script)).astype(np.uint8)
divs=np.zeros_like(blk)
for a,b in [(PL,TR),(BL,PR)]: cv2.line(divs,tuple(np.int32(a*S)),tuple(np.int32(b*S)),1,int(24*S))
script=(cv2.dilate(script,disk(8*S))&blk&divs)|script
# other text by area
other=((cc>0)&~np.isin(cc,list(ids_script))).astype(np.uint8)
rt=rast(R['red top'].buffer(-2)); rb=rast(R['red bottom'].buffer(-2))
below=np.zeros_like(other); below[int(565*S):int(700*S),int(250*S):int(1100*S)]=1
def pick(zone,minarea=40*S*S):
  m=np.zeros_like(other); k,c2,st,_=cv2.connectedComponentsWithStats(other)
  for i in range(1,k):
    if st[i,4]<minarea: continue
    comp=(c2==i)
    if (comp&(zone>0)).sum()>0.8*comp.sum(): m|=comp.astype(np.uint8)
  return m
small=pick(rb); small[:,:int(600*S)]=0
ys,_=np.nonzero(small); 
k,c3,st,cen=cv2.connectedComponentsWithStats(small)
mfrs=np.isin(c3,[i for i in range(1,k) if cen[i,1]<455*S]).astype(np.uint8)
chic=small&(1-mfrs)
parts['a product of']=pick(rt); parts['mfrs']=mfrs; parts['chicago']=chic; parts['tropic isle']=pick(below)
# border width: red/white boundary distance from script black, inside the white band
dt=cv2.distanceTransform(1-script,cv2.DIST_L2,5)
edge=(red>0)&(cv2.dilate(wht,disk(3*S))>0)&(wband>0)&(dt<12*S)
print('script border width (in):',np.median(dt[edge])/S/300, np.percentile(dt[edge],[25,75])/S/300)
np.savez_compressed('letters.npz',script=script,**{k.replace(' ','_'):v for k,v in parts.items()})
viz=np.zeros((H,W,3),np.uint8)+255
viz[script>0]=(0,0,0); viz[edge]=(0,0,255)
for k,c in zip(parts,[(255,0,0),(0,160,0),(0,120,255),(160,0,160)]): viz[parts[k]>0]=c
cv2.imwrite('letters.png',cv2.resize(viz,None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA))
