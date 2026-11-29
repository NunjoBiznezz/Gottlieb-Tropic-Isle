import cv2,numpy as np,json
from scipy import ndimage as ndi
def disk(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
u8=lambda m:m.astype(np.uint8)
dil=lambda m,k:cv2.dilate(u8(m),disk(k)).astype(bool)
ero=lambda m,k:cv2.erode(u8(m),disk(k)).astype(bool)
names=json.load(open('names.json')); I={n:i for i,n in enumerate(names)}
L=np.load('RL.npy'); h,w=L.shape
def comps(m,thr,big=True):
  l,n=ndi.label(m); s=ndi.sum(m,l,range(1,n+1)); return np.r_[False,(s>=thr) if big else (s<thr)][l]
is_=lambda k:L==I[k]
yy,xx=np.mgrid[0:h,0:w]
cut=np.zeros((h,w),np.uint8); cv2.fillPoly(cut,[np.int32([(893,40),(890,150),(905,200),(915,240),(940,262),(1100,262),(1100,40)])],1); LEG=cut.astype(bool)
bg=is_('blue')|is_('wood')|comps(is_('white'),4000)|comps(is_('yellow'),40000)|(comps(is_('skin'),60000)&~(~LEG&(xx>600)&(xx<1000)&(yy<360)))
# arc centre lines
cL=np.polyfit(*np.load('PLc.npy').T,5); cR=np.polyfit(*np.load('PRc.npy').T,5)
xs=np.arange(1300,1600,0.25); d=np.polyval(cL,xs)-np.polyval(cR,xs); i=np.argmin(abs(d)); VX=xs[i]; VY=np.polyval(cL,VX)
print('V',VX,VY)
def curve_dist(c,x0,x1):
  X=np.arange(x0,x1,0.5); P=np.c_[X,np.polyval(c,X)]
  img=np.zeros((h*2,w*2),np.uint8); cv2.polylines(img,[np.int32(np.round(P*2))],False,1,1)
  dd=ndi.distance_transform_edt(img==0)/2
  return cv2.resize(dd.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)
dL=curve_dist(cL,150,VX+40); dR=curve_dist(cR,VX-40,2700)
np.savez('arcs.npz',dL=dL,dR=dR,VX=VX,VY=VY,cL=cL,cR=cR)
band=((dL<26)&(xx<=VX+1))|((dR<26)&(xx>=VX-1))
cand=~bg
polys={'green':(60,60,1620,1150),'red':(1440,60,2905,1320)}
seeds={'green':(700,620),'red':(2000,650)}
own={'green':['green','yellow','skin','red','white','black'],'red':['red','yellow','skin','white','black']}
FIG={}
for n,(x0,y0,x1,y1) in polys.items():
  P=np.zeros((h,w),bool); P[y0:y1,x0:x1]=True
  c=cand&P
  if n=='green': c&=~LEG
  other='red' if n=='green' else 'green'
  c&=~comps(is_(other),400)    # other monkey's body colour (tails)
  if n=='green': c&=~(is_('red')&(xx>1380))
  # in the arc band keep only the feet colours
  c&=~(band&~(is_('skin')|is_('yellow')|(is_('green') if n=='green' else False)))
  c&=~(band&is_('yellow')&~dil(is_('skin'),12))
  l,nl=ndi.label(c); sx,sy=seeds[n]; z=l==l[sy,sx]
  sl_=ndi.sum(c,l,range(1,nl+1)); bl_=ndi.sum(is_('black')&c,l,range(1,nl+1))
  for _ in range(2):   # parts split off from the body by a gap (e.g. a hand on the coconut)
    near=np.unique(l[dil(z,8)&~z]); 
    for v in near:
      if v and 1500<sl_[v-1]<30000 and bl_[v-1]/sl_[v-1]<0.6: z|=l==v
  if n=='red':   # tail end hidden behind the green tail loop
    for v in np.unique(l[dil(z,45)&~z&is_('red')]):
      if v and sl_[v-1]>800 and bl_[v-1]/sl_[v-1]<0.7: z|=l==v
  if n=='green': z&=~(is_('black')&(xx>1470)&(xx<1540)&(yy>1105)&(yy<1160))   # red tail's outline stubs
  z=cv2.morphologyEx(u8(z),cv2.MORPH_CLOSE,disk(2)).astype(bool)
  # cut long thin lines leaving the figure (shoreline, leg outline)
  op=cv2.morphologyEx(u8(z),cv2.MORPH_OPEN,disk(6)).astype(bool)
  pr=z&~op; lp,npr=ndi.label(pr)
  for i,sl in enumerate(ndi.find_objects(lp)):
    hh=sl[0].stop-sl[0].start; ww=sl[1].stop-sl[1].start
    pm=lp==i+1
    if max(hh,ww)>45 and is_('black')[pm].mean()>0.85: z&=~pm
  l2,n2=ndi.label(z); main=l2==l2[sy,sx]; nearm=dil(main,50)
  s2=ndi.sum(z,l2,range(1,n2+1))
  for v in range(1,n2+1):
    if v!=l2[sy,sx] and s2[v-1]>300 and (nearm&(l2==v)).any(): main|=l2==v
  z=main
  z=ndi.binary_fill_holes(z)
  # loose black marks belonging to the monkey (speed lines, motion marks, drops)
  bk=is_('black')&P&~z&~band; lb,nbk=ndi.label(bk); near=dil(z,90); MK=np.zeros((h,w),bool)
  for i,sl in enumerate(ndi.find_objects(lb)):
    hh=sl[0].stop-sl[0].start; ww=sl[1].stop-sl[1].start; m=lb[sl]==i+1
    if max(hh,ww)<230 and m.sum()>=40 and near[sl][m].mean()>0.9 and sl[0].start>y0 and sl[1].start>x0 and sl[0].stop<y1 and sl[1].stop<x1: MK[sl]|=m
  for (a,b,c_,d) in [(2220,260,2470,345)]: 
    lm,_=ndi.label(MK); bad=np.unique(lm[b:d,a:c_]); MK&=~np.isin(lm,bad[bad>0])
  FIG[n+'_marks']=MK
  FIG[n]=z
  print(n,z.sum())
np.savez_compressed('mfig.npz',**FIG)
v=cv2.imread('rendL.png'); o=v.copy()
o[FIG['green']]=(0,255,0); o[FIG['red']]=(0,0,255); o[FIG['green_marks']|FIG['red_marks']]=(255,0,255)
cv2.imwrite('mfig.jpg',cv2.resize(cv2.addWeighted(v,0.5,o,0.5,0),None,fx=0.35,fy=0.35))
