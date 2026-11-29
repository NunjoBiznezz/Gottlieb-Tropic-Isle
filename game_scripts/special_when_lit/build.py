import cv2,numpy as np,json
from scipy import ndimage as nd
S=4                      # work at 4x (1200 px/in)
W_OUT=0.025*300          # outer / red keyline width (units)
W_LET=0.020*300          # SPECIAL letter border
UNDER=0.013*300          # colour runs under black
def disk(r): r=max(1,int(round(r))); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
u8=lambda m:m.astype(np.uint8)
def up(m,sig=2.0):
  f=cv2.GaussianBlur(m.astype(np.float32),(0,0),sig)
  return cv2.resize(f,None,fx=S,fy=S,interpolation=cv2.INTER_LINEAR)>0.5
def ero(m,d): return cv2.erode(u8(m),disk(d*S)).astype(bool) if d>0 else m
def dil(m,d): return cv2.dilate(u8(m),disk(d*S)).astype(bool)
def smooth(m,r): m=cv2.morphologyEx(u8(m),cv2.MORPH_OPEN,disk(r)); return cv2.morphologyEx(m,cv2.MORPH_CLOSE,disk(r)).astype(bool)
PICK={'LL':[(230,1500),(450,1450)],'LR':[(700,1400)]}
SCREW={'LL':[(223.6,366.6),(225.3,464.1)],'LR':[(918.6,366.0),(907.2,456.0)]}
info=json.load(open('info.json'))
for n in ['LL','LR']:
  c=np.load(f'cls_{n}.npz'); m=np.load(f'm_{n}.npz'); A,red,l=m['A'],m['red'],m['l']
  cream,black=c['cream'],c['black']
  C=np.isin(l,[l[y,x] for x,y in PICK[n]])
  C=nd.binary_fill_holes(smooth(C,4))&~A
  # holes inside the red: insert + lettering
  hl=A&~red; k,lab,st,cen=cv2.connectedComponentsWithStats(u8(hl),8)
  big=np.argmax(st[1:,4])+1
  ins=nd.binary_fill_holes(lab==big)
  ys,xs=np.where(ins); cx,cy=xs.mean(),ys.mean(); r=np.sqrt(ins.sum()/np.pi)
  # refine circle with edge fit
  cnt,_=cv2.findContours(u8(ins),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); P=cnt[0][:,0].astype(float)
  Am=np.c_[2*P,np.ones(len(P))]; sol=np.linalg.lstsq(Am,(P**2).sum(1),rcond=None)[0]
  cx,cy=sol[0],sol[1]; r=np.sqrt(sol[2]+cx*cx+cy*cy)
  print(n,'insert centre',round(cx,1),round(cy,1),'dia in',round(2*r/300,3))
  top=cy+r+15
  spec0=np.zeros_like(A); wl=np.zeros_like(A)
  for i in range(1,k):
    if i==big or st[i,4]<150 or cen[i][1]<top: continue
    comp=lab==i
    if (comp&cream).sum()>0.15*st[i,4]: spec0|=comp
    else: wl|=comp
  ys_,xs_=np.where(spec0); band=np.zeros_like(A); band[ys_.min()-25:ys_.max()+25,:]=True
  crb=cream&band&~C
  # letters that reach the splash edge (LR "L"): add them to the splash
  cl_=nd.binary_fill_holes(cv2.morphologyEx(u8(A),cv2.MORPH_CLOSE,disk(30)).astype(bool))
  A=A|(cl_&cv2.dilate(u8(crb&cl_),disk(10)).astype(bool)&band)
  A=nd.binary_fill_holes(A)
  yy,xx=np.mgrid[:A.shape[0],:A.shape[1]]
  F=crb&A&((xx-cx)**2+(yy-cy)**2>(r+20)**2)
  F=cv2.morphologyEx(u8(F),cv2.MORPH_OPEN,disk(2)); F=cv2.morphologyEx(F,cv2.MORPH_CLOSE,disk(2)).astype(bool)
  k2,l2,st2,_=cv2.connectedComponentsWithStats(u8(F),8); F=np.isin(l2,[i for i in range(1,k2) if st2[i,4]>200])
  wl=smooth(wl,2)
  Au=up(A); Cu=up(C); Fu=up(F,1.2); wl_u=up(wl,1.2)
  Rs=dil(Au,W_OUT); E=nd.binary_fill_holes(smooth(Rs|dil(Cu,W_OUT),2*S))
  ringE=E&~ero(E,W_OUT); ringR=Rs&~ero(Rs,W_OUT)
  L={}
  L['black|outline']=(ringE|ringR)
  L['black|SPECIAL']=dil(Fu,W_LET)&~Fu
  L['black|WHEN LIT']=wl_u
  L['red|splash and arrow']=ero(Rs,W_OUT-UNDER)&~dil(Fu,W_LET-UNDER)
  L['white|cloud']=ero(E,W_OUT-UNDER)&~ero(Rs,UNDER)
  L['white|SPECIAL']=dil(Fu,UNDER)
  holes={'insert':(cx,cy,r),'screws':SCREW[n]}
  np.savez_compressed(f'L_{n}.npz',**{k:v for k,v in L.items()})
  json.dump({'insert':[cx,cy,r],'screws':SCREW[n],'X0':info[n]['X0'],'Y0':info[n]['Y0']},open(f'holes_{n}.json','w'))
  vis=np.full(E.shape+(3,),(180,200,210),np.uint8)
  vis[L['white|cloud']|L['white|SPECIAL']]=(224,235,242); vis[L['red|splash and arrow']]=(30,40,184)
  for kk in ['black|outline','black|SPECIAL','black|WHEN LIT']: vis[L[kk]]=(20,23,26)
  cv2.circle(vis,(int(cx*S),int(cy*S)),int(r*S),(255,120,0),6)
  cv2.imwrite(f'b_{n}.jpg',cv2.resize(vis,None,fx=0.1,fy=0.1,interpolation=cv2.INTER_AREA))
