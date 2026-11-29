# yellow band below each sling: straight edges fitted to the yellow on playfield-rectified.png (100 dpi)
import cv2,numpy as np,json,sys
root=sys.argv[1] if len(sys.argv)>1 else '..'
b=cv2.imread(root+'/playfield-rectified.png')
hsv=cv2.cvtColor(cv2.GaussianBlur(b,(5,5),0),cv2.COLOR_BGR2HSV); h,s_,v=[x.astype(int) for x in cv2.split(hsv)]
yel=(h>=19)&(h<=34)&(s_>110)&(v>170)
def ransac_line(P,it=2000,tol=1.5,seed=1):
  rng=np.random.default_rng(seed); best=None
  for _ in range(it):
    a,b=P[rng.choice(len(P),2,replace=False)]
    d=b-a; n=np.array([-d[1],d[0]]); nn=np.linalg.norm(n)
    if nn<1e-6: continue
    n/=nn; r=np.abs((P-a)@n); k=(r<tol).sum()
    if best is None or k>best[0]: best=(k,r<tol)
  Q=P[best[1]]; c=Q.mean(0); u,s,vt=np.linalg.svd(Q-c); d=vt[0]
  res=np.abs((Q-c)@vt[1])
  return c,d,len(Q),len(P),np.sqrt((res**2).mean())
def edge_pts(x0,y0,x1,y1,dirn,lo=None,hi=None):
  """boundary pixels of the yellow mask in box; dirn = side where yellow is: 'down','up','left','right'"""
  m=yel[y0:y1,x0:x1].astype(np.int8); P=[]
  if dirn in('down','up'):
    for x in range(m.shape[1]):
      col=m[:,x]; d=np.diff(col)
      ys=np.where(d==(1 if dirn=='down' else -1))[0]
      for y in ys:
        a=col[max(0,y-6):y+1]; b=col[y+1:y+8]
        if (a==(0 if dirn=='down' else 1)).all() and (b==(1 if dirn=='down' else 0)).all(): P.append((x0+x+0.5,y0+y+1))
  else:
    for y in range(m.shape[0]):
      row=m[y]; d=np.diff(row)
      xs=np.where(d==(1 if dirn=='right' else -1))[0]
      for x in xs:
        a=row[max(0,x-6):x+1]; b=row[x+1:x+8]
        if (a==(0 if dirn=='right' else 1)).all() and (b==(1 if dirn=='right' else 0)).all(): P.append((x0+x+1,y0+y+0.5))
  return np.array(P,float)
BOX={
 'LL':{'water':(15,3080,165,3190,'down'),'bottom':(20,3260,600,3640,'up'),'brown':(560,3390,650,3590,'left')},
 'LR':{'water':(1660,3080,1800,3190,'down'),'bottom':(1110,3250,1800,3700,'up'),'brown':(1090,3330,1250,3640,'right'),'side':(1760,3120,1850,3270,'left')},
}
out={}
# LL brown edge: fitted to the brown itself (the yellow beside it is worn white near the tip)
brn=(h<=14)&(v<165)
P=[]
for y in range(3440,3616):
  row=brn[y,560:700]
  for x in range(len(row)-5):
    if row[x:x+5].all(): P.append((560+x,y+0.5)); break
P=np.array(P,float)
_c,_d,_k,_n,_r=ransac_line(P,tol=1.5)
print('LL brown (from brown) inliers %d/%d rms %.2fpx angle %.2f'%(_k,_n,_r,np.degrees(np.arctan2(_d[1],_d[0]))))
BROWN_LL=[(_c/100).tolist(),_d.tolist()]
for side,bx in BOX.items():
  out[side]={}
  for nm,(x0,y0,x1,y1,dr) in bx.items():
    P=edge_pts(x0,y0,x1,y1,dr)
    c,d,k,n,rms=ransac_line(P,tol=2.0)
    print(side,nm,'inliers %d/%d rms %.2fpx'%(k,n,rms),'angle %.2f'%np.degrees(np.arctan2(d[1],d[0])))
    out[side][nm]=[(c/100).tolist(),d.tolist()]   # point in board inches, direction
out['LL']['brown_true']=BROWN_LL
out['LL']['tip_x']=6.485   # short vertical edge at the bottom-right tip (dark line centre, measured on the board photo)
json.dump(out,open('band_lines.json','w'),indent=1)
