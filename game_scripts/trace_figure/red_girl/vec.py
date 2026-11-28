import cv2,numpy as np,json
Z=np.load('layers.npz'); fig=np.load('fig.npy')
pal=json.load(open('/dev/stdin'))['colors']
ys,xs=np.where(fig)
PX,PY=(11.283-6.8)*300,(20.3730-18)*300   # 50-pts post 3 screw
m=30
x0=int(min(xs.min(),PX-60)-m); y0=int(min(ys.min(),PY-60)-m)
x1=int(max(xs.max(),PX+60)+m); y1=int(max(ys.max(),PY+60)+m)
x0=max(0,(x0//3)*3); y0=max(0,(y0//3)*3)   # keep origin on 0.01in
W=x1-x0; H=y1-y0
def smooth_path(cnt):
  c=cnt.reshape(-1,2).astype(float)
  ap=cv2.approxPolyDP(cnt,1.1,True).reshape(-1,2).astype(float)
  n=len(ap)
  if n<3: return ''
  P=ap-[x0,y0]
  # corner detection
  def ang(i):
    a=P[i-1]-P[i]; b=P[(i+1)%n]-P[i]
    na=np.linalg.norm(a); nb=np.linalg.norm(b)
    if na<1e-6 or nb<1e-6: return 180
    return np.degrees(np.arccos(np.clip(a@b/(na*nb),-1,1)))
  corner=[ang(i)<115 for i in range(n)]
  d='M %.2f %.2f'%tuple(P[0])
  for i in range(n):
    p0=P[i-1];p1=P[i];p2=P[(i+1)%n];p3=P[(i+2)%n]
    t1=(p2-p0)/6 if not corner[i] else np.zeros(2)
    t2=(p3-p1)/6 if not corner[(i+1)%n] else np.zeros(2)
    seglen=np.linalg.norm(p2-p1)
    if seglen>25 and (corner[i] or corner[(i+1)%n]) and False: pass
    c1=p1+t1; c2=p2-t2
    if np.allclose(t1,0) and np.allclose(t2,0): d+=' L %.2f %.2f'%tuple(p2)
    else: d+=' C %.2f %.2f %.2f %.2f %.2f %.2f'%(*c1,*c2,*p2)
  return d+' Z',n
def layer_path(mask):
  mk=cv2.GaussianBlur(mask.astype(np.float32),(0,0),0.9)>0.5
  mk=mk.astype(np.uint8)
  cs,_=cv2.findContours(mk,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
  ds=[];nodes=0
  for c in cs:
    if abs(cv2.contourArea(c))<20: continue
    r=smooth_path(c)
    if r: ds.append(r[0]); nodes+=r[1]
  return ' '.join(ds),nodes
def circ(cx,cy,r):
  k=0.5523*r
  return ('M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z'%(
   cx+r,cy, cx+r,cy+k, cx+k,cy+r, cx,cy+r, cx-k,cy+r, cx-r,cy+k, cx-r,cy, cx-r,cy-k, cx-k,cy-r, cx,cy-r, cx+k,cy-r, cx+r,cy-k, cx+r,cy))
out=['<?xml version="1.0" encoding="UTF-8"?>',
f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W:.1f} {H:.1f}">']
tot={}
for k in [k for k in ['skin','white','cream','yellow','red','blue','black'] if k in Z.files]:
  d,n=layer_path(Z[k]); tot[k]=n
  out.append(f'<g inkscape:groupmode="layer" id="{k}" inkscape:label="{k}">')
  out.append(f'<path id="{k}-fill" inkscape:label="{k}" fill="{pal[k]["hex"]}" fill-rule="evenodd" d="{d}"/>')
  out.append('</g>')
px,py=PX-x0,PY-y0
out.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
out.append('<g id="post-3" inkscape:label="50 points post 3 (lower right)">')
out.append(f'<path id="post-3-outline" inkscape:label="post 3 outline" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(px,py,51.56)}"/>')
out.append(f'<path id="post-3-screw" inkscape:label="post 3 screw" fill="none" stroke="#0077ff" stroke-width="1.5" d="{circ(px,py,10.5)}"/>')
out.append('</g></g></svg>')
open('girl.svg','w').write('\n'.join(out))
print('page',W/300,H/300,'origin in',(x0/300+6.8),(y0/300+18.0),'post',px/300,py/300,tot)
json.dump({'x0':x0,'y0':y0,'W':W,'H':H},open('page.json','w'))
