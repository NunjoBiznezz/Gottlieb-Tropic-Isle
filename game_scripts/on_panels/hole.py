import cv2, numpy as np, json
info=json.load(open('info.json'))
def fitc(p):
    x,y=p[:,0],p[:,1]; A=np.c_[2*x,2*y,np.ones(len(x))]; s=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0]
    return s[:2], np.sqrt(s[2]+s[0]**2+s[1]**2)
for n in 'PG':
    im=cv2.imread(n+'_reg.png'); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(float)
    c=np.array(info[n]['hc']); r=info[n]['hr']
    pts=[]
    for a in np.linspace(0,2*np.pi,360,endpoint=False):
        u=np.array([np.cos(a),np.sin(a)])
        rs=np.arange(r-40,r+40,0.5); q=c+rs[:,None]*u
        V=cv2.remap(hsv[...,2].astype(np.float32),q[:,0].astype(np.float32)[None],q[:,1].astype(np.float32)[None],cv2.INTER_LINEAR)[0]
        V=np.convolve(V,np.ones(5)/5,'same')
        g=np.diff(V)    # going outward: dark brown -> bright cream = big positive step
        k=np.argmax(g[5:-5])+5; pts.append(c+rs[k]*u)
    pts=np.array(pts)
    for it in range(4):
        c2,r2=fitc(pts); d=np.abs(np.linalg.norm(pts-c2,axis=1)-r2); pts_=pts[d<max(3,2.5*np.median(d))]
        c2,r2=fitc(pts_); pts=pts if it<1 else pts_
    d=np.abs(np.linalg.norm(pts-c2,axis=1)-r2)
    print(n,'centre',np.round(c2,1),'dia in',round(2*r2/300,4),'resid px',round(np.median(d),2),len(pts))
    info[n]['hc']=c2.tolist(); info[n]['hr']=float(r2)
    o=im.copy(); cv2.circle(o,tuple(int(round(x)) for x in c2),int(round(r2)),(255,0,255),1)
    x,y=int(c2[0]),int(c2[1]); R=int(r2)+40; cv2.imwrite(n+'_hole.jpg',o[y-R:y+R,x-R:x+R])
json.dump(info,open('info.json','w'))
