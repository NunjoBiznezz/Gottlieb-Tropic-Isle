import numpy as np, json
P=np.load('C_sk.npy')[:,::-1].astype(float)  # x,y
def circ3(a,b,c):
    a,b,c=map(np.array,(a,b,c)); 
    A=np.array([[b[0]-a[0],b[1]-a[1]],[c[0]-a[0],c[1]-a[1]]])*2
    B=np.array([b@b-a@a,c@c-a@a]); o=np.linalg.solve(A,B); return o,np.linalg.norm(a-o)
def fitc(pts):
    x,y=pts[:,0],pts[:,1]; A=np.c_[2*x,2*y,np.ones(len(x))]; s=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0]
    return s[:2], np.sqrt(s[2]+s[0]**2+s[1]**2)
def sel_circle(o,r,tol,box):
    x0,y0,x1,y1=box
    d=np.abs(np.linalg.norm(P-o,axis=1)-r)
    m=(d<tol)&(P[:,0]>=x0)&(P[:,0]<=x1)&(P[:,1]>=y0)&(P[:,1]<=y1)
    return P[m]
def refine(o,r,box,tols=(25,12,6)):
    for t in tols:
        pts=sel_circle(o,r,t,box)
        o,r=fitc(pts)
    res=np.abs(np.linalg.norm(pts-o,axis=1)-r)
    return o,r,len(pts),res.mean()
def fitline(p):
    c=p.mean(0); u,s,vt=np.linalg.svd(p-c); d=vt[0]; return c,d
def refine_line(a,b,box,tols=(20,10,5)):
    c=np.array(a,float); d=np.array(b,float)-c; d/=np.linalg.norm(d)
    x0,y0,x1,y1=box
    for t in tols:
        n=np.array([-d[1],d[0]]); dist=np.abs((P-c)@n)
        m=(dist<t)&(P[:,0]>=x0)&(P[:,0]<=x1)&(P[:,1]>=y0)&(P[:,1]<=y1)
        c,d=fitline(P[m])
    return c,d,m.sum()
out={}
c,d,n=refine_line((55,300),(55,1300),(20,250,100,1350)); out['L_left']=(c.tolist(),d.tolist()); print('left',c,d,n)
c,d,n=refine_line((300,130),(760,690),(250,100,820,720)); out['L_diag']=(c.tolist(),d.tolist()); print('diag',c,d,n)
for name,g,box in [('post2arc',[(850,780),(920,880),(870,970)],(820,740,960,990)),
                   ('upper',[(900,955),(1080,1000),(1145,1155)],(870,930,1160,1170)),
                   ('right',[(1145,1165),(1255,1320),(1200,1470)],(1140,1150,1300,1520)),
                   ('bottom',[(395,1470),(600,1560),(1100,1555)],(380,1400,1250,1640))]:
    o,r=circ3(*g); o,r,n,e=refine(o,r,box); out[name]=(o.tolist(),float(r)); print(name,np.round(o,1),round(r,1),n,round(e,2))
json.dump(out,open('geo.json','w'))
