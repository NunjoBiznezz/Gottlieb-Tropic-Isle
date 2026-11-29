import numpy as np,json,re
L=np.load('RL.npy'); n=json.load(open('names.json')); R=n.index('red')
def mids(xr,yguess):
  P=[]
  for x in xr:
    col=(L[:,x]==R)
    best=None
    for m in re.finditer(r'1+',''.join('1' if c else '0' for c in col)):
      a,b=m.start(),m.end(); mid=(a+b-1)/2
      if 15<=b-a<=60 and abs(mid-yguess(x))<35 and (best is None or abs(mid-yguess(x))<abs(best-yguess(x))): best=mid
    if best is not None: P.append((x,best))
  return np.array(P)
LA=np.array([(100,1080),(260,1030),(400,992),(530,972),(700,965),(920,990),(1040,1040),(1200,1140),(1320,1240),(1440,1385)],float)
RA=np.array([(1440,1385),(1500,1320),(1560,1259),(1650,1173),(1760,1090),(1900,1030),(2020,995),(2300,945),(2500,950),(2660,1000),(2790,1075)],float)
gl=lambda x:np.interp(x,LA[:,0],LA[:,1]); gr=lambda x:np.interp(x,RA[:,0],RA[:,1])
PL=mids(list(range(230,530,4))+list(range(880,925,4))+list(range(1230,1430,4)),gl)
PR=mids(list(range(1450,1800,4))+list(range(2390,2700,4)),gr)
np.save('PL.npy',PL); np.save('PR.npy',PR)
for nm,P in [('L',PL),('R',PR)]:
  for deg in [3,4,5]:
    c=np.polyfit(P[:,0],P[:,1],deg); r=np.polyval(c,P[:,0])-P[:,1]
    print(nm,deg,len(P),'maxres',round(abs(r).max(),2),'med',round(np.median(abs(r)),2))
