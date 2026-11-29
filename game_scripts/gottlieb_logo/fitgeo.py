# Fit the banner's straight keylines (centre line + width) from the segmented rendition
import numpy as np,json
S=4; lab=np.load('lab.npy'); blk=(lab==0)
ys,xs=np.nonzero(blk); P=np.c_[xs,ys]/S   # 300dpi coords
L={'top':((120,112),(1165,100)),'right':((1162,100),(1155,530)),'bottom':((1155,530),(100,548)),
 'left':((100,548),(118,112)),'div_up':((118,290),(1160,112)),'div_lo':((200,545),(1155,368)),
 'fold_diag':((100,548),(215,625)),'fold_vert':((215,625),(215,548)),
 'tab_vert':((1052,35),(1052,100)),'tab_diag':((1052,35),(1162,100))}
out={}
for n,(a,b) in L.items():
  a=np.array(a,float); b=np.array(b,float)
  for it in range(4):
    d=b-a; ln=np.linalg.norm(d); t=d/ln; nv=np.array([-t[1],t[0]])
    s=(P-a)@t/ln; o=(P-a)@nv
    band=12 if it==0 else 6
    m=(s>0.15)&(s<0.85)&(np.abs(o)<band)
    Q=P[m]; o2=o[m]
    # robust: keep pixels near the median offset
    med=np.median(o2); Q=Q[np.abs(o2-med)<band]
    c=Q.mean(0); ev,V=np.linalg.eigh(np.cov((Q-c).T)); dirn=V[:,1]
    if dirn@t<0: dirn=-dirn
    a=c+dirn*((a-c)@dirn); b=c+dirn*((b-c)@dirn)
  # width: black area per unit length within the trimmed band
  w=len(Q)/(S*S)/(0.7*np.linalg.norm(b-a))
  out[n]=dict(c=c.tolist(),d=dirn.tolist(),w=w)
  print(n,'w %.1fpx = %.4fin'%(w,w/300),'angle %.2f'%np.degrees(np.arctan2(dirn[1],dirn[0])))
json.dump(out,open('lines.json','w'),indent=1)
