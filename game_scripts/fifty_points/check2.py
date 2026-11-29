import cv2,numpy as np,sys,subprocess,json
side=sys.argv[1]; P=json.load(open(side+'_page.json'))
subprocess.run(['rsvg-convert','-d','100','-p','100','-b','white','-o',side+'_r2.png',f'{side} 50 points.svg'],check=True)
r=cv2.imread(side+'_r2.png')
b=cv2.imread((sys.argv[2] if len(sys.argv)>2 else '..')+'/playfield-rectified.png')
x0,y0=int(round(P['X0']/3)),int(round(P['Y0']/3)); h,w=r.shape[:2]
bb=np.full_like(r,255); xs=max(0,x0); ys=max(0,y0); sub=b[ys:y0+h,xs:x0+w]; bb[ys-y0:ys-y0+sub.shape[0],xs-x0:xs-x0+sub.shape[1]]=sub
ov=cv2.addWeighted(bb,0.5,r,0.5,0)
cv2.imwrite(side+'_band_ck.jpg',cv2.resize(np.hstack([bb,r,ov]),None,fx=1.0,fy=1.0))
