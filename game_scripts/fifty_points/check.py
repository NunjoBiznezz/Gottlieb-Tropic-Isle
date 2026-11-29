import cv2,numpy as np,sys,subprocess,pickle
side=sys.argv[1]; D=pickle.load(open(side+'_parts.pkl','rb'))
subprocess.run(['rsvg-convert','-d','300','-p','300','-b','white','-o',side+'_r.png',f'{side} 50 points.svg'],check=True)
r=cv2.imread(side+'_r.png'); ph=cv2.imread(side+'_ph.png')[D['Y0P']:D['Y0P']+D['PH'],D['X0P']:D['X0P']+D['PW']]
r=cv2.resize(r,(ph.shape[1],ph.shape[0]))
cv2.imwrite(f'{side} 50 points check.jpg',np.vstack([np.hstack([ph,r]),np.hstack([cv2.addWeighted(ph,0.45,r,0.55,0),np.full_like(r,255)])]),[cv2.IMWRITE_JPEG_QUALITY,85])
cv2.imwrite(side+'_ck.jpg',cv2.resize(np.hstack([ph,r,cv2.addWeighted(ph,0.45,r,0.55,0)]),None,fx=0.45,fy=0.45))
