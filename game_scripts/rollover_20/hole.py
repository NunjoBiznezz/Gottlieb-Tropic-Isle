# rollover hole: circle fit to the outer edge of the counterbore
import cv2,numpy as np
from scipy.ndimage import map_coordinates
g=cv2.GaussianBlur(cv2.cvtColor(cv2.imread('ph.png'),cv2.COLOR_BGR2GRAY).astype(float),(5,5),0)
cx,cy=1062,770; P=[]
for a in np.linspace(0,2*np.pi,180,endpoint=False):
  r=np.arange(120,200,0.5); p=map_coordinates(g,[cy+r*np.sin(a),cx+r*np.cos(a)],order=1); d=np.abs(np.gradient(p))
  rr=r[np.where(d>0.5*d.max())[0].max()]; P.append((cx+rr*np.cos(a),cy+rr*np.sin(a)))
P=np.array(P)
for it in range(3):
  s=np.linalg.lstsq(np.c_[2*P,np.ones(len(P))],(P**2).sum(1),rcond=None)[0]; c=s[:2]; R=np.sqrt(s[2]+c@c)
  res=np.linalg.norm(P-c,axis=1)-R; P=P[np.abs(res)<max(3,2.5*np.median(np.abs(res)))]
print('centre',c,'diameter in',2*R/300,'(build.py HC)')
