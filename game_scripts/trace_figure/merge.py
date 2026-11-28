import cv2,numpy as np
from scipy import ndimage as ndi
A=dict(np.load('layers.npz')); Hh=dict(np.load('head_layers.npz'))
Z=Hh['Z']; fg=Hh['fg']
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
# raw (untrapped) old masks outside the zone
fig_old=np.load('fig.npy')
fig=(fig_old&~Z)|(fg&Z)
black=(A['black']&~Z)|(Hh['black']&Z)
# keyline round the new head where it meets the background
key=fig&~cv2.erode(fig.astype(np.uint8),disk(5)).astype(bool)
black|=key&Z
def clean(m,minarea):
  l,n=ndi.label(m); s=ndi.sum(m,l,range(1,n+1)); return np.r_[False,s>=minarea][l]
black=clean(black,25)
cols={}
for k in ['skin','yellow','red','blue','white']:
  old=A.get(k,np.zeros_like(Z))
  # old layers were trapped; strip trap by removing black overlap
  cols[k]=((old&~black)&~Z)|(Hh[k]&Z&~black)
  cols[k]=clean(cols[k],30)
T=4
out={}
for k,m in cols.items():
  out[k]=(m|(cv2.dilate(m.astype(np.uint8),disk(T)).astype(bool)&black))&fig
out['black']=black&fig
np.save('fig.npy',fig)
np.savez_compressed('layers.npz',**out)
