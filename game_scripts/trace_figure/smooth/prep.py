# Render each layer of the current SVG at 2 px/unit into old.npz (input for rebuild.py). Needs rsvg-convert.
import re,subprocess,sys,cv2,numpy as np
from scipy import ndimage as ndi
src=sys.argv[1]; s=open(src).read()
ids=re.findall(r'<path\s+id="([a-z]+)-fill"',s); Z={}
W=int(float(re.search(r'viewBox="0 0 ([\d.]+)',s).group(1))*2)
for k in ids:
  t=s
  for o in ids+['holes']:
    if o!=k: t=re.sub(r'(<g\s+inkscape:groupmode="layer"\s+id="%s")'%o, r'\1 style="display:none"', t)
  open('/tmp/L.svg','w').write(t)
  subprocess.run(['rsvg-convert','-w',str(W),'-b','black','/tmp/L.svg','-o','/tmp/L.png'],check=True)
  Z[k]=cv2.imread('/tmp/L.png').max(2)>20
fig=np.zeros_like(Z['skin'])
for k in ids: fig|=Z[k]
l,n=ndi.label(fig); sz=ndi.sum(fig,l,range(1,n+1)); fig=l==(np.argmax(sz)+1)
# seams between abutting layer paths leave hairline gaps: close them and fill small holes
fig=cv2.morphologyEx(fig.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)).astype(bool)
hl,hn=ndi.label(~fig); hs=ndi.sum(~fig,hl,range(1,hn+1)); fig|=np.r_[False,hs<20000][hl]
Z['fig']=fig
np.savez_compressed('old.npz',**Z)
