"""Step 1: rasterize each monkey path at 300 dpi (needs rsvg-convert). python3 hands_raster.py <svg> old.npz"""
import re,subprocess,numpy as np,cv2,json,sys
from xml.etree import ElementTree as ET
NS={'svg':'http://www.w3.org/2000/svg','ink':'http://www.inkscape.org/namespaces/inkscape'}
def paths(fn):
  t=ET.parse(fn); out={}
  for g in t.getroot().findall('svg:g',NS):
    for p in g.iter('{http://www.w3.org/2000/svg}path'):
      out[p.get('id')]=p.get('d')
  return out
def rast(d,W=2067,H=1436,sc=1):
  s=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*sc}" height="{H*sc}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/><path fill="black" fill-rule="evenodd" d="{d}"/></svg>'
  png=subprocess.run(['rsvg-convert'],input=s.encode(),capture_output=True).stdout
  im=cv2.imdecode(np.frombuffer(png,np.uint8),0); return im<128
if __name__=='__main__':
  P=paths(sys.argv[1]); M={k:rast(v) for k,v in P.items() if 'monkey' in k}
  np.savez_compressed(sys.argv[2],**M); print(list(M))
