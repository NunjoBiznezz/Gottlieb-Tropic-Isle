import numpy as np, cv2, subprocess, re, potrace
from refit import refit_d
def path_bbox(d):
    xy=np.array([[float(a),float(b)] for a,b in re.findall(r'(-?\d+\.?\d*) (-?\d+\.?\d*)',d)]); return xy.min(0),xy.max(0)
def trace_mask(m, scale, ox, oy, tol):
    pl=potrace.Bitmap(~m).trace(turdsize=50,alphamax=1.0,opticurve=True,opttolerance=0.5)
    out=[]
    for c in pl.curves:
        f=lambda p:f'{p.x/scale+ox:.2f} {p.y/scale+oy:.2f}'
        s='M '+f(c.start_point)
        for sg in c.segments:
            s+=(' L '+f(sg.c)+' L '+f(sg.end_point)) if sg.is_corner else (' C '+f(sg.c1)+' '+f(sg.c2)+' '+f(sg.end_point))
        out.append(s+' Z')
    d=' '.join(out)
    return refit_d(d,tol)[0] if d else ''
def offset(d, dist, tol=0.8, S=4):
    """inward offset of filled path d by dist units (evenodd), returned as a path"""
    lo,hi=path_bbox(d); lo=np.floor(lo-10); hi=np.ceil(hi+10); w,h=(hi-lo)
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(w*S)}" height="{int(h*S)}" viewBox="{lo[0]} {lo[1]} {w} {h}"><rect x="{lo[0]}" y="{lo[1]}" width="{w}" height="{h}" fill="white"/><path d="{d}" fill="black" fill-rule="evenodd"/></svg>'
    open('_o.svg','w').write(svg); subprocess.run(['rsvg-convert','_o.svg','-o','_o.png'])
    m=(cv2.imread('_o.png',0)<128).astype(np.uint8)
    if dist>0:
        r=int(round(dist*S)); m=cv2.erode(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))
    return trace_mask(m>0,S,lo[0],lo[1],tol)
