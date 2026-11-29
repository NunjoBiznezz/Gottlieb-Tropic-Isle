import cv2, numpy as np, potrace
def smooth(m,sig=1.2):
    f=cv2.GaussianBlur(m.astype(np.float32),(0,0),sig); return f>0.5
def trace(mask, up=2, alphamax=1.0, opttol=0.6, turd=40, sig=1.5):
    m=cv2.resize(mask.astype(np.uint8),None,fx=up,fy=up,interpolation=cv2.INTER_NEAREST)
    m=smooth(m,sig*up)
    bm=potrace.Bitmap(~m)
    pl=bm.trace(turdsize=turd*up*up,alphamax=alphamax,opticurve=True,opttolerance=opttol)
    return pl, up
def curve_d(curve, up, flipx=None):
    def P(p):
        x,y=p.x/up,p.y/up
        if flipx is not None: x=flipx-x
        return f'{x:.2f} {y:.2f}'
    s=['M '+P(curve.start_point)]; n=0
    for seg in curve.segments:
        if seg.is_corner: s.append('L '+P(seg.c)+' L '+P(seg.end_point)); n+=2
        else: s.append('C '+P(seg.c1)+' '+P(seg.c2)+' '+P(seg.end_point)); n+=1
    return ' '.join(s)+' Z', n
def shapes(mask, flipx=None, **kw):
    """returns list of (d, nsegs, outer_bbox_center, area) per outer contour with its holes"""
    pl,up=trace(mask,alphamax=kw.get('alphamax',1.0),opttol=kw.get('opttol',0.6),turd=kw.get('turd',40),sig=kw.get('sig',1.5)); out=[]
    # potracer: curves list; use children via tree? build by containment using cv2 on polygons
    curves=list(pl.curves)
    polys=[]
    for c in curves:
        pts=[(c.start_point.x,c.start_point.y)]; prev=c.start_point
        for s in c.segments:
            if s.is_corner: pts+=[(s.c.x,s.c.y),(s.end_point.x,s.end_point.y)]
            else:
                for tt in np.linspace(0.125,1,8):
                    u=1-tt
                    x=u**3*prev.x+3*u*u*tt*s.c1.x+3*u*tt*tt*s.c2.x+tt**3*s.end_point.x
                    y=u**3*prev.y+3*u*u*tt*s.c1.y+3*u*tt*tt*s.c2.y+tt**3*s.end_point.y
                    pts.append((x,y))
            prev=s.end_point
        pts=np.array(pts,np.float32)/up; polys.append(pts)
    keep=[i for i,p in enumerate(polys) if not (p[:,0].min()<=0.5 and p[:,1].min()<=0.5 and p[:,0].max()>=mask.shape[1]-0.5)]
    curves=[curves[i] for i in keep]; polys=[polys[i] for i in keep]
    areas=[cv2.contourArea(p) for p in polys]
    # containment depth
    depth=[]
    for i,p in enumerate(polys):
        d=0
        for j,q in enumerate(polys):
            if i!=j and areas[j]>areas[i] and cv2.pointPolygonTest(q,tuple(map(float,p[0])),False)>0: d+=1
        depth.append(d)
    for i,p in enumerate(polys):
        if depth[i]%2: continue
        parts=[i]+[j for j,q in enumerate(polys) if depth[j]==depth[i]+1 and cv2.pointPolygonTest(p,tuple(map(float,q[0])),False)>0]
        ds=[];n=0
        for k in parts:
            d,nn=curve_d(curves[k],up,flipx); ds.append(d); n+=nn
        c=p.mean(0); 
        if flipx is not None: c=np.array([flipx-c[0],c[1]])
        out.append((' '.join(ds),n,c,areas[i]))
    return out
