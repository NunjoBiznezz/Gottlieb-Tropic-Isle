import cv2, numpy as np, re, json, sys
_a=list(sys.argv); sys.argv=[sys.argv[0]]
from geom import path, ref0
from trace import shapes
from vec3 import trace_mask, offset
W,H=1300,1640
pal=json.load(open('/mnt/user-data/uploads/Gottlieb-Tropic-Isle/palette.json')) if False else None
COL={'red':'#b8281e','green':'#1f6b4a','black':'#1a1714','brown':'#6b4124'}
UNDER=4  # 0.013in
SIG,AM,OT=[float(x) for x in _a[1:4]] if len(_a)>3 else (2.0,1.1,1.0)
SB=float(_a[4]) if len(_a)>4 else 2.2
STOL=float(_a[5]) if len(_a)>5 else 3.0
RM=int(_a[6]) if len(_a)>6 else 6
A=open('UL A 10 points.svg').read()
M=np.load('saucerM.npy')
def tf(d, flip=False):
    def rep(m):
        x,y=float(m.group(1)),float(m.group(2)); X=M@[x,y,1]
        if flip: X[0]=W-X[0]
        return f'{X[0]:.2f} {X[1]:.2f}'
    return re.sub(r'(-?\d+\.?\d*) (-?\d+\.?\d*)',rep,d)
def getd(id_): return re.search(rf'id="{id_}"[^>]*d="([^"]+)"',A).group(1)
def flipd(d): return re.sub(r'(-?\d+\.?\d*) (-?\d+\.?\d*)',lambda m:f'{W-float(m.group(1)):.2f} {m.group(2)}',d)
def circle(cx,cy,r):
    k=0.5523*r
    return (f'M {cx+r:.2f} {cy:.2f} C {cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} '
            f'C {cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} '
            f'C {cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} '
            f'C {cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} Z')
POSTS=[(191.9,149.5),(812.2,863.8),(183.7,1405.3)]
POSTS_D=[(1109.7,153.1),(485.3,867.0),(1117.7,1394.2)]   # measured on D's own photo
HOLE_D=(759.0,466.8)
KEY_D=(-26,2); SAU_D=(-22,11)   # D's printed keyline / saucer cut sit ~0.08in left of a mirror of C
HOLE=(540.6,462.4,0.375*150)
import subprocess
def raster(d):
    open('_r.svg','w').write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="white"/><path d="{d}" fill="black" fill-rule="evenodd"/></svg>')
    subprocess.run(['rsvg-convert','_r.svg','-o','_r.png']); return cv2.imread('_r.png',0)<128
def re_w(s_):
    xs=[float(a) for a,b in re.findall(r'(-?\d+\.\d+) (-?\d+\.\d+)',s_[0])]; return max(xs)-min(xs)
def build(letter, segname, mirror):
    ell=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    WOUT=6; GAP=5
    def tr(m):
        sh=shapes(m,sig=SIG,alphamax=AM,opttol=OT); sh.sort(key=lambda s:-s[3]); return sh[0] if sh else None
    R_=cv2.imread(f'{letter}_rend.png'); hsv=cv2.cvtColor(R_,cv2.COLOR_BGR2HSV); h,s_,v=[hsv[...,i].astype(int) for i in range(3)]
    red=((h<12)|(h>165))&(s_>110)&(v>60)
    green=(h>=45)&(h<=95)&(s_>90)&(v>40)
    black=(v<80)
    # lettering zone: inside the panel keyline, away from the saucer
    kd=path(-14)[0]
    if mirror: kd=flipd(kd); kd=re.sub(r'(-?\d+\.?\d*) (-?\d+\.?\d*)',lambda m:f'{float(m.group(1))+KEY_D[0]:.2f} {float(m.group(2))+KEY_D[1]:.2f}',kd)
    zone=raster(kd)
    sr=tf(getd('saucer-ring'))
    if mirror: sr=flipd(sr); sr=re.sub(r'(-?\d+\.?\d*) (-?\d+\.?\d*)',lambda m:f'{float(m.group(1))+SAU_D[0]:.2f} {float(m.group(2))+SAU_D[1]:.2f}',sr)
    sz=raster(sr); cnt,_=cv2.findContours(sz.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    sf=np.zeros((H,W),np.uint8); cv2.drawContours(sf,cnt,-1,1,-1); zone&=~(cv2.dilate(sf,ell(25))>0)
    zone[:900]=False
    ink=((red|green|black)&zone).astype(np.uint8)
    ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,ell(2))
    def comps(m,minarea):
        n,lab,st,cen=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        return [(lab==i,st[i,4],cen[i]) for i in range(1,n) if st[i,4]>=minarea]
    def clean(m,r=2):
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,ell(r)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,ell(r))
        n,lab,st,_=cv2.connectedComponentsWithStats(m); 
        if n<=1: return m>0
        return lab==(1+int(np.argmax(st[1:,4])))
    redc=sorted(comps(red&zone,150),key=lambda c:-c[1])[:2]
    grc=sorted(comps(green&zone,150),key=lambda c:-c[1])[:3]
    arrow=grc[0]; digs=sorted(grc[1:],key=lambda c:c[2][0])
    seeds=[('red',f'letter {letter}',clean(redc[0][0])),('red','small arrow',clean(redc[1][0])),
           ('green','big arrow',clean(arrow[0])),('green','10 zero',clean(digs[1][0])),('green','10 one',clean(digs[0][0]))]
    dist={nm:cv2.distanceTransform((~sd).astype(np.uint8),cv2.DIST_L2,5) for _,nm,sd in seeds}
    allseed=np.zeros((H,W),bool)
    for _,_,sd in seeds: allseed|=sd
    out_outl=[]; red_l=[]; green_l=[]; rings=np.zeros((H,W),bool); owner=np.zeros((H,W),np.int32); used=np.zeros((H,W),bool)
    names=[nm for _,nm,_ in seeds]
    for k,(col,nm,sd) in enumerate(seeds,1):
        # silhouette = this colour shape + its own black outline (ink component pieces nearest to this seed)
        own=np.ones((H,W),bool)
        for _,o,_ in seeds:
            if o!=nm: own&=(dist[o]-dist[nm])>0
        nI,labI=cv2.connectedComponents((ink>0).astype(np.uint8))
        touch=set(np.unique(labI[cv2.dilate(sd.astype(np.uint8),ell(2))>0]))-{0}
        sil=(sd|(np.isin(labI,list(touch))&(dist[nm]<40)&own)).astype(np.uint8)
        # fill pinholes, keep real counters (cream holes bigger than a speck)
        inv=1-sil; n,lab,st,_=cv2.connectedComponentsWithStats(inv,connectivity=4)
        for i in range(1,n):
            if i!=lab[0,0] and st[i,4]<120: sil[lab==i]=1
        if 'arrow' in nm:
            sil=cv2.morphologyEx(sil,cv2.MORPH_CLOSE,ell(2))
        else:   # letters and digits: drop spurs and nicks
            sil=cv2.morphologyEx(sil,cv2.MORPH_OPEN,ell(RM)); sil=cv2.morphologyEx(sil,cv2.MORPH_CLOSE,ell(RM))
        sil=(cv2.GaussianBlur(sil.astype(np.float32),(0,0),SB if 'arrow' not in nm else 1.2)>0.5)&own
        if nm=='10 zero': zero_sil=sil.copy()
        if nm=='10 one': sil&=~(cv2.dilate(zero_sil.astype(np.uint8),ell(GAP))>0)   # 1 tucks behind the 0 with a gap
        P=trace_mask(sil,1,0,0,STOL if 'small' not in nm else 1.2)                 # simplified outer edge
        I=offset(P,WOUT); F=offset(P,WOUT-UNDER)      # constant border inner edge, colour fill under it
        (red_l if col=='red' else green_l).append((f'{col}-{nm.replace(" ","-").lower()}',nm,(F,0,None,0)))
        out_outl.append((f'{nm.replace(" ","-").lower()}-outline',f'{nm} outline',(P+' '+I,0,None,0)))
        used|=sil
    for m,a,_ in []:
        ks=sorted(set(owner[m].ravel())-{0}); nms=[names[k-1] for k in ks]
        t_=tr(m)
        if t_: out_black.append(('-'.join(t.replace(' ','-') for t in nms)+'-outline',' + '.join(nms)+' outline',t_))
    out_black=list(out_outl)
    pts=(ink>0)&black&~(cv2.dilate(used.astype(np.uint8),ell(3))>0)
    letters=[]
    kdz=cv2.distanceTransform((~raster(kd)).astype(np.uint8),cv2.DIST_L2,5)   # distance outside the lettering zone edge
    edge=cv2.distanceTransform(zone.astype(np.uint8),cv2.DIST_L2,5)
    for m,a,_ in comps(pts,400):
        if np.median(edge[m])<45: continue        # bits of the panel keyline, not lettering
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,ell(2))
        m=cv2.GaussianBlur(m.astype(np.float32),(0,0),SB*0.8)>0.5
        d_=trace_mask(m,1,0,0,STOL)
        if d_:
            ys,xs=np.nonzero(m); letters.append((d_,0,np.array([xs.mean(),ys.mean()]),len(xs)))
    letters.sort(key=lambda s:s[2][0])
    groups=[1]*len(letters)
    while sum(groups)<6 and letters:
        wd=[(re_w(s_)/g) for s_,g in zip(letters,groups)]; groups[int(np.argmax(wd))]+=1
    i0=0
    for s_,g in zip(letters,groups):
        lt='POINTS'[i0:i0+g]; i0+=g
        nm=('letter ' if g==1 else 'letters ')+lt
        out_black.append((nm.lower().replace(' ','-'),nm,s_))
    # geometry
    kl_outer,n1=path(+4.5); kl_inner,n2=path(-4.5,reverse=True); cl,n3=path(0)
    ring=tf(getd('saucer-ring')); band=tf(getd('saucer-band')); hole=tf(getd('saucer'))
    posts=POSTS; hx,hy,hr=HOLE
    if mirror:
        kl_outer,kl_inner,cl,ring,band,hole=[flipd(d) for d in (kl_outer,kl_inner,cl,ring,band,hole)]
        sh=lambda d,dx,dy: re.sub(r'(-?\d+\.?\d*) (-?\d+\.?\d*)',lambda m:f'{float(m.group(1))+dx:.2f} {float(m.group(2))+dy:.2f}',d)
        kl_outer,kl_inner,cl=[sh(d,*KEY_D) for d in (kl_outer,kl_inner,cl)]
        ring,band,hole=[sh(d,*SAU_D) for d in (ring,band,hole)]
        posts=POSTS_D; hx,hy=HOLE_D
    L=[]
    L.append('<?xml version="1.0" encoding="UTF-8"?>')
    L.append(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W}.0 {H}.0">')
    def layer(id_,label,items,fill):
        L.append(f'<g inkscape:groupmode="layer" id="{id_}" inkscape:label="{label}">')
        for pid,plab,d in items:
            L.append(f'<path id="{pid}" inkscape:label="{plab}" fill="{fill}" fill-rule="evenodd" d="{d}"/>')
        L.append('</g>')
    layer('brown','brown',[('saucer-band','saucer band',band)],COL['brown'])
    layer('red','red',[(i,n,s[0]) for i,n,s in red_l],COL['red'])
    layer('green','green',[(i,n,s[0]) for i,n,s in green_l],COL['green'])
    layer('black','black',[('keyline','panel keyline',kl_outer+' '+kl_inner),('saucer-ring','saucer ring',ring)]+[(i,n,s[0]) for i,n,s in out_black],COL['black'])
    L.append('<g inkscape:groupmode="layer" id="centerline" inkscape:label="centerline" data-width="0.030in" style="display:inline">')
    L.append(f'<path id="centerline-keyline" inkscape:label="keyline centre line" fill="none" stroke="#ff00ff" stroke-width="1.5" d="{cl}"/>')
    L.append('</g>')
    L.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
    st='fill="none" stroke="#0077ff" stroke-width="1.5"'
    L.append(f'<path id="saucer" inkscape:label="saucer (through-hole)" {st} d="{hole}"/>')
    L.append(f'<path id="hole-1" inkscape:label="hole 1" {st} d="{circle(hx,hy,hr)}"/>')
    for i,(x,y) in enumerate(posts,1):
        L.append(f'<g id="post-{i}" inkscape:label="post {i}"><path id="post-{i}-outline" inkscape:label="post {i} outline" {st} d="{circle(x,y,51.5625)}"/><path id="post-{i}-screw" inkscape:label="post {i} screw" {st} d="{circle(x,y,10.5)}"/></g>')
    L.append('</g>'); L.append('</svg>')
    fn=f'{"CL" if letter=="C" else "CR"} {letter} 10 points.svg'
    open(fn,'w').write('\n'.join(L))
    # report
    def cnt(d): return d.count('C ')+d.count('L ')
    print(fn)
    for lay,items in [('red',red_l),('green',green_l)]:
        for i,n,s in items: print(f'  {lay:6s} {n:28s} segs {cnt(s[0])}')
    print(f'  black  panel keyline                segs {cnt(kl_outer)+cnt(kl_inner)}')
    for i,n,s in out_black: print(f'  black  {n:28s} segs {cnt(s[0])}')
build('C','C',False)
build('D','Dm',True)
