import cv2, numpy as np, re, json, sys
_a=list(sys.argv); sys.argv=[sys.argv[0]]
from geom import path, ref0
from trace import shapes
W,H=1300,1640
pal=json.load(open('/mnt/user-data/uploads/Gottlieb-Tropic-Isle/palette.json')) if False else None
COL={'red':'#b8281e','green':'#1f6b4a','black':'#1a1714','brown':'#6b4124'}
UNDER=4  # 0.013in
SIG,AM,OT=[float(x) for x in _a[1:4]] if len(_a)>3 else (2.0,1.1,1.0)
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
def re_w(s_):
    xs=[float(a) for a,b in re.findall(r'(-?\d+\.\d+) (-?\d+\.\d+)',s_[0])]; return max(xs)-min(xs)
def build(letter, segname, mirror):
    seg=np.load(f'seg_{segname}.npz'); red,green,black=seg['red'],seg['green'],seg['black']
    U=red|green|black
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*UNDER+1,2*UNDER+1))
    redf=(cv2.dilate(red.astype(np.uint8),k)>0)&U
    greenf=(cv2.dilate(green.astype(np.uint8),k)>0)&U
    blk=U&~red&~green
    fx=W if mirror else None
    if mirror:  # masks are in the mirrored frame; flip back so tracing follows D's own art
        redf,greenf,blk,red,green=[np.ascontiguousarray(m[:,::-1]) for m in (redf,greenf,blk,red,green)]
        fx=None
    def comps(m,minarea):
        n,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        return [(lab==i,st[i,4]) for i in range(1,n) if st[i,4]>=minarea]
    TK=dict(sig=SIG,alphamax=AM,opttol=OT)
    def tr(m): 
        sh=shapes(m,**TK); sh.sort(key=lambda s:-s[3]); return sh[0] if sh else None
    rc=sorted(comps(redf,150),key=lambda c:-c[1]); gc=sorted(comps(greenf,150),key=lambda c:-c[1])
    rn=[f'letter {letter}','small arrow']
    red_l=[(f'red-{rn[i].replace(" ","-").lower()}',rn[i],tr(m),m) for i,(m,a) in enumerate(rc[:2])]
    big=gc[0]; rest=sorted(gc[1:3],key=lambda c:np.nonzero(c[0])[1].mean())
    green_l=[('green-big-arrow','big arrow',tr(big[0]),big[0]),('green-10-one','10 one',tr(rest[0][0]),rest[0][0]),('green-10-zero','10 zero',tr(rest[1][0]),rest[1][0])]
    out_black=[]; letters=[]
    ell=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    cream=seg['cream']
    if mirror: cream=np.ascontiguousarray(cream[:,::-1])
    WOUT=6   # outline width 0.020in, constant
    allcol=(red|green).astype(np.uint8)
    rings=np.zeros((H,W),bool); owner=np.zeros((H,W),np.int32); used=np.zeros((H,W),bool)
    newfill={}
    elems=red_l+green_l
    nb,blab=cv2.connectedComponents(blk.astype(np.uint8))
    def mkseed(pid,cm):
        rawc=(red if pid.startswith('red') else green)
        sd=(rawc&(cv2.dilate(cm.astype(np.uint8),ell(1))>0)).astype(np.uint8)
        return cv2.morphologyEx(sd,cv2.MORPH_CLOSE,ell(4))
    dseed={nm:mkseed(pid,cm) for pid,nm,_,cm in elems if nm.startswith('10 ')}
    ONE_OVERRIDE=None
    if letter=='C':   # C's "1" is worn into a notch; use D's clean "1" fitted onto it (C_one_from_D.npy)
        ONE_OVERRIDE=np.load('C_one_from_D.npy').astype(np.uint8); dseed['10 one']=ONE_OVERRIDE
    ddist={nm:cv2.distanceTransform((1-m).astype(np.uint8),cv2.DIST_L2,5) for nm,m in dseed.items()}
    DOPEN=11
    GAP=5   # keep the 1's and 0's outlines apart (~0.017in of cream between)
    for k,(pid,nm,_,cm) in enumerate(elems,1):
        rawc=(red if pid.startswith('red') else green)
        seed=(rawc&(cv2.dilate(cm.astype(np.uint8),ell(1))>0)).astype(np.uint8)
        seed=cv2.morphologyEx(seed,cv2.MORPH_CLOSE,ell(4))
        other=(allcol>0)&~(cv2.dilate(seed,ell(3))>0)
        touching=set(np.unique(blab[(cv2.dilate(seed,ell(4))>0)&blk]))-{0}
        near=np.isin(blab,list(touching))&(cv2.dilate(seed,ell(30))>0)&~(cv2.dilate(other.astype(np.uint8),ell(2))>0)
        outer=(seed|near).astype(np.uint8)
        outer=cv2.morphologyEx(outer,cv2.MORPH_CLOSE,ell(5))
        inv=(1-outer); n,lab,st,_=cv2.connectedComponentsWithStats(inv,connectivity=4)
        for i in range(1,n):
            if i==lab[0,0]: continue
            reg=lab==i
            if cream[reg].sum()<150: outer[reg]=1
        outer=np.maximum(outer,cv2.dilate(seed,ell(WOUT-2)))
        outer=cv2.morphologyEx(outer,cv2.MORPH_OPEN,ell(3))
        if nm in dseed:
            seed=cv2.morphologyEx(seed,cv2.MORPH_OPEN,ell(DOPEN))          # drop worn notches on the digit
            seed=(cv2.GaussianBlur(seed.astype(np.float32),(0,0),4)>0.5).astype(np.uint8)
            outer=cv2.morphologyEx(outer.astype(np.uint8),cv2.MORPH_OPEN,ell(DOPEN))
            outer=(cv2.GaussianBlur(outer.astype(np.float32),(0,0),4)>0.5).astype(np.uint8)
            outer=np.maximum(outer,cv2.dilate(seed,ell(WOUT)))
            if nm=='10 one' and ONE_OVERRIDE is not None:
                seed=ONE_OVERRIDE.copy(); outer=cv2.dilate(seed,ell(WOUT))
            oth=[o for o in dseed if o!=nm][0]
            outer=outer&((ddist[oth]-ddist[nm])>GAP).astype(np.uint8)    # stay on own side, leave a gap
            seed=seed&outer
        outer=cv2.GaussianBlur(outer.astype(np.float32),(0,0),2.0)>0.5
        sm=cv2.GaussianBlur(seed.astype(np.float32),(0,0),1.5)>0.5
        if nm in dseed: outer=outer&~((cv2.GaussianBlur(outer.astype(np.float32),(0,0),1)<0.5))
        if nm.startswith('letter'): sm=cv2.morphologyEx(sm.astype(np.uint8),cv2.MORPH_CLOSE,ell(5))>0
        colin=sm&(cv2.erode(outer.astype(np.uint8),ell(WOUT))>0)
        ring=outer&~colin
        newfill[k]=(cv2.dilate(colin.astype(np.uint8),ell(UNDER))>0)&outer
        rings|=ring; owner[ring&(owner==0)]=k; used|=outer
    for k,(pid,nm,_,cm) in enumerate(elems,1):
        sh=tr(newfill[k])
        if pid.startswith('red'): red_l=[(p,n_,sh if p==pid else s_,c_) for p,n_,s_,c_ in red_l]
        else: green_l=[(p,n_,sh if p==pid else s_,c_) for p,n_,s_,c_ in green_l]
    for m,a in comps(rings,60):
        ks=sorted(set(owner[m].ravel())-{0}); nms=[elems[k-1][1] for k in ks]
        t_=tr(m)
        if t_: out_black.append(('-'.join(t.replace(' ','-') for t in nms)+'-outline',' + '.join(nms)+' outline',t_))
    pts=blk&~(cv2.dilate(used.astype(np.uint8),ell(2))>0)
    for m,a in comps(pts,400):
        t_=tr(m)
        if t_: letters.append(t_)
    red_l=[x[:3] for x in red_l]; green_l=[x[:3] for x in green_l]
    letters=[s for s in letters if s[3]>150]; letters.sort(key=lambda s:s[2][0])
    # name POINTS letters left to right; if two letters touch, the widest piece takes two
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
