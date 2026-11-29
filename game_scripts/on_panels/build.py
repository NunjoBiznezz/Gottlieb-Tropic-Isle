import cv2, numpy as np, json, re, sys
from scipy import ndimage as ndi
from skimage import measure
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','cd_panels'))
from trace import shapes
from refit import fit_cubic, refit_d
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
info=json.load(open('info.json'))
pal=json.load(open('palette.json'))['colors']; COL={k:v['hex'] for k,v in pal.items()}
DARK={'P':105,'G':72}
HUG=9      # px: where a letter behind the O comes this close to it, its outline is cut and run into the O
REND={'P':{(0,'O'),(0,'N'),(1,'E')},'G':{(0,'O'),(0,'N')}}   # letters rebuilt from the rendition (O is then fitted as an ellipse)
REND_U={'P'}            # BUMPERS U on the purple panel: worn on the board, from the rendition
KW_IN=0.025; KW=KW_IN*300     # panel keyline width
WOUT=6; UNDER=4               # letter outline 0.020in; colour runs 0.013in under black
HOLE_D=1.1875
MARGIN=30
UP=4
f2=lambda q:f'{q[0]:.2f} {q[1]:.2f}'
def closed_fit(poly, tol=1.0, corner=70, win=12, smooth=10):
    N=len(poly); P=poly
    def tang(i,k): v=P[(i+k)%N]-P[i]; return v/np.linalg.norm(v)
    ang=np.array([np.degrees(np.arccos(np.clip(-tang(i,-win)@tang(i,win),-1,1))) for i in range(N)])
    turn=ang
    cand=[i for i in range(N) if turn[i]>corner and turn[i]==turn[max(0,i-win):i+win+1].max()]
    if not cand: cuts=[0,N//3,2*N//3]; sharp=set()
    else: cuts=sorted(cand); sharp=set(cuts)
    if smooth:
        Q=P.copy(); cc=cuts if sharp else []
        if not cc:
            ext=np.vstack([P[-3*smooth:],P,P[:3*smooth]]); Q=ndi.gaussian_filter1d(ext,smooth,axis=0)[3*smooth:-3*smooth]
        else:
            for j,c in enumerate(cc):
                e=cc[(j+1)%len(cc)]; idx=np.arange(c,e+(N if e<=c else 0)+1)%N
                seg=P[idx]; sg=ndi.gaussian_filter1d(seg,min(smooth,len(seg)/6),axis=0,mode='nearest')
                w=np.minimum(np.arange(len(seg)),np.arange(len(seg))[::-1]); w=np.clip(w/(2*smooth),0,1)[:,None]
                Q[idx[1:-1]]=(seg*(1-w)+sg*w)[1:-1]
        P=Q
    def tin(i):
        if i in sharp: return -tang(i,-2), tang(i,2)
        t=P[(i+2)%N]-P[i-2]; t/=np.linalg.norm(t); return t,t
    segs=[]
    for j,c in enumerate(cuts):
        e=cuts[(j+1)%len(cuts)]
        idx=np.arange(c,e+(N if e<=c else 0)+1)%N
        segs+=fit_cubic(P[idx],tin(c)[1],tin(e)[0],tol)
    d='M '+f2(segs[0][0])+' '+' '.join('C '+f2(b[1])+' '+f2(b[2])+' '+f2(b[3]) for b in segs)+' Z'
    return d,len(segs)
def contour_of(field, level=0.5, step=2.0):
    cs=measure.find_contours(field,level); c=max(cs,key=len)[:,::-1]/UP
    # resample
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; t=np.arange(0,L[-1],step)
    p=np.c_[np.interp(t,L,c[:,0]),np.interp(t,L,c[:,1])]
    return p
def orient(p,cw=True):
    a=np.sum(p[:,0]*np.roll(p[:,1],-1)-np.roll(p[:,0],-1)*p[:,1])
    return p if (a>0)==cw else p[::-1]
def build(n, colname, words, fname, label):
    S=np.load(n+'_seg.npz'); inner,col,blk,cream=S['inner'],S['col'],S['blk'],S['cream']
    Hh,Ww=inner.shape
    # --- panel keyline from the cream area (inner edge of the printed line)
    sm=cv2.GaussianBlur(inner.astype(np.float32),(0,0),9)>0.5
    big=cv2.resize(sm.astype(np.uint8),None,fx=UP,fy=UP,interpolation=cv2.INTER_NEAREST)
    big=cv2.GaussianBlur(big.astype(np.float32),(0,0),6*UP)>0.5
    dout=cv2.distanceTransform((~big).astype(np.uint8),cv2.DIST_L2,5)/UP
    din=cv2.distanceTransform(big.astype(np.uint8),cv2.DIST_L2,5)/UP
    sd=np.where(big,-din,dout)            # signed distance from the cream edge, px
    fld=-(sd-KW/2)                         # centre line = cream edge + KW/2
    cl=contour_of(fld,0); outer=contour_of(-(sd-KW),0); inn=contour_of(-(sd-0.0),0)
    ys,xs=np.nonzero(sd<KW+1); x0=xs.min()//UP-MARGIN; y0=ys.min()//UP-MARGIN; x1=xs.max()//UP+MARGIN; y1=ys.max()//UP+MARGIN
    W,H=int(x1-x0),int(y1-y0); off=np.array([x0,y0],float)
    TOL=2.5
    cl_d,ncl=closed_fit(orient(cl-off),TOL); out_d,no=closed_fit(orient(outer-off),TOL); in_d,ni=closed_fit(orient(inn-off,False),TOL)
    # --- letters
    ell=E
    dcol=cv2.distanceTransform((~col).astype(np.uint8),cv2.DIST_L2,5)
    lab,nl=ndi.label(col)
    elems=[]
    im=cv2.imread(n+'_reg.png'); V=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,2]
    openpx=(V>140)&~col
    dinn=cv2.distanceTransform(inner.astype(np.uint8),cv2.DIST_L2,5)
    yy,xx=np.indices(inner.shape); hcx,hcy=info[n]['hc']
    zone=inner&(dinn>14)&(np.hypot(xx-hcx,yy-hcy)>info[n]['hr']+12)
    seedall=col&(V>DARK[n])
    seedall=cv2.morphologyEx(seedall.astype(np.uint8),cv2.MORPH_OPEN,ell(1))
    lab,nl=ndi.label(seedall); sz=ndi.sum(seedall,lab,range(1,nl+1))
    keep=[i+1 for i in range(nl) if sz[i]>400]
    for i in keep:
        seed=(lab==i).astype(np.uint8)
        others=(np.isin(lab,keep)&(lab!=i)).astype(np.uint8)
        dk=(V<DARK[n]+10)&zone
        near=dk&(cv2.distanceTransform(1-seed,cv2.DIST_L2,5)<14)&~(cv2.dilate(others,ell(2))>0)
        dth=cv2.distanceTransform(1-others,cv2.DIST_L2,5); dts=cv2.distanceTransform(1-seed,cv2.DIST_L2,5)
        near&=dts<=dth+1
        o=(seed|near).astype(np.uint8)
        o=cv2.morphologyEx(o,cv2.MORPH_CLOSE,ell(3))
        inv=1-o; l2,n2=ndi.label(inv)
        for j in range(1,n2+1):
            if j==l2[0,0]: continue
            r=l2==j
            if openpx[r].sum()<40: o[r]=1
        o=np.maximum(o,cv2.dilate(seed,ell(WOUT-2)))
        o=cv2.morphologyEx(o,cv2.MORPH_OPEN,ell(3))
        o=cv2.GaussianBlur(o.astype(np.float32),(0,0),2.5)>0.5
        ys,xs=np.nonzero(seed)
        elems.append(dict(outer=o,cx=xs.mean(),cy=ys.mean(),w=xs.max()-xs.min()))
    # ---- identify letters (lines top to bottom, left to right)
    srt=sorted(elems,key=lambda e:e['cy']); L_=[]
    for e in srt:
        (L_[-1].append(e) if L_ and abs(e['cy']-np.mean([q['cy'] for q in L_[-1]]))<90 else L_.append([e]))
    for li,(L,txt) in enumerate(zip(L_,words[0])):
        L.sort(key=lambda e:e['cx'])
        assert len(L)==len(txt),(n,txt,len(L))
        for e,ch in zip(L,txt): e['ch']=ch; e['li']=li
    R=np.load(n+'_rseg.npz'); rcol=np.zeros(inner.shape,bool); rblk=np.zeros(inner.shape,bool)
    pj=json.load(open(n+'_page.json')); px0,py0=pj['x0'],pj['y0']; hh_,ww_=R['col'].shape
    rcol[py0:py0+hh_,px0:px0+ww_]=R['col']; rblk[py0:py0+hh_,px0:px0+ww_]=R['blk']
    assert (px0,py0)==(x0,y0)
    rlab,rn=ndi.label(rcol)
    def rend_outer(e):
        # rendition colour letter nearest the photo letter, plus its black outline, moved/scaled onto the photo letter
        best=min(range(1,rn+1),key=lambda i:np.hypot(*(np.array(ndi.center_of_mass(rlab==i))[::-1]-[e['cx'],e['cy']])) if (rlab==i).sum()>300 else 1e9)
        seed=(rlab==best).astype(np.uint8); oth=((rlab>0)&(rlab!=best)).astype(np.uint8)
        ds=cv2.distanceTransform(1-seed,cv2.DIST_L2,5); do=cv2.distanceTransform(1-oth,cv2.DIST_L2,5)
        o=seed|(rblk&(ds<16)&(ds<=do))
        o=cv2.morphologyEx(o.astype(np.uint8),cv2.MORPH_CLOSE,ell(2))
        o=cv2.morphologyEx(o,cv2.MORPH_OPEN,ell(2))
        return align(o>0,e['outer'])
    def align(src,dst):
        m1=cv2.moments(src.astype(np.uint8),True); m2=cv2.moments(dst.astype(np.uint8),True)
        sc=np.sqrt(m2['m00']/m1['m00']); c1=np.array([m1['m10'],m1['m01']])/m1['m00']; c2=np.array([m2['m10'],m2['m01']])/m2['m00']
        M=np.float32([[sc,0,c2[0]-sc*c1[0]],[0,sc,c2[1]-sc*c1[1]]])
        out=cv2.warpAffine(src.astype(np.float32),M,(src.shape[1],src.shape[0]))
        return cv2.GaussianBlur(out,(0,0),1.5)>0.5
    oval=None
    photo_outers=np.zeros(inner.shape,bool)
    for e in elems: photo_outers|=e['outer']
    for e in elems:
        if (e['li'],e['ch']) in REND[n]: e['outer']=rend_outer(e)
        if e['ch']=='O':
            cs,hier=cv2.findContours(e['outer'].astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
            outer_c=max(cs,key=cv2.contourArea)
            holes=[c for c,hh in zip(cs,hier[0]) if hh[3]>=0]
            inner_c=max(holes,key=cv2.contourArea)
            Eo=cv2.fitEllipse(outer_c); Ei=cv2.fitEllipse(inner_c)
            def res(c,El):
                (cx,cy),(A,B),ang=El; t=np.radians(ang); p=c[:,0].astype(float)-[cx,cy]
                u=p@[np.cos(t),np.sin(t)]; v=p@[-np.sin(t),np.cos(t)]
                return np.abs(np.sqrt((u/(A/2))**2+(v/(B/2))**2)-1)*min(A,B)/2
            print(f'  O ellipse fit: outer {Eo[1][0]/300:.3f}x{Eo[1][1]/300:.3f}in resid {np.median(res(outer_c,Eo)):.1f}px, counter {Ei[1][0]/300:.3f}x{Ei[1][1]/300:.3f}in resid {np.median(res(inner_c,Ei)):.1f}px')
            oval=(Eo,Ei); e['is_O']=True
            if False: dbg=cv2.cvtColor((e['outer']*255).astype(np.uint8),cv2.COLOR_GRAY2BGR); cv2.ellipse(dbg,Eo,(0,0,255),1); cv2.ellipse(dbg,Ei,(0,0,255),1)
            if False: cv2.imwrite(n+'_Ofit.png',dbg[ys_.min()-20:ys_.max()+20,xs_.min()-20:xs_.max()+20])
            m=np.zeros(inner.shape,np.uint8); cv2.ellipse(m,Eo,1,-1); cv2.ellipse(m,Ei,0,-1); e['outer']=m>0
    # stack back to front: within a line the left letter is in front
    canvas=np.zeros(inner.shape,np.uint8)
    if oval:
        Eo,Ei=oval; fullO=np.zeros(inner.shape,np.uint8); cv2.ellipse(fullO,Eo,1,-1)
    for e in sorted(elems,key=lambda e:-e['cx']):
        if e.get('is_O'): continue
        m=e['outer']
        if oval and (cv2.dilate(m.astype(np.uint8),ell(4))&fullO).any():
            # letter behind the O carries on under it, so its own border is hidden where the O overlaps it
            # cut the letter's outline where it starts hugging the O and carry both ends straight on into the O,
            # so its border crosses the O's border at an angle instead of running alongside it
            l_,n_=ndi.label(m)
            if n_>1: sz_=ndi.sum(m,l_,range(1,n_+1)); m=l_==(np.argmax(sz_)+1)
            P=max(cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float)
            dO=cv2.distanceTransform((1-fullO).astype(np.uint8),cv2.DIST_L2,5)
            hug=dO[P[:,1].astype(int),P[:,0].astype(int)]<HUG
            if hug.any() and not hug.all():
                k0=int(np.argmin(hug)); P=np.roll(P,-k0,0); hug=np.roll(hug,-k0)   # start outside the hugging run
                runs=[]; i=0; N_=len(P)
                while i<N_:
                    if hug[i]:
                        j=i
                        while j<N_ and hug[j]: j+=1
                        runs.append((i,j)); i=j
                    else: i+=1
                i0,i1=max(runs,key=lambda r:r[1]-r[0])
                a_=i0-1; b_=i1
                da=P[a_]-P[max(a_-8,0)]; da/=np.linalg.norm(da)+1e-9
                db=P[b_%N_]-P[min(b_+8,N_-1)]; db/=np.linalg.norm(db)+1e-9
                poly=np.vstack([P[:a_+1],P[a_]+da*4*WOUT,P[b_%N_]+db*4*WOUT,P[b_:]])
                S=np.zeros(m.shape,np.uint8); cv2.fillPoly(S,[np.round(poly).astype(np.int32)],1)
                m=(S>0)|(m&(fullO>0))
                print('   cut',e.get('ch'),'along the O: ',i1-i0,'contour points')
            m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,ell(3))>0
        canvas[m]=1; canvas[cv2.erode(m.astype(np.uint8),ell(WOUT))>0]=2
    if oval:
        # the O sits in front. The letter behind keeps going under the O's black border and is hidden there:
        # its border is kept only inside the O's border band, its colour runs UNDER into that band.
        Ocore=np.zeros(inner.shape,np.uint8); cv2.ellipse(Ocore,(Eo[0],(Eo[1][0]-2*WOUT,Eo[1][1]-2*WOUT),Eo[2]),1,-1)
        Oin=np.zeros(inner.shape,np.uint8); cv2.ellipse(Oin,(Eo[0],(Eo[1][0]-2*(WOUT-UNDER),Eo[1][1]-2*(WOUT-UNDER)),Eo[2]),1,-1)
        canvas[(canvas==1)&(Ocore>0)]=0
        canvas[(canvas==2)&(Oin>0)]=0
        elems=[e for e in elems if not e.get('is_O')]
    allo=canvas>0; colm=canvas==2; blkm=canvas==1
    # merge touching letters into words-pieces
    lab,nl=ndi.label(allo)
    merged=[]
    for i in range(1,nl+1):
        m=lab==i
        if m.sum()<300: continue
        mem=[e for e in elems if (e['outer']&m).any()]
        ys,xs=np.nonzero(m)
        merged.append(dict(outer=m,cx=xs.mean(),cy=np.mean([q['cy'] for q in mem]),w=xs.max()-xs.min(),k=len(mem),
                           fill=(cv2.dilate(colm.astype(np.uint8)*m.astype(np.uint8),ell(UNDER))>0)&m, ring=blkm&m))
    elems=merged
    used=allo|photo_outers|(fullO>0 if oval else False)
    def name_groups(items, text):
        items.sort(key=lambda e:e['cx']); g=[e.get('k',1) for e in items]
        while sum(g)<len(text): k=int(np.argmax([e['w']/gg for e,gg in zip(items,g)])); g[k]+=1
        i0=0
        for e,gg in zip(items,g): e['txt']=text[i0:i0+gg]; i0+=gg
        return items
    lines=[]
    for e in sorted(elems,key=lambda e:e['cy']):
        (lines[-1].append(e) if lines and abs(e['cy']-np.mean([q['cy'] for q in lines[-1]]))<90 else lines.append([e]))
    wl=[w_ for w_ in words[0]]
    if oval: wl[0]=wl[0].replace('O','',1)
    assert len(lines)==len(wl),(n,[len(l) for l in lines])
    for L,txt in zip(lines,wl): name_groups(L,txt)
    # black text: blk not part of coloured letters
    rest=blk&~(cv2.dilate(used.astype(np.uint8),ell(3))>0)
    l3,n3=ndi.label(cv2.morphologyEx(rest.astype(np.uint8),cv2.MORPH_CLOSE,ell(1)))
    bl=[]
    for j in range(1,n3+1):
        m=l3==j
        if m.sum()<250: continue
        ys_,xs_=np.nonzero(m)
        if np.min(np.hypot(xs_-info[n]['hc'][0],ys_-info[n]['hc'][1]))<info[n]['hr']+40: continue
        HS=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); loose=np.zeros(HS.shape[:2],bool)
        m=m|(loose&(cv2.dilate(m.astype(np.uint8),ell(10))>0))
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,ell(1))
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,ell(3)); m=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5)>0.5
        ys,xs=np.nonzero(m); bl.append(dict(m=m,cx=xs.mean(),cy=ys.mean(),w=xs.max()-xs.min()))
    blines=[]
    for e in sorted(bl,key=lambda e:e['cx']):
        # a line follows the text baseline; assign by nearest running y
        best=None
        for L in blines:
            d=abs(e['cy']-L[-1]['cy'])
            if d<60 and abs(e['cx']-L[-1]['cx'])<200 and (best is None or d<best[0]): best=(d,L)
        (best[1].append(e) if best else blines.append([e]))
    btxt=words[1]
    blines.sort(key=lambda L:(np.mean([e['cy'] for e in L])//80, L[0]['cx']))
    allb=sorted([e for L in blines for e in L],key=lambda e:e['cx']); name_groups(allb,''.join(btxt)); blines=[allb]
    for e in allb:
        if n in REND_U and e['txt']=='U':
            l7,n7=ndi.label(rblk)
            ids=[i for i in range(1,n7+1) if 200<(l7==i).sum()<20000]
            best=min(ids,key=lambda i:np.hypot(*(np.array(ndi.center_of_mass(l7==i))[::-1]-[e['cx'],e['cy']])))
            src=l7==best; ys1,xs1=np.nonzero(src); ys2,xs2=np.nonzero(e['m'])
            dx=xs2.max()-xs1.max(); dy=ys2.max()-ys1.max()      # same size; match the good right stroke and the base
            M=np.float32([[1,0,dx],[0,1,dy]]); e['m']=cv2.warpAffine(src.astype(np.uint8),M,(src.shape[1],src.shape[0]))>0
            from skimage.morphology import skeletonize
            def sw(m_):
                d_=cv2.distanceTransform(m_.astype(np.uint8),cv2.DIST_L2,5); return 2*np.median(d_[skeletonize(m_>0)])
            ref=np.median([sw(q['m']) for q in allb if q is not e])
            grow=max(0,int(round((ref-sw(e['m']))/2)))
            if grow: e['m']=cv2.dilate(e['m'].astype(np.uint8),ell(grow))>0
            print('   U moved by',dx,dy,'stroke',round(sw(e['m']),1),'others',round(ref,1),'grew',grow)
        if False:   # worn left stroke: mirror the good right half about the letter's axis
            m=e['m']; ys,xs=np.nonzero(m); y_0,y_1=ys.min(),ys.max()
            xr=xs.max(); bot=xs[ys>y_1-8].mean()          # axis through the bottom of the bowl
            ax=bot; mm=np.zeros_like(m)
            src=m&(np.indices(m.shape)[1]>=ax)
            yy,xx=np.nonzero(src); xm=np.round(2*ax-xx).astype(int)
            mm[yy,xm]=True; mm=cv2.morphologyEx(mm.astype(np.uint8),cv2.MORPH_CLOSE,ell(1))>0
            m2=src|mm|(m&(np.indices(m.shape)[1]<ax))
            e['m']=cv2.GaussianBlur(m2.astype(np.float32),(0,0),1.2)>0.5
    print(' black pieces',len(allb))
    # --- trace
    TK=dict(sig=1.2,alphamax=1.1,opttol=1.0)
    def tr(m):
        sub=np.zeros((H,W),bool); sub[:]=m[y0:y1,x0:x1]
        sh=shapes(sub,**TK); 
        d=' '.join(s[0] for s in sh)
        return refit_d(d,1.2)
    colour_items=[];black_items=[]
    for e in sorted(elems,key=lambda e:(e['cy']//90,e['cx'])):
        t=e['txt']; nm=('letter ' if len(t)==1 else 'letters ')+t
        d,k=tr(e['fill']); colour_items.append((f'{colname}-{nm.replace(" ","-").lower()}',nm,d,k))
        d,k=tr(e['ring']); black_items.append((f'{nm.replace(" ","-").lower()}-outline',nm+' outline',d,k))
    if oval:
        Eo,Ei=oval
        def ell_d(El,grow,rev=False):
            (cx,cy),(A,B),ang=El; a=A/2+grow; b=B/2+grow; t=np.radians(ang); c,s_=np.cos(t),np.sin(t)
            k=0.5523
            P=lambda u,v:(cx-x0+u*c-v*s_, cy-y0+u*s_+v*c)
            pts=[(a,0),(a,k*b),(k*a,b),(0,b),(-k*a,b),(-a,k*b),(-a,0),(-a,-k*b),(-k*a,-b),(0,-b),(k*a,-b),(a,-k*b),(a,0)]
            if rev: pts=pts[::-1]
            Q=[P(*p) for p in pts]
            return 'M '+f2(Q[0])+' '+' '.join('C '+f2(Q[i])+' '+f2(Q[i+1])+' '+f2(Q[i+2]) for i in range(1,13,3))+' Z'
        g=WOUT-UNDER
        colour_items.insert(0,(f'{colname}-letter-o','letter O',ell_d(Eo,-g)+' '+ell_d(Ei,g,True),8))
        black_items.insert(0,('letter-o-outline','letter O outline',ell_d(Eo,0)+' '+ell_d(Eo,-WOUT,True)+' '+ell_d(Ei,WOUT)+' '+ell_d(Ei,0,True),16))
    for L in blines:
        for e in L:
            t=e['txt']; nm=('letter ' if len(t)==1 else 'letters ')+t
            d,k=tr(e['m']); black_items.append((nm.replace(' ','-').lower()+'-'+str(int(e['cx'])),nm,d,k))
    # hole
    hc=np.array(info[n]['hc'])-off; hr=HOLE_D*150
    def circle(cx,cy,r):
        k=0.5523*r
        return (f'M {cx+r:.2f} {cy:.2f} C {cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} '
                f'C {cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} '
                f'C {cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} '
                f'C {cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} Z')
    Lx=['<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W/300:.3f}in" height="{H/300:.3f}in" viewBox="0 0 {W}.0 {H}.0">']
    def layer(id_,items,fill):
        Lx.append(f'<g inkscape:groupmode="layer" id="{id_}" inkscape:label="{id_}">')
        for pid,plab,d,k in items: Lx.append(f'<path id="{pid}" inkscape:label="{plab}" fill="{fill}" fill-rule="evenodd" d="{d}"/>')
        Lx.append('</g>')
    layer(colname,colour_items,COL[colname])
    layer('black',[('keyline','panel keyline',out_d+' '+in_d,no+ni)]+black_items,COL['black'])
    Lx.append(f'<g inkscape:groupmode="layer" id="centerline" inkscape:label="centerline" data-width="{KW_IN:.3f}in" style="display:inline">')
    Lx.append(f'<path id="centerline-keyline" inkscape:label="keyline centre line" fill="none" stroke="#ff00ff" stroke-width="1.5" d="{cl_d}"/>')
    Lx.append('</g>')
    st='fill="none" stroke="#0077ff" stroke-width="1.5"'
    Lx.append('<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">')
    Lx.append(f'<path id="hole-1" inkscape:label="hole 1 (insert, {HOLE_D}in)" {st} d="{circle(hc[0],hc[1],hr)}"/>')
    Lx.append('</g></svg>')
    open(fname,'w').write('\n'.join(Lx))
    org={'P':(3.5,23.0),'G':(10.0,23.0)}[n]
    bx,by=org[0]+x0/300,org[1]+y0/300
    print(f'{fname}: {W/300:.3f} x {H/300:.3f} in, board origin x {bx:.2f} y {by:.2f} in; hole centre board ({bx+hc[0]/300:.2f},{by+hc[1]/300:.2f})')
    print(f'  centerline segs {ncl}, keyline segs {no}+{ni}')
    for lay,items in [(colname,colour_items),('black',black_items)]:
        for pid,plab,d,k in items: print(f'  {lay:6s} {plab:28s} {k}')
    json.dump(dict(W=W,H=H,x0=int(x0),y0=int(y0),bx=bx,by=by),open(n+'_page.json','w'))
build('P','blue',(['ON','PURPLE'],['POP','BUMPERS']),'CL On purple.svg','On purple')
build('G','green',(['ON','GREEN'],['POP','BUMPERS']),'CR On green.svg','On green')
