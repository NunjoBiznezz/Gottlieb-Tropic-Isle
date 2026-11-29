import re,subprocess,numpy as np,cv2,sys
Z=np.load('new.npz')
def trace(mask,O=1.0,a=1.0,t=10):
  h,w=mask.shape
  img=np.where(mask,0,255).astype(np.uint8)
  cv2.imwrite('/tmp/l.pgm',img)
  subprocess.run(['potrace','-s','--flat','-a',str(a),'-O',str(O),'-t',str(t),'-u','10','/tmp/l.pgm','-o','/tmp/l.svg'],check=True)
  s=open('/tmp/l.svg').read()
  tr=re.search(r'translate\(([-\d.]+),([-\d.]+)\) scale\(([-\d.]+),([-\d.]+)\)',s)
  tx,ty,sx,sy=map(float,tr.groups())
  d=' '.join(re.findall(r' d="([^"]+)"',s))
  toks=re.findall(r'[MmCcLlZz]|-?\d+\.?\d*',d)
  out=[];i=0;cur=np.zeros(2);start=np.zeros(2);cmd=None;nodes=0
  f=lambda p:'%.2f %.2f'%((tx+sx*p[0])/2,(ty+sy*p[1])/2)
  while i<len(toks):
    t_=toks[i]
    if t_ in 'MmCcLlZz': cmd=t_; i+=1
    if cmd in 'Zz': out.append('Z'); cur=start.copy(); cmd=None; continue
    if cmd in 'Mm':
      p=np.array([float(toks[i]),float(toks[i+1])]); i+=2
      cur=p if cmd=='M' else cur+p; start=cur.copy(); out.append('M '+f(cur)); cmd='l' if cmd=='m' else 'L'
    elif cmd in 'Cc':
      v=[float(x) for x in toks[i:i+6]]; i+=6
      b=cur if cmd=='c' else np.zeros(2)
      p1=b+v[0:2];p2=b+v[2:4];p3=b+v[4:6]
      out.append('C '+f(p1)+' '+f(p2)+' '+f(p3)); cur=p3; nodes+=1
    elif cmd in 'Ll':
      v=np.array([float(toks[i]),float(toks[i+1])]); i+=2
      cur=cur+v if cmd=='l' else v; out.append('L '+f(cur)); nodes+=1
  return ' '.join(out),nodes
svg=open('girl.svg').read()
res={}
for k in [k for k in Z.files if k!='fig']:
  d,n=trace(Z[k]); res[k]=n
  svg,c=re.subn(r'(<path\s+id="%s-fill"[^>]*?\sd=")[^"]*(")'%k, lambda m:m.group(1)+d+m.group(2), svg, flags=re.S)
  assert c==1,k
open('girl_new.svg','w').write(svg)
print(res)
