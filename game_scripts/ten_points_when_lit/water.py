import cv2,numpy as np,json
import os; ROOT=os.environ.get("REPO","..")
im=cv2.imread(ROOT+'/images/LC monkeys rectified.jpg')
hsv=cv2.cvtColor(cv2.GaussianBlur(im,(5,5),0),cv2.COLOR_BGR2HSV); h,s,v=[x.astype(int) for x in cv2.split(hsv)]
yel=(h>=15)&(h<=36)&(s>90)&(v>140)
OX,OY=4.46*300,26.49*300
out={}
for nm,(x0,x1,y0,y1) in {'L':(4,55,990,1110),'R':(2735,2795,980,1100)}.items():
  P=[]
  for x in range(x0,x1):
    col=yel[y0:y1,x]
    for y in range(6,len(col)-10):
      if not col[y-6:y].any() and col[y:y+10].all(): P.append((x+0.5+OX,y0+y+OY)); break
  P=np.array(P); A=np.c_[P[:,0],np.ones(len(P))]; m,b=np.linalg.lstsq(A,P[:,1],rcond=None)[0]
  res=P[:,1]-(m*P[:,0]+b)
  print(nm,len(P),'slope deg %.1f'%np.degrees(np.arctan(m)),'rms %.2f'%res.std(), 'y at ends',(m*P[0,0]+b)/300,(m*P[-1,0]+b)/300)
  out[nm]=[m,b]
json.dump(out,open('water.json','w'))
