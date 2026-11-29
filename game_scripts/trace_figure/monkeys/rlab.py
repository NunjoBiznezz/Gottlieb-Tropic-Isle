import cv2,numpy as np,json
rL=cv2.imread('rendL.png'); rg=cv2.imread('rend.png')
boxes=json.load(open('boxes.json')); x0,y0,x1,y1=boxes['green']
rL[y0:y1,x0:x1]=rg[y0:y1,x0:x1]
cv2.imwrite('rendL.png',rL)
refs={'wood':['c86a2e','b5551c','d9823f','a64e1e','e08a4a'],'white':['e4e6da','f4f4ee'],'skin':['e8ab8c','f0b898'],'red':['bb281f','d23a2a'],'green':['007a4c','0d6b45'],
 'yellow':['d2c559','dccd5c'],'black':['030303','221d17','3a3028'],'blue':['3fa6d0','2b8ab5']}
names=list(refs);R=[];C=[]
for i,n in enumerate(names):
  for hx in refs[n]:
    R.append(cv2.cvtColor(np.uint8([[[int(hx[4:6],16),int(hx[2:4],16),int(hx[0:2],16)]]]),cv2.COLOR_BGR2LAB)[0,0].astype(np.float32));C.append(i)
R=np.array(R);C=np.array(C)
lab=cv2.cvtColor(cv2.medianBlur(rL,3),cv2.COLOR_BGR2LAB).astype(np.float32); h,w=lab.shape[:2]
L=np.zeros((h,w),np.uint8)
for y in range(0,h,100):
  blk=lab[y:y+100].reshape(-1,1,3); L[y:y+100]=C[((blk-R.reshape(1,-1,3))**2).sum(2).argmin(1)].reshape(-1,w)
np.save('RL.npy',L); json.dump(names,open('names.json','w'))
pal={'wood':(40,100,200),'white':(240,240,240),'skin':(140,170,230),'red':(30,40,190),'green':(70,120,0),'yellow':(80,200,210),'black':(0,0,0),'blue':(210,160,60)}
vis=np.array([pal[n] for n in names],np.uint8)[L]
cv2.imwrite('RL_vis.jpg',cv2.resize(vis,None,fx=0.4,fy=0.4))
