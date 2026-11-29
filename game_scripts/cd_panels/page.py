import cv2, numpy as np
W,Hh=1300,1640
OXc,OYc=115/300, 17.5+530/300   # C page origin on board, inches
HC=np.load('C_reg_H.npy'); HD=np.load('D_reg_H.npy')
# C_reg coords = board*300 - (0,17.5*300); D_reg = board*300 - (13.7*300, 17.5*300)
def T(tx,ty): return np.array([[1,0,tx],[0,1,ty],[0,0,1]],float)
postsC=np.array([(306.9,679.5),(927.2,1393.8),(298.7,1935.3),(655.6,992.4)])
postsD=np.array([(1071.1,663.8),(446.7,1377.7),(1079.1,1904.9),(720.4,977.5)])
pc=(postsC+[0,17.5*300])/300 - [OXc,OYc]          # inches in C page
pdb=(postsD+[13.7*300,17.5*300])/300               # board inches
# D page: x_board = OXd + (W/300 - x_page_mirror) ... D page is drawn mirrored: x_d_page = W/300 - x_c_page
OXd=np.mean(pdb[:,0]-(W/300-pc[:,0])); OYd=np.mean(pdb[:,1]-pc[:,1])
print('C page origin',OXc,OYc,' D page origin',OXd,OYd,' axis',(OXc+OXd+W/300)/2)
print('D residuals in',np.round(pdb-np.c_[OXd+W/300-pc[:,0],OYd+pc[:,1]],3))
cp=cv2.imread('CL C 10 points.jpg'); dp=cv2.imread('CR D 10 points.jpg')
MC=T(-OXc*300,-(OYc-17.5)*300)@HC
MD=T(-(OXd-13.7)*300,-(OYd-17.5)*300)@HD
c=cv2.warpPerspective(cp,MC,(W,Hh),flags=cv2.INTER_AREA); d=cv2.warpPerspective(dp,MD,(W,Hh),flags=cv2.INTER_AREA)
cv2.imwrite('C_page.png',c); cv2.imwrite('D_page.png',d); cv2.imwrite('D_page_mir.png',cv2.flip(d,1))
np.save('MC.npy',MC); np.save('MD.npy',MD)
open('origins.txt','w').write(f'{OXc} {OYc} {OXd} {OYd}\n')
print('C page posts px',np.round(pc*300,1))
