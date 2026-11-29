# Smoothing zones for CR red girl (svg units). 0 = strong (default: arms, legs, torso, skirt sides), 1 = mild (keep detail), 2 = medium
import cv2,numpy as np
S=2
def poly(pts): return np.int32([(x*S,y*S) for x,y in pts])
MILD=[
 [(1560,90),(1960,90),(1960,600),(1560,600)],      # face
 [(1960,100),(2190,100),(2190,420),(1960,420)],    # flower
 [(1460,580),(2060,580),(2060,1360),(1460,1360)],  # lei
]
MEDIUM=[
 [(430,1330),(660,1330),(660,1700),(430,1700)],    # hand on knee
 [(0,2330),(200,2330),(200,2760),(0,2760)],        # left foot
 [(480,2820),(830,2820),(830,3127),(480,3127)],    # lower foot
 [(1950,1150),(2279,1150),(2279,1400),(1950,1400)],# right arm cut end
]
HAIR=[[(1480,0),(2279,0),(2279,800),(1480,800)]]  # hair outline: smooth lobes
SIGS=(22,3,9,15)   # strong, mild, medium, hair
def mild_mask(h,w):
  m=np.zeros((h,w),np.uint8)
  for p in HAIR: cv2.fillPoly(m,[poly(p)],3)
  for p in MEDIUM: cv2.fillPoly(m,[poly(p)],2)
  for p in MILD: cv2.fillPoly(m,[poly(p)],1)
  return m
def limb_mask(h,w,zone):  # where cream slivers / colour specks are trace noise
  return zone==0
