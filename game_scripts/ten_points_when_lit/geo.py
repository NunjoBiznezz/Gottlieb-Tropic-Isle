import xml.etree.ElementTree as ET,numpy as np
import os; ROOT=os.environ.get("REPO","..")
from svgpathtools import parse_path
from shapely.geometry import Polygon,MultiPolygon
from shapely.ops import unary_union
SRC=ROOT+'/stencils/LC monkeys.svg'
OX,OY=4.46*300,26.49*300
def paths():
  r=ET.parse(SRC).getroot(); return {p.get('id'):p.get('d') for p in r.iter('{http://www.w3.org/2000/svg}path')}
def subpolys(d,dx=OX,dy=OY,step=1.0):
  out=[]
  for sub in parse_path(d).continuous_subpaths():
    pts=[]
    for seg in sub:
      n=max(2,int(seg.length()/step)+1)
      for t in np.linspace(0,1,n,endpoint=False):
        z=seg.point(t); pts.append((z.real+dx,z.imag+dy))
    if len(pts)>2: out.append(Polygon(pts).buffer(0))
  return out
def filled(d,**k): return unary_union(subpolys(d,**k))
def evenodd(d,**k):
  ps=subpolys(d,**k); g=ps[0]
  for p in ps[1:]: g=g.symmetric_difference(p)
  return g
