import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path

LUMA = np.array([0.2126,0.7152,0.0722])
root = Path('/tmp/r51' if False else '/tmp/materials/r51')
# bright lines of rising source inside field
src = (np.asarray(Image.open(root/'rising-source.png').convert('RGB'),dtype=np.float64)/255)@LUMA
f = src[16:80,24:88]
# find a bright pixel and trace its bright line: where value is near max, check neighboring rows
thr = f > f.max()-5
ys, xs = np.nonzero(thr)
# slope dx/dy via least squares on bright points
A = np.vstack([ys, np.ones_like(ys)]).T
slope, intercept = np.linalg.lstsq(A, xs, rcond=None)[0]
print('rising-source bright-line slope dx/dy =', round(slope,3), '(positive => up-right / 上斜)')
src2 = (np.asarray(Image.open(root/'falling-source.png').convert('RGB'),dtype=np.float64)/255)@LUMA
f2 = src2[16:80,24:88]; thr2 = f2 > f2.max()-5
ys2, xs2 = np.nonzero(thr2)
slope2, _ = np.linalg.lstsq(np.vstack([ys2,np.ones_like(ys2)]).T, xs2, rcond=None)[0]
print('falling-source bright-line slope dx/dy =', round(slope2,3), '(negative => down-right / 下斜)')

# infer the realized fixture kernel from the returns and verify it lies in the Stage-A family
# transfer of e-vertex (a=.2,e=.4): rising=1, falling=.2
k = np.pi/4
for name,p in [('e-vertex (a=.2,e=.4)',[.2,0,0,0,.4]),('d-vertex (a=.2,d=.4)',[.2,0,0,.4,0])]:
    tr = p[0]+2*p[1]*np.cos(k)+2*p[2]*np.cos(k)+2*p[3]*np.cos(2*k)+2*p[4]
    tf = p[0]+2*p[1]*np.cos(k)+2*p[2]*np.cos(k)+2*p[3]+2*p[4]*np.cos(2*k)
    print(f'{name}: T_rise={tr:.3f} T_fall={tf:.3f}')
