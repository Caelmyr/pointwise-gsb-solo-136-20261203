import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path

root = Path('/tmp/materials/intake')
def gray(name):
    return np.asarray(Image.open(root / name).convert('L'), dtype=np.float64)

tc = gray('cross-columns-target.png')
cc = gray('cross-columns-capture.png')
tr = gray('cross-rows-target.png')
cr = gray('cross-rows-capture.png')
H, W = tc.shape
print('shape', tc.shape)
for nm, a in [('col-target', tc), ('col-capture', cc), ('row-target', tr), ('row-capture', cr)]:
    print(nm, 'unique count', len(np.unique(a)), 'sample row32 cols0..15:', np.round(a[32, :16], 2))
print()
# look at vertical structure: mean across rows of columns target
print('col-target col means (first 24):', np.round(tc.mean(axis=0)[:24], 2))
print('row-target row means (first 24):', np.round(tr.mean(axis=1)[:24], 2))
print()
# check capture = convolution of target with some 3x3 symmetric kernel?
# Build design matrix from target
pairs = [('columns', tc, cc), ('rows', tr, cr)]
for nm, t, c in pairs:
    diff = c - t
    print(nm, 'capture-target residual: max abs', np.abs(diff).max(), 'rms', diff.std())
