import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path

root = Path('/tmp/materials/intake')
def gray(name):
    return np.asarray(Image.open(root / name).convert('L'), dtype=np.float64)

tc, cc = gray('cross-columns-target.png'), gray('cross-columns-capture.png')
tr, cr = gray('cross-rows-target.png'), gray('cross-rows-capture.png')
H, W = tc.shape

# shifts: capture[y,x] = sum over (dy,dx) in {-1,0,1}^2 of w[dy,dx] * target[y+dy, x+dx]
# valid where all 9 neighbors exist
interior = np.zeros((H, W), bool); interior[1:-1, 1:-1] = True

def design(t):
    cols = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(np.roll(t, -dy, axis=0), -dx, axis=1)
            cols.append(shifted)
    A = np.stack(cols, axis=-1)  # H,W,9
    return A

# symmetry: w(-dy,-dx)=w(dy,dx); 5 params:
# a=w(0,0); b=w(1,0)=w(-1,0); c=w(0,1)=w(0,-1); d=w(1,1)=w(-1,-1); e=w(1,-1)=w(-1,1)
# map kernel index (dy,dx):
# index = (dy+1)*3+(dx+1)
sym_map = {  # param -> list of flat indices
 'a': [4],
 'b': [1, 7],          # (-1,0),(1,0)
 'c': [3, 5],          # (0,-1),(0,1)
 'd': [0, 8],          # (-1,-1),(1,1)
 'e': [2, 6],          # (-1,1),(1,-1)
}
def sym_design(t):
    A9 = design(t)
    blocks = []
    for p in ('a','b','c','d','e'):
        blocks.append(A9[..., sym_map[p]].sum(axis=-1))
    return np.stack(blocks, axis=-1)  # H,W,5

Acol = sym_design(tc)[interior]
Arow = sym_design(tr)[interior]
ycol = cc[interior]
yrow = cr[interior]
print('Acol shape', Acol.shape, 'Arow shape', Arow.shape)

# exact fit? least squares jointly
A = np.vstack([Acol, Arow]); y = np.concatenate([ycol, yrow])
coef, res, rank, sv = np.linalg.lstsq(A, y, rcond=None)
print('lstsq params a,b,c,d,e =', coef, 'rank', rank)
pred = A @ coef
print('joint residual max abs', np.abs(pred-y).max(), 'rms', (pred-y).std())

# per-image LS
for nm, Ai, yi in [('cols', Acol, ycol), ('rows', Arow, yrow)]:
    p, _, rk, _ = np.linalg.lstsq(Ai, yi, rcond=None)
    err = Ai @ p - yi
    print(nm, 'params', np.round(p, 6), 'rank', rk, 'resid max', np.abs(err).max())

# Check unweighted 9-param fit to see whether the true kernel itself is symmetric as ground truth
def design9_fit(t, c):
    A9 = design(t)[interior]; yy = c[interior]
    p, _, rk, _ = np.linalg.lstsq(A9, yy, rcond=None)
    err = A9 @ p - yy
    print('9-param resid max', np.abs(err).max(), 'rank', rk)
    print(np.round(p.reshape(3,3), 4))
print('--- columns free 3x3 ---'); design9_fit(tc, cc)
print('--- rows free 3x3 ---'); design9_fit(tr, cr)
