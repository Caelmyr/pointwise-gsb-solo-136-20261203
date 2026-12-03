import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path
root = Path('/tmp/materials/intake')
for nm in ('cross-columns-target.png','cross-rows-target.png'):
    a = np.asarray(Image.open(root/nm).convert('L'))
    print(nm, a.shape)
    gx = np.abs(np.diff(a.astype(float), axis=1, prepend=a[:, :1]))
    gy = np.abs(np.diff(a.astype(float), axis=0, prepend=a[:1, :]))
    cols = np.where(gx.sum(axis=0) > 0)[0]
    rows = np.where(gy.sum(axis=1) > 0)[0]
    print(' vertical-edge columns:', cols[:20], '...' if len(cols)>20 else '')
    print(' horizontal-edge rows:', rows[:20], '...' if len(rows)>20 else '')
    # print an ASCII thumbnail downsampled 4x
    small = a[::4, ::4]
    for r in small[:24]:
        print(''.join('#' if v>120 else '.' for v in r))
    print()
