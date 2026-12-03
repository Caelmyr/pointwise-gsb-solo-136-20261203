"""Independent audit: recompute every claim from the raw material bytes."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')

import numpy as np
from PIL import Image

MAT = Path('/workspace/examples/edge-transfer-materials')
LUMA = np.array([0.2126, 0.7152, 0.0722])


def load_from_zip(zf: zipfile.ZipFile, name: str):
    with zf.open(name) as fh:
        im = Image.open(fh)
        arr = np.array(im.convert('RGBA'))
    return (arr[..., :3].astype(np.float64) / 255) @ LUMA, arr[..., 3] == 255


ok = True
def check(label, cond, detail=''):
    global ok
    print(('PASS' if cond else 'FAIL'), label, detail)
    ok = ok and cond


# ---- Stage A from the intake zip ----
with zipfile.ZipFile(MAT / 'native-orthogonal-edge-intake.zip') as zf:
    tc, ta = load_from_zip(zf, 'cross-columns-target.png')
    cc, ca = load_from_zip(zf, 'cross-columns-capture.png')
    tr, _ = load_from_zip(zf, 'cross-rows-target.png')
    cr, _ = load_from_zip(zf, 'cross-rows-capture.png')
check('intake alpha fully opaque', ta.all() and ca.all())

H, W = tc.shape
def taps(t, dy, dx):
    return t[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]

def design(t):
    return np.stack([t[1:-1, 1:-1], taps(t, -1, 0) + taps(t, 1, 0),
                     taps(t, 0, -1) + taps(t, 0, 1), taps(t, -1, -1) + taps(t, 1, 1),
                     taps(t, -1, 1) + taps(t, 1, -1)], -1).reshape(-1, 5)

A = np.vstack([design(tc), design(tr)])
y = np.concatenate([cc[1:-1, 1:-1].ravel(), cr[1:-1, 1:-1].ravel()])
p_ls, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
check('evidence model exact (residual < 1e-10 luma)', np.abs(A @ p_ls - y).max() < 1e-10,
      f"max={np.abs(A @ p_ls - y).max():.2e}")
check('design rank = 3', rank == 3, f'rank={rank}')

# The four claimed polytope vertices
vertices = [(0.0, 0.1, 0.1, 0.0, 0.3), (0.0, 0.1, 0.1, 0.3, 0.0),
            (0.2, 0.0, 0.0, 0.0, 0.4), (0.2, 0.0, 0.0, 0.4, 0.0)]
k = np.pi / 4
trv = np.array([1, 2*np.cos(k), 2*np.cos(k), 2*np.cos(2*k), 2.0])
tfv = np.array([1, 2*np.cos(k), 2*np.cos(k), 2.0, 2*np.cos(2*k)])
for p in vertices:
    p = np.array(p)
    check(f'vertex {tuple(p)} fits both photos',
          np.abs(A @ p - y).max() < 1e-10 and abs(p @ [1, 2, 2, 2, 2] - 1) < 1e-9)
rise_vals = [trv @ np.array(p) for p in vertices]
fall_vals = [tfv @ np.array(p) for p in vertices]
check('rising bounds [0.20, 1.00]', abs(min(rise_vals) - 0.2) < 1e-9 and abs(max(rise_vals) - 1.0) < 1e-9,
      f'{min(rise_vals):.4f}..{max(rise_vals):.4f}')
check('falling bounds [0.20, 1.00]', abs(min(fall_vals) - 0.2) < 1e-9 and abs(max(fall_vals) - 1.0) < 1e-9,
      f'{min(fall_vals):.4f}..{max(fall_vals):.4f}')
# no interior point of the polytope can reach 0.75 on both (check convex hull via vertices)
check('no vertex jointly >= 0.75', not any(r >= 0.75 and f >= 0.75 for r, f in zip(rise_vals, fall_vals)))

# ---- Stage B from each return zip ----
field = (slice(16, 80), slice(24, 88))
yy, xx = np.mgrid[0:64, 0:64]
summary = json.loads(Path('/workspace/work/stage_b_results.json').read_text())
for ret in ('R51', 'R52', 'R53', 'R54'):
    with zipfile.ZipFile(MAT / f'independent-paired-{ret}.zip') as zf:
        for direction in ('rising', 'falling'):
            src, sa = load_from_zip(zf, f'{direction}-source.png')
            test, ta = load_from_zip(zf, f'{direction}-test.png')
            blank, ba = load_from_zip(zf, f'{direction}-blank.png')
            joint = (sa & ta & ba)[field]
            frac = joint.mean()
            fx, fy = (0.125, 0.125) if direction == 'rising' else (0.125, -0.125)
            c = np.exp(-2j * np.pi * (fx * xx + fy * yy))
            net = (test - blank)[field]
            s = src[field]
            def proj(sig):
                n = joint.sum()
                return ((sig[joint] - sig[joint].mean()) * np.conj(c[joint] - c[joint].mean())).sum() / n
            ratio = float(proj(net).real / proj(s).real)
            stored = summary[ret][direction]
            check(f'{ret} {direction} support matches', abs(frac - stored['joint_support_fraction']) < 1e-9,
                  f'{frac:.4f}')
            check(f'{ret} {direction} ratio matches', abs(ratio - stored['inphase_transfer_ratio']) < 5e-5,
                  f'{ratio:.4f} vs stored {stored["inphase_transfer_ratio"]}')
            if frac < 0.8:
                expect = 'hold'
            elif ratio >= 0.75:
                expect = 'accept'
            else:
                expect = 'reject'
            check(f'{ret} {direction} verdict = {expect}', expect.split()[0] in stored['verdict'])

# ---- Chosen kernel realizes rising=1, falling=.2 and exactly reproduces both photos ----
chosen = np.array([0.2, 0.0, 0.0, 0.0, 0.4])
check('chosen kernel unit sum', abs(chosen @ [1, 2, 2, 2, 2] - 1) < 1e-12)
check('chosen kernel rising transfer = 1.00', abs(trv @ chosen - 1.0) < 1e-12)
check('chosen kernel falling transfer = 0.20', abs(tfv @ chosen - 0.20) < 1e-12)
check('chosen kernel reproduces both native photos', np.abs(A @ chosen - y).max() < 1e-10,
      f"max={np.abs(A @ chosen - y).max():.2e}")

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
