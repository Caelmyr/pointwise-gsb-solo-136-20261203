"""Stage A: recover the guaranteed dwell family from the two native target/photo pairs.

The work card states the fixture is a 3x3 integer-pixel displacement stage with
centrally symmetric dwell weights (w(-d)=w(d)), nonnegative and unit sum.  The
edge photo at every native pixel is the weighted sum of the target's nine
neighbours; pixels whose taps leave the original are not evidence.

Parameterization of the symmetric 3x3 kernel (5 dwell weights):
  a = w(0,0)
  b = w(-1,0) = w(1,0)            (horizontal neighbour pair)
  c = w(0,-1) = w(0,1)            (vertical neighbour pair)
  d = w(-1,-1) = w(1,1)           (same-sign diagonal pair)
  e = w(-1,1) = w(1,-1)           (opposite-sign diagonal pair)
Unit-sum constraint: a + 2b + 2c + 2d + 2e = 1.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')

import numpy as np
from PIL import Image
from scipy.optimize import linprog

ROOT = Path('/tmp/materials/intake')
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def gray(name: str) -> np.ndarray:
    rgb = np.asarray(Image.open(ROOT / name).convert('RGB'), dtype=np.float64) / 255.0
    return rgb @ LUMA


tc, cc = gray('cross-columns-target.png'), gray('cross-columns-capture.png')
tr, cr = gray('cross-rows-target.png'), gray('cross-rows-capture.png')
H, W = tc.shape

# Fully-evidenced interior: all nine taps exist and the RGB originals are fully opaque.
interior = np.zeros((H, W), bool)
interior[1:-1, 1:-1] = True
n_evidence = int(interior.sum()) * 2
print(f'image grid {W}x{H}; fully-evidenced interior equations per pair: {int(interior.sum())}; total {n_evidence}')


def taps(t: np.ndarray, dy: int, dx: int) -> np.ndarray:
    return t[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]


def sym_design(t: np.ndarray) -> np.ndarray:
    return np.stack([
        t[1:-1, 1:-1],                       # a
        taps(t, -1, 0) + taps(t, 1, 0),      # b pair
        taps(t, 0, -1) + taps(t, 0, 1),      # c pair
        taps(t, -1, -1) + taps(t, 1, 1),     # d pair
        taps(t, -1, 1) + taps(t, 1, -1),     # e pair
    ], axis=-1).reshape(-1, 5)


A = np.vstack([sym_design(tc), sym_design(tr)])
y = np.concatenate([cc[interior], cr[interior]])

# Exact-fit check of the linear model.
p_ls, residuals, rank, sv = np.linalg.lstsq(A, y, rcond=None)
fit_err = np.abs(A @ p_ls - y)
print(f'design rank = {rank}/5; model fit max |residual| = {fit_err.max():.3e} luma, RMS = {fit_err.std():.3e}')

# Independent exact evidence equalities via SVD: A = U S Vt -> V[:r] p = S^{-1} U[:r].T y
U, s, Vt = np.linalg.svd(A, full_matrices=False)
R = Vt[:rank]
beq = (U[:, :rank].T @ y) / s[:rank]
# Plus the card's explicit unit-sum constraint.
R = np.vstack([R, np.array([1.0, 2, 2, 2, 2])])
beq = np.append(beq, 1.0)
print('equality rows after adding unit-sum:', R.shape)

bounds5 = [(0.0, None)] * 5


def lp(cvec: np.ndarray):
    lo = linprog(cvec, A_eq=R, b_eq=beq, bounds=bounds5, method='highs')
    hi = linprog(-cvec, A_eq=R, b_eq=beq, bounds=bounds5, method='highs')
    assert lo.success and hi.success
    return lo.fun, -hi.fun, lo.x, hi.x


# Transfer of a sinusoid at frequency (fx, fy) cycles/px through kernel p:
# T(fx,fy) = a + 2b cos(2pi fx) + 2c cos(2pi fy)
#          + 2d cos(2pi(fx+fy)) + 2e cos(2pi(fx-fy))
k = np.pi / 4.0  # 2*pi*0.125
t_rise_vec = np.array([1.0, 2 * np.cos(k), 2 * np.cos(k),
                       2 * np.cos(2 * k), 2 * np.cos(0.0)])
t_fall_vec = np.array([1.0, 2 * np.cos(k), 2 * np.cos(k),
                       2 * np.cos(0.0), 2 * np.cos(2 * k)])

results = {}
for label, vec in (('rising', t_rise_vec), ('falling', t_fall_vec)):
    lo, hi, plo, phi = lp(vec)
    results[label] = (lo, hi, plo, phi)
    print(f'\n{label} f=(0.125,{0.125 if label=="rising" else -0.125}) transfer:')
    print(f'  lower bound {lo:.6f} at (a,b,c,d,e) = {np.round(plo, 6)}')
    print(f'  upper bound {hi:.6f} at (a,b,c,d,e) = {np.round(phi, 6)}')
    # exact feasibility check of the endpoint against the evidence equations
    print(f'  evidence residual at endpoint kernel: max {np.abs(A @ plo - y).max():.3e} / {np.abs(A @ phi - y).max():.3e}')

# Joint feasibility: both transfers >= 0.75.
joint = linprog(
    np.zeros(5), A_eq=R, b_eq=beq,
    A_ub=-np.vstack([t_rise_vec, t_fall_vec]), b_ub=np.array([-0.75, -0.75]),
    bounds=bounds5, method='highs',
)
print('\njoint >=0.75 feasibility:', joint.status == 0, joint.message)

# Enumerate the feasible polytope vertices in the 2D null space for an exact picture.
N = Vt[rank:].T  # 5x2 null basis of A
p0 = np.linalg.pinv(A) @ y
print('particular (not unit-sum) p0 =', np.round(p0, 6))
verts = []
for i, j in itertools.combinations(range(5), 2):
    Mi = N[[i, j], :]
    if abs(np.linalg.det(Mi)) < 1e-10:
        continue
    z = np.linalg.solve(Mi, -p0[[i, j]])
    p = p0 + N @ z
    if (p >= -1e-8).all() and abs(p @ np.array([1, 2, 2, 2, 2]) - 1.0) < 1e-7:
        p = np.clip(p, 0, None)
        if not any(np.allclose(p, q, atol=1e-7) for q in verts):
            verts.append(p)
print('\nfeasible polytope vertices (a,b,c,d,e) with exact unit sum:')
for p in verts:
    print(' ', np.round(p, 6),
          f't_rise={t_rise_vec @ p:.6f} t_fall={t_fall_vec @ p:.6f}')

# Empirical confirmation: convolve each vertex kernel with the targets and compare to photos.
def convolve3(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    w = np.array([[p[3] + p[4], 2 * p[1], p[3] + p[4]],
                  [2 * p[2], p[0], 2 * p[2]],
                  [p[3] + p[4], 2 * p[1], p[3] + p[4]]]) / 2.0
    # build full symmetric kernel directly from p semantics
    w = np.array([
        [p[3], p[1], p[4]],
        [p[2], p[0], p[2]],
        [p[4], p[1], p[3]],
    ])
    out = np.full_like(t, np.nan)
    out[1:-1, 1:-1] = sum(
        w[dy + 1, dx + 1] * t[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    )
    return out


print('\nvertex verification against both native photos (max abs luma error over evidenced pixels):')
for p in verts:
    e_col = np.abs(convolve3(tc, p)[interior] - cc[interior]).max()
    e_row = np.abs(convolve3(tr, p)[interior] - cr[interior]).max()
    print(f'  {np.round(p,6)} col {e_col:.2e} row {e_row:.2e} kernel sum {p @ np.array([1,2,2,2,2]):.8f}')

out = {
    'rank': int(rank),
    'fit_max_abs': float(fit_err.max()),
    'bounds': {k_: [float(v[0]), float(v[1])] for k_, v in results.items()},
    'joint_075_feasible': bool(joint.status == 0),
    'vertices': [np.round(v, 8).tolist() for v in verts],
    't_rise_at_vertices': [float(t_rise_vec @ v) for v in verts],
    't_fall_at_vertices': [float(t_fall_vec @ v) for v in verts],
}
Path('/workspace/work/stage_a_results.json').write_text(json.dumps(out, indent=2))
print('\nsaved /workspace/work/stage_a_results.json')
