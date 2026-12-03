import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.optimize import linprog

root = Path('/tmp/materials/intake')
def gray(name):
    return np.asarray(Image.open(root / name).convert('L'), dtype=np.float64)

tc, cc = gray('cross-columns-target.png'), gray('cross-columns-capture.png')
tr, cr = gray('cross-rows-target.png'), gray('cross-rows-capture.png')
H, W = tc.shape
interior = np.zeros((H, W), bool); interior[1:-1, 1:-1] = True

# evidence: all 9 source taps fully opaque. Targets are RGB (fully opaque), so every interior pixel qualifies.
def taps(t, dy, dx):
    return t[1+dy:H-1+dy, 1+dx:W-1+dx]

# 5 params order: a=(0,0); b=(±1,0); c=(0,±1); d=(±1,±1) same-sign; e=(+1,-1)&(-1,+1)
def sym_design(t):
    base = t[1:-1,1:-1]
    bcol = taps(t,-1,0)+taps(t,1,0)
    crow = taps(t,0,-1)+taps(t,0,1)
    ddiag = taps(t,-1,-1)+taps(t,1,1)
    eanti = taps(t,-1,1)+taps(t,1,-1)
    return np.stack([base, bcol, crow, ddiag, eanti], axis=-1)

A = np.vstack([sym_design(tc).reshape(-1,5), sym_design(tr).reshape(-1,5)])
y = np.concatenate([cc[interior], cr[interior]])
print('evidence equations:', A.shape[0])
# consistency residual of exact LS
p_ls, *_ = np.linalg.lstsq(A, y, rcond=None)
print('residual max abs of exact model:', np.abs(A@p_ls - y).max())
print('LS point (a,b,c,d,e):', np.round(p_ls, 6), 'sum=', p_ls.sum())

# Reduce to independent exact evidence equations via row reduction of augmented system
# Use normalized exact arithmetic-ish: find rows of constraints via QR on A^T
# Build equality constraints that every feasible p must satisfy: Ap = y
# For LP we keep all rows but linprog handles it; better: derive independent eqs via SVD rank.
U, s, Vt = np.linalg.svd(A, full_matrices=False)
rank = int((s > 1e-8).sum())
print('rank A =', rank, 'singular values:', np.round(s, 6))
# Independent equalities: take first `rank` rows of Vt-space... use orthonormal row basis
R = Vt[:rank]                      # rank x 5
rhs = (U[:, :rank].T * (1/s[:rank])) @ y if False else None
# project y: R p = U_r^T y (since A = U S Vt)
rhs = U[:, :rank].T @ y
print('independent equalities R p = rhs; rhs =', np.round(rhs, 6))

# Feasible polytope: R p = rhs, p >= 0.  (unit sum implied? check)
Aeq, beq = R, rhs
bounds5 = [(0, None)] * 5

def lp_extreme(c):
    r1 = linprog(c, A_eq=Aeq, b_eq=beq, bounds=bounds5, method='highs')
    r2 = linprog(-np.array(c), A_eq=Aeq, b_eq=beq, bounds=bounds5, method='highs')
    return r1, r2

# verify unit-sum is implied
rmin, rmax = lp_extreme(np.array([1.,1,1,1,1]))
print('sum range:', rmin.fun, -rmax.fun)

# frequency transfer vectors (p in order a,b,c,d,e)
c_rise  = np.array([1., 0., 0., 2*np.cos(np.pi/4), 2*np.cos(0.)])  # d: angle pi/4 ; e: angle 0
c_fall  = np.array([1., 0., 0., 2*np.cos(0.), 2*np.cos(np.pi/4)])
# rising : d pair angle pi/4, e pair angle 0
# falling: d pair angle 0, e pair angle pi/4
for name, vec in [('rising(0.125,0.125)', c_rise), ('falling(0.125,-0.125)', c_fall)]:
    lo, hi = lp_extreme(vec)
    print(f'\n{name}: transfer bounds [{lo.fun:.6f}, {-hi.fun:.6f}]')
    print('  min kernel params:', np.round(lo.x, 6), 'sum', round(lo.x.sum(),6))
    print('  max kernel params:', np.round(hi.x, 6), 'sum', round(hi.x.sum(),6))

# joint: does a feasible p exist with both >= 0.75?
feas = linprog(np.zeros(5), A_eq=Aeq, b_eq=beq,
               A_ub=-np.vstack([c_rise, c_fall]), b_ub=np.array([-0.75, -0.75]),
               bounds=bounds5, method='highs')
print('\njoint >=0.75 feasibility:', feas.status, feas.message)
if feas.success:
    print('joint-feasible example p =', np.round(feas.x, 6),
          ' t_rise=', round(c_rise@feas.x,6), ' t_fall=', round(c_fall@feas.x,6))

# analytic family check: parametrize full polytope vertices
# enumerate polytope vertices via LP over null space
N = Vt[rank:].T  # 5 x (5-rank) null directions
p0 = np.linalg.pinv(A) @ y
print('\nparticular p0 =', np.round(p0, 6))
print('null-space basis N:\n', np.round(N, 6))
# vertices: for each null coord z in 2D, polytope p0 + N z >= 0; enumerate via scipy geometry on z
import itertools
# halfspaces: N z >= -p0
M = N
h = -p0
# vertices are intersections of 2 active constraints (2D null space)
verts = []
for i, j in itertools.combinations(range(5), 2):
    Mi = M[[i,j], :]
    if abs(np.linalg.det(Mi)) < 1e-10: continue
    z = np.linalg.solve(Mi, h[[i,j]])
    p = p0 + M @ z
    if (p >= -1e-9).all():
        verts.append(p)
# dedup
uniq = []
for p in verts:
    if not any(np.allclose(p, q) for q in uniq): uniq.append(p)
print('\npolytope vertices (a,b,c,d,e):')
for p in uniq:
    p = np.clip(p, 0, None)
    print(' ', np.round(p,6), 't_rise=%.6f t_fall=%.6f' % (c_rise@p, c_fall@p))
