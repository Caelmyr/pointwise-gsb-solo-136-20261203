"""Stage B: recheck the independent teaching returns R51-R54 per the work card.

Rules from work-card.md:
 * Only native cells jointly supported (fully opaque alpha) by test AND blank
   count; the source PNGs are RGB and carry no alpha. If the joint supported
   fraction inside the card's rectangle is below 0.80 -> 待补 (hold for more).
 * Linear gray codes: subtract the same-run blank cell from the test cell.
 * Project the net bright fringe onto the corresponding source's in-phase
   carrier at the direction's frequency. A carrier shifted by a quarter period
   contributes zero (in-phase component only).
 * Pass (签收) when in-phase transfer >= 0.75 of the source's in-phase response;
   with adequate support but below the limit -> 退 (reject).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')

import numpy as np
from PIL import Image

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
FIELD = dict(x=24, y=16, w=64, h=64)
MIN_SUPPORT = 0.80
MIN_TRANSFER = 0.75
FREQ = {'rising': (0.125, 0.125), 'falling': (0.125, -0.125)}
SL = (slice(FIELD['y'], FIELD['y'] + FIELD['h']), slice(FIELD['x'], FIELD['x'] + FIELD['w']))
NY, NX = FIELD['h'], FIELD['w']


def load(path: Path):
    im = Image.open(path)
    arr = np.asarray(im)
    luma = (arr[..., :3].astype(np.float64) / 255.0) @ LUMA
    alpha = arr[..., 3] == 255 if arr.ndim == 3 and arr.shape[2] == 4 else np.ones(arr.shape[:2], bool)
    return luma, alpha


def carrier(direction: str):
    fx, fy = FREQ[direction]
    yy, xx = np.mgrid[0:NY, 0:NX]
    return np.exp(-2j * np.pi * (fx * xx + fy * yy))


def inphase_project(signal: np.ndarray, c: np.ndarray, mask: np.ndarray) -> complex:
    """Mean complex projection over jointly supported cells (DC removed)."""
    m = mask
    n = int(m.sum())
    s0 = signal[m].mean()
    c0 = c[m].mean()
    return ((signal[m] - s0) * (c[m] - c0).conj()).sum() / n


records = {}
for ret in ('R51', 'R52', 'R53', 'R54'):
    root = Path(f'/tmp/materials/{ret.lower()}')
    records[ret] = {}
    for direction in ('rising', 'falling'):
        src, src_alpha = load(root / f'{direction}-source.png')
        test, test_alpha = load(root / f'{direction}-test.png')
        blank, blank_alpha = load(root / f'{direction}-blank.png')
        joint = (src_alpha & test_alpha & blank_alpha)[SL]
        support_fraction = float(joint.mean())
        c = carrier(direction)
        s = src[SL]
        net = test[SL] - blank[SL]
        S = inphase_project(s, c, joint)
        N = inphase_project(net, c, joint)
        # In-phase (real) components relative to the source carrier; quadrature -> zero contribution.
        source_inphase = float(S.real)
        net_inphase = float(N.real)
        transfer = net_inphase / source_inphase if source_inphase != 0 else float('nan')
        if support_fraction < MIN_SUPPORT:
            verdict = 'hold-pending-support (待补)'
        elif transfer >= MIN_TRANSFER:
            verdict = 'accept (签收)'
        else:
            verdict = 'reject (退)'
        records[ret][direction] = {
            'supported_cells': int(joint.sum()),
            'field_cells': int(joint.size),
            'joint_support_fraction': round(support_fraction, 4),
            'source_inphase_response': round(source_inphase, 6),
            'net_inphase_response': round(net_inphase, 6),
            'net_quadrature_abs': round(abs(float(N.imag)), 6),
            'inphase_transfer_ratio': round(transfer, 6),
            'verdict': verdict,
        }

for ret, dirs in records.items():
    print('=' * 18, ret)
    for direction, r in dirs.items():
        print(f"  {direction:7s} support={r['joint_support_fraction']:.4f} "
              f"src={r['source_inphase_response']:.5f} net={r['net_inphase_response']:.5f} "
              f"quad={r['net_quadrature_abs']:.5f} ratio={r['inphase_transfer_ratio']:.4f} -> {r['verdict']}")

Path('/workspace/work/stage_b_results.json').write_text(json.dumps(records, indent=2, ensure_ascii=False))
print('\nsaved /workspace/work/stage_b_results.json')
