"""Stage B recheck readings, built and saved through AngleProof's own Library.

For every (return, direction) pair we open the board's retained originals (the
exact stored oriented PNGs), restrict to the card rectangle, keep only cells
jointly opaque in test and blank, subtract the same-run blank, project the net
fringe onto the source's in-phase carrier and apply the card's thresholds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')

import numpy as np

from angleproof.imaging import LUMA, Rect, outline, to_png
from angleproof.library import Library, Reading

DATA = Path('/workspace/work/benchdata')
IDS = json.loads(Path('/workspace/work/board_ids.json').read_text())
BOARD_ID = IDS['board_id']
FIELD = Rect(24, 16, 64, 64)
MIN_SUPPORT = 0.80
MIN_TRANSFER = 0.75
FREQ = {'rising': (0.125, 0.125), 'falling': (0.125, -0.125)}
CN = {'rising': '上斜细字 rising (0.125,+0.125)', 'falling': '下斜细线 falling (0.125,-0.125)'}

lib = Library(DATA)
yy, xx = np.mgrid[0:FIELD.h, 0:FIELD.w]


def luma(frame):
    return (frame.rgb.astype(np.float64) / 255.0) @ LUMA


def support_png(mask: np.ndarray) -> bytes:
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask] = (80, 200, 120, 255)   # supported = green
    rgba[~mask] = (200, 70, 70, 255)   # unsupported = red
    return to_png(rgba)


def fringe_png(net: np.ndarray, mask: np.ndarray) -> bytes:
    scale = max(float(np.abs(net[mask]).max()), 1e-6)
    tone = np.clip(np.rint((net / scale) * 127 + 128), 0, 255).astype(np.uint8)
    rgba = np.repeat(tone[:, :, None], 4, axis=2)
    rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    return to_png(rgba)


def project(signal: np.ndarray, carrier: np.ndarray, mask: np.ndarray) -> complex:
    n = int(mask.sum())
    s0 = signal[mask].mean()
    c0 = carrier[mask].mean()
    return complex(((signal[mask] - s0) * np.conj(carrier[mask] - c0)).sum() / n)


saved_rows = []
with lib.connect():
    for ret in ('R51', 'R52', 'R53', 'R54'):
        for direction in ('rising', 'falling'):
            src_id = IDS['returns'][ret][f'{direction}-source']
            test_id = IDS['returns'][ret][f'{direction}-test']
            blank_id = IDS['returns'][ret][f'{direction}-blank']
            src, test, blank = (lib.load(BOARD_ID, i) for i in (src_id, test_id, blank_id))

            joint = (src.frame.valid & test.frame.valid & blank.frame.valid)[FIELD.slices]
            fraction = float(joint.mean())
            fx, fy = FREQ[direction]
            carrier = np.exp(-2j * np.pi * (fx * xx + fy * yy))

            s = luma(src.frame)[FIELD.slices]
            net = luma(test.frame)[FIELD.slices] - luma(blank.frame)[FIELD.slices]
            S, N = project(s, carrier, joint), project(net, carrier, joint)
            src_resp, net_resp = float(S.real), float(N.real)
            ratio = net_resp / src_resp

            if fraction < MIN_SUPPORT:
                verdict, rule = '待补 hold-pending-support', '共同支持 %.2f < 0.80' % fraction
            elif ratio >= MIN_TRANSFER:
                verdict, rule = '签收 accept', '同相传递 %.4f >= 0.75 且支持 %.2f >= 0.80' % (ratio, fraction)
            else:
                verdict, rule = '退 reject', '同相传递 %.4f < 0.75（支持 %.2f 充分）' % (ratio, fraction)

            reading = Reading('edge-transfer-recheck', f'{ret} {direction} 同相传递复检')
            reading.include(src, test, blank)
            reading.fields = {
                'return_card': ret,
                'direction': CN[direction],
                'field_native_px': FIELD.as_dict(),
                'frequency_cycles_per_native_px': [fx, fy],
                'joint_supported_cells': int(joint.sum()),
                'field_cells': int(joint.size),
                'joint_support_fraction': round(fraction, 4),
                'minimum_required_support': MIN_SUPPORT,
                'source_inphase_response': round(src_resp, 6),
                'blank_subtracted_net_inphase_response': round(net_resp, 6),
                'net_quadrature_component_abs': round(abs(float(N.imag)), 6),
                'inphase_transfer_ratio': round(ratio, 6),
                'minimum_required_transfer': MIN_TRANSFER,
                'verdict': verdict,
                'applied_rule': rule,
            }
            reading.rows = [{
                'return': ret, 'direction': direction,
                'joint_support_fraction': round(fraction, 4),
                'source_inphase': round(src_resp, 6),
                'net_inphase': round(net_resp, 6),
                'net_quadrature_abs': round(abs(float(N.imag)), 6),
                'transfer_ratio': round(ratio, 6),
                'verdict': verdict,
            }]
            reading.marks = [outline(FIELD, '工卡原矩形 x24 y16 w64 h64')]
            reading.files['joint-support-map.png'] = support_png(joint)
            reading.files['blank-subtracted-net-fringe.png'] = fringe_png(net, joint)
            reading.scope = {'return': ret, 'direction': direction,
                             'sources': {'source': src_id, 'test': test_id, 'blank': blank_id},
                             'field': FIELD.as_dict()}
            reading.hints = [
                '仅在 test 与 blank 共同不透明的原格计算；source 为 RGB 全幅有证。',
                '观察值已逐格扣除同次 blank；只保留与 source 同相的分量，正交（1/4 周期）分量不计入。',
                '共同支持 <0.80 待补；支持充分且同相传递 >=0.75 签收，否则退。',
            ]
            reading.state = {'request': {'tool': 'edge-transfer-recheck', 'return': ret, 'direction': direction}}
            saved = lib.save(BOARD_ID, reading, f'{ret} {CN[direction].split()[0]} 复检单')
            saved_rows.append((ret, direction, saved['id'], verdict, round(fraction, 4), round(ratio, 4)))
            print(f'{ret} {direction:7s} support={fraction:.4f} ratio={ratio:.4f} -> {verdict} [reading {saved["id"]}]')

IDS['recheck_readings'] = [
    {'return': r, 'direction': d, 'reading_id': rid, 'verdict': v, 'support': s, 'ratio': q}
    for r, d, rid, v, s, q in saved_rows
]
Path('/workspace/work/board_ids.json').write_text(json.dumps(IDS, indent=2, ensure_ascii=False))
print('saved', len(saved_rows), 'recheck readings')
