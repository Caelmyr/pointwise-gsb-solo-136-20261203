"""Build and save the operator dwell sheet (驻留单) as an AngleProof reading."""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')

import numpy as np

from angleproof.archive import print_json
from angleproof.library import Library, Reading

DATA = Path('/workspace/work/benchdata')
IDS = json.loads(Path('/workspace/work/board_ids.json').read_text())
BOARD_ID = IDS['board_id']
STAGE_A = json.loads(Path('/workspace/work/stage_a_results.json').read_text())
STAGE_B = json.loads(Path('/workspace/work/stage_b_results.json').read_text())

# Chosen single fixture: e-vertex of the evidence polytope, supported by the return evidence.
P = {'a': 0.2, 'b': 0.0, 'c': 0.0, 'd': 0.0, 'e': 0.4}
kernel9 = np.array([
    [P['d'], P['b'], P['e']],
    [P['c'], P['a'], P['c']],
    [P['e'], P['b'], P['d']],
])
assert abs(kernel9.sum() - 1.0) < 1e-12
T_RISE = 1.0
T_FALL = 0.2

lib = Library(DATA)

# Collect all originals evidence (4 intake + 24 returns) via a quick board read.
board = lib.board(BOARD_ID)
all_source_ids = [s['id'] for s in board['sources']]

# Recheck verdict table ordered like the work card.
recheck_rows = []
for ret in ('R51', 'R52', 'R53', 'R54'):
    for direction in ('rising', 'falling'):
        r = STAGE_B[ret][direction]
        recheck_rows.append({
            '回件': ret,
            '方向': '上斜细字 rising' if direction == 'rising' else '下斜细线 falling',
            '共同支持率': r['joint_support_fraction'],
            '标样同相响应': r['source_inphase_response'],
            '净亮纹同相响应': r['net_inphase_response'],
            '正交分量(不计入)': r['net_quadrature_abs'],
            '同相传递比': r['inphase_transfer_ratio'],
            '判定': r['verdict'],
        })

# CSV bytes for the workstation (opens from Saved readings -> files).
buf = io.StringIO(newline='')
writer = csv.DictWriter(buf, fieldnames=list(recheck_rows[0].keys()))
writer.writeheader()
writer.writerows(recheck_rows)
recheck_csv = ('﻿' + buf.getvalue()).encode('utf-8')

dwell_csv = ('﻿回件,方向,微移dx,微移dy,驻留权重\n' + ''.join(
    f'本次装夹,上斜细字 rising 采用,{dx},{dy},{kernel9[dy + 1, dx + 1]:.2f}\n'
    for dy in (-1, 0, 1) for dx in (-1, 0, 1))).encode('utf-8')

reading = Reading('dwell-sheet', '斜纹装夹驻留单（本次采用：上斜细字 rising）')
# Attach all board originals for full byte-level provenance.
originals = [lib.load(BOARD_ID, sid) for sid in all_source_ids]
reading.include(*originals)

reading.fields = {
    '工卡': '斜纹复验工卡 work-card.md（合成教学原料）',
    '装夹模型': '3x3 整数原像素微移 (-1..1)^2；中心对称 w(-d)=w(d)；非负；总驻留=1',
    '证据方程数': 20680,
    '设计矩阵秩': f"{STAGE_A['rank']}/5（两张原照共定 3 个独立约束，核族留 2 维，加总驻留=1）",
    '线性模型最大拟合残差_luma': STAGE_A['fit_max_abs'],
    '可行核族顶点_(a,b,c,d,e)': STAGE_A['vertices'],
    '参数定义': 'a=w(0,0); b=w(±1,0); c=w(0,±1); d=w(-1,-1)=w(1,1); e=w(-1,1)=w(1,-1)',
    '上斜细字_rising_同相传递上下界': STAGE_A['bounds']['rising'],
    '下斜细线_falling_同相传递上下界': STAGE_A['bounds']['falling'],
    '两种同设能否同时过0.75': '不能：线性规划证伪（任一可行核都无法让两个方向同时 ≥0.75）',
    '本次采用方向': '上斜细字 rising (0.125,+0.125)',
    '未保住方向': '下斜细线 falling (0.125,-0.125)：本装夹下其同相传递仅 0.20，低于 0.75',
    '采用核_(a,b,c,d,e)': [P['a'], P['b'], P['c'], P['d'], P['e']],
    '采用核_3x3按dy行dx列': kernel9.tolist(),
    '采用核_rising传递': T_RISE,
    '采用核_falling传递': T_FALL,
    '决定依据': '回件实证：rising 可评两次均签收(R51/R54)、R52退、R53待补；falling 可评三次仅 R54 签收(R51/R52退)。'
                '两方向数学对称、界相同，按实证通过率保 rising。',
    '签收线': '同相传递 ≥ 0.75；共同原格支持 < 0.80 待补；支持充分而未过线退',
    '关联EdgeTarget原读': IDS['edge_readings'],
    '关联复检单': [item['reading_id'] for item in IDS['recheck_readings']],
}
reading.rows = [
    {'项目': 'rising 上斜细字 传递下界', '值': STAGE_A['bounds']['rising'][0]},
    {'项目': 'rising 上斜细字 传递上界', '值': STAGE_A['bounds']['rising'][1]},
    {'项目': 'falling 下斜细线 传递下界', '值': STAGE_A['bounds']['falling'][0]},
    {'项目': 'falling 下斜细线 传递上界', '值': STAGE_A['bounds']['falling'][1]},
    {'项目': '共同过线(均≥0.75)', '值': '不可行'},
    {'项目': '本次采用', '值': 'rising 上斜细字；采用核 e-顶点 (a=.2,e=.4)'},
]
reading.hints = [
    '工位照“采用核 3x3”设置九个微移驻留，权重和为 1；只装这一套。',
    '换印下斜细线须另换装夹；本单已明确本次不保 falling。',
    '回件复检只在工卡矩形 (24,16,64,64) 的共同有证原格内、扣同次 blank 后计同相分量。',
]
reading.files['recheck-verdicts.csv'] = recheck_csv
reading.files['dwell-weights-3x3.csv'] = dwell_csv
reading.files['dwell-sheet.json'] = print_json(reading.view())
reading.scope = {
    'intake_originals': IDS['sources'],
    'return_originals': IDS['returns'],
    'edge_readings': IDS['edge_readings'],
    'recheck_readings': [item['reading_id'] for item in IDS['recheck_readings']],
}
reading.state = {'request': {'tool': 'dwell-sheet', 'adopted_direction': 'rising',
                             'kernel_abcde': [P['a'], P['b'], P['c'], P['d'], P['e']]}}

with lib.connect():
    saved = lib.save(BOARD_ID, reading, '斜纹装夹驻留单（保上斜细字 rising）')
IDS['dwell_sheet_reading'] = saved['id']
Path('/workspace/work/board_ids.json').write_text(json.dumps(IDS, indent=2, ensure_ascii=False))
print('dwell sheet saved as reading', saved['id'])
print(json.dumps(reading.fields, indent=2, ensure_ascii=False))
