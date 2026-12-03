"""Update the saved dwell-sheet reading: corrected rationale + supported artifact types only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')

from angleproof.library import Library

DATA = Path('/workspace/work/benchdata')
IDS = json.loads(Path('/workspace/work/board_ids.json').read_text())
BOARD_ID, RID = IDS['board_id'], IDS['dwell_sheet_reading']
lib = Library(DATA)

# Fresh write transaction (connect() defaults to read-only; write=True is required to commit).
with lib.connect(write=True) as db:
    row = db.execute('SELECT body, artifacts FROM reading WHERE id=?', (RID,)).fetchone()
    body, artifacts = json.loads(row['body']), json.loads(row['artifacts'])
    body['fields']['决定依据'] = (
        'R51-R54 为四次相互独立的教学回件，逐件判定、不跨件平均。两方向在核族中数学对称、保障界相同，'
        '取舍看“候选核须同时符合两张原刀口照且方向传递有同板实证”。采用 e-顶点核 (a=.2,e=.4) 精确复现两原照'
        '（残差<6e-15），rising 传递=1.00，由 R51 rising 同相=1.0000、正交=0 的满分签收实证背书；'
        '同核 falling 仅 0.20，与 R51 falling=0 退件自洽。对称的 d-顶点核保 falling（R52/R54 签收背书），'
        '但一套夹具只能取一边，按工卡授权保上斜细字 rising；R53 两方向支持仅 .75 待补，不能用于背书。'
    )
    body['fields']['回件判定汇总'] = {
        'R51': {'rising': '签收 1.0000', 'falling': '退 0.0000'},
        'R52': {'rising': '退 0.0000', 'falling': '签收 1.0000'},
        'R53': {'rising': '待补（支持.75）', 'falling': '待补（支持.75）'},
        'R54': {'rising': '退 0.0051', 'falling': '签收 1.0000'},
    }
    # keep only API-servable artifact types
    artifacts = [a for a in artifacts if Path(a).suffix in {'.png', '.pdf', '.csv', '.json'}]
    db.execute('UPDATE reading SET body=?, artifacts=? WHERE id=?',
               (json.dumps(body, ensure_ascii=False, separators=(',', ':')),
                json.dumps(artifacts, ensure_ascii=False, separators=(',', ':')), RID))
    # verify by re-reading in the same transaction style
    row2 = db.execute('SELECT artifacts FROM reading WHERE id=?', (RID,)).fetchone()
    print('stored artifacts:', json.loads(row2['artifacts']))

# write the full human sheet next to the bench data and into the work folder (not as an .md artifact)
sheet = Path('/workspace/work/驻留单-斜纹装夹.md').read_bytes()
Path(DATA / '驻留单-斜纹装夹.md').write_bytes(sheet)
print('human sheet copied to', DATA / '驻留单-斜纹装夹.md')
