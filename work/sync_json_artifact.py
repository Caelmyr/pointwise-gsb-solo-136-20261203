import json, sqlite3, sys
from pathlib import Path
sys.path.insert(0,'/workspace'); sys.path.insert(0,'/opt/pointwise-env/site-packages')
from angleproof.archive import print_json
ids = json.load(open('/workspace/work/board_ids.json'))
RID = ids['dwell_sheet_reading']; DATA = Path('/workspace/work/benchdata')
db = sqlite3.connect(DATA/'bench.sqlite3'); db.row_factory = sqlite3.Row
body = json.loads(db.execute('SELECT body FROM reading WHERE id=?',(RID,)).fetchone()['body'])
out = DATA/'boards'/ids['board_id']/'readings'/RID/'dwell-sheet.json'
out.write_bytes(print_json(body))
print('regenerated', out, out.stat().st_size, 'bytes')
