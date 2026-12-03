import json, urllib.request
from pathlib import Path
ids = json.loads(Path('/workspace/work/board_ids.json').read_text())
b = ids['board_id']
def get(path):
    with urllib.request.urlopen('http://127.0.0.1:19941'+path) as r:
        return json.loads(r.read())
board = get(f'/api/boards/{b}')
print('board:', board['name'])
print('sources:', len(board['sources']), 'readings:', len(board['readings']))
for rd in board['readings']:
    print(' -', rd['kind'], '|', rd['name'])
# verify the dwell sheet opens with all artifacts
d = get(f"/api/boards/{b}/readings/{ids['dwell_sheet_reading']}")
print('\ndwell sheet artifacts:', d['body']['artifacts'])
print('dwell sheet originals count:', len(d['body']['originals']))
# verify one recheck reading artifact is downloadable via the saved-files endpoint
rid = ids['recheck_readings'][0]['reading_id']
rec = get(f'/api/boards/{b}/readings/{rid}')
print('\nsample recheck', rec['name'], 'artifacts:', rec['body']['artifacts'])
for fn in rec['body']['artifacts']:
    with urllib.request.urlopen(f'http://127.0.0.1:19941/api/boards/{b}/readings/{rid}/files/{fn}') as r:
        data = r.read()
    print('  downloadable', fn, len(data), 'bytes', r.headers.get_content_type())
# edge target reading files
er = get(f"/api/boards/{b}/readings/{ids['edge_readings']['columns']}")
print('\nedge-target columns artifacts:', er['body']['artifacts'])
