import json, urllib.request
ids = json.load(open('/workspace/work/board_ids.json'))
b = ids['board_id']
def get(p):
    with urllib.request.urlopen('http://127.0.0.1:19941'+p) as r:
        return json.loads(r.read())
d = get(f"/api/boards/{b}/readings/{ids['dwell_sheet_reading']}")
print('artifacts:', d['body']['artifacts'])
print('decision starts:', d['body']['fields']['决定依据'][:50])
print('summary present:', '回件判定汇总' in d['body']['fields'])
print('kernel 3x3:', d['body']['fields']['采用核_3x3按dy行dx列'])
for fn in d['body']['artifacts']:
    with urllib.request.urlopen(f"http://127.0.0.1:19941/api/boards/{b}/readings/{ids['dwell_sheet_reading']}/files/{fn}") as r:
        payload = r.read()
    print(' OK', fn, len(payload), r.headers.get_content_type())
# all 8 recheck readings open
for item in ids['recheck_readings']:
    rec = get(f"/api/boards/{b}/readings/{item['reading_id']}")
    assert rec['body']['fields']['verdict']
print('all 8 recheck readings open OK')
# board-level count
board = get(f'/api/boards/{b}')
print('board sources/readings:', len(board['sources']), len(board['readings']))
