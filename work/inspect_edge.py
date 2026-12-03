import json, urllib.request
from pathlib import Path
ids = json.loads(Path('/workspace/work/board_ids.json').read_text())
b = ids['board_id']
for pair, rid in ids['edge_readings'].items():
    with urllib.request.urlopen(f'http://127.0.0.1:19941/api/boards/{b}/readings/{rid}') as r:
        rec = json.loads(r.read())
    f = rec['body']['fields']
    print('='*20, pair)
    print('transfer:', json.dumps(f['transfer'], ensure_ascii=False))
    print('fitted_edge:', f['fitted_edge'], 'residual', f['model_residual_px'], 'anchors', f['anchors'])
    rows = rec['body']['rows']
    vals = [(r['offset_px'], r['luma'], r['samples']) for r in rows]
    print('first 6 ESF bins:', vals[:6])
    print('last 6 ESF bins:', vals[-6:])
    # luminance range across ESF
    lum = [v for _,v,_ in vals if v is not None]
    print('luma min/max:', min(lum), max(lum))
