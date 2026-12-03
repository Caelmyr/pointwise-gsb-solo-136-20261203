"""Import all R51-R54 return PNGs into the board through the live API."""
from __future__ import annotations

import json
from pathlib import Path

import urllib.request

BASE = 'http://127.0.0.1:19941'
ids = json.loads(Path('/workspace/work/board_ids.json').read_text())
board_id = ids['board_id']


def call(method: str, path: str, data=None, files=None):
    if files is not None:
        boundary = '----angleproof-boundary-2m8x4q'
        body = bytearray()
        for key, value in (data or {}).items():
            if value is None:
                continue
            body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
        for field, (filename, payload) in files.items():
            body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
                        f'Content-Type: image/png\r\n\r\n'.encode())
            body.extend(payload)
            body.extend(b'\r\n')
        body.extend(f'--{boundary}--\r\n'.encode())
        req = urllib.request.Request(BASE + path, data=bytes(body), method=method,
                                     headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    else:
        req = urllib.request.Request(BASE + path, data=json.dumps(data).encode(), method=method,
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


returns = ids.setdefault('returns', {})
for ret in ('R51', 'R52', 'R53', 'R54'):
    returns[ret] = {}
    for direction in ('rising', 'falling'):
        for kind in ('source', 'test', 'blank'):
            filename = f'{direction}-{kind}.png'
            local = Path(f'/tmp/materials/{ret.lower()}/{filename}')
            label = f'{ret} {direction} {kind}'
            rec = call('POST', f'/api/boards/{board_id}/sources',
                       data={'name': label, 'role': 'scan', 'angle': None},
                       files={'original': (filename, local.read_bytes())})
            returns[ret][f'{direction}-{kind}'] = rec['id']
            print('imported', label, rec['id'])

Path('/workspace/work/board_ids.json').write_text(json.dumps(ids, indent=2))
print('updated board_ids.json; total sources now', 4 + sum(len(v) for v in returns.values()))
