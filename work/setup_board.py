"""Drive the live AngleProof HTTP API: board, intake imports, native Edge target readings."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import urllib.request

BASE = 'http://127.0.0.1:19941'
INTAKE = Path('/tmp/materials/intake')


def call(method: str, path: str, data=None, files=None):
    url = BASE + path
    if files is not None:
        boundary = '----angleproof-boundary-7f3k9d'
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
        req = urllib.request.Request(url, data=bytes(body), method=method,
                                     headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    else:
        req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                     method=method, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main() -> None:
    board = call('POST', '/api/boards', {'name': '斜纹装夹复验板 Edge transfer R51-R54',
                                         'note': '同一3x3对称装夹；两正交实尺目标+原照；回件R51-R54'})
    board_id = board['id']
    print('board', board_id)

    sources = [
        ('cross-columns-target.png', 'columns 实尺目标 (垂直刀口)', 'target'),
        ('cross-columns-capture.png', 'columns 方向原照', 'photo'),
        ('cross-rows-target.png', 'rows 实尺目标 (水平刀口)', 'target'),
        ('cross-rows-capture.png', 'rows 方向原照', 'photo'),
    ]
    ids = {}
    for filename, name, role in sources:
        payload = (INTAKE / filename).read_bytes()
        rec = call('POST', f'/api/boards/{board_id}/sources',
                   data={'name': name, 'role': role, 'angle': '0'},
                   files={'original': (filename, payload)})
        ids[filename] = rec['id']
        print('source', filename, rec['id'], role)

    # Native Edge target readings on fully-evidenced fields around each knife edge.
    fields = {
        'columns': {'x': 38, 'y': 12, 'w': 36, 'h': 72},   # vertical edge at x=56
        'rows': {'x': 20, 'y': 30, 'w': 72, 'h': 36},      # horizontal edge at y=48
    }
    edge_readings = {}
    for pair, direction, target_file, capture_file, fld in [
        ('columns', 'vertical', 'cross-columns-target.png', 'cross-columns-capture.png', fields['columns']),
        ('rows', 'horizontal', 'cross-rows-target.png', 'cross-rows-capture.png', fields['rows']),
    ]:
        report = call('POST', f'/api/boards/{board_id}/run/edge-target', {
            'source': ids[target_file],
            'photo': ids[capture_file],
            'field': fld,
            'direction': direction,
            'aperture_px': 9,
            'subpixels': 4,
        })
        token = report['token']
        saved = call('POST', f'/api/boards/{board_id}/readings', {'token': token,
                     'name': f'Edge target 原读 - {pair}（{direction}刀口，全有证内格）'})
        edge_readings[pair] = saved['id']
        tr = report['fields']['transfer']
        print(f'edge-target {pair}: usable={tr.get("usable")} mtf50={tr.get("mtf50_cycles_per_px")} '
              f'nyquist={tr.get("nyquist_mtf")} anchors={report["fields"]["anchors"]} '
              f'bins={report["fields"]["supported_intensity_bins"]} -> saved {saved["id"]}')

    Path('/workspace/work/board_ids.json').write_text(json.dumps(
        {'board_id': board_id, 'sources': ids, 'edge_readings': edge_readings, 'fields': fields}, indent=2))
    print('saved board ids -> /workspace/work/board_ids.json')


if __name__ == '__main__':
    main()
