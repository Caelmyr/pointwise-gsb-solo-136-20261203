import sys, json, urllib.request
sys.path.insert(0,'/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
# R53 hole locations within the card rectangle
for direction in ('rising','falling'):
    for kind in ('test','blank'):
        a = np.asarray(Image.open(f'/tmp/materials/r53/{direction}-{kind}.png'))[...,3]
        holes = np.argwhere(a==0)
        in_field = [(int(y),int(x)) for y,x in holes if 16<=y<80 and 24<=x<88]
        print(f'r53 {direction}-{kind}: {len(holes)} transparent px total, {len(in_field)} inside card rect')
# verify the saved R53 rising reading via API equals the raw computation
ids=json.load(open('/workspace/work/board_ids.json'))
b=ids['board_id']
rid=next(i['reading_id'] for i in ids['recheck_readings'] if i['return']=='R53' and i['direction']=='rising')
with urllib.request.urlopen(f'http://127.0.0.1:19941/api/boards/{b}/readings/{rid}') as r:
    rec=json.loads(r.read())
print('\nsaved R53 rising fields:', json.dumps(rec['body']['fields'], ensure_ascii=False, indent=1))
