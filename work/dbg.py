import json, sqlite3
db = sqlite3.connect('/workspace/work/benchdata/bench.sqlite3')
db.row_factory = sqlite3.Row
row = db.execute("SELECT body FROM reading WHERE id='80d3ef5a9dd24f04'").fetchone()
body = json.loads(row['body'])
print('stored decision starts:', body['fields']['决定依据'][:60])
print('has 回件判定汇总:', '回件判定汇总' in body['fields'])
print('artifacts in body:', body['artifacts'])
# check WAL files
import os
for f in os.listdir('/workspace/work/benchdata'):
    print(f, os.path.getsize('/workspace/work/benchdata/'+f) if os.path.isfile('/workspace/work/benchdata/'+f) else '<dir>')
