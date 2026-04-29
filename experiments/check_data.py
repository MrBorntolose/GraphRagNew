import json, sys, io, sqlite3, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

conn = sqlite3.connect(os.path.join(root, 'artifacts', 'para.sqlite3'))
cur = conn.cursor()

data = json.load(open(os.path.join(root, 'data', 'dev.json'), 'r', encoding='utf-8'))
