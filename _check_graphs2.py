import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
data = [json.loads(l) for l in open(r'c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\artifacts\graphs_train.jsonl', 'r', encoding='utf-8') if l.strip()]
print(f'Graphs: {len(data)}')
print(f'Avg nodes: {sum(len(g["nodes"]) for g in data)/len(data):.1f}')
print(f'Avg edges: {sum(len(g["edges"]) for g in data)/len(data):.1f}')
print(f'Avg paths: {sum(len(g["paths"]) for g in data)/len(data):.1f}')
