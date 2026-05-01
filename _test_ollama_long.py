import requests, json, time

prompt = """Answer this multi-hop question by reasoning through the documents step by step.

Documents:
[Numbered Wikipedia Document Excerpts]:
[Polish-Russian War (Film)::0] Polish-Russian War is a 2011 Polish comedy film directed by Xawery Zulawski.
[Polish-Russian War (Film)::1] The film is based on the novel by Dorota Maslowska.

Question: Who is the mother of the director of film Polish-Russian War (Film)?

Step 1: Identify the key entities and relations needed.
Step 2: Find the relevant facts from the documents.
Step 3: Chain the facts together to reach the answer.

Output JSON with your reasoning and the final answer:
{"answer": "exact entity name or yes/no", "evidence_ids": ["[Title::sent_idx]"], "evidence_triples": [["Title", "relation", "Entity"]]}

RULES: Answer must be a SINGLE entity name, date, yes, or no. No sentences. English only."""

start = time.time()
try:
    r = requests.post('http://localhost:11434/api/chat', 
        json={
            'model': 'qwen3:8b',
            'messages': [
                {'role': 'system', 'content': 'You are a precise multi-hop QA system. Respond ONLY in English. Output valid JSON only.'},
                {'role': 'user', 'content': prompt}
            ],
            'stream': False,
            'options': {'temperature': 0.5}
        }, 
        timeout=180)
    elapsed = time.time() - start
    resp = r.json()['message']['content']
    result = f"Status: {r.status_code}\nTime: {elapsed:.1f}s\nResponse: {resp[:500]}\n"
except Exception as e:
    elapsed = time.time() - start
    result = f"FAILED after {elapsed:.1f}s: {e}\n"

with open(r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_ollama_long_test.txt", "w") as f:
    f.write(result)
