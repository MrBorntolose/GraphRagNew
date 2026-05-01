import requests, json
try:
    r = requests.post('http://localhost:11434/api/chat', 
        json={'model':'qwen3:8b','messages':[{'role':'user','content':'Say hello in one word'}],'stream':False}, 
        timeout=60)
    result = f"Status: {r.status_code}\nResponse: {r.json()['message']['content'][:200]}\n"
except Exception as e:
    result = f"FAILED: {e}\n"

with open(r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_ollama_test.txt", "w") as f:
    f.write(result)
