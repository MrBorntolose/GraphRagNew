import subprocess, sys
result = subprocess.run(
    [r"D:\python_env\Anaconda3\python.exe", 
     r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\experiments\train_path_gat.py",
     "--graphs_jsonl", r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\artifacts\graphs_train.jsonl",
     "--precomputed_embs", r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\artifacts\precomputed_embs.pt",
     "--batch_size", "64", "--epochs", "2", "--lr", "2e-4", "--hidden_dim", "256", "--heads", "4", "--dropout", "0.15", "--patience", "10"],
    capture_output=True, text=True, env={**__import__('os').environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    cwd=r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main"
)
with open(r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_train_output.txt", "w", encoding="utf-8") as f:
    f.write("=== STDOUT ===\n")
    f.write(result.stdout[-5000:] if len(result.stdout) > 5000 else result.stdout)
    f.write("\n=== STDERR ===\n")
    f.write(result.stderr[-5000:] if len(result.stderr) > 5000 else result.stderr)
    f.write(f"\n=== EXIT CODE: {result.returncode} ===\n")
