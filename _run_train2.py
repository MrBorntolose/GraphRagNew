import subprocess, sys, os, time

env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}

proc = subprocess.Popen(
    [r"D:\python_env\Anaconda3\python.exe", "-u",
     r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\experiments\train_path_gat.py",
     "--graphs_jsonl", r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\artifacts\graphs_train.jsonl",
     "--precomputed_embs", r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\artifacts\precomputed_embs.pt",
     "--batch_size", "64", "--epochs", "50", "--lr", "2e-4", "--hidden_dim", "256", "--heads", "4",
     "--dropout", "0.15", "--patience", "10", "--subsample", "0.3", "--pos_weight", "2.0"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    cwd=r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main",
    env=env
)

out_path = r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_train_full_log.txt"
with open(out_path, "w", encoding="utf-8") as f:
    for line in proc.stdout:
        f.write(line)
        f.flush()

proc.wait()
with open(out_path, "a", encoding="utf-8") as f:
    f.write(f"\n=== EXIT CODE: {proc.returncode} ===\n")
