import subprocess, os

env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}

proc = subprocess.Popen(
    [r"D:\python_env\Anaconda3\python.exe", "-u",
     r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\experiments\run_inference.py"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    cwd=r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main",
    env=env
)

out_path = r"C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_inference_log2.txt"
with open(out_path, "w", encoding="utf-8") as f:
    for line in proc.stdout:
        f.write(line)
        f.flush()

proc.wait()
with open(out_path, "a", encoding="utf-8") as f:
    f.write(f"\n=== EXIT CODE: {proc.returncode} ===\n")
