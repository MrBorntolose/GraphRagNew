import py_compile, os
exp_dir = os.path.dirname(os.path.abspath(__file__))
files = [
    os.path.join(exp_dir, "run_inference.py"),
    os.path.join(exp_dir, "graph_build.py"),
    os.path.join(exp_dir, "train_path_gat.py"),
    os.path.join(exp_dir, "ollama_client.py"),
]
for f in files:
    try:
        py_compile.compile(f, doraise=True)
        print(f"OK: {os.path.basename(f)}")
    except py_compile.PyCompileError as e:
        print(f"ERROR: {os.path.basename(f)}: {e}")
