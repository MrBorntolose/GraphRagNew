import sys, os, traceback
sys.path.insert(0, r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

out_path = r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_debug3.txt"

try:
    from experiments.train_path_gat import PathScorer
    msg = "PathScorer imported OK\n"
    from experiments.graph_build import build_graph_for_sample
    msg += "graph_build imported OK\n"
    from experiments.run_inference import _load_precomputed_embs, _get_emb_batch, _get_emb_for_text
    msg += "run_inference helpers imported OK\n"
except Exception as e:
    msg = f"IMPORT FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}\n"

with open(out_path, "w", encoding="utf-8") as f:
    f.write(msg)
