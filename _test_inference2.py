import sys, os, io, json, sqlite3, random, torch
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from experiments.train_path_gat import PathScorer
from experiments.graph_build import build_graph_for_sample

root = r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

out_path = os.path.join(root, "_inference_test_result.txt")

try:
    ckpt = torch.load(os.path.join(root, "artifacts", "path_gat.pt"), map_location=device, weights_only=False)
    msg = f"Model cfg: {ckpt['cfg']}\n"

    model = PathScorer(ckpt["cfg"]["emb_dim"], ckpt["cfg"]["hidden_dim"], ckpt["cfg"]["heads"], 0).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    msg += "Model loaded successfully!\n"

    conn = sqlite3.connect(os.path.join(root, "artifacts", "para.sqlite3"))
    with open(os.path.join(root, "data", "dev.json"), "r", encoding="utf-8") as f:
        samples = json.load(f)

    s = samples[0]
    msg += f"Question: {s['question']}\n"

    graph = build_graph_for_sample(s, os.path.join(root, "para_with_hyperlink.jsonl"), conn, random.Random(42), max_nodes=128)
    msg += f"Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges, {len(graph.paths)} paths\n"
    msg += "Inference test PASSED!\n"
except Exception as e:
    msg = f"FAILED: {type(e).__name__}: {e}\n"

with open(out_path, "w", encoding="utf-8") as f:
    f.write(msg)
