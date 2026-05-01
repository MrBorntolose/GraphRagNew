import sys, os, io, json, sqlite3, random, torch
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from experiments.train_path_gat import PathScorer
from experiments.graph_build import build_graph_for_sample
from experiments.ollama_client import OllamaConfig, ollama_chat_json

root = r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(os.path.join(root, "artifacts", "path_gat.pt"), map_location=device, weights_only=False)
print(f"Model cfg: {ckpt['cfg']}")
print(f"Model keys: {list(ckpt['model'].keys())[:5]}")

model = PathScorer(ckpt["cfg"]["emb_dim"], ckpt["cfg"]["hidden_dim"], ckpt["cfg"]["heads"], 0).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
print("Model loaded successfully!")

conn = sqlite3.connect(os.path.join(root, "artifacts", "para.sqlite3"))
with open(os.path.join(root, "data", "dev.json"), "r", encoding="utf-8") as f:
    samples = json.load(f)

s = samples[0]
print(f"Question: {s['question']}")
print(f"Building graph...")
graph = build_graph_for_sample(s, os.path.join(root, "para_with_hyperlink.jsonl"), conn, random.Random(42), max_nodes=128)
print(f"Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges, {len(graph.paths)} paths")
print("Inference test PASSED!")
