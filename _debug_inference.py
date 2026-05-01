import sys, os, io, json, sqlite3, random, torch, traceback
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from experiments.train_path_gat import PathScorer
from experiments.graph_build import build_graph_for_sample

root = r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

out_path = os.path.join(root, "_inference_debug.txt")
log_lines = []

def log(msg):
    log_lines.append(msg)
    print(msg)

try:
    ckpt = torch.load(os.path.join(root, "artifacts", "path_gat.pt"), map_location=device, weights_only=False)
    log(f"Model cfg: {ckpt['cfg']}")

    model = PathScorer(ckpt["cfg"]["emb_dim"], ckpt["cfg"]["hidden_dim"], ckpt["cfg"]["heads"], 0).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log("Model loaded successfully!")

    conn = sqlite3.connect(os.path.join(root, "artifacts", "para.sqlite3"))
    with open(os.path.join(root, "data", "dev.json"), "r", encoding="utf-8") as f:
        samples = json.load(f)

    s = samples[0]
    qid, q_text = s["_id"], s["question"]
    log(f"Question: {q_text}")

    graph = build_graph_for_sample(s, os.path.join(root, "para_with_hyperlink.jsonl"), conn, random.Random(42), max_nodes=128)
    log(f"Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges, {len(graph.paths)} paths")

    node_titles = [graph.node_titles.get(n, n) for n in graph.nodes]
    log(f"Node titles sample: {node_titles[:3]}")

    from experiments.run_inference import _load_precomputed_embs, _get_emb_batch, _get_emb_for_text
    _load_precomputed_embs()

    x = _get_emb_batch(node_titles)
    log(f"x shape: {x.shape}")

    q_emb = _get_emb_for_text(q_text)
    log(f"q_emb shape: {q_emb.shape}")

    rel_list = list(set([str(e.get("rel", "hyperlink")) for e in graph.edges] + ["self_loop"]))
    rel_map = {r: v for r, v in zip(rel_list, _get_emb_batch(rel_list))}
    log(f"rel_list: {rel_list}")

    edges, e_attrs = [], []
    id2l = {n: idx for idx, n in enumerate(graph.nodes)}
    for e in graph.edges:
        if e["src"] in id2l and e["dst"] in id2l:
            u, v = id2l[e["src"]], id2l[e["dst"]]
            edges.extend([[u, v], [v, u]])
            e_attrs.extend([rel_map.get(e.get("rel", "hyperlink"))] * 2)
    for j in range(len(graph.nodes)):
        edges.append([j, j])
        e_attrs.append(rel_map["self_loop"])

    log(f"edges: {len(edges)}, e_attrs: {len(e_attrs)}")

    if graph.paths and edges:
        p_nodes = [[id2l[n] for n in p["nodes"] if n in id2l] for p in graph.paths if
                   [id2l[n] for n in p["nodes"] if n in id2l]]
        log(f"p_nodes count: {len(p_nodes)}")

        if p_nodes:
            max_p = max(len(p) for p in p_nodes)
            p_tensor = torch.zeros((len(p_nodes), max_p), dtype=torch.long, device=device)
            p_mask = torch.zeros((len(p_nodes), max_p), device=device)
            for j, p in enumerate(p_nodes):
                p_tensor[j, :len(p)] = torch.tensor(p)
                p_mask[j, :len(p)] = 1.0

            log(f"p_tensor shape: {p_tensor.shape}, p_mask shape: {p_mask.shape}")
            log(f"edge_index shape: {torch.tensor(edges, device=device).t().shape}")
            log(f"e_attrs shape: {torch.stack(e_attrs).shape}")
            log(f"q_emb expanded path: {q_emb.expand(len(p_nodes), -1).shape}")
            log(f"q_emb expanded node: {q_emb.expand(len(graph.nodes), -1).shape}")

            with torch.no_grad():
                logits = model(x, torch.tensor(edges, device=device).t(), torch.stack(e_attrs),
                               p_tensor, p_mask, q_emb.expand(len(p_nodes), -1), q_emb.expand(len(graph.nodes), -1))
                scores = torch.sigmoid(logits).tolist()

            log(f"Scores sample: {scores[:5]}")
            log("Inference PASSED!")
        else:
            log("No valid path nodes")
    else:
        log("No paths or edges")

except Exception as e:
    log(f"FAILED: {type(e).__name__}: {e}")
    log(traceback.format_exc())

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
