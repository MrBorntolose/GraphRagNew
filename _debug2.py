import sys, os, json, sqlite3, random, torch, traceback
sys.path.insert(0, r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

out_path = r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_debug_result.txt"
log_lines = []

def log(msg):
    log_lines.append(str(msg))

try:
    log("Step 1: Importing PathScorer...")
    from experiments.train_path_gat import PathScorer
    log("OK")

    log("Step 2: Loading model...")
    root = r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(root, "artifacts", "path_gat.pt"), map_location=device, weights_only=False)
    log(f"cfg: {ckpt['cfg']}")

    model = PathScorer(ckpt["cfg"]["emb_dim"], ckpt["cfg"]["hidden_dim"], ckpt["cfg"]["heads"], 0).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log("Model loaded OK")

    log("Step 3: Importing graph_build...")
    from experiments.graph_build import build_graph_for_sample
    log("OK")

    log("Step 4: Loading data...")
    conn = sqlite3.connect(os.path.join(root, "artifacts", "para.sqlite3"))
    with open(os.path.join(root, "data", "dev.json"), "r", encoding="utf-8") as f:
        samples = json.load(f)
    s = samples[0]
    log(f"Question: {s['question']}")

    log("Step 5: Building graph...")
    graph = build_graph_for_sample(s, os.path.join(root, "para_with_hyperlink.jsonl"), conn, random.Random(42), max_nodes=128)
    log(f"Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges, {len(graph.paths)} paths")

    log("Step 6: Importing run_inference helpers...")
    from experiments.run_inference import _load_precomputed_embs, _get_emb_batch, _get_emb_for_text
    log("OK")

    log("Step 7: Loading precomputed embs...")
    _load_precomputed_embs()
    log("OK")

    log("Step 8: Getting embeddings...")
    node_titles = [graph.node_titles.get(n, n) for n in graph.nodes]
    x = _get_emb_batch(node_titles)
    q_emb = _get_emb_for_text(s["question"])
    log(f"x: {x.shape}, q_emb: {q_emb.shape}")

    log("Step 9: Building edge tensors...")
    rel_list = list(set([str(e.get("rel", "hyperlink")) for e in graph.edges] + ["self_loop"]))
    rel_map = {r: v for r, v in zip(rel_list, _get_emb_batch(rel_list))}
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

    log("Step 10: Running model inference...")
    p_nodes = [[id2l[n] for n in p["nodes"] if n in id2l] for p in graph.paths if
               [id2l[n] for n in p["nodes"] if n in id2l]]
    p_nodes = [p for p in p_nodes if len(p) > 0]
    max_p = max(len(p) for p in p_nodes)
    p_tensor = torch.zeros((len(p_nodes), max_p), dtype=torch.long, device=device)
    p_mask = torch.zeros((len(p_nodes), max_p), device=device)
    for j, p in enumerate(p_nodes):
        p_tensor[j, :len(p)] = torch.tensor(p)
        p_mask[j, :len(p)] = 1.0

    with torch.no_grad():
        logits = model(x, torch.tensor(edges, device=device).t(), torch.stack(e_attrs),
                       p_tensor, p_mask, q_emb.expand(len(p_nodes), -1), q_emb.expand(len(graph.nodes), -1))
        scores = torch.sigmoid(logits).tolist()
    log(f"Scores: {scores[:5]}")
    log("ALL STEPS PASSED!")

except Exception as e:
    log(f"FAILED at some step: {type(e).__name__}: {e}")
    log(traceback.format_exc())

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
