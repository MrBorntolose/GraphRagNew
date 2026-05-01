import argparse
import json
import os
import random
import sqlite3
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional
from collections import deque
import networkx as nx
import torch
from sentence_transformers import SentenceTransformer

# 🌟 opt-v3: 强制离线模式，防止模型加载时尝试联网
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 🌟 opt-v3: 使用本地缓存路径加载模型，避免联网超时
_BGE_LOCAL_PATH = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                                "models--BAAI--bge-small-en-v1.5", "snapshots",
                                "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")

# ==========================================
# 核心开关：SOTA 模式 (开启 KNN 语义连边)
# ==========================================
CLEAN_GRAPH_MODE = False
SEMANTIC_THRESHOLD = 0.65

chunk_embedder = None
CHUNK_DEVICE = None


def _get_chunk_embedder():
    global chunk_embedder, CHUNK_DEVICE
    if chunk_embedder is None and not CLEAN_GRAPH_MODE:
        print("正在加载 BGE-small 模型用于构建 KNN 语义连边...")
        CHUNK_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model_path = _BGE_LOCAL_PATH if os.path.isdir(_BGE_LOCAL_PATH) else 'BAAI/bge-small-en-v1.5'
        chunk_embedder = SentenceTransformer(_model_path).to(CHUNK_DEVICE)
    return chunk_embedder


def _ensure_repo_root_on_path() -> None:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(this_dir)
    if root not in sys.path:
        sys.path.insert(0, root)


_ensure_repo_root_on_path()

from experiments.ollama_client import OllamaConfig


@dataclass
class GraphSample:
    qid: str
    question: str
    nodes: List[str]
    node_titles: Dict[str, str]
    node_summaries: Dict[str, str]  # 全局摘要特征
    edges: List[dict]
    paths: List[dict]


def norm_title(title: str) -> str:
    t = title.strip().lower().replace("_", " ")
    return " ".join(t.split())


def get_para_offset(conn: sqlite3.Connection, title: str) -> Optional[int]:
    cur = conn.cursor()
    cur.execute("SELECT byte_offset FROM para_offset WHERE title_norm = ? LIMIT 1", (norm_title(title),))
    row = cur.fetchone()
    return row[0] if row else None


def read_para_at_offset(para_path: str, offset: int) -> dict:
    with open(para_path, "rb") as f:
        f.seek(offset)
        line = f.readline()
        return json.loads(line.decode("utf-8", errors="replace"))


def build_graph_for_sample(
        sample: dict,
        para_path: str,
        conn: sqlite3.Connection,
        rng: random.Random,
        max_nodes: int = 128,  # 提升节点容量
        max_depth: int = 4,
        max_paths: int = 128,  # 提升候选路径数量
        max_branch: int = 15,  # 增加分支宽度
        neg_per_pos: int = 3,
        use_ollama: bool = False,
        ollama_cfg: Optional[OllamaConfig] = None,
        skip_knn: bool = False
) -> GraphSample:
    qid = sample.get("_id", "unknown")
    question = sample.get("question", "")

    support_titles = set(sp[0] for sp in sample.get("supporting_facts", []))
    context_titles = [ctx[0] for ctx in sample.get("context", [])]

    nodes_set = set(context_titles)
    edges_list = []

    node_summaries = {}
    context_texts = []
    valid_context_titles = []

    # 1. 提取超链接并抽取长摘要 (释放 BGE 性能)
    for title in context_titles:
        offset = get_para_offset(conn, title)
        if offset is None: continue
        para_data = read_para_at_offset(para_path, offset)

        # 🌟 优化：提升视野至 1500 字符
        text = para_data.get("text", "")
        if not text and "sentences" in para_data:
            text = "".join(para_data["sentences"])

        node_summaries[title] = text[:1500]
        context_texts.append(text[:800])  # 相似度计算截断
        valid_context_titles.append(title)

        # 🌟 opt-v3 修复: 使用 mentions 字段（而非 hyperlinks/links，实际数据没有这些字段！）
        # mentions 格式: {'id': 0, 'start': 18, 'end': 24, 'ref_url': 'Title', 'sent_idx': 1}
        mentions = para_data.get("mentions", [])
        for m in mentions:
            target = m.get("ref_url", "")
            if isinstance(target, str) and target.strip():
                nodes_set.add(target)
                # 保存 anchor text 和 sent_idx 用于 evidence 三元组
                anchor = ""
                sent_idx = m.get("sent_idx", 0)
                sents = para_data.get("sentences", [])
                if sent_idx < len(sents):
                    try:
                        anchor = sents[sent_idx][m.get("start", 0):m.get("end", 0)]
                    except (IndexError, TypeError):
                        anchor = ""
                edges_list.append({
                    "src": title,
                    "dst": target,
                    "rel": "hyperlink",
                    "anchor": anchor,  # 🌟 opt-v3: 保存锚文本（关系描述）
                    "sent_idx": sent_idx  # 🌟 opt-v3: 保存句子索引
                })

        # 兼容旧格式（如果有 hyperlinks 字段）
        links = para_data.get("hyperlinks", []) or para_data.get("links", [])
        for link in links:
            target = link[1] if isinstance(link, list) and len(link) > 1 else link
            if isinstance(target, str) and target.strip():
                if target not in nodes_set:  # 避免重复
                    nodes_set.add(target)
                    edges_list.append({"src": title, "dst": target, "rel": "hyperlink"})

    # 优化：基于相似度矩阵的 KNN 稀疏连边
    if not skip_knn:
        embedder = _get_chunk_embedder()
    if not skip_knn and not CLEAN_GRAPH_MODE and embedder is not None and len(context_texts) > 1:
        with torch.no_grad():
            embs = embedder.encode(context_texts, convert_to_tensor=True, show_progress_bar=False)
            embs = torch.nn.functional.normalize(embs, p=2, dim=1)
            sim_matrix = torch.mm(embs, embs.t())

        for i in range(len(valid_context_titles)):
            k_val = min(5, len(valid_context_titles))
            scores, indices = torch.topk(sim_matrix[i], k=k_val)
            for score, j in zip(scores, indices):
                if i < j and score.item() > SEMANTIC_THRESHOLD:
                    edges_list.append(
                        {"src": valid_context_titles[i], "dst": valid_context_titles[j], "rel": "semantic_knn"})

    nodes_list = list(nodes_set)
    if len(nodes_list) > max_nodes:
        must_keep = list(support_titles & nodes_set)
        others = list(nodes_set - support_titles)
        rng.shuffle(others)
        nodes_list = must_keep + others[:max_nodes - len(must_keep)]

    final_nodes_set = set(nodes_list)
    final_edges = [e for e in edges_list if e["src"] in final_nodes_set and e["dst"] in final_nodes_set]

    # 2. 启发式 BFS 寻路
    graph_nx = nx.MultiDiGraph()
    for e in final_edges:
        # 给 hyperlink 更高的权重（数值越小权重越大）
        weight = 1 if e["rel"] == "hyperlink" else 2
        graph_nx.add_edge(e["src"], e["dst"], rel=e["rel"], weight=weight)

    start_nodes = [t for t in context_titles if t in final_nodes_set]
    if not start_nodes and final_nodes_set: start_nodes = [list(final_nodes_set)[0]]

    all_found_paths = []
    for start_node in start_nodes:
        queue = deque([[start_node]])
        while queue:
            path = queue.popleft()
            all_found_paths.append(path)
            if len(path) >= max_depth: continue

            cur = path[-1]
            if cur not in graph_nx: continue

            # 🌟 启发式选择：优先选择 hyperlink 邻居和在 support_titles 中的邻居
            neighbors = list(graph_nx.successors(cur))

            def neighbor_priority(n):
                score = 0
                if n in support_titles: score -= 10  # 最高优先级
                if any(d.get('rel') == 'hyperlink' for d in graph_nx.get_edge_data(cur, n).values()):
                    score -= 5  # 强逻辑优先级
                return score

            neighbors.sort(key=neighbor_priority)

            for nxt in neighbors[:max_branch]:
                if nxt not in path:
                    queue.append(path + [nxt])

    # ========================================================
    # 3. 动态平滑软标签 (Soft Labeling)
    # ========================================================
    total_golden = len(support_titles) if support_titles else 1
    final_paths = []

    seen_paths = set()
    for p in all_found_paths:
        p_tuple = tuple(p)
        if p_tuple in seen_paths: continue
        seen_paths.add(p_tuple)

        overlap = len(support_titles & set(p))
        soft_y = overlap / total_golden

        if soft_y > 0 or len(p) <= 2:
            final_paths.append({"nodes": p, "y": soft_y})

    # 实现 neg_per_pos: 对每条正路径采样不经过任何 support_title 的负路径
    if neg_per_pos > 0:
        neg_paths_pool = [p for p in final_paths if p["y"] == 0.0]
        pos_paths = [p for p in final_paths if p["y"] > 0.0]
        if neg_paths_pool and pos_paths:
            needed = min(len(pos_paths) * neg_per_pos, len(neg_paths_pool))
            rng.shuffle(neg_paths_pool)
            existing_neg = sum(1 for p in final_paths if p["y"] == 0.0)
            extra_neg = max(0, needed - existing_neg)
            for np_item in neg_paths_pool[:extra_neg]:
                final_paths.append(np_item)

    rng.shuffle(final_paths)

    return GraphSample(
        qid=qid,
        question=question,
        nodes=list(final_nodes_set),
        node_titles={n: n for n in final_nodes_set},
        node_summaries=node_summaries,
        edges=final_edges,
        paths=final_paths[:max_paths]
    )


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser()
    p.add_argument("--qa_json", type=str, required=True)
    p.add_argument("--para_jsonl", type=str, required=True)
    p.add_argument("--para_sqlite", type=str, required=True)
    p.add_argument("--out_jsonl", type=str, required=True)
    p.add_argument("--max_nodes", type=int, default=128)
    p.add_argument("--max_depth", type=int, default=4)
    p.add_argument("--max_paths", type=int, default=128)
    p.add_argument("--max_branch", type=int, default=15)
    p.add_argument("--neg_per_pos", type=int, default=3)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    conn = sqlite3.connect(args.para_sqlite)
    rng = random.Random(42)

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    out_f = open(args.out_jsonl, "w", encoding="utf-8")

    t0 = time.time()
    n = 0
    with open(args.qa_json, "r", encoding="utf-8") as f:
        data = json.load(f)
        if args.limit: data = data[:args.limit]

    for sample in data:
        try:
            g = build_graph_for_sample(
                sample=sample, para_path=args.para_jsonl, conn=conn, rng=rng,
                max_nodes=args.max_nodes, max_depth=args.max_depth,
                max_paths=args.max_paths, max_branch=args.max_branch
            )
            out_f.write(json.dumps({
                "_id": g.qid, "question": g.question, "nodes": g.nodes,
                "node_titles": g.node_titles, "node_summaries": g.node_summaries,
                "edges": g.edges, "paths": g.paths
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"[{n}] 正在处理，耗时: {time.time() - t0:.1f}s", file=sys.stderr)
        except Exception as e:
            continue

    out_f.close()
    conn.close()
    print(f"完成！生成 {n} 个增强图谱 -> {args.out_jsonl}")


if __name__ == "__main__":
    main()