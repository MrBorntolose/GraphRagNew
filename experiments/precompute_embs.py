import os
import sys
import json
import torch
import time
from sentence_transformers import SentenceTransformer

# 🌟 opt-v3: 强制离线模式，防止模型加载时尝试联网
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 🌟 opt-v3: 使用本地缓存路径加载模型，避免联网超时
_BGE_LOCAL_PATH = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                                "models--BAAI--bge-small-en-v1.5", "snapshots",
                                "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")


def _ensure_repo_root_on_path() -> None:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(this_dir)
    if root not in sys.path:
        sys.path.insert(0, root)


_ensure_repo_root_on_path()


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    graphs_jsonl = os.path.join(root_dir, "artifacts", "graphs_train.jsonl")
    out_pt = os.path.join(root_dir, "artifacts", "precomputed_embs.pt")

    print("1. 正在扫描所有图谱，构建特征映射字典...")

    # 我们用一个字典来存储：Key是查字典的名字，Value是真正送去 BGE 的富文本
    text_to_embed_map = {}
    text_to_embed_map["self_loop"] = "self_loop"

    with open(graphs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)

            if "question" in g:
                q = g["question"]
                text_to_embed_map[q] = q

            # 🌟 优化 4：用“标题+摘要”替换原先干瘪的“标题”！
            node_titles = g.get("node_titles", {})
            node_summaries = g.get("node_summaries", {})
            for nid in g.get("nodes", []):
                title = node_titles.get(nid, nid)
                summ = node_summaries.get(title, "")
                if summ:
                    # Key 不变（保证 train_gat 能查到），但送给 BGE 的内容变丰富了
                    text_to_embed_map[title] = f"{title}: {summ}"
                else:
                    text_to_embed_map[title] = title

            for e in g.get("edges", []):
                rel = str(e.get("rel", "hyperlink")).strip()
                anchor = e.get("anchor", "")
                if anchor and rel == "hyperlink":
                    rich_rel = f"hyperlink: {anchor}"
                    text_to_embed_map[rich_rel] = rich_rel
                text_to_embed_map[rel] = rel

    keys_list = list(text_to_embed_map.keys())
    rich_texts_list = [text_to_embed_map[k] for k in keys_list]

    print(f"扫描完毕！共发现 {len(keys_list)} 条实体字典。")

    print("2. 正在加载 BGE-small 模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 🌟 opt-v3: 优先使用本地路径加载模型
    _model_path = _BGE_LOCAL_PATH if os.path.isdir(_BGE_LOCAL_PATH) else 'BAAI/bge-small-en-v1.5'
    embedder = SentenceTransformer(_model_path)

    print("3. 开始批量计算 富文本 Embedding...")
    t0 = time.time()
    # 🌟 opt-v3: 使用 GPU 加速，batch_size=256 适配 RTX 4080
    embs = embedder.encode(rich_texts_list, batch_size=256, convert_to_tensor=True, device=device,
                           show_progress_bar=True)
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)

    print("4. 正在组装字典并落盘...")
    # 把向量和最初的 Key 对应起来
    text2emb = {keys_list[i]: embs[i].cpu() for i in range(len(keys_list))}

    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(text2emb, out_pt)
    print(f"搞定！预计算完成，耗时 {time.time() - t0:.1f} 秒。已保存至: {out_pt}")


if __name__ == "__main__":
    main()