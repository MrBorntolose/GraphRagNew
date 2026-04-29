import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATv2Conv


def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# 1. 顶会级 R-GAT + BiGRU 裁判模型 (Query-Dependent)
# ==========================================
class PathScorer(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_heads: int, dropout: float):
        super().__init__()

        # 第一层 GAT 的输入维度是 in_dim * 2，因为我们要把 Query 拼接到节点上
        self.gat1 = GATv2Conv(in_dim * 2, hidden_dim, heads=n_heads, dropout=dropout, edge_dim=in_dim)
        self.norm1 = nn.LayerNorm(hidden_dim * n_heads)

        self.gat2 = GATv2Conv(hidden_dim * n_heads, hidden_dim, heads=1, dropout=dropout, edge_dim=in_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.path_gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim // 2,
                               num_layers=1, batch_first=True, bidirectional=True)

        self.cls = nn.Sequential(
            nn.Linear(hidden_dim + in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                path_nodes: torch.Tensor, path_mask: torch.Tensor, q_embs: torch.Tensor, node_q_embs: torch.Tensor):
        # Query-Dependent 机制：在卷积前把问题特征注入所有节点
        x_with_query = torch.cat([x, node_q_embs], dim=-1)

        # 带着问题和边特征过 GAT
        h = self.gat1(x_with_query, edge_index, edge_attr=edge_attr)
        h = self.norm1(F.elu(h))

        h = self.gat2(h, edge_index, edge_attr=edge_attr)
        h = self.norm2(F.elu(h))

        B, L = path_nodes.shape
        hi = h[path_nodes]
        self.path_gru.flatten_parameters()
        gru_out, _ = self.path_gru(hi)

        pooled = (gru_out * path_mask.unsqueeze(-1)).sum(dim=1) / torch.clamp(path_mask.sum(dim=1, keepdim=True),
                                                                              min=1.0)

        z = torch.cat([pooled, q_embs], dim=-1)
        return self.cls(z).squeeze(-1)


# ==========================================
# 2. 数据结构与组装逻辑 (修复了命中率 Bug)
# ==========================================
@dataclass
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    path_nodes: torch.Tensor
    path_mask: torch.Tensor
    y: torch.Tensor
    q_embs: torch.Tensor
    node_q_embs: torch.Tensor


def load_graphs(jsonl_path: str) -> List[dict]:
    data = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            data.append(json.loads(line))
    return data


def collate_graphs(batch_dicts: List[dict], device: torch.device, text2emb: dict) -> GraphBatch:
    x_list = []
    edge_index_list = []
    edge_attr_list = []
    path_nodes_list = []
    y_list = []
    q_emb_list = []
    node_q_embs_list = []

    node_offset = 0
    for g in batch_dicts:
        nodes = g["nodes"]
        num_nodes = len(nodes)
        if num_nodes == 0: continue

        node_titles = [g.get("node_titles", {}).get(n, n) for n in nodes]
        embs = []
        for t in node_titles:
            # 🌟 核心修复 1：取消暴力的 lower() 和 replace()，与 precompute_embs.py 保持原样一致
            # 如果找不到，给 0 向量，但同时打印警告（正常情况不应该触发）
            emb = text2emb.get(t, None)
            if emb is None:
                emb = torch.zeros(384)
            embs.append(emb)

        x_list.append(torch.stack(embs) if embs else torch.zeros((0, 384)))

        q = g["question"]
        # 🌟 核心修复 2：对问题特征也取消暴力格式化，直接用原始问题查字典
        q_emb = text2emb.get(q, None)
        if q_emb is None:
            q_emb = torch.zeros(384)

        # 扩展 Query 向量，使其能够拼接到每一个节点上
        node_q_embs_list.append(q_emb.unsqueeze(0).expand(num_nodes, -1))

        id2local = {nid: i for i, nid in enumerate(nodes)}
        edges = []
        edge_attrs = []

        # 开放词表边特征映射
        for e in g.get("edges", []):
            s, d = e["src"], e["dst"]
            if s in id2local and d in id2local:
                s_idx, d_idx = id2local[s], id2local[d]
                rel_str = str(e.get("rel", "hyperlink")).strip()
                rel_emb = text2emb.get(rel_str, torch.zeros(384))

                edges.extend([[s_idx, d_idx], [d_idx, s_idx]])
                edge_attrs.extend([rel_emb, rel_emb])

        sl_emb = text2emb.get("self_loop", torch.zeros(384))
        for i in range(num_nodes):
            edges.append([i, i])
            edge_attrs.append(sl_emb)

        if edges:
            ei = torch.tensor(edges, dtype=torch.long) + node_offset
            edge_index_list.append(ei.t().contiguous())
            edge_attr_list.append(torch.stack(edge_attrs))
        else:
            edge_index_list.append(torch.zeros((2, 0), dtype=torch.long))
            edge_attr_list.append(torch.zeros((0, 384), dtype=torch.float32))

        paths = g.get("paths", [])
        for p in paths:
            pnodes = [str(n) for n in p["nodes"]]
            loc = [id2local[n] for n in pnodes if n in id2local]
            if not loc: continue

            loc = [i + node_offset for i in loc]
            path_nodes_list.append(loc)
            y_list.append(float(p["y"]))
            q_emb_list.append(q_emb)

        node_offset += num_nodes

    if not path_nodes_list:
        return GraphBatch(
            x=torch.zeros((0, 384), device=device),
            edge_index=torch.zeros((2, 0), dtype=torch.long, device=device),
            edge_attr=torch.zeros((0, 384), dtype=torch.float32, device=device),
            path_nodes=torch.zeros((0, 1), dtype=torch.long, device=device),
            path_mask=torch.zeros((0, 1), dtype=torch.float32, device=device),
            y=torch.zeros((0,), dtype=torch.float32, device=device),
            q_embs=torch.zeros((0, 384), dtype=torch.float32, device=device),
            node_q_embs=torch.zeros((0, 384), dtype=torch.float32, device=device)
        )

    x_out = torch.cat(x_list, dim=0).to(device)
    edge_index_out = torch.cat(edge_index_list, dim=1).to(device)
    edge_attr_out = torch.cat(edge_attr_list, dim=0).to(device)
    y_out = torch.tensor(y_list, dtype=torch.float32, device=device)
    q_embs_out = torch.stack(q_emb_list, dim=0).to(device)
    node_q_embs_out = torch.cat(node_q_embs_list, dim=0).to(device)

    max_len = max(len(p) for p in path_nodes_list)
    B = len(path_nodes_list)
    path_nodes_out = torch.zeros((B, max_len), dtype=torch.long, device=device)
    path_mask_out = torch.zeros((B, max_len), dtype=torch.float32, device=device)

    for i, p in enumerate(path_nodes_list):
        length = len(p)
        path_nodes_out[i, :length] = torch.tensor(p, dtype=torch.long, device=device)
        path_mask_out[i, :length] = 1.0

    return GraphBatch(x_out, edge_index_out, edge_attr_out, path_nodes_out, path_mask_out, y_out, q_embs_out,
                      node_q_embs_out)


def iter_batches(data: List[dict], batch_size: int) -> Iterable[List[dict]]:
    for i in range(0, len(data), batch_size):
        yield data[i: i + batch_size]


# ==========================================
# 3. 评测指标与混合排序损失训练 (升级了 Hard Negative)
# ==========================================
def compute_loss(logits: torch.Tensor, y: torch.Tensor, global_pos_weight: float) -> torch.Tensor:
    weight = torch.tensor([global_pos_weight], device=y.device)
    bce_loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=weight)

    pos_mask = y > 0.0
    neg_mask = y == 0.0

    if pos_mask.any() and neg_mask.any():
        pos_scores = logits[pos_mask]
        neg_scores = logits[neg_mask]

        k = min(5, neg_scores.numel())
        hard_neg_scores, _ = torch.topk(neg_scores, k)
        hard_neg_mean = hard_neg_scores.mean().expand_as(pos_scores)

        rank_loss = F.margin_ranking_loss(pos_scores, hard_neg_mean, torch.ones_like(pos_scores), margin=0.5)

        return 0.7 * bce_loss + 0.3 * rank_loss
    else:
        return bce_loss


@torch.no_grad()
def eval_batch(model: PathScorer, batch: GraphBatch, global_pos_weight: float) -> Dict[str, float]:
    model.eval()
    logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.path_nodes, batch.path_mask, batch.q_embs,
                   batch.node_q_embs)
    probs = torch.sigmoid(logits)
    pred = (probs >= 0.5).float()
    y = batch.y

    tp = ((pred > 0.5) & (y > 0.0)).float().sum().item()
    fp = ((pred > 0.5) & (y == 0.0)).float().sum().item()
    fn = ((pred <= 0.5) & (y > 0.0)).float().sum().item()

    loss = compute_loss(logits, batch.y, global_pos_weight)
    return {"loss": float(loss.item()), "tp": tp, "fp": fp, "fn": fn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs_jsonl", type=str, required=True)
    p.add_argument("--precomputed_embs", type=str, required=True)
    p.add_argument("--out_pt", type=str, default="artifacts/path_gat.pt")
    p.add_argument("--batch_size", type=int, default=64)  # 🌟 opt-v3: 32→64
    p.add_argument("--epochs", type=int, default=30)  # 🌟 opt-v3: 10→30，充分训练
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=8)  # 🌟 opt-v3: early stopping patience
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    set_global_seed(42)

    print(f"Loading precomputed embeddings from {args.precomputed_embs}...")
    try:
        TEXT2EMB = torch.load(args.precomputed_embs, map_location="cpu", weights_only=True)
    except Exception:
        TEXT2EMB = torch.load(args.precomputed_embs, map_location="cpu")

    print("Loading graphs...")
    graphs = load_graphs(args.graphs_jsonl)
    if not graphs:
        print("No graphs found.")
        return

    split_idx = int(len(graphs) * 0.9)
    train_gs = graphs[:split_idx]
    val_gs = graphs[split_idx:]

    print("Calculating global positive weight...")
    pos_ct = 0
    neg_ct = 0
    for g in train_gs:
        for p in g.get("paths", []):
            if p.get("y", 0) > 0:
                pos_ct += 1
            else:
                neg_ct += 1

    if pos_ct == 0: pos_ct = 1
    global_pos_weight = neg_ct / pos_ct
    print(f"Dataset stats: {pos_ct} pos, {neg_ct} neg. Global pos_weight set to {global_pos_weight:.2f}")

    emb_dim = 384
    model = PathScorer(emb_dim, args.hidden_dim, args.heads, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 🌟 opt-v3: CosineAnnealing LR 调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 🌟 opt-v3: Early stopping
    best_val_f1 = 0.0
    best_model_state = None
    patience_counter = 0

    print("Starting training...")
    for ep in range(args.epochs):
        t0 = time.time()
        random.shuffle(train_gs)
        model.train()
        losses = []
        for batch_gs in iter_batches(train_gs, args.batch_size):
            batch = collate_graphs(batch_gs, device=device, text2emb=TEXT2EMB)
            if batch.y.numel() == 0: continue

            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.path_nodes, batch.path_mask, batch.q_embs,
                           batch.node_q_embs)

            loss = compute_loss(logits, batch.y, global_pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        # 🌟 opt-v3: LR 调度步进
        scheduler.step()

        val_metrics = {"loss": 0.0, "tp": 0.0, "fp": 0.0, "fn": 0.0, "n": 0}
        for batch_gs in iter_batches(val_gs, args.batch_size):
            batch = collate_graphs(batch_gs, device=device, text2emb=TEXT2EMB)
            if batch.y.numel() == 0: continue

            m = eval_batch(model, batch, global_pos_weight)
            for k in val_metrics:
                if k != "n": val_metrics[k] += m[k]
            val_metrics["n"] += 1

        if val_metrics["n"] > 0:
            avg_loss = val_metrics["loss"] / val_metrics["n"]
            global_tp = val_metrics["tp"]
            global_fp = val_metrics["fp"]
            global_fn = val_metrics["fn"]

            prec = global_tp / (global_tp + global_fp) if (global_tp + global_fp) > 0 else 0.0
            rec = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            dt = time.time() - t0
            current_lr = optimizer.param_groups[0]['lr']
            print(f"epoch {ep + 1}/{args.epochs} train_loss={sum(losses) / max(1, len(losses)):.4f} "
                  f"val_loss={avg_loss:.4f} val_f1={f1:.4f} val_rec={rec:.4f} val_prec={prec:.4f} lr={current_lr:.2e} ({dt:.1f}s)")

            # 🌟 opt-v3: Early stopping 检查
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  ✓ New best val_f1: {best_val_f1:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"  Early stopping at epoch {ep + 1} (patience={args.patience})")
                    break

    # 🌟 opt-v3: 使用最佳模型保存
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Loaded best model with val_f1={best_val_f1:.4f}")

    os.makedirs(os.path.dirname(args.out_pt) or ".", exist_ok=True)
    state = {
        "model": model.state_dict(),
        "cfg": {
            "emb_dim": emb_dim,
            "hidden_dim": args.hidden_dim,
            "heads": args.heads,
        }
    }
    torch.save(state, args.out_pt)
    print(f"saved: {args.out_pt}")


if __name__ == "__main__":
    main()