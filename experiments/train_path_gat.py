import argparse
import json
import math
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


class EdgeTypeEncoder(nn.Module):
    def __init__(self, num_edge_types: int, edge_dim: int, out_dim: int):
        super().__init__()
        self.type_emb = nn.Embedding(num_edge_types, out_dim)
        self.proj = nn.Linear(edge_dim + out_dim, out_dim)

    def forward(self, edge_attr: torch.Tensor, edge_type_ids: torch.Tensor) -> torch.Tensor:
        type_feat = self.type_emb(edge_type_ids)
        combined = torch.cat([edge_attr, type_feat], dim=-1)
        return self.proj(combined)


class QueryAwareGatedFusion(nn.Module):
    def __init__(self, node_dim: int, q_dim: int, dropout: float):
        super().__init__()
        self.q_proj = nn.Linear(q_dim, node_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(node_dim * 2, node_dim),
            nn.Sigmoid()
        )
        self.value_net = nn.Sequential(
            nn.Linear(node_dim * 2, node_dim),
            nn.GELU()
        )
        self.norm = nn.LayerNorm(node_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        q_feat = self.q_proj(q_emb)
        combined = torch.cat([node_features, q_feat], dim=-1)
        gate = self.gate_net(combined)
        value = self.value_net(combined)
        out = node_features + gate * self.dropout(value)
        return self.norm(out)


class MultiHopPathEncoder(nn.Module):
    def __init__(self, hidden_dim: int, q_dim: int, dropout: float):
        super().__init__()
        self.q_proj = nn.Linear(q_dim, hidden_dim)
        self.transition_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.start_transition = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.trans_norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim * 3, hidden_size=hidden_dim // 2,
            num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.pos_emb = nn.Embedding(32, hidden_dim)
        self.hop_gate = nn.Linear(hidden_dim, hidden_dim)
        self.q_gate = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, path_node_features: torch.Tensor, path_mask: torch.Tensor,
                q_emb: torch.Tensor) -> torch.Tensor:
        B, L, D = path_node_features.shape

        positions = torch.arange(L, device=path_node_features.device).unsqueeze(0).expand(B, -1)
        pos_feat = self.pos_emb(positions.clamp(max=31))
        path_input = path_node_features + torch.sigmoid(self.hop_gate(pos_feat)) * pos_feat

        q_feat = self.q_proj(q_emb).unsqueeze(1).expand(B, L, -1)
        q_gate = torch.sigmoid(self.q_gate(q_feat))
        path_input = path_input * q_gate + q_feat * (1 - q_gate)

        if L > 1:
            node_i = path_input[:, :-1, :]
            node_j = path_input[:, 1:, :]
            transitions = self.transition_mlp(torch.cat([node_i, node_j], dim=-1))
            transitions = self.trans_norm(transitions)
            start = self.start_transition.unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
            transitions = torch.cat([start, transitions], dim=1)
        else:
            transitions = self.start_transition.unsqueeze(0).unsqueeze(0).expand(B, L, -1)

        gru_input = torch.cat([path_input, transitions, q_feat], dim=-1)

        self.gru.flatten_parameters()
        gru_out, _ = self.gru(gru_input)

        attn_weights = self.attn_pool(gru_out).squeeze(-1)
        attn_weights = attn_weights.masked_fill(path_mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=1)
        pooled = (gru_out * attn_weights.unsqueeze(-1)).sum(dim=1)

        first_valid = path_mask.bool().int().argmax(dim=1)
        first_node = gru_out[torch.arange(B, device=gru_out.device), first_valid]
        last_valid = (path_mask.cumsum(dim=1) == path_mask.sum(dim=1, keepdim=True)).int().argmax(dim=1)
        last_node = gru_out[torch.arange(B, device=gru_out.device), last_valid]

        out = pooled + 0.3 * (first_node + last_node)
        return self.out_norm(self.out_proj(out))


class PathQueryInteraction(nn.Module):
    def __init__(self, path_dim: int, q_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.path_proj = nn.Linear(path_dim, hidden_dim)
        self.q_proj = nn.Linear(q_dim, hidden_dim)
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Sigmoid()
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU()
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, path_feat: torch.Tensor, q_feat: torch.Tensor) -> torch.Tensor:
        p = self.path_proj(path_feat)
        q = self.q_proj(q_feat)
        bilinear_out = self.bilinear(p, q)
        combined = torch.cat([p, q, bilinear_out], dim=-1)
        gate = self.gate(combined)
        value = self.value(combined)
        out = p + gate * self.dropout(value)
        return self.norm(out)


class PathScorer(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_heads: int, dropout: float, num_edge_types: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.q_proj = nn.Linear(in_dim, in_dim)
        self.node_proj = nn.Linear(in_dim, in_dim)
        self.edge_encoder = EdgeTypeEncoder(num_edge_types, in_dim, in_dim)

        self.gat1 = GATv2Conv(in_dim * 2, hidden_dim, heads=n_heads, dropout=dropout, edge_dim=in_dim)
        self.norm1 = nn.LayerNorm(hidden_dim * n_heads)

        self.gat2 = GATv2Conv(hidden_dim * n_heads, hidden_dim, heads=n_heads, dropout=dropout, edge_dim=in_dim)
        self.norm2 = nn.LayerNorm(hidden_dim * n_heads)

        self.gat3 = GATv2Conv(hidden_dim * n_heads, hidden_dim, heads=1, dropout=dropout, edge_dim=in_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.res_proj1 = nn.Linear(in_dim * 2, hidden_dim * n_heads)
        self.res_proj2 = nn.Linear(hidden_dim * n_heads, hidden_dim * n_heads)
        self.res_proj3 = nn.Linear(hidden_dim * n_heads, hidden_dim)

        jk_in_dim = hidden_dim * n_heads + hidden_dim * n_heads + hidden_dim
        self.jk_proj = nn.Sequential(
            nn.Linear(jk_in_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.jk_norm = nn.LayerNorm(hidden_dim)

        self.q_node_fusion = QueryAwareGatedFusion(hidden_dim, in_dim, dropout=dropout)

        self.node_importance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.path_encoder = MultiHopPathEncoder(hidden_dim, in_dim, dropout=dropout)

        self.path_query_interact = PathQueryInteraction(hidden_dim, in_dim, hidden_dim, dropout=dropout)

        self.path_len_emb = nn.Embedding(16, hidden_dim // 4)
        self.cls = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim // 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                path_nodes: torch.Tensor, path_mask: torch.Tensor, q_embs: torch.Tensor,
                node_q_embs: torch.Tensor, edge_type_ids: torch.Tensor = None):
        x_proj = self.node_proj(x)
        q_proj = self.q_proj(node_q_embs)
        x_with_query = torch.cat([x_proj, q_proj], dim=-1)

        if edge_type_ids is not None:
            edge_attr = self.edge_encoder(edge_attr, edge_type_ids)

        h1 = self.gat1(x_with_query, edge_index, edge_attr=edge_attr)
        h1 = self.norm1(F.elu(h1)) + self.res_proj1(x_with_query)

        h2 = self.gat2(h1, edge_index, edge_attr=edge_attr)
        h2 = self.norm2(F.elu(h2)) + self.res_proj2(h1)

        h3 = self.gat3(h2, edge_index, edge_attr=edge_attr)
        h3 = self.norm3(F.elu(h3)) + self.res_proj3(h2)

        h = self.jk_norm(self.jk_proj(torch.cat([h1, h2, h3], dim=-1)))

        h = self.q_node_fusion(h, node_q_embs)

        node_imp_logits = self.node_importance_head(h).squeeze(-1)

        B, L = path_nodes.shape
        hi = h[path_nodes]
        pooled = self.path_encoder(hi, path_mask, q_embs)

        interact_feat = self.path_query_interact(pooled, q_embs)

        path_lengths = path_mask.sum(dim=1).long().clamp(min=1, max=15)
        len_feat = self.path_len_emb(path_lengths)

        z = torch.cat([pooled, interact_feat, len_feat], dim=-1)
        path_scores = self.cls(z).squeeze(-1)

        return path_scores, node_imp_logits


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
    edge_type_ids: torch.Tensor
    node_labels: torch.Tensor


EDGE_TYPE_MAP = {
    "hyperlink": 0,
    "semantic_knn": 1,
    "self_loop": 2,
    "related_to": 3,
}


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
    edge_type_list = []
    path_nodes_list = []
    y_list = []
    q_emb_list = []
    node_q_embs_list = []
    node_label_list = []

    node_offset = 0
    for g in batch_dicts:
        nodes = g["nodes"]
        num_nodes = len(nodes)
        if num_nodes == 0: continue

        node_titles = [g.get("node_titles", {}).get(n, n) for n in nodes]
        embs = []
        for t in node_titles:
            emb = text2emb.get(t, None)
            if emb is None:
                emb = torch.zeros(384)
            embs.append(emb)

        x_list.append(torch.stack(embs) if embs else torch.zeros((0, 384)))

        q = g["question"]
        q_emb = text2emb.get(q, None)
        if q_emb is None:
            q_emb = torch.zeros(384)

        node_q_embs_list.append(q_emb.unsqueeze(0).expand(num_nodes, -1))

        support_titles = set()
        for sp in g.get("supporting_facts", []):
            if isinstance(sp, list) and len(sp) > 0:
                support_titles.add(str(sp[0]))
        node_labels = torch.zeros(num_nodes, dtype=torch.float32)
        for idx, n in enumerate(nodes):
            if str(n) in support_titles or str(g.get("node_titles", {}).get(n, n)) in support_titles:
                node_labels[idx] = 1.0
        node_label_list.append(node_labels)

        id2local = {nid: i for i, nid in enumerate(nodes)}
        edges = []
        edge_attrs = []
        edge_types = []

        for e in g.get("edges", []):
            s, d = e["src"], e["dst"]
            if s in id2local and d in id2local:
                s_idx, d_idx = id2local[s], id2local[d]
                rel_str = str(e.get("rel", "hyperlink")).strip()
                rel_emb = text2emb.get(rel_str, torch.zeros(384))
                etype = EDGE_TYPE_MAP.get(rel_str, 0)

                edges.extend([[s_idx, d_idx], [d_idx, s_idx]])
                edge_attrs.extend([rel_emb, rel_emb])
                edge_types.extend([etype, etype])

        sl_emb = text2emb.get("self_loop", torch.zeros(384))
        for i in range(num_nodes):
            edges.append([i, i])
            edge_attrs.append(sl_emb)
            edge_types.append(EDGE_TYPE_MAP["self_loop"])

        if edges:
            ei = torch.tensor(edges, dtype=torch.long) + node_offset
            edge_index_list.append(ei.t().contiguous())
            edge_attr_list.append(torch.stack(edge_attrs))
            edge_type_list.append(torch.tensor(edge_types, dtype=torch.long))
        else:
            edge_index_list.append(torch.zeros((2, 0), dtype=torch.long))
            edge_attr_list.append(torch.zeros((0, 384), dtype=torch.float32))
            edge_type_list.append(torch.zeros((0,), dtype=torch.long))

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
            node_q_embs=torch.zeros((0, 384), dtype=torch.float32, device=device),
            edge_type_ids=torch.zeros((0,), dtype=torch.long, device=device),
            node_labels=torch.zeros((0,), dtype=torch.float32, device=device)
        )

    x_out = torch.cat(x_list, dim=0).to(device)
    edge_index_out = torch.cat(edge_index_list, dim=1).to(device)
    edge_attr_out = torch.cat(edge_attr_list, dim=0).to(device)
    edge_type_out = torch.cat(edge_type_list, dim=0).to(device)
    y_out = torch.tensor(y_list, dtype=torch.float32, device=device)
    q_embs_out = torch.stack(q_emb_list, dim=0).to(device)
    node_q_embs_out = torch.cat(node_q_embs_list, dim=0).to(device)
    node_labels_out = torch.cat(node_label_list, dim=0).to(device)

    max_len = max(len(p) for p in path_nodes_list)
    B = len(path_nodes_list)
    path_nodes_out = torch.zeros((B, max_len), dtype=torch.long, device=device)
    path_mask_out = torch.zeros((B, max_len), dtype=torch.float32, device=device)

    for i, p in enumerate(path_nodes_list):
        length = len(p)
        path_nodes_out[i, :length] = torch.tensor(p, dtype=torch.long, device=device)
        path_mask_out[i, :length] = 1.0

    return GraphBatch(x_out, edge_index_out, edge_attr_out, path_nodes_out, path_mask_out, y_out, q_embs_out,
                      node_q_embs_out, edge_type_out, node_labels_out)


def iter_batches(data: List[dict], batch_size: int) -> Iterable[List[dict]]:
    for i in range(0, len(data), batch_size):
        yield data[i: i + batch_size]


def compute_path_loss(logits: torch.Tensor, y: torch.Tensor, global_pos_weight: float) -> torch.Tensor:
    weight = torch.tensor([global_pos_weight], device=y.device)

    probs = torch.sigmoid(logits)
    pt = torch.where(y > 0.5, probs, 1 - probs)
    gamma = 2.0
    focal_weight = (1 - pt) ** gamma
    focal_loss = (focal_weight * F.binary_cross_entropy_with_logits(logits, y, pos_weight=weight, reduction='none')).mean()

    pos_mask = y > 0.0
    neg_mask = y == 0.0

    if pos_mask.any() and neg_mask.any():
        pos_scores = logits[pos_mask]
        neg_scores = logits[neg_mask]

        k = min(10, neg_scores.numel())
        hard_neg_scores, _ = torch.topk(neg_scores, k)
        hard_neg_mean = hard_neg_scores.mean().expand_as(pos_scores)

        rank_loss = F.margin_ranking_loss(pos_scores, hard_neg_mean, torch.ones_like(pos_scores), margin=0.5)

        pos_mean = pos_scores.mean()
        neg_mean = hard_neg_scores.mean()
        contrastive_loss = F.relu(neg_mean - pos_mean + 0.3)

        soft_mask = (y > 0.0) & (y < 1.0)
        if soft_mask.any():
            soft_scores = logits[soft_mask]
            soft_targets = y[soft_mask]
            soft_loss = F.mse_loss(torch.sigmoid(soft_scores), soft_targets)
        else:
            soft_loss = torch.tensor(0.0, device=y.device)

        return 0.3 * focal_loss + 0.3 * rank_loss + 0.2 * contrastive_loss + 0.2 * soft_loss
    else:
        return focal_loss


def compute_diversity_loss(path_nodes: torch.Tensor, path_mask: torch.Tensor, scores: torch.Tensor,
                           y: torch.Tensor) -> torch.Tensor:
    pos_mask = y > 0.0
    if pos_mask.sum() < 2:
        return torch.tensor(0.0, device=y.device)

    pos_indices = pos_mask.nonzero(as_tuple=True)[0]
    if len(pos_indices) < 2:
        return torch.tensor(0.0, device=y.device)

    pos_paths = path_nodes[pos_indices]
    pos_masks = path_mask[pos_indices]

    n_pos = len(pos_indices)
    overlap_sum = 0.0
    count = 0
    for i in range(n_pos):
        for j in range(i + 1, min(i + 5, n_pos)):
            nodes_i = set(pos_paths[i][pos_masks[i] > 0].tolist())
            nodes_j = set(pos_paths[j][pos_masks[j] > 0].tolist())
            if nodes_i and nodes_j:
                overlap = len(nodes_i & nodes_j) / min(len(nodes_i), len(nodes_j))
                overlap_sum += overlap
                count += 1

    if count == 0:
        return torch.tensor(0.0, device=y.device)

    avg_overlap = overlap_sum / count
    return torch.tensor(avg_overlap * 0.1, device=y.device)


def compute_node_loss(node_logits: torch.Tensor, node_labels: torch.Tensor) -> torch.Tensor:
    if node_labels.numel() == 0 or node_logits.shape[0] != node_labels.shape[0]:
        return torch.tensor(0.0, device=node_logits.device)

    n_pos = (node_labels > 0.5).sum().float()
    n_neg = (node_labels <= 0.5).sum().float()
    pw = (n_neg / n_pos.clamp(min=1.0)).clamp(max=10.0)

    return F.binary_cross_entropy_with_logits(
        node_logits, node_labels, pos_weight=torch.tensor([pw], device=node_logits.device)
    )


def compute_total_loss(path_logits: torch.Tensor, node_logits: torch.Tensor, y: torch.Tensor,
                       node_labels: torch.Tensor, path_nodes: torch.Tensor, path_mask: torch.Tensor,
                       global_pos_weight: float) -> torch.Tensor:
    path_loss = compute_path_loss(path_logits, y, global_pos_weight)
    node_loss = compute_node_loss(node_logits, node_labels)
    div_loss = compute_diversity_loss(path_nodes, path_mask, path_logits, y)

    return 0.6 * path_loss + 0.25 * node_loss + 0.15 * div_loss


@torch.no_grad()
def eval_batch(model: PathScorer, batch: GraphBatch, global_pos_weight: float) -> Dict[str, float]:
    model.eval()
    path_logits, node_logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.path_nodes, batch.path_mask, batch.q_embs,
                   batch.node_q_embs, batch.edge_type_ids)
    probs = torch.sigmoid(path_logits)
    y = batch.y

    best_f1 = 0.0
    best_tp = 0.0
    best_fp = 0.0
    best_fn = 0.0
    for thr in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
        pred = (probs >= thr).float()
        tp = ((pred > 0.5) & (y > 0.0)).float().sum().item()
        fp = ((pred > 0.5) & (y == 0.0)).float().sum().item()
        fn = ((pred <= 0.5) & (y > 0.0)).float().sum().item()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tp = tp
            best_fp = fp
            best_fn = fn

    loss = compute_total_loss(path_logits, node_logits, batch.y, batch.node_labels, batch.path_nodes, batch.path_mask, global_pos_weight)
    return {"loss": float(loss.item()), "tp": best_tp, "fp": best_fp, "fn": best_fn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs_jsonl", type=str, required=True)
    p.add_argument("--precomputed_embs", type=str, required=True)
    p.add_argument("--out_pt", type=str, default="artifacts/path_gat.pt")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--subsample", type=float, default=0.5)
    p.add_argument("--pos_weight", type=float, default=2.0)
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
    global_pos_weight = max(neg_ct / pos_ct, args.pos_weight)
    print(f"Dataset stats: {pos_ct} pos, {neg_ct} neg. Global pos_weight set to {global_pos_weight:.2f}")

    if args.subsample < 1.0:
        n_sub = max(1, int(len(train_gs) * args.subsample))
        random.shuffle(train_gs)
        train_gs = train_gs[:n_sub]
        print(f"Subsampled training graphs: {len(train_gs)} (ratio={args.subsample})")

    emb_dim = 384
    model = PathScorer(emb_dim, args.hidden_dim, args.heads, args.dropout).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    warmup_steps = min(5, args.epochs // 5)
    def lr_lambda(epoch):
        if epoch < warmup_steps:
            return (epoch + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_steps) / (args.epochs - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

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
            path_logits, node_logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.path_nodes, batch.path_mask, batch.q_embs,
                           batch.node_q_embs, batch.edge_type_ids)

            loss = compute_total_loss(path_logits, node_logits, batch.y, batch.node_labels, batch.path_nodes, batch.path_mask, global_pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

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

            if f1 > best_val_f1:
                best_val_f1 = f1
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  * New best val_f1: {best_val_f1:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"  Early stopping at epoch {ep + 1} (patience={args.patience})")
                    break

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
