"""
Phase 1 — Step 3: GraphSAGE + Fusion Model
===========================================
What this file does:
  - Defines the GraphSAGE encoder (learns structural node embeddings)
  - Defines the Fusion scoring head (combines graph + text features)
  - Puts them together into WikiNavigator — the full model

Architecture recap:
  ┌─────────────────────────────────────────────────────┐
  │  Input: (current_article, target_article, candidates)│
  └──────────────────┬──────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
   GraphSAGE encoder       Text embeddings
   (learns from graph       (pre-computed,
    structure)               frozen)
         │                       │
         └───────────┬───────────┘
                     ▼
           Feature vector per candidate:
           [text_sim, graph_sim, bfs_dist, degree, ...]
                     │
                     ▼
               MLP scoring head
                     │
                     ▼
           Score per candidate → rank → recommend
"""

import pickle
import numpy as np
import torchq
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn   import SAGEConv


# ──────────────────────────────────────────────────────────────────────────────
# 1. GraphSAGE Encoder
# ──────────────────────────────────────────────────────────────────────────────
class GraphSAGEEncoder(nn.Module):
    """
    Learns a structural embedding for each node (article) by aggregating
    information from its neighbours.

    Why GraphSAGE (vs GAT, GCN)?
      - GCN: requires the full graph adjacency at training time (transductive).
             If you add a new article later, you must retrain from scratch.
      - GraphSAGE: samples a fixed-size neighbourhood at each layer.
                   Inductive — can embed articles not seen at training time.
      - GAT: adds attention weights over neighbours (more expressive than SAGE
             but ~3x slower and harder to tune). Good next step if SAGE plateaus.

    Architecture: 2-layer SAGE
      Layer 1: input_dim → hidden_dim   (aggregates 1-hop neighbourhood)
      Layer 2: hidden_dim → out_dim     (aggregates 2-hop neighbourhood)

    After training, each node has an `out_dim`-dimensional vector that captures:
      - Which articles it commonly links to
      - Which articles link TO it
      - Its position in the broader graph community
    """

    def __init__(
        self,
        input_dim:  int = 384,   # matches text embedding dim (MiniLM output)
        hidden_dim: int = 256,
        out_dim:    int = 128,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.conv1   = SAGEConv(input_dim,  hidden_dim)
        self.conv2   = SAGEConv(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        x:          (N, input_dim)  — initial node features (text embeddings)
        edge_index: (2, E)          — directed edges in COO format

        Returns: (N, out_dim) — structural node embeddings
        """
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.normalize(x, p=2, dim=-1)  # L2 normalize for stable cosine sim
        return x


# ──────────────────────────────────────────────────────────────────────────────
# 2. Feature Builder
# ──────────────────────────────────────────────────────────────────────────────
class FeatureBuilder:
    """
    Given pre-computed embeddings + BFS distances + graph stats,
    builds a fixed-size feature vector for each (current, candidate, target)
    triplet.

    These features are what the MLP scoring head actually sees.

    Feature breakdown:
      [0]   text_sim(candidate, target)     — semantic closeness to goal
      [1]   text_sim(current, candidate)    — topic continuity
      [2]   text_sim(current, target)       — how far are we from goal (context)
      [3]   graph_sim(candidate, target)    — structural closeness to goal
      [4]   graph_sim(current, candidate)   — structural continuity
      [5]   bfs_dist(candidate, target)     — hops from candidate to target
      [6]   bfs_dist(current, target)       — hops from current (context)
      [7]   log(out_degree(candidate))      — is this a well-connected hub?
      [8]   log(in_degree(candidate))       — is this a popular destination?
      [9]   is_target                       — is this candidate THE target? (binary)

    Total: 10 features per candidate
    """

    def __init__(
        self,
        text_embeddings: np.ndarray,   # (N, 384)
        graph_embeddings: np.ndarray,  # (N, 128) — from GraphSAGE
        article2idx: dict,
        bfs_distances: dict,
        graph,                         # nx.DiGraph
    ):
        self.text_emb   = torch.tensor(text_embeddings,  dtype=torch.float32)
        self.graph_emb  = torch.tensor(graph_embeddings, dtype=torch.float32)
        self.a2i        = article2idx
        self.bfs        = bfs_distances
        self.out_degree = dict(graph.out_degree())
        self.in_degree  = dict(graph.in_degree())
        self.feature_dim = 10

    def _tidx(self, article: str) -> int | None:
        return self.a2i.get(article, None)

    def _text_sim(self, a: str, b: str) -> float:
        ia, ib = self._tidx(a), self._tidx(b)
        if ia is None or ib is None: return 0.0
        return float(torch.dot(self.text_emb[ia], self.text_emb[ib]))

    def _graph_sim(self, a: str, b: str) -> float:
        ia, ib = self._tidx(a), self._tidx(b)
        if ia is None or ib is None: return 0.0
        return float(torch.dot(self.graph_emb[ia], self.graph_emb[ib]))

    def _bfs(self, a: str, b: str, max_dist: float = 10.0) -> float:
        d = self.bfs.get((a, b), max_dist)
        return d / max_dist  # normalize to [0, 1]

    def build(
        self,
        current: str,
        target: str,
        candidates: list[str],
    ) -> torch.Tensor:
        """
        Returns: (len(candidates), feature_dim) tensor
        """
        rows = []
        for cand in candidates:
            od = self.out_degree.get(cand, 0)
            id_ = self.in_degree.get(cand, 0)
            feat = [
                self._text_sim(cand,    target),   # 0
                self._text_sim(current, cand),     # 1
                self._text_sim(current, target),   # 2
                self._graph_sim(cand,   target),   # 3
                self._graph_sim(current, cand),    # 4
                self._bfs(cand,    target),        # 5
                self._bfs(current, target),        # 6
                np.log1p(od) / 10.0,               # 7  (log-scale, normalize)
                np.log1p(id_) / 10.0,              # 8
                float(cand == target),             # 9  (is this THE target?)
            ]
            rows.append(feat)
        return torch.tensor(rows, dtype=torch.float32)   # (C, 10)


# ──────────────────────────────────────────────────────────────────────────────
# 3. MLP Scoring Head
# ──────────────────────────────────────────────────────────────────────────────
class ScoringHead(nn.Module):
    """
    Takes the 10-dim feature vector for each candidate and outputs a scalar score.
    Higher score = better next-hop recommendation.

    Architecture: 3-layer MLP with residual skip connection
      10 → 64 → 32 → 1

    Why residual?
      - Helps gradient flow during training
      - Allows the model to learn "refinements" over a linear baseline
      - Reduces vanishing gradient in deeper layers

    Why small?
      - Our feature vector is already well-engineered (10 meaningful features)
      - A large network would overfit on 51K samples with 10 features
      - Interpretability: fewer parameters = easier to debug
    """

    def __init__(self, input_dim: int = 10, dropout: float = 0.2):
        super().__init__()
        self.fc1     = nn.Linear(input_dim, 64)
        self.fc2     = nn.Linear(64, 32)
        self.fc3     = nn.Linear(32, 1)
        self.skip    = nn.Linear(input_dim, 32)   # residual shortcut
        self.dropout = nn.Dropout(dropout)
        self.bn1     = nn.BatchNorm1d(64)
        self.bn2     = nn.BatchNorm1d(32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (C, input_dim) — feature matrix for C candidates
        Returns: (C,) — scalar score per candidate
        """
        residual = self.skip(x)                      # (C, 32)
        x = F.relu(self.bn1(self.fc1(x)))            # (C, 64)
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x))) + residual # (C, 32) + skip
        x = self.fc3(x).squeeze(-1)                  # (C,)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# 4. Full WikiNavigator Model
# ──────────────────────────────────────────────────────────────────────────────
class WikiNavigator(nn.Module):
    """
    The complete model. Combines:
      - GraphSAGE: learns structural embeddings from the graph
      - Pre-computed text embeddings: semantic meaning (frozen)
      - FeatureBuilder: assembles the 10-dim feature vector
      - ScoringHead: maps features → scalar score → ranking

    At training time:
      - We do a forward pass on the full graph to get graph embeddings
      - Then for each training sample, build features + score candidates
      - Loss = BPR (see training file)

    At inference time:
      - graph embeddings are pre-computed once
      - only FeatureBuilder + ScoringHead run per query (~1ms)
    """

    def __init__(
        self,
        text_embeddings: np.ndarray,
        article2idx: dict,
        bfs_distances: dict,
        graph,
        sage_hidden: int = 256,
        sage_out: int = 128,
    ):
        super().__init__()
        input_dim = text_embeddings.shape[1]

        self.sage   = GraphSAGEEncoder(input_dim, sage_hidden, sage_out)
        self.scorer = ScoringHead(input_dim=10)

        # Store text embeddings as a non-trainable buffer
        # Why? We don't want to fine-tune DistilBERT inside this model —
        # that would require the full transformer on every forward pass.
        # The embeddings are fixed, high-quality representations.
        self.register_buffer(
            "text_emb",
            torch.tensor(text_embeddings, dtype=torch.float32)
        )

        self.a2i = article2idx
        self.bfs = bfs_distances
        self.nx_graph = graph

        # Graph data for PyG (built once)
        self.pyg_data = self._build_pyg_data(graph, article2idx, text_embeddings)

        # FeatureBuilder is built after first graph forward pass
        self.feat_builder = None

    def _build_pyg_data(self, graph, article2idx, text_embeddings) -> Data:
        """Convert NetworkX graph to PyTorch Geometric Data object."""
        import torch
        edges = list(graph.edges())
        if not edges:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            src = [article2idx[u] for u, v in edges if u in article2idx and v in article2idx]
            dst = [article2idx[v] for u, v in edges if u in article2idx and v in article2idx]
            edge_index = torch.tensor([src, dst], dtype=torch.long)

        x = torch.tensor(text_embeddings, dtype=torch.float32)
        return Data(x=x, edge_index=edge_index)

    def compute_graph_embeddings(self) -> torch.Tensor:
        """
        Run GraphSAGE on the full graph to get structural embeddings.
        Call this once before building the FeatureBuilder.
        Returns: (N, sage_out) tensor
        """
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            data = self.pyg_data.to(device)
            graph_emb = self.sage(data.x, data.edge_index)
        return graph_emb.cpu().numpy()

    def build_feature_builder(self):
        """Call after compute_graph_embeddings() to wire up the FeatureBuilder."""
        graph_emb = self.compute_graph_embeddings()
        self.feat_builder = FeatureBuilder(
            text_embeddings  = self.text_emb.cpu().numpy(),
            graph_embeddings = graph_emb,
            article2idx      = self.a2i,
            bfs_distances    = self.bfs,
            graph            = self.nx_graph,
        )

    def forward(
        self,
        current: str,
        target: str,
        candidates: list[str],
    ) -> torch.Tensor:
        """
        Scores each candidate link.
        Returns: (len(candidates),) — score per candidate (higher = better)
        """
        assert self.feat_builder is not None, "Call build_feature_builder() first"
        device = next(self.parameters()).device
        features = self.feat_builder.build(current, target, candidates).to(device)  # (C, 10)
        scores   = self.scorer(features)                                  # (C,)
        return scores

    def score_batch(self, samples: list[dict]) -> list[torch.Tensor]:
        """
        Batched scoring API for training/evaluation.

        Each sample has variable number of candidates, so we:
          1) build per-sample feature tensors,
          2) concatenate into one big tensor,
          3) run scorer once,
          4) split scores back per sample.
        """
        assert self.feat_builder is not None, "Call build_feature_builder() first"
        if len(samples) == 0:
            return []

        device = next(self.parameters()).device

        feats = []
        lengths = []
        for s in samples:
            f = self.feat_builder.build(s["current"], s["target"], s["candidates"])
            feats.append(f)
            lengths.append(f.size(0))

        all_features = torch.cat(feats, dim=0).to(device)   # (sum_C, 10)
        all_scores = self.scorer(all_features)              # (sum_C,)
        return list(torch.split(all_scores, lengths, dim=0))

    def recommend(
        self,
        current: str,
        target: str,
        candidates: list[str],
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """
        Inference API.
        Returns top_k (article, score) pairs, sorted best-first.
        """
        self.eval()
        with torch.no_grad():
            scores = self.forward(current, target, candidates)
        ranked = sorted(
            zip(candidates, scores.tolist()),
            key=lambda x: x[1],
            reverse=True
        )
        return ranked[:top_k]


# ──────────────────────────────────────────────────────────────────────────────
# Quick model summary (run this file directly to see it)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os

    OUT_DIR = "./processed"

    with open(os.path.join(OUT_DIR, "article_index.pkl"), "rb") as f:
        idx_data = pickle.load(f)
    with open(os.path.join(OUT_DIR, "bfs_distances.pkl"), "rb") as f:
        bfs = pickle.load(f)
    with open(os.path.join(OUT_DIR, "graph.pkl"), "rb") as f:
        graph = pickle.load(f)

    text_emb = np.load(os.path.join(OUT_DIR, "text_embeddings.npy"))
    a2i = idx_data["article2idx"]
    i2a = idx_data["idx2article"]

    model = WikiNavigator(
        text_embeddings = text_emb,
        article2idx     = a2i,
        bfs_distances   = bfs,
        graph           = graph,
    )

    print("\nModel Architecture:")
    print(model.sage)
    print(model.scorer)

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {total:,}")

    print("\nBuilding graph embeddings (first-time setup)...")
    model.build_feature_builder()

    # Demo recommendation
    current    = "Solar_System"
    target     = "Norway"
    candidates = list(graph.successors(current))[:10]  # first 10 links on page

    recs = model.recommend(current, target, candidates)
    print(f"\nRecommendations from '{current}' → '{target}':")
    for rank, (art, score) in enumerate(recs, 1):
        print(f"  {rank}. {art:<40} score={score:.4f}")
