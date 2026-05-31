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
import torch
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
    def __init__(self, text_embeddings: torch.Tensor, graph_embeddings: torch.Tensor, article2idx: dict, bfs_distances: dict, graph):
        self.text_emb   = text_embeddings
        self.graph_emb  = graph_embeddings
        self.a2i        = article2idx
        self.bfs        = bfs_distances
        self.out_degree = dict(graph.out_degree())
        self.in_degree  = dict(graph.in_degree())
        self.device     = graph_embeddings.device

    def update_graph_embeddings(self, new_graph_embeddings: torch.Tensor) -> None:
        self.graph_emb = new_graph_embeddings

    def build(self, current: str, target: str, candidates: list[str], history: list[str]) -> torch.Tensor:
        """Fully Vectorized feature building. Drops epoch time from 40 mins to seconds."""
        
        # 1. Safely get indices
        curr_idx = self.a2i.get(current, 0)
        tgt_idx = self.a2i.get(target, 0)
        
        # Filter out candidates not in index (extremely rare in clean datasets, but safe)
        valid_cands = [c for c in candidates if c in self.a2i]
        C = len(valid_cands)
        if C == 0:
            return torch.empty((0, 10), device=self.device)
            
        cand_indices = [self.a2i[c] for c in valid_cands]
        cand_tensor = torch.tensor(cand_indices, dtype=torch.long, device=self.device)
        
        # 2. Gather all embeddings simultaneously (Shape: C x embedding_dim)
        cand_text = self.text_emb[cand_tensor]
        cand_graph = self.graph_emb[cand_tensor]
        
        curr_text = self.text_emb[curr_idx]
        tgt_text = self.text_emb[tgt_idx]
        curr_graph = self.graph_emb[curr_idx]
        tgt_graph = self.graph_emb[tgt_idx]
        
        # 3. Vectorized Dot Products (torch.mv = Matrix-Vector multiplication)
        # This one operation replaces the entire python text_sim/graph_sim loop!
        f0 = torch.mv(cand_text, tgt_text)       # text_sim(candidate, target)
        f1 = torch.mv(cand_text, curr_text)      # text_sim(current, candidate)
        f2 = torch.dot(curr_text, tgt_text).expand(C) # text_sim(current, target)
        
        f3 = torch.mv(cand_graph, tgt_graph)     # graph_sim(candidate, target)
        f4 = torch.mv(cand_graph, curr_graph)    # graph_sim(current, candidate)
        
        # 4. Process non-graph scalars in pure Python (much faster), then push to GPU once
        bfs_cand_tgt = [self.bfs.get((c, target), 10.0) / 10.0 for c in valid_cands]
        bfs_curr_tgt = [self.bfs.get((current, target), 10.0) / 10.0] * C
        ods = [np.log1p(self.out_degree.get(c, 0)) / 10.0 for c in valid_cands]
        ids = [np.log1p(self.in_degree.get(c, 0)) / 10.0 for c in valid_cands]
        is_tgts = [float(c == target) for c in valid_cands]
        
        f5 = torch.tensor(bfs_cand_tgt, dtype=torch.float32, device=self.device)
        f6 = torch.tensor(bfs_curr_tgt, dtype=torch.float32, device=self.device)
        f7 = torch.tensor(ods, dtype=torch.float32, device=self.device)
        f8 = torch.tensor(ids, dtype=torch.float32, device=self.device)
        f9 = torch.tensor(is_tgts, dtype=torch.float32, device=self.device)
        
        # 5. Stack into columns -> Shape (C, 10)
        # return torch.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], dim=1)
        engineered_features = torch.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], dim=1)
        
        # ─── NEW: 6. Mean History Pooling ──────────────────────────────────────
        valid_history = [h for h in history if h in self.a2i]
        
        if len(valid_history) > 0:
            hist_indices = torch.tensor([self.a2i[h] for h in valid_history], dtype=torch.long, device=self.device)
            # Take the mean across all historical embeddings -> Shape: (384,)
            mean_hist_emb = self.text_emb[hist_indices].mean(dim=0) 
        else:
            # Fallback: If no history (first click of the game), use the current article
            mean_hist_emb = self.text_emb[self.a2i.get(current, 0)]
            
        # Expand the single history vector to match the number of candidates -> Shape: (C, 384)
        mean_hist_expanded = mean_hist_emb.unsqueeze(0).expand(len(valid_cands), -1)
        
        # Concatenate engineered features with the history vector -> Shape: (C, 394)
        final_features = torch.cat([engineered_features, mean_hist_expanded], dim=1)

        return final_features
    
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

    def __init__(self, input_dim: int, dropout: float = 0.2):
        super().__init__()
        # Widened the hidden layers to handle the dense vector
        self.fc1     = nn.Linear(input_dim, 128) 
        self.fc2     = nn.Linear(128, 64)
        self.fc3     = nn.Linear(64, 1)
        self.skip    = nn.Linear(input_dim, 64)   
        self.dropout = nn.Dropout(dropout)
        self.bn1     = nn.BatchNorm1d(128)
        self.bn2     = nn.BatchNorm1d(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)                      # (C, 64)
        x = F.relu(self.bn1(self.fc1(x)))            # (C, 128)
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x))) + residual # (C, 64) + skip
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
        # self.scorer = ScoringHead(input_dim=10)
        self.scorer = ScoringHead(input_dim=10 + input_dim)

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

    def compute_graph_embeddings(self, train_mode: bool = False) -> torch.Tensor:
        """
        Run GraphSAGE on the full graph.
        If train_mode=True, returns a live tensor with gradients attached.
        If train_mode=False, returns a detached tensor for inference.
        """
        device = next(self.parameters()).device
        data = self.pyg_data.to(device)
        
        if train_mode:
            self.sage.train()
            return self.sage(data.x, data.edge_index)
        else:
            self.sage.eval()
            with torch.no_grad():
                return self.sage(data.x, data.edge_index)

    def build_feature_builder(self):
        """Initializes the FeatureBuilder (used once before training/inference)."""
        graph_emb = self.compute_graph_embeddings(train_mode=False)
        self.feat_builder = FeatureBuilder(
            text_embeddings  = self.text_emb, # Already a tensor from register_buffer
            graph_embeddings = graph_emb,
            article2idx      = self.a2i,
            bfs_distances    = self.bfs,
            graph            = self.nx_graph,
        )

    def score_batch(self, samples: list[dict], train_mode: bool = False) -> list[torch.Tensor]:
        """Batched scoring API. In train_mode, it dynamically updates graph weights."""
        assert self.feat_builder is not None, "Call build_feature_builder() first"
        if len(samples) == 0:
            return []

        # If training, compute fresh embeddings so gradients flow back into GraphSAGE
        if train_mode:
            graph_emb = self.compute_graph_embeddings(train_mode=True)
            self.feat_builder.update_graph_embeddings(graph_emb)

        device = next(self.parameters()).device

        feats = []
        lengths = []
        for s in samples:
            # f = self.feat_builder.build(s["current"], s["target"], s["candidates"])
            hist = s.get("path_so_far", []) 
            f = self.feat_builder.build(s["current"], s["target"], s["candidates"], hist)
            feats.append(f)
            lengths.append(f.size(0))           

        all_features = torch.cat(feats, dim=0).to(device, dtype=torch.float32)   # (sum_C, 10)
        all_scores = self.scorer(all_features)              # (sum_C,)
        
        return list(torch.split(all_scores, lengths, dim=0))

    def forward(
        self,
        current: str,
        target: str,
        candidates: list[str],
        history: list[str] = None,
    ) -> torch.Tensor:
        """
        Scores each candidate link.
        Returns: (len(candidates),) — score per candidate (higher = better)
        """
        if history is None:
            history = []
        assert self.feat_builder is not None, "Call build_feature_builder() first"
        device = next(self.parameters()).device
        features = self.feat_builder.build(current, target, candidates, history).to(device, dtype=torch.float32)  # (C, 10)
        scores   = self.scorer(features)                                  # (C,)
        return scores

    def recommend(
        self,
        current: str,
        target: str,
        candidates: list[str],
        top_k: int = 5,
        history: list[int] = None,
    ) -> list[tuple[str, float]]:
        """
        Inference API.
        Returns top_k (article, score) pairs, sorted best-first.
        """
        self.eval()
        with torch.no_grad():
            scores = self.forward(current, target, candidates, history)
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
    history    = ["Universe", "Galaxy"]
    candidates = list(graph.successors(current))[:10]  # first 10 links on page

    recs = model.recommend(current, target, candidates, 5, history)
    print(f"\nRecommendations from '{current}' → '{target}':")
    for rank, (art, score) in enumerate(recs, 1):
        print(f"  {rank}. {art:<40} score={score:.4f}")

