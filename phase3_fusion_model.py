"""
Phase 3: The Ultimate Two-Tower Fusion Model
=============================================
Combines the autoregressive sequence modeling of the Transformer
with the structural topology of GraphSAGE.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the components we already built perfectly!
from phase1_model import GraphSAGEEncoder
from phase2_model import PathTransformer

# ──────────────────────────────────────────────────────────────────────────────
# 1. The Fusion Feature Builder
# ──────────────────────────────────────────────────────────────────────────────
class FusionFeatureBuilder:
    """
    Builds the final feature vector for the MLP.
    Instead of raw text similarities, it uses the Transformer's contextualized output!
    """
    def __init__(self, text_embeddings, graph_embeddings, article2idx, bfs_distances, graph):
        self.text_emb  = text_embeddings
        self.graph_emb = graph_embeddings
        self.a2i       = article2idx
        self.bfs       = bfs_distances
        self.out_deg   = dict(graph.out_degree())
        self.in_deg    = dict(graph.in_degree())
        self.device    = graph_embeddings.device

    def update_graph_embeddings(self, new_graph_emb):
        self.graph_emb = new_graph_emb

    def build(self, current: str, target: str, candidates: list[str], transformer_context: torch.Tensor) -> torch.Tensor:
        """
        transformer_context: (384,) vector output from the PathTransformer
        """
        valid_cands = [c for c in candidates if c in self.a2i]
        C = len(valid_cands)
        if C == 0: return torch.empty((0, 8), device=self.device)

        # 1. Gather Tensors
        cand_idx   = torch.tensor([self.a2i[c] for c in valid_cands], dtype=torch.long, device=self.device)
        cand_text  = self.text_emb[cand_idx]   # (C, 384)
        cand_graph = self.graph_emb[cand_idx]  # (C, 128)
        
        curr_graph = self.graph_emb[self.a2i.get(current, 0)]
        tgt_graph  = self.graph_emb[self.a2i.get(target, 0)]

        # 2. Vectorized Operations
        # FEATURE 1: How well does the candidate match the Transformer's "train of thought"?
        f0 = torch.mv(cand_text, transformer_context) 
        
        # FEATURE 2 & 3: Structural Graph connectivity
        f1 = torch.mv(cand_graph, tgt_graph)   # graph_sim(candidate, target)
        f2 = torch.mv(cand_graph, curr_graph)  # graph_sim(current, candidate)

        # 3. Pure Topological Features
        f3 = torch.tensor([self.bfs.get((c, target), 10.0) / 10.0 for c in valid_cands], dtype=torch.float32, device=self.device)
        f4 = torch.tensor([self.bfs.get((current, target), 10.0) / 10.0] * C, dtype=torch.float32, device=self.device)
        f5 = torch.tensor([np.log1p(self.out_deg.get(c, 0)) / 10.0 for c in valid_cands], dtype=torch.float32, device=self.device)
        f6 = torch.tensor([np.log1p(self.in_deg.get(c, 0)) / 10.0 for c in valid_cands], dtype=torch.float32, device=self.device)
        f7 = torch.tensor([float(c == target) for c in valid_cands], dtype=torch.float32, device=self.device)

        # Output shape: (C, 8)
        return torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=1)

# ──────────────────────────────────────────────────────────────────────────────
# 2. The Final Fusion Head
# ──────────────────────────────────────────────────────────────────────────────
class FusionScoringHead(nn.Module):
    def __init__(self, input_dim: int = 8, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

# ──────────────────────────────────────────────────────────────────────────────
# 3. The God Model (Wiring it all together)
# ──────────────────────────────────────────────────────────────────────────────
class WikiFusionRecommender(nn.Module):
    def __init__(
        self, 
        text_embeddings: np.ndarray, 
        article2idx: dict, 
        bfs_distances: dict, 
        graph,
        max_seq_len: int = 20
    ):
        super().__init__()
        self.a2i = article2idx
        self.nx_graph = graph
        self.bfs = bfs_distances
        self.register_buffer("text_emb", torch.tensor(text_embeddings, dtype=torch.float32))

        # Tower 1: Text Sequence
        self.transformer = PathTransformer(text_embeddings, article2idx, max_seq_len)
        
        # Tower 2: Graph Structure
        self.sage = GraphSAGEEncoder(input_dim=384, hidden_dim=256, out_dim=128)
        
        # PyG Data for GraphSAGE
        import torch_geometric.data as pyg_data
        edges = list(graph.edges())
        src = [article2idx[u] for u, v in edges if u in article2idx and v in article2idx]
        dst = [article2idx[v] for u, v in edges if u in article2idx and v in article2idx]
        self.edge_index = torch.tensor([src, dst], dtype=torch.long)
        
        # The Decision Maker
        self.scorer = FusionScoringHead(input_dim=8)
        self.feat_builder = None

    def compute_graph_embeddings(self, train_mode: bool = False) -> torch.Tensor:
        device = next(self.parameters()).device
        edge_idx = self.edge_index.to(device)
        
        if train_mode:
            self.sage.train()
            return self.sage(self.text_emb, edge_idx)
        else:
            self.sage.eval()
            with torch.no_grad():
                return self.sage(self.text_emb, edge_idx)

    def build_feature_builder(self):
        graph_emb = self.compute_graph_embeddings(train_mode=False)
        self.feat_builder = FusionFeatureBuilder(
            self.text_emb, graph_emb, self.a2i, self.bfs, self.nx_graph
        )

    def score_batch(self, samples: list[dict], train_mode: bool = False) -> list[torch.Tensor]:
        if len(samples) == 0: return []
        
        # 1. Update GraphSAGE Tower dynamically
        if train_mode:
            graph_emb = self.compute_graph_embeddings(train_mode=True)
            self.feat_builder.update_graph_embeddings(graph_emb)

        # 2. Get Sequence Context from Transformer Tower
        # Note: We modified PathTransformer's score_batch slightly in our heads just now to output 
        # the (Batch, 384) context vector instead of final scores. 
        # Let's write the extraction logic here directly to keep it self-contained!
        
        device = next(self.parameters()).device
        B = len(samples)
        seq_list, pad_mask_list = [], []
        
        for s in samples:
            hist = s.get("path_so_far", [])[-(self.transformer.max_seq_len - 2):]
            seq_names = [s["target"]] + hist + [s["current"]]
            seq_idx = [self.a2i.get(name, 0) for name in seq_names]
            pad_len = self.transformer.max_seq_len - len(seq_idx)
            seq_list.append(seq_idx + [0] * pad_len)
            pad_mask_list.append([False] * len(seq_idx) + [True] * pad_len)
            
        seq_tensor = torch.tensor(seq_list, dtype=torch.long, device=device)
        pad_mask_tensor = torch.tensor(pad_mask_list, dtype=torch.bool, device=device)
        
        # Transformer Forward Pass
        seq_emb = self.transformer.pos_encoder(self.text_emb[seq_tensor])
        memory = self.transformer.transformer(seq_emb, src_key_padding_mask=pad_mask_tensor)
        
        valid_lens = (~pad_mask_tensor).sum(dim=1) - 1
        transformer_contexts = memory[torch.arange(B), valid_lens] # (B, 384)

        # 3. Fuse & Score
        feats, lengths = [], []
        for i, s in enumerate(samples):
            f = self.feat_builder.build(s["current"], s["target"], s["candidates"], transformer_contexts[i])
            feats.append(f)
            lengths.append(f.size(0))

        all_features = torch.cat(feats, dim=0)
        all_scores = self.scorer(all_features)
        
        return list(torch.split(all_scores, lengths, dim=0))

    def recommend(
        self,
        current: str,
        target: str,
        candidates: list[str],
        history: list[str] = None,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Inference API for the Fusion Model."""
        if history is None: history = []
        self.eval()
        with torch.no_grad():
            dummy_sample = [{
                "current": current, 
                "target": target, 
                "candidates": candidates, 
                "history": history
            }]
            # Get scores with train_mode=False to disable gradient tracking
            scores = self.score_batch(dummy_sample, train_mode=False)[0]
            
        ranked = sorted(zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ──────────────────────────────────────────────────────────────────────────────
# Quick model summary (run this file directly to see it)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    import pickle

    OUT_DIR = "./processed"

    print("Loading data for Fusion Model test...")
    with open(os.path.join(OUT_DIR, "article_index.pkl"), "rb") as f:
        idx_data = pickle.load(f)
    with open(os.path.join(OUT_DIR, "bfs_distances.pkl"), "rb") as f:
        bfs = pickle.load(f)
    with open(os.path.join(OUT_DIR, "graph.pkl"), "rb") as f:
        graph = pickle.load(f)

    text_emb = np.load(os.path.join(OUT_DIR, "text_embeddings.npy"))
    a2i = idx_data["article2idx"]

    # 1. Initialize the Fusion Model
    model = WikiFusionRecommender(
        text_embeddings=text_emb,
        article2idx=a2i,
        bfs_distances=bfs,
        graph=graph,
        max_seq_len=20
    )

    print("\nModel Architecture:")
    print(model)

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {total:,}")

    # 2. Build the initial graph embeddings (Required for Phase 1 & 3)
    print("\nBuilding initial graph features...")
    model.build_feature_builder()

    # 3. Demo recommendation
    current    = "Solar_System"
    target     = "Norway"
    history    = ["Universe", "Galaxy"]
    candidates = list(graph.successors(current))[:10]  

    print("\nRunning forward pass through Two-Tower Fusion...")
    recs = model.recommend(
        current=current, 
        target=target, 
        candidates=candidates, 
        history=history, 
        top_k=5
    )
    
    print(f"\nRecommendations from '{current}' → '{target}':")
    print(f"History context: {history}")
    for rank, (art, score) in enumerate(recs, 1):
        print(f"  {rank}. {art:<40} score={score:.4f}")