"""
Phase 2: Sequential Path Modeling (The Transformer)
====================================================
Architecture recap:
  1. Sequence Construction: [Target, History_1, History_2, ..., Current]
  2. Positional Encoding: Injects chronological timestamps into embeddings.
  3. Transformer Encoder: Self-Attention contextualizes the entire path.
  4. Scoring: Dot product between the Transformer's output for the 
     "Current" token and all available candidate embeddings on the page.

Why place Target first?
  Placing the target at index 0 makes it act like a global [CLS] token.
  Every historical step can attend to the ultimate goal, shaping its meaning.
"""

import math
import numpy as np
import torch
import torch.nn as nn

from seed_utils import set_seed
set_seed(42)

# ──────────────────────────────────────────────────────────────────────────────
# 1. Positional Encoding (The Timestamp)
# ──────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """
    Standard Sine/Cosine positional encoding.
    Since Transformers process all tokens simultaneously, they have no concept 
    of order. This injects a unique mathematical frequency signature into each 
    embedding so the model knows "Farm" happened before "Apple".
    """
    def __init__(self, d_model: int = 384, max_len: int = 50):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer so it moves to GPU automatically but isn't updated by optimizer
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (Batch, Seq_Len, d_model)
        """
        # Add the positional vector to the semantic embedding
        x = x + self.pe[:x.size(1), :].unsqueeze(0)
        return x

# ──────────────────────────────────────────────────────────────────────────────
# 2. The Path Transformer Model
# ──────────────────────────────────────────────────────────────────────────────
class PathTransformer(nn.Module):
    def __init__(
        self, 
        text_embeddings: np.ndarray, 
        article2idx: dict, 
        max_seq_len: int = 20, 
        embed_dim: int = 384, 
        num_heads: int = 8,   # 384 is perfectly divisible by 8 (48 dim per head)
        num_layers: int = 2,  # 2 layers is usually optimal for short sequences
        dropout: float = 0.2
    ):
        super().__init__()
        self.a2i = article2idx
        self.max_seq_len = max_seq_len
        
        # Frozen SentenceTransformer embeddings (No gradients needed here)
        self.register_buffer("text_emb", torch.tensor(text_embeddings, dtype=torch.float32))
        
        self.pos_encoder = PositionalEncoding(d_model=embed_dim, max_len=max_seq_len)
        
        # The core Attention Engine
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=1024, # MLP size inside the transformer block
            dropout=dropout, 
            batch_first=True      # Critical: Expects (Batch, Seq, Dim), not (Seq, Batch, Dim)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def score_batch(self, samples: list[dict], train_mode: bool = False) -> list[torch.Tensor]:
        """
        Takes a batch of navigation steps and returns scores for candidates.
        (train_mode is accepted to maintain compatibility with your train.py loop)
        """
        if len(samples) == 0:
            return []
            
        device = next(self.parameters()).device
        B = len(samples)

        seq_list = []
        pad_mask_list = []
        cand_emb_list = []
        
        # 1. Build Sequences & Masks
        for s in samples:
            # Grab history and truncate if it exceeds our maximum window
            hist = s.get("path_so_far", [])
            max_hist_len = self.max_seq_len - 2 # Reserve space for Target and Current
            hist = hist[-max_hist_len:]
            
            # Sequence structure: [TARGET, hist_0, hist_1, ..., CURRENT]
            seq_names = [s["target"]] + hist + [s["current"]]
            seq_idx = [self.a2i.get(name, 0) for name in seq_names]
            
            # Pad sequence to max_seq_len
            pad_len = self.max_seq_len - len(seq_idx)
            seq_padded = seq_idx + [0] * pad_len
            
            # Padding Mask: False means "pay attention", True means "ignore this padding"
            mask = [False] * len(seq_idx) + [True] * pad_len
            
            seq_list.append(seq_padded)
            pad_mask_list.append(mask)
            
            # Get Candidate Embeddings
            # cand_names = [c for c in s["candidates"] if c in self.a2i]
            # if not cand_names: cand_names = s["candidates"] # Fallback
            
            cand_names = [c for c in s["candidates"] if c in self.a2i]
            if not cand_names:
                return [torch.zeros(1)]
            
            cand_idx = [self.a2i.get(c, 0) for c in cand_names]
            cand_emb_list.append(self.text_emb[torch.tensor(cand_idx, dtype=torch.long, device=device)])

        # 2. Push to GPU
        seq_tensor = torch.tensor(seq_list, dtype=torch.long, device=device)       # (B, max_len)
        pad_mask_tensor = torch.tensor(pad_mask_list, dtype=torch.bool, device=device) # (B, max_len)

        # 3. Embedding Lookup & Positional Encoding
        seq_emb = self.text_emb[seq_tensor]  # (B, max_len, 384)
        seq_emb = self.pos_encoder(seq_emb)

        # 4. Run Transformer
        # We pass the padding mask so attention ignores the empty slots
        memory = self.transformer(seq_emb, src_key_padding_mask=pad_mask_tensor) # (B, max_len, 384)

        # 5. Extract the Context Vector
        # We want the output vector corresponding to the "Current" article.
        # It is always the last non-padded token in our sequence.
        valid_lens = (~pad_mask_tensor).sum(dim=1) - 1 # Index of the last valid token
        context_vectors = memory[torch.arange(B), valid_lens] # (B, 384)

        # 6. Score Candidates via Vectorized Dot Product
        all_scores = []
        for i in range(B):
            ctx = context_vectors[i]  # Shape: (384,)
            cands = cand_emb_list[i]  # Shape: (C_i, 384)
            
            # Matrix-Vector multiply replaces the scoring MLP from Phase 1
            scores = torch.mv(cands, ctx) 
            all_scores.append(scores)

        return all_scores

    def recommend(
        self,
        current: str,
        target: str,
        candidates: list[str],
        history: list[str] = None,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Inference API mapping."""
        if history is None: history = []
        self.eval()
        with torch.no_grad():
            dummy_sample = [{
                "current": current, "target": target, "candidates": candidates, "history": history
            }]
            scores = self.score_batch(dummy_sample)[0]
            
        ranked = sorted(zip(candidates, scores.tolist()), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    

# ──────────────────────────────────────────────────────────────────────────────
# Quick model summary (run this file directly to see it)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    import pickle

    OUT_DIR = "./processed"

    print("Loading data for model test...")
    with open(os.path.join(OUT_DIR, "article_index.pkl"), "rb") as f:
        idx_data = pickle.load(f)
    with open(os.path.join(OUT_DIR, "graph.pkl"), "rb") as f:
        graph = pickle.load(f)  # Only loaded to get dummy candidates for the demo

    text_emb = np.load(os.path.join(OUT_DIR, "text_embeddings.npy"))
    a2i = idx_data["article2idx"]
    i2a = idx_data["idx2article"]

    # 1. Initialize the Transformer
    model = PathTransformer(
        text_embeddings=text_emb,
        article2idx=a2i,
        max_seq_len=20,    # Looks up to 20 steps back in history
        embed_dim=384,
        num_heads=8,
        num_layers=2
    )

    print("\nModel Architecture:")
    print(model)

    # Note: Trainable parameters will be MUCH higher than Phase 1 
    # because of the Transformer Multi-Head Attention layers.
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {total:,}")

    # 2. Demo recommendation
    current    = "Solar_System"
    target     = "Norway"
    history    = ["Universe", "Galaxy"]
    
    # Grab the first 10 actual Wikipedia links from the "Solar_System" article
    candidates = list(graph.successors(current))[:10]  

    print("\nRunning forward pass through Transformer...")
    # Using keyword arguments for safety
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