"""
Phase 1 — Improvement Experiments
===================================
Current results:  MRR=0.5584, Hit@1=0.435, +12.3% over baseline
Target:           MRR>0.65,   Hit@1>0.55,  +30%+ over baseline

Run each experiment independently and compare in MLflow.
Each is a targeted fix to a specific weakness identified in the baseline run.
"""

import os, pickle, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mlflow
from tqdm import tqdm
from phase1_model import WikiNavigator, FeatureBuilder, ScoringHead
from phase1_train import evaluate, bpr_loss, WikiDataset, collate_fn
from torch.utils.data import DataLoader
from torch_geometric.nn import SAGEConv, GATConv
import torch.optim as optim

from seed_utils import set_seed
set_seed(42)
# ──────────────────────────────────────────────────────────────────────────────
# GPU Configuration: Enforce cuda:1
# ──────────────────────────────────────────────────────────────────────────────
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise RuntimeError("cuda:1 is required but not available on this machine.")
DEVICE = torch.device("cuda:1")
# DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")

OUT_DIR  = "./processed"
CKPT_DIR = "./checkpoints"


# ──────────────────────────────────────────────────────────────────────────────
# FIX 1: Hard Negative Mining
# ──────────────────────────────────────────────────────────────────────────────
# Problem: random negatives are too easy (random links on the page are obviously
# wrong). The model learns a shallow decision surface and plateaus early.
#
# Fix: instead of sampling random negatives, sample the HARDEST negatives —
# the candidates that the model currently scores HIGHEST (but are wrong).
# This forces the model to make finer distinctions.
#
# Expected gain: +5-8% MRR

def hard_negative_bpr_loss(
    scores: torch.Tensor,
    clicked_idx: int,
    n_neg: int = 5,
) -> torch.Tensor:
    """
    Instead of random negatives, use the top-scoring wrong candidates.
    These are the ones the model is most confused about — hardest to learn from,
    but most informative.
    """
    pos_score = scores[clicked_idx]
    n_candidates = len(scores)

    neg_mask = torch.ones(n_candidates, dtype=torch.bool)
    neg_mask[clicked_idx] = False
    neg_scores_all = scores[neg_mask]

    # Take the top n_neg highest-scoring negatives
    hard_negs = torch.topk(neg_scores_all, min(n_neg, len(neg_scores_all))).values

    loss = -torch.log(torch.sigmoid(pos_score - hard_negs) + 1e-8).mean()
    return loss


# ──────────────────────────────────────────────────────────────────────────────
# FIX 2: Richer Feature Vector (10 → 16 features)
# ──────────────────────────────────────────────────────────────────────────────
# Problem: the 10-feature vector has redundancy between text_sim and graph_sim
# because GraphSAGE was initialized with text embeddings.
#
# Fix: add features that are *purely structural* and can't be derived from text:
#   - PageRank score of candidate (global importance)
#   - Clustering coefficient (how "hub-like" is this node)
#   - Whether candidate has a direct edge to target (1-hop shortcut)
#   - Path length deviation from BFS optimal so far
#
# Expected gain: +3-5% MRR

import networkx as nx

def build_structural_features(graph: nx.DiGraph, articles: list[str]) -> dict:
    """
    Precompute structural features for every article.
    These are graph-topology features that text embeddings cannot capture.
    """
    print("Computing PageRank...")
    pagerank = nx.pagerank(graph, alpha=0.85)

    print("Computing clustering coefficients (undirected)...")
    G_und = graph.to_undirected()
    clustering = nx.clustering(G_und)

    # Normalize PageRank to [0,1]
    pr_values  = np.array([pagerank.get(a, 0) for a in articles])
    pr_max     = pr_values.max() + 1e-8
    pr_norm    = {a: pagerank.get(a, 0) / pr_max for a in articles}

    return {
        "pagerank":    pr_norm,
        "clustering":  clustering,
        "successors":  {a: set(graph.successors(a)) for a in articles},
    }


class RicherFeatureBuilder(FeatureBuilder):
    """
    Extends base FeatureBuilder with 6 additional structural features.
    Total: 16 features per candidate.

    New features [10-15]:
      [10]  pagerank(candidate)              — global importance
      [11]  clustering(candidate)            — hub-like structure
      [12]  candidate links directly to target (binary)
      [13]  target links directly to candidate (binary)
      [14]  text_sim(candidate, current) - text_sim(candidate, target)
            (negative = moving away from target semantically)
      [15]  graph_sim(candidate, target) - graph_sim(current, target)
            (positive = moving structurally closer to target)
    """

    def __init__(self, *args, structural_feats: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.pagerank   = structural_feats["pagerank"]
        self.clustering = structural_feats["clustering"]
        self.successors = structural_feats["successors"]
        self.feature_dim = 16

    def build(self, current: str, target: str, candidates: list[str]) -> torch.Tensor:
        base = super().build(current, target, candidates)  # (C, 10)
        extra_rows = []

        cur_target_text_sim  = self._text_sim(current,  target)
        cur_target_graph_sim = self._graph_sim(current, target)
        target_succs = self.successors.get(target, set())

        for cand in candidates:
            cand_succs = self.successors.get(cand, set())
            extra = [
                self.pagerank.get(cand, 0),                              # [10]
                self.clustering.get(cand, 0),                            # [11]
                float(target in cand_succs),                             # [12] direct link to target
                float(cand in target_succs),                             # [13] target links to candidate
                self._text_sim(cand, current) - self._text_sim(cand, target),  # [14] direction
                self._graph_sim(cand, target) - cur_target_graph_sim,   # [15] progress
            ]
            extra_rows.append(extra)

        extra_tensor = torch.tensor(extra_rows, dtype=torch.float32)  # (C, 6)
        return torch.cat([base, extra_tensor], dim=-1)                 # (C, 16)


class RicherScoringHead(nn.Module):
    """Wider MLP to handle the 16-feature input."""
    def __init__(self, input_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.fc1  = nn.Linear(input_dim, 128)
        self.fc2  = nn.Linear(128, 64)
        self.fc3  = nn.Linear(64, 32)
        self.fc4  = nn.Linear(32, 1)
        self.skip = nn.Linear(input_dim, 32)
        self.drop = nn.Dropout(dropout)
        self.bn1  = nn.BatchNorm1d(128)
        self.bn2  = nn.BatchNorm1d(64)
        self.bn3  = nn.BatchNorm1d(32)

    def forward(self, x):
        residual = self.skip(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.drop(x)
        x = F.relu(self.bn3(self.fc3(x))) + residual
        return self.fc4(x).squeeze(-1)


# ──────────────────────────────────────────────────────────────────────────────
# FIX 3: GAT Instead of GraphSAGE (more expressive graph encoder)
# ──────────────────────────────────────────────────────────────────────────────
# Problem: GraphSAGE aggregates neighbours with equal weight.
#          In Wikipedia, not all links are equally important —
#          a link to "United_States" carries less signal than a link to "Viking"
#          when navigating to "Norway".
#
# Fix: Graph Attention Network (GAT) learns to weight neighbours differently
#      based on the node features. More expensive but more expressive.
#
# Expected gain: +3-6% MRR (especially on ambiguous pages)

class GATEncoder(nn.Module):
    """
    2-layer GAT with multi-head attention.
    heads=4 means 4 parallel attention functions are learned and concatenated.
    """
    def __init__(
        self,
        input_dim:  int = 384,
        hidden_dim: int = 64,   # per head (total = 64*4 = 256)
        out_dim:    int = 128,
        heads:      int = 4,
        dropout:    float = 0.3,
    ):
        super().__init__()
        self.conv1   = GATConv(input_dim,  hidden_dim, heads=heads,      dropout=dropout)
        self.conv2   = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = out_dim

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.normalize(x, p=2, dim=-1)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# FIX 4: ListNet Loss (softer ranking objective)
# ──────────────────────────────────────────────────────────────────────────────
# Problem: BPR compares pairs (pos vs 1 neg at a time).
#          It doesn't model the full ranking distribution.
#
# Fix: ListNet uses a softmax-based loss over ALL candidates at once.
#      It minimises the KL divergence between the model's score distribution
#      and the ideal distribution (all probability mass on the clicked link).
#
#      This is the loss used in top recommender system papers.
#
# Expected gain: +2-4% MRR (more stable training, better calibration)

def listnet_loss(scores: torch.Tensor, clicked_idx: int) -> torch.Tensor:
    """
    ListNet loss: treat scores as logits of a categorical distribution.
    The "true" distribution puts all mass on the clicked link.
    Minimise cross-entropy between model distribution and true distribution.

    Equivalent to: -scores[clicked_idx] + log(sum(exp(scores)))
    i.e., standard cross-entropy with the clicked link as the label.
    """
    return F.cross_entropy(scores.unsqueeze(0), torch.tensor([clicked_idx]))


# ──────────────────────────────────────────────────────────────────────────────
# Combined Improved Training Loop
# ──────────────────────────────────────────────────────────────────────────────

def train_improved(
    model: WikiNavigator,
    feat_builder: RicherFeatureBuilder,
    scorer: RicherScoringHead,
    train_samples: list[dict],
    val_samples:   list[dict],
    use_hard_negatives: bool = True,
    use_listnet:        bool = True,
    n_epochs: int  = 20,
    lr: float      = 2e-4,
    batch_size: int = 64,
    patience: int   = 20,
    run_name: str   = "option_a_improved",
    device: torch.device = DEVICE,
):
    """
    Improved training with:
      - Hard negative mining (or ListNet — pick one)
      - Richer 16-feature vector
      - Cosine LR annealing (better than ReduceLROnPlateau for ranking tasks)
    """
    scorer = scorer.to(device)
    
    dataset    = WikiDataset(train_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            collate_fn=collate_fn, num_workers=0)

    # Only train the scorer — graph embeddings are pre-computed
    optimiser = optim.AdamW(scorer.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=n_epochs)

    best_mrr   = 0.0
    no_improve = 0

    loss_fn_name = "listnet" if use_listnet else ("hard_bpr" if use_hard_negatives else "bpr")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model":             "WikiNavigator_OptionA_Improved",
            "loss":              loss_fn_name,
            "features":          16,
            "n_epochs":          n_epochs,
            "lr":                lr,
            "lr_schedule":       "cosine_annealing",
            "hard_negatives":    use_hard_negatives,
        })

        for epoch in range(1, n_epochs + 1):
            scorer.train()
            epoch_loss = 0.0
            t0 = time.time()

            for batch in tqdm(dataloader, desc=f"Epoch {epoch}/{n_epochs}", leave=False):
                optimiser.zero_grad()

                # ────── VECTORIZED: Build features for all samples at once ──────
                all_features = []
                clicked_indices = []
                sample_lengths = []  # track samples for later splitting

                for sample in batch:
                    features = feat_builder.build(
                        sample["current"], sample["target"], sample["candidates"]
                    )
                    all_features.append(features)  # (C_i, 16)
                    clicked_indices.append(sample["clicked_idx"])
                    sample_lengths.append(len(sample["candidates"]))

                # Concatenate all features into one batch tensor: (sum(C_i), 16)
                all_features_tensor = torch.cat(all_features, dim=0).to(device)

                # Score ALL candidates in batch with ONE forward pass (vectorized GPU op)
                all_scores = scorer(all_features_tensor)  # (sum(C_i),)

                # Score ALL candidates in batch with ONE forward pass (vectorized GPU op)
                all_scores = scorer(all_features_tensor)  # (sum(C_i),)

                # Split scores back per-sample
                scores_per_sample = torch.split(all_scores, sample_lengths)

                # Compute loss for each sample
                batch_loss = torch.tensor(0.0)
                for scores, clicked_idx in zip(scores_per_sample, clicked_indices):
                    if use_listnet:
                        loss = listnet_loss(scores, clicked_idx)
                    elif use_hard_negatives:
                        loss = hard_negative_bpr_loss(scores, clicked_idx)
                    else:
                        loss = bpr_loss(scores, clicked_idx)
                    batch_loss = batch_loss + loss

                batch_loss = batch_loss / len(batch)
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
                optimiser.step()
                epoch_loss += batch_loss.item()

            scheduler.step()

            # Evaluate — patch model to use richer features temporarily
            val_metrics = evaluate_with_richer_feats(
                scorer, feat_builder, val_samples, device=device
            )

            print(
                f"Epoch {epoch:02d} | loss={epoch_loss/len(dataloader):.4f} | "
                f"MRR={val_metrics['mrr']:.4f} | Hit@1={val_metrics['hit@1']:.3f} | "
                f"time={time.time()-t0:.1f}s"
            )
            mlflow.log_metrics({
                "val_mrr":   val_metrics["mrr"],
                "val_hit_at_1": val_metrics["hit@1"],
                "val_hit_at_3": val_metrics["hit@3"],
            }, step=epoch)

            if val_metrics["mrr"] > best_mrr:
                best_mrr   = val_metrics["mrr"]
                no_improve = 0
                torch.save(scorer.state_dict(),
                           os.path.join(CKPT_DIR, "best_improved_scorer.pt"))
                print(f"  ✅ New best MRR={best_mrr:.4f}")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"\nEarly stopping.")
                    break

        mlflow.log_metric("best_val_mrr", best_mrr)

    return best_mrr


def evaluate_with_richer_feats(
    scorer: RicherScoringHead,
    feat_builder: RicherFeatureBuilder,
    samples: list[dict],
    max_eval: int = 2000,
    batch_size: int = 256,
    device: torch.device = DEVICE,
) -> dict:
    """Vectorized evaluation: process 256 samples at once through scorer."""
    scorer = scorer.to(device)
    scorer.eval()
    eval_samples = random.sample(samples, min(max_eval, len(samples)))
    mrr_sum = hit1 = hit3 = hit5 = total = 0

    with torch.no_grad():
        # Process in batches of 256 samples
        for batch_idx in range(0, len(eval_samples), batch_size):
            batch_samples = eval_samples[batch_idx : batch_idx + batch_size]

            # Build features for all samples in batch
            all_features = []
            clicked_indices = []
            sample_lengths = []

            for s in batch_samples:
                candidates = s["candidates"]
                if len(candidates) < 2:
                    continue  # Skip invalid samples

                features = feat_builder.build(s["current"], s["target"], candidates)
                all_features.append(features)
                clicked_indices.append(s["clicked_idx"])
                sample_lengths.append(len(candidates))

            if not all_features:
                continue

            # Vectorized scoring: all candidates in batch scored in one forward pass
            all_features_tensor = torch.cat(all_features, dim=0).to(device)  # (sum(C_i), 16)
            all_scores = scorer(all_features_tensor)  # (sum(C_i),)

            # Split scores back per-sample
            scores_per_sample = torch.split(all_scores, sample_lengths)

            # Compute metrics
            for scores, clicked_idx in zip(scores_per_sample, clicked_indices):
                ranked = torch.argsort(scores, descending=True).tolist()
                rank = ranked.index(clicked_idx) + 1

                mrr_sum += 1.0 / rank
                hit1 += int(rank == 1)
                hit3 += int(rank <= 3)
                hit5 += int(rank <= 5)
                total += 1

    if total == 0:
        return {"mrr": 0.0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0}

    return {
        "mrr":   mrr_sum / total,
        "hit@1": hit1    / total,
        "hit@3": hit3    / total,
        "hit@5": hit5    / total,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Ablation Study Runner
# ──────────────────────────────────────────────────────────────────────────────
def run_ablation(model, train_samples, val_samples, text_emb, article2idx, bfs, graph):
    """
    Run 4 experiments and log all to MLflow so you can compare in the UI.
    This is the ablation table for your resume / writeup.

    Experiment        | Features | Loss      | Expected MRR
    ──────────────────|──────────|───────────|─────────────
    A: Baseline       | 10       | BPR       | 0.558 (current)
    B: Hard Negs      | 10       | Hard BPR  | ~0.59
    C: ListNet        | 10       | ListNet   | ~0.60
    D: Full Improved  | 16       | ListNet   | ~0.65+
    """
    articles = [model.feat_builder.a2i.copy()]  # just to get article list

    print("\n" + "="*60)
    print("ABLATION STUDY — 4 experiments")
    print("="*60)

    # Structural features (needed for experiments C and D)
    print("\nPrecomputing structural features for richer model...")
    articles_list = list(article2idx.keys())
    struct_feats  = build_structural_features(graph, articles_list)

    graph_emb = model.compute_graph_embeddings()

    results = {}

    # ── Experiment B: Hard Negatives only ─────────────────────────────────
    print("\n── Experiment B: Hard Negative Mining ────────────────────────")
    scorer_b = ScoringHead(input_dim=10)
    feat_b   = FeatureBuilder(text_emb, graph_emb, article2idx, bfs, graph)

    # Patch scorer into model temporarily for eval
    # (In production, unify into one cleaner class)
    mrr_b = train_improved(
        model, feat_b, scorer_b, train_samples, val_samples,
        use_hard_negatives=True, use_listnet=False,
        n_epochs=15, run_name="exp_B_hard_negatives"
    )
    results["B_hard_negs"] = mrr_b

    # ── Experiment C: ListNet only ─────────────────────────────────────────
    print("\n── Experiment C: ListNet Loss ────────────────────────────────")
    scorer_c = ScoringHead(input_dim=10)
    feat_c   = FeatureBuilder(text_emb, graph_emb, article2idx, bfs, graph)
    mrr_c    = train_improved(
        model, feat_c, scorer_c, train_samples, val_samples,
        use_hard_negatives=False, use_listnet=True,
        n_epochs=15, run_name="exp_C_listnet"
    )
    results["C_listnet"] = mrr_c

    # ── Experiment D: Full Improved (16 features + ListNet) ───────────────
    print("\n── Experiment D: Full Improved ───────────────────────────────")
    scorer_d = RicherScoringHead(input_dim=16)
    feat_d   = RicherFeatureBuilder(
        text_emb, graph_emb, article2idx, bfs, graph,
        structural_feats=struct_feats
    )
    mrr_d    = train_improved(
        model, feat_d, scorer_d, train_samples, val_samples,
        use_hard_negatives=False, use_listnet=True,
        n_epochs=20, run_name="exp_D_full_improved"
    )
    results["D_full"] = mrr_d

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ABLATION RESULTS")
    print("="*60)
    print(f"  A (baseline, BPR, 10 feat):          MRR = 0.5584")
    print(f"  B (hard negatives, 10 feat):         MRR = {results.get('B_hard_negs', '?'):.4f}")
    print(f"  C (ListNet, 10 feat):                MRR = {results.get('C_listnet', '?'):.4f}")
    print(f"  D (ListNet + 16 feat, full):         MRR = {results.get('D_full', '?'):.4f}")
    print("="*60)
    print("\nThis table goes directly into your writeup / README as Table 1.")
    print("Open MLflow UI with: mlflow ui")

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from phase1_model import WikiNavigator, ScoringHead

    print("Loading data...")
    with open(os.path.join(OUT_DIR, "article_index.pkl"), "rb") as f:
        idx_data = pickle.load(f)
    with open(os.path.join(OUT_DIR, "bfs_distances.pkl"), "rb") as f:
        bfs = pickle.load(f)
    with open(os.path.join(OUT_DIR, "graph.pkl"), "rb") as f:
        graph = pickle.load(f)
    with open(os.path.join(OUT_DIR, "train_samples.pkl"), "rb") as f:
        train_samples = pickle.load(f)
    with open(os.path.join(OUT_DIR, "val_samples.pkl"), "rb") as f:
        val_samples = pickle.load(f)

    text_emb    = np.load(os.path.join(OUT_DIR, "text_embeddings.npy"))
    article2idx = idx_data["article2idx"]

    model = WikiNavigator(text_emb, article2idx, bfs, graph)
    model.build_feature_builder()

    mlflow.set_experiment("wikispeedia_ablation")
    run_ablation(model, train_samples, val_samples, text_emb, article2idx, bfs, graph)