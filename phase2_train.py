"""
Phase 1 — Step 4: Training Loop
================================
What this file does:
  - Defines the loss function (BPR — Bayesian Personalised Ranking)
  - Trains the WikiNavigator model
  - Evaluates with MRR and Hit@k metrics
  - Logs everything to MLflow
  - Saves the best checkpoint

Why BPR Loss?
  Classic cross-entropy would treat this as "classify which link is correct."
  But we don't want classification — we want RANKING.

  BPR (Bayesian Personalised Ranking) directly optimises the idea:
    "The clicked link should score HIGHER than all non-clicked links."

  For each training sample:
    pos_score = score of the link the human clicked
    neg_score = score of a randomly sampled non-clicked link
    loss = -log(sigmoid(pos_score - neg_score))

  This is equivalent to saying: "I don't care about the absolute scores —
  I just want the correct answer ranked above wrong answers."

  Why not cross-entropy?
    Cross-entropy would push the positive score high and all negatives low.
    With 50+ candidates per page, most negatives are actually reasonable links —
    punishing all of them equally is wrong. BPR is softer and more appropriate.
"""

import os
import pickle
import random
import time

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from phase1_model_new import WikiNavigator
from phase2_model import PathTransformer
from seed_utils import set_seed

OUT_DIR = "./processed"
CKPT_DIR = "/home/sai/wikispeed/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

set_seed(42)

if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise RuntimeError("cuda:1 is required but not available on this machine.")
DEVICE = torch.device("cuda:1")
# DEVICE = torch.device("cpu")


# ──────────────────────────────────────────────────────────────────────────────
# 1. Dataset
# ──────────────────────────────────────────────────────────────────────────────
class WikiDataset(Dataset):
    """
    Wraps the training samples. Each item is one navigation step:
      {current, target, clicked, candidates, clicked_idx}

    We don't batch by article — we batch by navigation step.
    Each step is independent given the graph + embeddings.
    """

    def __init__(self, samples: list[dict]):
        # Filter out samples with no meaningful choice
        self.samples = [s for s in samples if len(s["candidates"]) >= 2]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    """
    Custom collate: just return the list of dicts.
    We can't stack them into tensors because candidates lists have different lengths.
    The model handles variable-length candidates internally.
    """
    return batch


# ──────────────────────────────────────────────────────────────────────────────
# 2. BPR Loss
# ──────────────────────────────────────────────────────────────────────────────
def bpr_loss(
    scores: torch.Tensor,     # (C,) — scores for all candidates
    clicked_idx: int,         # index of the human-clicked link
    n_neg: int = 5,           # number of negatives to sample per positive
) -> torch.Tensor:
    """
    Bayesian Personalised Ranking loss.

    For each positive (clicked link), sample n_neg negatives and compute:
      loss = mean(-log(sigmoid(pos_score - neg_score)))

    Why sample negatives instead of using all?
      With 50+ candidates per step, using all negatives per step
      would create very noisy gradients (most are reasonable choices).
      Sampling 5 negatives is faster and often performs as well.
    """
    pos_score = scores[clicked_idx]

    # Sample negative indices (excluding the positive)
    n_candidates = len(scores)
    neg_indices  = [i for i in range(n_candidates) if i != clicked_idx]

    if len(neg_indices) == 0:
        return torch.zeros((), device=scores.device, requires_grad=True)

    sampled_neg = random.sample(neg_indices, min(n_neg, len(neg_indices)))
    neg_scores  = scores[sampled_neg]

    # BPR: we want pos_score > neg_score for all negatives
    loss = -torch.log(torch.sigmoid(pos_score - neg_scores) + 1e-8).mean()
    return loss

# def bpr_loss(
#     scores: torch.Tensor,     # (C,) — scores for all candidates
#     clicked_idx: int,         # index of the human-clicked link
#     n_neg: int = 5,           # total negatives to sample per positive
#     hard_ratio: float = 0.5   # Ratio of hard negatives to random negatives
# ) -> torch.Tensor:
#     """
#     Bayesian Personalised Ranking loss with Online Hard Negative Mining.
    
#     Mixes random negative sampling (for stability) with hard negative mining 
#     (punishing the incorrect links the model incorrectly scored the highest).
#     """
#     pos_score = scores[clicked_idx]
#     n_candidates = len(scores)
    
#     # All possible negative indices
#     neg_indices = [i for i in range(n_candidates) if i != clicked_idx]

#     if len(neg_indices) == 0:
#         # Edge case: No other links to click on the page
#         return torch.tensor(0.0, requires_grad=True, device=scores.device)

#     # 1. Determine how many of each type to sample
#     n_hard = int(n_neg * hard_ratio)
#     n_random = min(n_neg - n_hard, len(neg_indices))

#     # 2. Sample Random Negatives (Exploration)
#     sampled_neg = random.sample(neg_indices, n_random)

#     # 3. Mine Hard Negatives (Exploitation)
#     # We want the negatives that the model incorrectly scored the HIGHEST.
#     if n_hard > 0:
#         with torch.no_grad(): # Don't track gradients for the mining process
#             # Clone scores so we don't break the computational graph
#             pool_scores = scores.clone()
            
#             # Mask out the positive item so it cannot be selected
#             pool_scores[clicked_idx] = -float('inf')
            
#             # Mask out the random negatives we already selected
#             for idx in sampled_neg:
#                 pool_scores[idx] = -float('inf')
            
#             # Check how many valid candidates are left to choose from
#             remaining_valid = (pool_scores > -float('inf')).sum().item()
#             k = min(n_hard, remaining_valid)
            
#             if k > 0:
#                 # torch.topk gets the indices of the highest scoring remaining mistakes
#                 _, hard_indices = torch.topk(pool_scores, k)
#                 sampled_neg.extend(hard_indices.tolist())

#     # 4. Gather the final negative scores and compute BPR
#     neg_scores = scores[sampled_neg]
    
#     # BPR: we want pos_score > neg_score for all sampled negatives
#     loss = -torch.log(torch.sigmoid(pos_score - neg_scores) + 1e-8).mean()
    
#     return loss

# ──────────────────────────────────────────────────────────────────────────────
# 3. Evaluation Metrics
# ──────────────────────────────────────────────────────────────────────────────
def evaluate(
    model: PathTransformer,
    samples: list[dict],
    max_eval: int = 2000,
    device: torch.device = DEVICE,
) -> dict:
    """
    Computes:
      MRR  (Mean Reciprocal Rank):
        For each sample, rank all candidates by score.
        Find where the correct link lands (rank r).
        MRR = mean(1/r) across all samples.
        MRR=1.0 means we always rank the correct link first.
        MRR=0.5 means it's usually ranked 2nd.

      Hit@1: fraction of samples where correct link is ranked #1
      Hit@3: fraction of samples where correct link is in top 3
      Hit@5: fraction of samples where correct link is in top 5

    Why MRR?
      It's the standard metric for ranking/recommendation systems.
      It penalises getting the answer at rank 5 much more than rank 2.
      It's directly interpretable: "on average, the correct link is at rank 1/MRR".
    """
    model.eval()
    eval_samples = random.sample(samples, min(max_eval, len(samples)))

    mrr_sum = 0.0
    hit1 = hit3 = hit5 = 0
    total = 0

    with torch.no_grad():
        eval_batch_size = 256
        for i in tqdm(range(0, len(eval_samples), eval_batch_size), desc="Evaluating", leave=False):
            chunk = eval_samples[i:i + eval_batch_size]
            chunk = [s for s in chunk if len(s["candidates"]) >= 2]
            if len(chunk) == 0:
                continue

            score_list = model.score_batch(chunk, train_mode=False)
            for s, scores in zip(chunk, score_list):
                clicked_idx = s["clicked_idx"]
                ranked  = torch.argsort(scores, descending=True).tolist()
                rank    = ranked.index(clicked_idx) + 1  # 1-indexed

                mrr_sum += 1.0 / rank
                hit1    += int(rank == 1)
                hit3    += int(rank <= 3)
                hit5    += int(rank <= 5)
                total   += 1

    if total == 0:
        return {"mrr": 0, "hit@1": 0, "hit@3": 0, "hit@5": 0}

    return {
        "mrr":    mrr_sum / total,
        "hit@1":  hit1   / total,
        "hit@3":  hit3   / total,
        "hit@5":  hit5   / total,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 4. Baseline Evaluation
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_baseline_tfidf(
    samples: list[dict],
    text_embeddings: np.ndarray,
    article2idx: dict,
    max_eval: int = 2000,
) -> dict:
    """
    TF-IDF cosine baseline:
      "Pick the candidate whose text embedding is most similar to the target."

    No learning, no graph. Just semantic similarity.
    This is what we need to beat.
    """
    eval_samples = random.sample(samples, min(max_eval, len(samples)))
    mrr_sum = hit1 = hit3 = hit5 = total = 0

    for s in tqdm(eval_samples, desc="Baseline (TF-IDF)", leave=False):
        candidates  = s["candidates"]
        clicked_idx = s["clicked_idx"]
        target      = s["target"]

        if target not in article2idx or len(candidates) < 2:
            continue

        t_idx = article2idx[target]
        t_vec = text_embeddings[t_idx]

        scores = []
        for cand in candidates:
            if cand in article2idx:
                c_vec = text_embeddings[article2idx[cand]]
                scores.append(float(np.dot(c_vec, t_vec)))
            else:
                scores.append(0.0)

        ranked = np.argsort(scores)[::-1].tolist()
        rank   = ranked.index(clicked_idx) + 1

        mrr_sum += 1.0 / rank
        hit1    += int(rank == 1)
        hit3    += int(rank <= 3)
        hit5    += int(rank <= 5)
        total   += 1

    return {
        "mrr":   mrr_sum / total,
        "hit@1": hit1    / total,
        "hit@3": hit3    / total,
        "hit@5": hit5    / total,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5. Training Loop
# ──────────────────────────────────────────────────────────────────────────────
def train(
    model: PathTransformer,
    train_samples: list[dict],
    val_samples: list[dict],
    n_epochs: int   = 15,
    lr: float       = 3e-4,
    batch_size: int = 64,
    patience: int   = 3,       # early stopping patience
    run_name: str   = "option_a_fusion",
    device: torch.device = DEVICE,
):
    """
    Training loop with:
      - BPR loss (ranking objective)
      - Adam optimiser with learning rate scheduling
      - Early stopping on validation MRR
      - MLflow logging of all metrics and hyperparameters
      - Model checkpointing (save best)
    """
    dataset    = WikiDataset(train_samples)
    dataloader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = True,
        collate_fn  = collate_fn,
        num_workers = 0,
    )

    optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=0.5, patience=2
    )

    best_mrr   = 0.0
    best_epoch = 0
    no_improve = 0

    with mlflow.start_run(run_name=run_name):
        # Log hyperparameters
        mlflow.log_params({
            "model":         "PathTransformer_OptionA",
            "n_epochs":      n_epochs,
            "lr":            lr,
            "batch_size":    batch_size,
            "sage_layers":   2,
            "sage_hidden":   256,
            "sage_out":      128,
            "scoring_mlp":   "10→64→32→1",
            "loss":          "BPR",
            "n_neg_per_pos": 5,
            "train_samples": len(train_samples),
            "val_samples":   len(val_samples),
        })

        for epoch in range(1, n_epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches  = 0
            t0 = time.time()

            for batch in tqdm(dataloader, desc=f"Epoch {epoch}/{n_epochs}", leave=False):
                optimiser.zero_grad()
                batch_loss = torch.zeros((), device=device)

                score_list = model.score_batch(batch, train_mode=True)
                for sample, scores in zip(batch, score_list):
                    loss = bpr_loss(scores, sample["clicked_idx"])
                    batch_loss = batch_loss + loss

                batch_loss = batch_loss / len(batch)
                batch_loss.backward()

                # Gradient clipping — prevents exploding gradients
                # especially important early in training when loss is large
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimiser.step()
                epoch_loss += batch_loss.item()
                n_batches  += 1

            avg_loss  = epoch_loss / max(n_batches, 1)
            elapsed   = time.time() - t0

            # Validate
            val_metrics = evaluate(model, val_samples, device=device)
            scheduler.step(val_metrics["mrr"])

            print(
                f"Epoch {epoch:02d} | loss={avg_loss:.4f} | "
                f"MRR={val_metrics['mrr']:.4f} | "
                f"Hit@1={val_metrics['hit@1']:.3f} | "
                f"Hit@3={val_metrics['hit@3']:.3f} | "
                f"time={elapsed:.1f}s"
            )

            # Log to MLflow
            mlflow.log_metrics({
                "train_loss": avg_loss,
                "val_mrr":    val_metrics["mrr"],
                "val_hit_at_1":  val_metrics["hit@1"],
                "val_hit_at_3":  val_metrics["hit@3"],
                "val_hit_at_5":  val_metrics["hit@5"],
                "lr":         optimiser.param_groups[0]["lr"],
            }, step=epoch)

            # Save best model
            if val_metrics["mrr"] > best_mrr:
                best_mrr   = val_metrics["mrr"]
                best_epoch = epoch
                no_improve = 0
                ckpt_path  = os.path.join(CKPT_DIR, "best_model_hns.pt")
                torch.save({
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "val_mrr":     best_mrr,
                }, ckpt_path)
                mlflow.log_artifact(ckpt_path)
                print(f"New best MRR={best_mrr:.4f} at epoch {epoch}")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs)")
                    break

        mlflow.log_metrics({"best_val_mrr": best_mrr, "best_epoch": best_epoch})
        print(f"\nTraining complete. Best MRR={best_mrr:.4f} at epoch {best_epoch}")

    return best_mrr


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load data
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
    with open(os.path.join(OUT_DIR, "test_samples.pkl"), "rb") as f:
        test_samples = pickle.load(f)

    text_emb    = np.load(os.path.join(OUT_DIR, "text_embeddings.npy"))
    article2idx = idx_data["article2idx"]

    # ── Baseline first ─────────────────────────────────────────────────────
    print("\n── Evaluating TF-IDF Baseline ────────────────────────────────")
    baseline = evaluate_baseline_tfidf(val_samples, text_emb, article2idx)
    print(f"  MRR={baseline['mrr']:.4f} | Hit@1={baseline['hit@1']:.3f} | "
          f"Hit@3={baseline['hit@3']:.3f} | Hit@5={baseline['hit@5']:.3f}")
    print("  (Our model must beat this)\n")

    # ── Build model ────────────────────────────────────────────────────────
    print("Building model...")
    # model = WikiNavigator(
    #     text_embeddings = text_emb,
    #     article2idx     = article2idx,
    #     bfs_distances   = bfs,
    #     graph           = graph,
    # )

    # Instead of WikiNavigator, initialize the Transformer:
    model = PathTransformer(
        text_embeddings=text_emb, 
        article2idx=idx_data["article2idx"], 
        max_seq_len=20
    )

    device = DEVICE
    print(f"Training on device: {device}")
    model.to(device)

    # print("Computing initial graph embeddings...")
    # model.build_feature_builder()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}\n")

    # ── Train ──────────────────────────────────────────────────────────────
    mlflow.set_experiment("wikispeedia_recommender")
    best_mrr = train(
        model          = model,
        train_samples  = train_samples,
        val_samples    = val_samples,
        n_epochs       = 100,
        lr             = 3e-4,
        batch_size     = 256,
        patience       = 100,
        run_name       = "option_a_graph_nlp_fusion",
        device         = device,
    )

    # ── Final test evaluation ──────────────────────────────────────────────
    print("\n── Final Test Evaluation ─────────────────────────────────────")
    # Load best checkpoint
    ckpt = torch.load(os.path.join(CKPT_DIR, "best_model_hns.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_samples, max_eval=5000, device=device)
    print(f"\n  Test MRR  = {test_metrics['mrr']:.4f}")
    print(f"  Hit@1     = {test_metrics['hit@1']:.3f}")
    print(f"  Hit@3     = {test_metrics['hit@3']:.3f}")
    print(f"  Hit@5     = {test_metrics['hit@5']:.3f}")

    print(f"\n  Baseline MRR  = {baseline['mrr']:.4f}")
    improvement = (test_metrics['mrr'] - baseline['mrr']) / baseline['mrr'] * 100
    print(f"  Improvement   = {improvement:+.1f}% over TF-IDF baseline")

    print("\n Phase 1 complete. Model checkpoint saved to ./checkpoints/best_model.pt")
