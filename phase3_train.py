import os
import pickle
import random
import time
import mlflow
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from seed_utils import set_seed
set_seed(42)

# IMPORT YOUR FUSION MODEL HERE
from phase3_fusion_model import WikiFusionRecommender

OUT_DIR = "./processed"
CKPT_DIR = "./checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

class WikiDataset(Dataset):
    def __init__(self, samples: list[dict]):
        self.samples = [s for s in samples if len(s["candidates"]) >= 2]
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

def collate_fn(batch):
    return batch

# ──────────────────────────────────────────────────────────────────────────────
# Loss & Evaluation (with Hard Negative Mining)
# ──────────────────────────────────────────────────────────────────────────────
def bpr_loss(scores: torch.Tensor, clicked_idx: int, n_neg: int = 5, hard_ratio: float = 0.5) -> torch.Tensor:
    pos_score = scores[clicked_idx]
    neg_indices = [i for i in range(len(scores)) if i != clicked_idx]

    if len(neg_indices) == 0:
        return torch.tensor(0.0, requires_grad=True, device=scores.device)

    n_hard = int(n_neg * hard_ratio)
    n_random = min(n_neg - n_hard, len(neg_indices))
    sampled_neg = random.sample(neg_indices, n_random)

    if n_hard > 0:
        with torch.no_grad():
            pool_scores = scores.clone()
            pool_scores[clicked_idx] = -float('inf')
            for idx in sampled_neg:
                pool_scores[idx] = -float('inf')
            
            remaining_valid = (pool_scores > -float('inf')).sum().item()
            k = min(n_hard, remaining_valid)
            if k > 0:
                _, hard_indices = torch.topk(pool_scores, k)
                sampled_neg.extend(hard_indices.tolist())

    neg_scores = scores[sampled_neg]
    loss = -torch.log(torch.sigmoid(pos_score - neg_scores) + 1e-8).mean()
    return loss

def evaluate(model: WikiFusionRecommender, samples: list[dict], max_eval: int = 2000) -> dict:
    model.eval()
    eval_samples = random.sample(samples, min(max_eval, len(samples)))
    mrr_sum = hit1 = hit3 = hit5 = total = 0

    with torch.no_grad():
        eval_batch_size = 256
        for i in tqdm(range(0, len(eval_samples), eval_batch_size), desc="Evaluating", leave=False):
            chunk = [s for s in eval_samples[i:i + eval_batch_size] if len(s["candidates"]) >= 2]
            if len(chunk) == 0: continue
            
            # NOTE: train_mode=False for fast inference
            score_list = model.score_batch(chunk, train_mode=False)
            for s, scores in zip(chunk, score_list):
                clicked_idx = s["clicked_idx"]
                ranked  = torch.argsort(scores, descending=True).tolist()
                rank    = ranked.index(clicked_idx) + 1

                mrr_sum += 1.0 / rank
                hit1    += int(rank == 1)
                hit3    += int(rank <= 3)
                hit5    += int(rank <= 5)
                total   += 1

    if total == 0: return {"mrr": 0, "hit@1": 0, "hit@3": 0, "hit@5": 0}
    return { "mrr": mrr_sum/total, "hit@1": hit1/total, "hit@3": hit3/total, "hit@5": hit5/total }

# ──────────────────────────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────────────────────────
"""
Fix for phase3_train.py — evaluate() section inside train()
============================================================
Two problems in the original:
  1. model.train() is set at epoch start but evaluate() runs without
     switching to model.eval() first. This means:
       - Dropout is ACTIVE during evaluation (scores are stochastic)
       - BatchNorm uses batch stats instead of running stats
       - MRR numbers are slightly wrong every epoch
  2. GraphSAGE embeddings are updated during training (train_mode=True)
     but evaluate() uses stale embeddings from build_feature_builder()
     called before training started. The eval is judging the model
     on old graph representations, not the ones it just trained.

Replace the train() function in phase3_train.py with this version.
Only the epoch loop body changed — everything else is identical.
"""

def train(
    model: WikiFusionRecommender,
    train_samples: list[dict],
    val_samples: list[dict],
    n_epochs: int = 15,
    lr: float = 3e-4,
    batch_size: int = 64,
    patience: int = 4,
):
    dataloader = DataLoader(
        WikiDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=0.5, patience=2
    )

    best_mrr, best_epoch, no_improve = 0.0, 0, 0

    with mlflow.start_run(run_name="phase3_two_tower_fusion"):
        mlflow.log_params({
            "lr": lr,
            "batch_size": batch_size,
            "loss": "BPR_Hard_Negative",
            "n_epochs": n_epochs,
            "patience": patience,
        })

        for epoch in range(1, n_epochs + 1):
            # ── Training phase ────────────────────────────────────────────
            model.train()
            epoch_loss, n_batches = 0.0, 0
            t0 = time.time()

            for batch in tqdm(dataloader, desc=f"Epoch {epoch}/{n_epochs}", leave=False):
                optimiser.zero_grad()
                batch_loss = torch.zeros((), device=DEVICE)

                # train_mode=True: SAGE runs with gradients, Transformer trains
                score_list = model.score_batch(batch, train_mode=True)

                for sample, scores in zip(batch, score_list):
                    loss = bpr_loss(scores, sample["clicked_idx"])
                    batch_loss = batch_loss + loss

                batch_loss = batch_loss / len(batch)
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

                epoch_loss += batch_loss.item()
                n_batches  += 1

            avg_loss  = epoch_loss / max(n_batches, 1)
            train_time = time.time() - t0

            # ── Eval phase ────────────────────────────────────────────────
            # Step 1: Switch to eval mode BEFORE refreshing embeddings.
            #         This disables dropout in both Transformer and SAGE.
            model.eval()

            # Step 2: Recompute graph embeddings using the TRAINED SAGE weights.
            #         Without this, evaluate() uses stale embeddings from
            #         build_feature_builder() which was called before training.
            #         The model trained on one set of graph embeddings but
            #         would be evaluated on a completely different (old) set.
            with torch.no_grad():
                fresh_graph_emb = model.compute_graph_embeddings(train_mode=False)
                model.feat_builder.update_graph_embeddings(fresh_graph_emb)

            # Step 3: Now evaluate — dropout off, fresh graph embeddings
            val_metrics = evaluate(model, val_samples)

            # ── LR scheduling & logging ───────────────────────────────────
            scheduler.step(val_metrics["mrr"])

            print(
                f"Epoch {epoch:02d} | loss={avg_loss:.4f} | "
                f"MRR={val_metrics['mrr']:.4f} | "
                f"Hit@1={val_metrics['hit@1']:.3f} | "
                f"Hit@3={val_metrics['hit@3']:.3f} | "
                f"Hit@5={val_metrics['hit@5']:.3f} | "
                f"time={train_time:.1f}s"
            )

            mlflow.log_metrics(
                {
                    "train_loss":  avg_loss,
                    "val_mrr":     val_metrics["mrr"],
                    "val_hit_at_1": val_metrics["hit@1"],
                    "val_hit_at_3": val_metrics["hit@3"],
                    "val_hit_at_5": val_metrics["hit@5"],
                    "lr": optimiser.param_groups[0]["lr"],
                },
                step=epoch,
            )

            # ── Checkpoint ────────────────────────────────────────────────
            if val_metrics["mrr"] > best_mrr:
                best_mrr   = val_metrics["mrr"]
                best_epoch = epoch
                no_improve = 0
                ckpt_path  = os.path.join(CKPT_DIR, "best_model_fusion.pt")
                torch.save(
                    {
                        "epoch":       epoch,
                        "model_state": model.state_dict(),
                        "val_mrr":     best_mrr,
                    },
                    ckpt_path,
                )
                mlflow.log_artifact(ckpt_path)
                print(f" New best MRR={best_mrr:.4f} at epoch {epoch}")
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
    print(f"Training on device: {DEVICE}")
    with open(os.path.join(OUT_DIR, "article_index.pkl"), "rb") as f: idx_data = pickle.load(f)
    with open(os.path.join(OUT_DIR, "bfs_distances.pkl"), "rb") as f: bfs = pickle.load(f)
    with open(os.path.join(OUT_DIR, "graph.pkl"), "rb") as f: graph = pickle.load(f)
    with open(os.path.join(OUT_DIR, "train_samples.pkl"), "rb") as f: train_samples = pickle.load(f)
    with open(os.path.join(OUT_DIR, "val_samples.pkl"), "rb") as f: val_samples = pickle.load(f)
    with open(os.path.join(OUT_DIR, "test_samples.pkl"), "rb") as f: test_samples = pickle.load(f)

    text_emb = np.load(os.path.join(OUT_DIR, "text_embeddings.npy"))

    # Initialize the Fusion God Model
    model = WikiFusionRecommender(
        text_embeddings=text_emb, 
        article2idx=idx_data["article2idx"], 
        bfs_distances=bfs, 
        graph=graph,
        max_seq_len=20
    )
    model.to(DEVICE)
    
    # Must build the initial graph state before training
    print("Building initial graph embeddings...")
    model.build_feature_builder()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}\n")

    mlflow.set_experiment("wikispeedia_recommender")
    
    # Because there are 2.7M parameters now, a batch size of 128 is perfect for GPU memory
    train(model, train_samples, val_samples, n_epochs=100, lr=3e-4, batch_size=128, patience=100)

    # ── Final test evaluation ──────────────────────────────────────────────
    print("\n── Final Test Evaluation ─────────────────────────────────────")
    # Load best checkpoint
    ckpt = torch.load(os.path.join(CKPT_DIR, "best_model_fusion.pt"), map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])

    test_metrics = evaluate(model, test_samples, max_eval=5000)
    print(f"\n  Test MRR  = {test_metrics['mrr']:.4f}")
    print(f"  Hit@1     = {test_metrics['hit@1']:.3f}")
    print(f"  Hit@3     = {test_metrics['hit@3']:.3f}")
    print(f"  Hit@5     = {test_metrics['hit@5']:.3f}")

    # print(f"\n  Baseline MRR  = {baseline['mrr']:.4f}")
    # improvement = (test_metrics['mrr'] - baseline['mrr']) / baseline['mrr'] * 100
    # print(f"  Improvement   = {improvement:+.1f}% over TF-IDF baseline")

    # print("\n Phase 1 complete. Model checkpoint saved to ./checkpoints/best_model.pt")