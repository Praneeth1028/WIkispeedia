"""
Phase 1 — Step 2: Text Embeddings with DistilBERT
==================================================
What this file does:
  - Loads the plain-text content of each Wikipedia article
  - Encodes every article into a 768-dim vector using DistilBERT
  - Saves the embedding matrix for use in the model

Why DistilBERT?
  - BERT captures deep semantic meaning; "Solar System" and "Planet"
    will have similar embeddings even with no shared words
  - DistilBERT is 40% smaller and 60% faster than BERT with 97% of
    the performance — ideal for 4,600 articles on a laptop/Colab
  - Sentence-transformers library makes this dead simple

Why not TF-IDF?
  - TF-IDF is a bag-of-words: "bank" (river) = "bank" (money)
  - DistilBERT understands context and semantics
  - Our model needs to understand that "Earth" is relevant to
    "Norway" not because they share words, but because both are
    geographic/physical concepts — that's a semantic judgment

Run time: ~5-10 minutes on CPU, ~1 min on GPU for 4,600 articles
"""

import os
import pickle
import re
import urllib.parse

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

DATA_DIR = "./data/wikispeedia_paths-and-graph"
OUT_DIR  = "./processed"
os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# 1. Load article text
# ──────────────────────────────────────────────────────────────────────────────
def load_article_texts(data_dir: str, articles: list[str]) -> dict[str, str]:
    """
    Loads plain text for each article from the plaintext_articles/ folder.

    The folder has one .txt file per article, named with URL encoding.
    e.g., "Solar_System" → "Solar_System.txt"

    We truncate to the first 512 characters because:
      - DistilBERT has a 512-token limit anyway
      - The first paragraph captures the article's core meaning
      - Processing shorter text is much faster
    """
    text_dir = os.path.join(data_dir, "plaintext_articles")
    article_texts = {}
    missing = 0

    for article in tqdm(articles, desc="Loading article texts"):
        # The file uses URL-encoded names
        filename = urllib.parse.quote(article, safe="") + ".txt"
        filepath = os.path.join(text_dir, filename)
        
        if not os.path.exists(filepath):
            # Fallback: use article name itself as the "text"
            # Better than nothing — the name alone carries meaning
            article_texts[article] = article.replace("_", " ")
            missing += 1
            continue

        with open(filepath, encoding="utf-8", errors="ignore") as f:
            raw = f.read()

        # Clean up: remove wiki markup artifacts
        text = re.sub(r"\n+", " ", raw)
        text = re.sub(r"\s+", " ", text).strip()

        # Use article name + first 400 chars of content
        # Prepending the name helps the encoder anchor on the topic
        article_name_clean = article.replace("_", " ")
        combined = f"{article_name_clean}. {text[:400]}"
        article_texts[article] = combined

    print(f"Article texts loaded: {len(article_texts)} | Missing files: {missing}")
    print(len(article_texts))
    print(list(article_texts.items())[100])
    return article_texts


# ──────────────────────────────────────────────────────────────────────────────
# 2. Encode with DistilBERT
# ──────────────────────────────────────────────────────────────────────────────
def encode_articles(
    article_texts: dict[str, str],
    articles: list[str],
    out_path: str,
    batch_size: int = 64,
    model_name: str = "all-MiniLM-L6-v2",   # fast + strong semantic model
) -> np.ndarray:
    """
    Encodes all articles into a matrix of shape (N_articles, embedding_dim).

    Why all-MiniLM-L6-v2 instead of raw DistilBERT?
      - It's a sentence-transformer fine-tuned specifically for
        semantic similarity tasks — exactly what we need
      - 384-dim output (vs 768 for BERT) — smaller, faster, still excellent
      - Trained with contrastive learning on 1B+ sentence pairs
      - Consistently outperforms raw DistilBERT on similarity benchmarks

    The output matrix rows correspond 1-to-1 with the `articles` list.
    So embedding[article2idx["Solar_System"]] = embedding of Solar System.
    """
    if os.path.exists(out_path):
        print(f"Loading cached embeddings from {out_path}")
        return np.load(out_path)

    print(f"Encoding {len(articles)} articles with {model_name}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = SentenceTransformer(model_name, device=device)

    # Encode in the same order as the articles list
    texts = [article_texts[a] for a in articles]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize → cosine sim = dot product
    )

    np.save(out_path, embeddings)
    print(f"Embeddings shape: {embeddings.shape} | Saved to {out_path}")
    return embeddings

def encode_articles_distilbert(
    article_texts: dict[str, str],
    articles: list[str],
    out_path: str,
    batch_size: int = 32,
    model_name: str = "distilbert-base-uncased",
    max_length: int = 256,
) -> np.ndarray:
    """
    Encode articles with raw DistilBERT (CLS embedding), output shape: (N, 768).
    """
    if os.path.exists(out_path):
        print(f"Loading cached embeddings from {out_path}")
        return np.load(out_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding {len(articles)} articles with {model_name} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    texts = [article_texts[a] for a in articles]
    all_embs = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="DistilBERT encoding"):
            batch_texts = texts[i:i + batch_size]

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            outputs = model(**enc)                      # last_hidden_state: (B, T, 768)
            cls_emb = outputs.last_hidden_state[:, 0]   # (B, 768)
            cls_emb = F.normalize(cls_emb, p=2, dim=1)  # cosine-friendly
            all_embs.append(cls_emb.cpu())

    embeddings = torch.cat(all_embs, dim=0).numpy()    # (N, 768)
    np.save(out_path, embeddings)
    print(f"Embeddings shape: {embeddings.shape} | Saved to {out_path}")
    return embeddings


# ──────────────────────────────────────────────────────────────────────────────
# 3. Quick sanity check
# ──────────────────────────────────────────────────────────────────────────────
def sanity_check(embeddings: np.ndarray, articles: list[str], article2idx: dict):
    """
    Spot-check: find the top-5 most similar articles to a query.
    This is NOT used in training — just a human-readable verification
    that the embeddings make semantic sense before we proceed.
    """
    print("\n── Sanity Check: Nearest Neighbours ─────────────────────────")

    def nearest(query: str, top_k: int = 5):
        if query not in article2idx:
            print(f"  '{query}' not in articles"); return
        idx  = article2idx[query]
        qvec = embeddings[idx]
        # Cosine similarity (embeddings are L2-normalized, so dot product = cosine)
        sims = embeddings @ qvec
        sims[idx] = -1  # exclude self
        top  = np.argsort(sims)[::-1][:top_k]
        print(f"\n  Most similar to '{query}':")
        for rank, i in enumerate(top, 1):
            print(f"    {rank}. {articles[i]:<40} sim={sims[i]:.3f}")

    nearest("Norway")
    nearest("Solar_System")
    nearest("Adolf_Hitler")
    print("─────────────────────────────────────────────────────────────\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load article index from step 1
    with open(os.path.join(OUT_DIR, "article_index.pkl"), "rb") as f:
        idx_data = pickle.load(f)
    article2idx = idx_data["article2idx"]
    idx2article = idx_data["idx2article"]
    articles    = [idx2article[i] for i in range(len(idx2article))]
    print(len(articles))

    # Load texts
    article_texts = load_article_texts(DATA_DIR, articles)

    # Encode
    embeddings_st = encode_articles(
        article_texts,
        articles,
        out_path=os.path.join(OUT_DIR, "text_embeddings.npy"),
    )

    embeddings_bert = encode_articles_distilbert(
        article_texts,
        articles,
        out_path=os.path.join(OUT_DIR, "text_embeddings_dbert.npy"),
    )

    # Sanity check
    sanity_check(embeddings_st, articles, article2idx)
    sanity_check(embeddings_bert, articles, article2idx)

    # Save texts too (useful for debugging later)
    with open(os.path.join(OUT_DIR, "article_texts.pkl"), "wb") as f:
        pickle.dump(article_texts, f)

    print("✅ Text embeddings ready.")
    print(f"   Shape: {embeddings_st.shape}   (n_articles × embed_dim)")
    print(f"   Each row = one article's semantic vector")
    print(f"   Cosine similarity between rows = semantic closeness")
