"""
Phase 1 — Step 1: Data Preparation & Graph Construction
========================================================
What this file does:
  - Loads the Wikispeedia dataset (articles, links, paths)
  - Builds a directed NetworkX graph of article links
  - Computes BFS shortest-path distances (used as a feature later)
  - Creates training samples: for each step in a finished path,
    we record (current, target, clicked_link, other_links_on_page)
  - Saves everything cleanly for the model to consume

Why each decision was made is explained inline.
"""

import os
import pickle
import urllib.parse
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

# ─── Paths ────────────────────────────────────────────────────────────────────
# Adjust DATA_DIR to wherever you unzipped the SNAP Wikispeedia dataset
DATA_DIR = "./data/wikispeedia_paths-and-graph"
OUT_DIR  = "./processed"
os.makedirs(OUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load Articles
# ──────────────────────────────────────────────────────────────────────────────
def load_articles(data_dir: str) -> list[str]:
    """
    Returns a list of article names (URL-decoded).
    The file has comment lines starting with '#' — we skip those.
    """
    articles = []
    with open(os.path.join(data_dir, "articles.tsv")) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            articles.append(urllib.parse.unquote(line))
    print(f"Loaded {len(articles)} articles")
    return articles


# ──────────────────────────────────────────────────────────────────────────────
# 2. Build the Link Graph
# ──────────────────────────────────────────────────────────────────────────────
def build_graph(data_dir: str, articles: list[str]) -> nx.DiGraph:
    """
    Builds a directed graph where:
      - Nodes  = articles
      - Edges  = hyperlinks from one article to another

    Why DiGraph (directed)?
      Wikipedia links are one-directional. A → B doesn't mean B → A.
      Navigation is also directional — you can only follow links forward.
    """
    G = nx.DiGraph()
    G.add_nodes_from(articles)

    with open(os.path.join(data_dir, "links.tsv")) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                src = urllib.parse.unquote(parts[0])
                dst = urllib.parse.unquote(parts[1])
                if src in G and dst in G:
                    G.add_edge(src, dst)

    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ──────────────────────────────────────────────────────────────────────────────
# 3. Load Navigation Paths
# ──────────────────────────────────────────────────────────────────────────────
def load_paths(data_dir: str) -> tuple[list, list]:
    """
    Returns (finished_paths, unfinished_paths).
    Each path is a list of article names.

    The dataset uses '<' to indicate a back-click (user pressed back button).
    We handle this by simulating the back navigation.

    Why keep unfinished paths?
      - Used in Option B (path success prediction)
      - Can also be used as hard negatives in training
    """

    def parse_path_file(filepath: str) -> list[dict]:
        records = []
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                # Format: hashedIpAddress  timestamp  durationInSec  path  rating(optional)
                if len(parts) < 4:
                    continue
                raw_path = parts[3].split(";")
                # Simulate back-clicks
                resolved = []
                for step in raw_path:
                    if step == "<":
                        if resolved:
                            resolved.pop()
                    else:
                        resolved.append(urllib.parse.unquote(step))
                records.append({
                    "duration_sec": float(parts[2]) if parts[2] != "NULL" else None,
                    "path": resolved,
                    "source": resolved[0] if resolved else None,
                    "target": resolved[-1] if resolved else None,
                    "n_clicks": len(resolved) - 1,
                    "raw_path": parts[3],   # keep original for analysis
                })
        return records

    finished   = parse_path_file(os.path.join(data_dir, "paths_finished.tsv"))
    unfinished = parse_path_file(os.path.join(data_dir, "paths_unfinished.tsv"))

    print(f"Finished paths:   {len(finished)}")
    print(f"Unfinished paths: {len(unfinished)}")
    return finished, unfinished


# ──────────────────────────────────────────────────────────────────────────────
# 4. Build Training Samples
# ──────────────────────────────────────────────────────────────────────────────
def build_training_samples(
    finished_paths: list[dict],
    graph: nx.DiGraph,
    min_path_len: int = 2,
) -> list[dict]:
    """
    For each step in each finished path, create one training sample:

      {
        "current":     "Solar_System",
        "target":      "Norway",
        "clicked":     "Earth",          ← the link the human chose (POSITIVE)
        "candidates":  ["Earth", "Sun",  ← all links on the current page
                        "Planet", ...],
        "clicked_idx": 0,               ← index of positive in candidates list
        "path_so_far": ["Asteroid", "Solar_System"]
      }

    Why this structure?
      - "clicked" is our supervision signal — the human chose this
      - "candidates" = out-neighbors of current in the graph
        (these are the only links visible on the page)
      - At training time: we want model to rank "clicked" above all others
      - At inference time: we rank "candidates" and return the top one

    Why only finished paths?
      - Unfinished paths don't have a reliable "correct" next step
      - The human gave up, so their clicks may not be good training signal
      - We'll use unfinished paths later for path-success prediction (Option B)
    """
    samples = []
    skipped = 0

    for record in tqdm(finished_paths, desc="Building training samples"):
        path = record["path"]
        target = record["target"]

        if len(path) < min_path_len:
            skipped += 1
            continue

        # Each consecutive pair (current → next) is one training sample
        for i in range(len(path) - 1):
            current = path[i]
            clicked = path[i + 1]

            # Get all links on the current page
            if current not in graph:
                skipped += 1
                continue

            candidates = list(graph.successors(current))

            if clicked not in candidates:
                # This happens when the human used back-navigation edge cases
                skipped += 1
                continue

            if len(candidates) < 2:
                # No meaningful ranking if only 1 or 0 links
                skipped += 1
                continue

            samples.append({
                "current":     current,
                "target":      target,
                "clicked":     clicked,
                "candidates":  candidates,
                "clicked_idx": candidates.index(clicked),
                "path_so_far": path[:i],
            })

    print(f"Training samples: {len(samples)} | Skipped: {skipped}")
    return samples


# ──────────────────────────────────────────────────────────────────────────────
# 5. Compute BFS Distance Matrix (used as a feature)
# ──────────────────────────────────────────────────────────────────────────────
def compute_bfs_distances(
    graph: nx.DiGraph,
    articles: list[str],
    out_path: str,
) -> dict:
    """
    Computes shortest path length from every article to every other article.

    This is used as a FEATURE in the model:
      bfs_dist(candidate, target) — how many hops is this candidate from target?

    Why precompute?
      - BFS on the full graph at inference time would be slow
      - Precomputing once (~4600 x 4600) takes ~2 min and saves forever

    Important: we use the UNDIRECTED version for distance because
    the directed graph can have many unreachable pairs.
    The undirected distance is a reasonable proxy for "closeness".

    Storage note: full matrix is 4600x4600 = ~21M entries.
    We store as a dict {(src, dst): distance} and use inf for unreachable.
    """
    if os.path.exists(out_path):
        print(f"Loading cached BFS distances from {out_path}")
        with open(out_path, "rb") as f:
            return pickle.load(f)

    print("Computing BFS distances (this takes ~2 minutes)...")
    G_undirected = graph.to_undirected()

    # nx.all_pairs_shortest_path_length returns a generator
    dist_dict = {}
    for src, lengths in tqdm(
        nx.all_pairs_shortest_path_length(G_undirected),
        total=len(articles),
        desc="BFS"
    ):
        for dst, d in lengths.items():
            dist_dict[(src, dst)] = d

    with open(out_path, "wb") as f:
        pickle.dump(dist_dict, f)

    print(f"BFS distance pairs saved: {len(dist_dict)}")
    return dist_dict


# ──────────────────────────────────────────────────────────────────────────────
# 6. Article Index (needed for PyTorch Geometric node IDs)
# ──────────────────────────────────────────────────────────────────────────────
def build_article_index(articles: list[str]) -> tuple[dict, dict]:
    """
    PyTorch Geometric needs integer node IDs, not strings.
    Returns:
      article2idx: {"Solar_System": 42, ...}
      idx2article: {42: "Solar_System", ...}
    """
    article2idx = {a: i for i, a in enumerate(articles)}
    idx2article = {i: a for i, a in enumerate(articles)}
    return article2idx, idx2article


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load raw data
    articles              = load_articles(DATA_DIR)
    graph                 = build_graph(DATA_DIR, articles)
    finished, unfinished  = load_paths(DATA_DIR)

    # 2. Build article index
    article2idx, idx2article = build_article_index(articles)

    # 3. Build training samples from finished paths
    samples = build_training_samples(finished, graph)

    # 4. Train/val/test split — 80/10/10
    # We split by PATH (not by step) to avoid data leakage.
    # Why? Steps from the same path share the same target — if we split
    # by step, the same (source, target) pair could appear in both train and test.
    np.random.seed(42)
    n = len(finished)
    idx = np.random.permutation(n)
    train_end = int(0.8 * n)
    val_end   = int(0.9 * n)

    # Rebuild samples with split labels
    all_path_samples = []
    for i, record in enumerate(finished):
        if i in idx[:train_end]:
            split = "train"
        elif i in idx[train_end:val_end]:
            split = "val"
        else:
            split = "test"
        for sample in build_training_samples([record], graph):
            sample["split"] = split
            all_path_samples.append(sample)

    train_samples = [s for s in all_path_samples if s["split"] == "train"]
    val_samples   = [s for s in all_path_samples if s["split"] == "val"]
    test_samples  = [s for s in all_path_samples if s["split"] == "test"]

    print(f"\nSplit sizes → Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

    # 5. BFS distances
    bfs_distances = compute_bfs_distances(
        graph,
        articles,
        out_path=os.path.join(OUT_DIR, "bfs_distances.pkl")
    )

    # 6. Save everything
    with open(os.path.join(OUT_DIR, "graph.pkl"), "wb") as f:
        pickle.dump(graph, f)

    with open(os.path.join(OUT_DIR, "article_index.pkl"), "wb") as f:
        pickle.dump({"article2idx": article2idx, "idx2article": idx2article}, f)

    with open(os.path.join(OUT_DIR, "train_samples.pkl"), "wb") as f:
        pickle.dump(train_samples, f)

    with open(os.path.join(OUT_DIR, "val_samples.pkl"), "wb") as f:
        pickle.dump(val_samples, f)

    with open(os.path.join(OUT_DIR, "test_samples.pkl"), "wb") as f:
        pickle.dump(test_samples, f)

    with open(os.path.join(OUT_DIR, "finished_paths.pkl"), "wb") as f:
        pickle.dump(finished, f)

    with open(os.path.join(OUT_DIR, "unfinished_paths.pkl"), "wb") as f:
        pickle.dump(unfinished, f)

    print("\n All data saved to ./processed/")
    print(f"   graph.pkl              — NetworkX DiGraph")
    print(f"   article_index.pkl      — str↔int mappings")
    print(f"   bfs_distances.pkl      — precomputed BFS features")
    print(f"   train/val/test samples — {len(train_samples)}/{len(val_samples)}/{len(test_samples)} steps")
