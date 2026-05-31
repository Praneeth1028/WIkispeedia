"""
Wikispeedia Navigation Recommender — Local Demo
================================================
Fixes:
  - Predictions persist after every move (not just the first)
  - Links shown vertically as individual styled radio options
  - Session stored in gr.State — no shared mutable globals

Run with:
    pip install gradio torch sentence-transformers networkx numpy
    python demo.py

Then open http://localhost:7860
"""

import os
import pickle
import random
import time
from typing import Optional

import gradio as gr
import networkx as nx
import numpy as np

PROCESSED_DIR = "./processed"
_REAL_MODEL_AVAILABLE = os.path.exists(os.path.join(PROCESSED_DIR, "graph.pkl"))


# ──────────────────────────────────────────────────────────────────────────────
# 1. Phase 1 Backend
# ──────────────────────────────────────────────────────────────────────────────
class Phase1Backend:
    def __init__(self):
        self.graph: Optional[nx.DiGraph] = None
        self.article2idx: dict = {}
        self.idx2article: dict = {}
        self.articles: list = []
        self.text_emb: Optional[np.ndarray] = None
        self.bfs: dict = {}
        self.model = None
        self._load()

    def _load(self):
        if not _REAL_MODEL_AVAILABLE:
            self._load_mock(); return
        try:
            with open(os.path.join(PROCESSED_DIR, "graph.pkl"), "rb") as f:
                self.graph = pickle.load(f)
            with open(os.path.join(PROCESSED_DIR, "article_index.pkl"), "rb") as f:
                idx = pickle.load(f)
            with open(os.path.join(PROCESSED_DIR, "bfs_distances.pkl"), "rb") as f:
                self.bfs = pickle.load(f)
            self.article2idx = idx["article2idx"]
            self.idx2article = idx["idx2article"]
            self.articles    = [self.idx2article[i] for i in range(len(self.idx2article))]
            self.text_emb    = np.load(os.path.join(PROCESSED_DIR, "text_embeddings.npy"))
            ckpt = "./checkpoints/best_model.pt"
            if os.path.exists(ckpt):
                import torch
                from phase1_model import WikiNavigator
                self.model = WikiNavigator(self.text_emb, self.article2idx, self.bfs, self.graph)
                self.model.build_feature_builder()
                self.model.load_state_dict(torch.load(ckpt, map_location="cpu")["model_state"])
                self.model.eval()
                print("[Phase1] Trained model ✓")
            else:
                print("[Phase1] No checkpoint — cosine fallback.")
        except Exception as e:
            print(f"[Phase1] Error: {e} — mock mode.")
            self._load_mock()

    def _load_mock(self):
        self.graph = nx.DiGraph()
        arts = [
            "Solar_System","Earth","Norway","Viking","Europe","Planet","Sun","Moon",
            "Scandinavia","Atlantic_Ocean","Geography","History","Science","Astronomy",
            "Geology","United_States","Asia","Africa","Ancient_Rome","Middle_Ages",
        ]
        edges = [
            ("Solar_System","Earth"),("Solar_System","Planet"),("Solar_System","Sun"),
            ("Solar_System","Moon"),("Solar_System","Astronomy"),
            ("Earth","Norway"),("Earth","Europe"),("Earth","Geography"),
            ("Earth","Geology"),("Earth","Atlantic_Ocean"),
            ("Norway","Viking"),("Norway","Scandinavia"),("Norway","Europe"),
            ("Viking","Norway"),("Viking","Scandinavia"),("Viking","Middle_Ages"),
            ("Europe","Norway"),("Europe","Atlantic_Ocean"),("Europe","Ancient_Rome"),
            ("Planet","Earth"),("Planet","Sun"),("Planet","Astronomy"),
            ("Astronomy","Solar_System"),("Astronomy","Science"),
            ("Scandinavia","Norway"),("Scandinavia","Viking"),
            ("History","Viking"),("History","Ancient_Rome"),("History","Middle_Ages"),
            ("Science","Astronomy"),("Science","Geology"),
            ("Geography","Europe"),("Geography","Norway"),
            ("Ancient_Rome","Europe"),("Middle_Ages","Viking"),
        ]
        self.graph.add_nodes_from(arts)
        self.graph.add_edges_from(edges)
        self.articles    = arts
        self.article2idx = {a: i for i, a in enumerate(arts)}
        self.idx2article = {i: a for i, a in enumerate(arts)}
        rng = np.random.RandomState(42)
        emb = rng.randn(len(arts), 384).astype(np.float32)
        self.text_emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        print("[Phase1] Mock graph ✓")

    def get_candidates(self, current: str) -> list[str]:
        if self.graph is None or current not in self.graph:
            return []
        return list(self.graph.successors(current))

    def recommend(self, current: str, target: str, top_k: int = 8) -> list[dict]:
        t0   = time.time()
        cands = self.get_candidates(current)
        if not cands:
            return []

        if self.model is not None:
            recs = self.model.recommend(current, target, cands, top_k=top_k)
            out  = [{"article": a, "score": round(s, 4),
                     "bfs_dist": self.bfs.get((a, target), "?")} for a, s in recs]
        else:
            if target not in self.article2idx:
                return [{"article": c, "score": 0.0, "bfs_dist": "?"} for c in cands[:top_k]]
            t_vec  = self.text_emb[self.article2idx[target]]
            scored = []
            for c in cands:
                if c in self.article2idx:
                    sim = float(np.dot(self.text_emb[self.article2idx[c]], t_vec))
                    scored.append({"article": c, "score": round(sim, 4),
                                   "bfs_dist": self.bfs.get((c, target), "?")})
            scored.sort(key=lambda x: x["score"], reverse=True)
            out = scored[:top_k]

        ms = round((time.time() - t0) * 1000, 1)
        for r in out:
            r["ms"] = ms
        return out

    def all_articles(self) -> list[str]:
        return sorted(self.articles)


# ──────────────────────────────────────────────────────────────────────────────
# 2. RL Stub
# ──────────────────────────────────────────────────────────────────────────────
class RLStub:
    def __init__(self, p1: Phase1Backend):
        self.p1 = p1

    def recommend(self, current: str, target: str, path: list[str], top_k: int = 8) -> list[dict]:
        t0    = time.time()
        cands = self.p1.get_candidates(current)
        if not cands:
            return []

        out = []
        for c in cands:
            score  = self._score(c, target, path)
            reward = self._reward(c, target, path)
            out.append({"article": c, "score": round(score, 4),
                        "bfs_dist": self.p1.bfs.get((c, target), "?"),
                        "reward": round(reward, 3)})
        out.sort(key=lambda x: x["score"], reverse=True)
        ms = round((time.time() - t0) * 1000, 1)
        for r in out[:top_k]:
            r["ms"] = ms
        return out[:top_k]

    def _score(self, c, target, path):
        s = 0.0
        d = self.p1.bfs.get((c, target), 10)
        if isinstance(d, (int, float)):
            s += max(0, (10 - d) / 10) * 0.5
        if (self.p1.text_emb is not None
                and c in self.p1.article2idx and target in self.p1.article2idx):
            cv = self.p1.text_emb[self.p1.article2idx[c]]
            tv = self.p1.text_emb[self.p1.article2idx[target]]
            s += float(np.dot(cv, tv)) * 0.3
        if c in path:
            s -= 0.4
        s += random.gauss(0, 0.03)
        return max(0.0, min(1.0, s))

    def _reward(self, c, target, path):
        if c == target: return 10.0
        if c in path:   return -1.0
        d = self.p1.bfs.get((c, target), 10)
        return -0.1 + (1.0 / max(d, 1) if isinstance(d, (int, float)) else 0)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Formatting
# ──────────────────────────────────────────────────────────────────────────────
MEDALS = ["🥇", "🥈", "🥉"]

def fmt_path(path, target, done, t0):
    if not path:
        return "*Select source and target, then click ▶ Start.*"
    parts = [f"**{a.replace('_',' ')}**" if a == path[-1] else a.replace("_"," ") for a in path]
    trail = " → ".join(parts)
    if done:
        return f"{trail}\n\n🎉 **Done in {len(path)-1} clicks · {int(time.time()-t0)}s**"
    return trail

def fmt_recs(recs, label, show_reward=False):
    if not recs:
        return "*No links from this article.*"
    ms   = recs[0].get("ms", "?")
    rows = [f"**{label}** &nbsp;·&nbsp; `{ms} ms`\n"]
    for i, r in enumerate(recs):
        medal = MEDALS[i] if i < 3 else f"{i+1}."
        name  = r["article"].replace("_", " ")
        bfs   = r.get("bfs_dist", "?")
        bstr  = f"&nbsp;·&nbsp;`BFS:{bfs}`" if bfs != "?" else ""
        rew   = f"&nbsp;·&nbsp;`r̂:{r['reward']}`" if show_reward and "reward" in r else ""
        rows.append(f"{medal} **{name}** &nbsp;`score:{r['score']}`{bstr}{rew}")
    return "\n\n".join(rows)

def ranked_display_names(recs):
    """
    Build display strings for radio buttons — one per candidate, vertical.
    Format: '🥇 Earth  [score:0.81 · BFS:2]'
    """
    choices = []
    for i, r in enumerate(recs):
        medal = MEDALS[i] if i < 3 else f"{i+1}."
        name  = r["article"].replace("_", " ")
        bfs   = r.get("bfs_dist", "?")
        rew   = f" · r̂:{r['reward']}" if "reward" in r else ""
        bstr  = f" · BFS:{bfs}" if bfs != "?" else ""
        choices.append(f"{medal} {name}  [score:{r['score']}{bstr}{rew}]")
    return choices

def display_to_article(display: str, recs: list[dict]) -> str:
    """Reverse-map a display string back to the article key."""
    for r in recs:
        name = r["article"].replace("_", " ")
        if name in display:
            return r["article"]
    return ""


# ──────────────────────────────────────────────────────────────────────────────
# 4. Demo
# ──────────────────────────────────────────────────────────────────────────────
def build_demo():
    phase1  = Phase1Backend()
    rl_stub = RLStub(phase1)
    articles = phase1.all_articles()

    def empty_state():
        return {"source": "", "target": "", "current": "",
                "path": [], "done": False, "t0": 0.0,
                "p1_recs": [], "rl_recs": []}

    # Store latest recs inside state so move() can reverse-map display→article
    def refresh(state):
        if not state["current"] or state["done"]:
            return state, [], []
        p1 = phase1.recommend(state["current"], state["target"])
        rl = rl_stub.recommend(state["current"], state["target"], state["path"])
        state["p1_recs"] = p1
        state["rl_recs"] = rl
        return state, p1, rl

    def start_game(source, target, state):
        if not source or not target or source == target:
            return (state,
                    "*Please choose two different articles.*",
                    "*—*", "*—*",
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None))

        state = empty_state()
        state.update({"source": source, "target": target,
                      "current": source, "path": [source], "t0": time.time()})

        state, p1, rl = refresh(state)

        return (state,
                fmt_path(state["path"], target, False, state["t0"]),
                fmt_recs(p1, "Phase 1 — Graph+NLP Fusion"),
                fmt_recs(rl, "Phase 3 — RL Agent (PPO stub)", show_reward=True),
                gr.update(choices=ranked_display_names(p1), value=None),
                gr.update(choices=ranked_display_names(rl), value=None))

    def move(display_name, which_col, state):
        """
        which_col: "p1" or "rl" — tells us which rec list to reverse-map from.
        display_name: the full display string the user clicked.
        """
        if not display_name or not state["current"] or state["done"]:
            p1d = ranked_display_names(state.get("p1_recs", []))
            rld = ranked_display_names(state.get("rl_recs", []))
            return (state,
                    fmt_path(state["path"], state["target"], state["done"], state["t0"]),
                    fmt_recs(state.get("p1_recs",[]), "Phase 1 — Graph+NLP Fusion"),
                    fmt_recs(state.get("rl_recs",[]), "Phase 3 — RL Agent (PPO stub)", show_reward=True),
                    gr.update(choices=p1d, value=None),
                    gr.update(choices=rld, value=None))

        recs    = state["p1_recs"] if which_col == "p1" else state["rl_recs"]
        article = display_to_article(display_name, recs)

        if not article:
            # fallback — no match found, just refresh
            p1d = ranked_display_names(state.get("p1_recs", []))
            rld = ranked_display_names(state.get("rl_recs", []))
            return (state,
                    fmt_path(state["path"], state["target"], state["done"], state["t0"]),
                    fmt_recs(state.get("p1_recs",[]), "Phase 1 — Graph+NLP Fusion"),
                    fmt_recs(state.get("rl_recs",[]), "Phase 3 — RL Agent (PPO stub)", show_reward=True),
                    gr.update(choices=p1d, value=None),
                    gr.update(choices=rld, value=None))

        # Apply move
        state["path"].append(article)
        state["current"] = article
        if article == state["target"]:
            state["done"] = True

        state, p1, rl = refresh(state)
        done = state["done"]

        p1_md  = fmt_recs(p1, "Phase 1 — Graph+NLP Fusion") if not done else "🎉 Reached target!"
        rl_md  = fmt_recs(rl, "Phase 3 — RL Agent (PPO stub)", show_reward=True) if not done else "🎉 Reached target!"
        p1_choices = ranked_display_names(p1) if not done else []
        rl_choices = ranked_display_names(rl) if not done else []

        return (state,
                fmt_path(state["path"], state["target"], done, state["t0"]),
                p1_md, rl_md,
                gr.update(choices=p1_choices, value=None),
                gr.update(choices=rl_choices, value=None))

    def random_pair():
        for _ in range(100):
            s = random.choice(articles)
            t = random.choice(articles)
            if s != t and phase1.get_candidates(s):
                return gr.update(value=s), gr.update(value=t)
        return gr.update(), gr.update()

    # ── CSS ──────────────────────────────────────────────────────────────
    css = """
    .gradio-container { max-width: 1100px !important; }
    footer { display: none !important; }
    .path-md  { font-size: 15px !important; line-height: 2.1 !important; }
    .rec-md   { font-size: 13px !important; line-height: 1.9 !important;
                min-height: 120px; }
    /* Vertical radio buttons styled as clickable link cards */
    .link-radio .wrap { flex-direction: column !important; gap: 4px !important; }
    .link-radio .wrap label {
        border: 1px solid var(--border-color-primary) !important;
        border-radius: 8px !important;
        padding: 9px 14px !important;
        font-size: 13px !important;
        font-family: 'DM Mono', monospace !important;
        cursor: pointer !important;
        transition: background 0.12s, border-color 0.12s !important;
        width: 100% !important;
    }
    .link-radio .wrap label:hover {
        background: var(--color-accent-soft) !important;
        border-color: var(--color-accent) !important;
    }
    .link-radio .wrap label.selected {
        background: var(--color-accent-soft) !important;
    }
    """

    with gr.Blocks(
        title="Wikispeedia Recommender",
        theme=gr.themes.Soft(
            primary_hue="blue", neutral_hue="slate",
            font=[gr.themes.GoogleFont("DM Sans"), "sans-serif"],
        ),
        css=css,
    ) as demo:

        state = gr.State(empty_state())

        gr.Markdown("# 🧭 Wikispeedia Navigation Recommender")
        gr.Markdown(
            "Navigate Wikipedia **source → target** · "
            "Compare **Phase 1** (Graph+NLP) vs **Phase 3** (RL stub)"
        )

        # Setup row
        with gr.Row():
            src_dd = gr.Dropdown(choices=articles, label="Source", filterable=True, scale=4)
            tgt_dd = gr.Dropdown(choices=articles, label="Target", filterable=True, scale=4)
            gr.Button("🎲 Random", variant="secondary", scale=1, min_width=80).click(
                fn=random_pair, outputs=[src_dd, tgt_dd]
            )
            start_btn = gr.Button("▶ Start", variant="primary", scale=1, min_width=80)

        # Path
        path_md = gr.Markdown(
            "*Select source and target, then click ▶ Start.*",
            elem_classes=["path-md"], label="Your path"
        )

        gr.Markdown("---")

        # Main columns
        with gr.Row(equal_height=False):
            with gr.Column():
                gr.Markdown("### 🔵 Phase 1 — Graph + NLP Fusion")
                p1_recs_md = gr.Markdown("*—*", elem_classes=["rec-md"])
                p1_links   = gr.Radio(
                    choices=[], label="Select next article:",
                    elem_classes=["link-radio"], interactive=True
                )

            with gr.Column():
                gr.Markdown("### 🔴 Phase 3 — RL Agent (PPO stub)")
                rl_recs_md = gr.Markdown("*—*", elem_classes=["rec-md"])
                rl_links   = gr.Radio(
                    choices=[], label="Select next article:",
                    elem_classes=["link-radio"], interactive=True
                )

        gr.Markdown("---")
        ckpt_ok = os.path.exists("./checkpoints/best_model.pt")
        gr.Markdown(
            f"**Phase 1:** {'✅ Trained model' if ckpt_ok else '⚠️ Cosine fallback'} &nbsp;·&nbsp; "
            f"**Phase 3:** ⏳ Stub active &nbsp;·&nbsp; "
            f"`score` = confidence · `BFS` = hops to target · `r̂` = reward estimate"
        )

        # Shared outputs
        outs = [state, path_md, p1_recs_md, rl_recs_md, p1_links, rl_links]

        start_btn.click(fn=start_game, inputs=[src_dd, tgt_dd, state], outputs=outs)

        p1_links.change(
            fn=lambda d, s: move(d, "p1", s),
            inputs=[p1_links, state], outputs=outs
        )
        rl_links.change(
            fn=lambda d, s: move(d, "rl", s),
            inputs=[rl_links, state], outputs=outs
        )

    return demo


if __name__ == "__main__":
    print("=" * 55)
    print("  Wikispeedia Recommender — Local Demo")
    print("=" * 55)
    print(f"  Real data:  {_REAL_MODEL_AVAILABLE}")
    print(f"  Checkpoint: {os.path.exists('./checkpoints/best_model.pt')}")
    print("=" * 55)
    build_demo().launch(server_name="127.0.0.1", server_port=7860,
                        show_error=True, share=False)