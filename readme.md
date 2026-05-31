pip install torch torch-geometric sentence-transformers networkx mlflow tqdm numpy

python phase1_data_prep.py       # builds graph, training samples, BFS distances
python phase1_text_embeddings.py # encodes all articles with MiniLM
python phase1_model.py           # sanity check: see architecture + demo recommendations
python phase1_train.py           # trains, evaluates vs baseline, saves best checkpoint
```

| File | Job |
|---|---|
| `phase1_data_prep.py` | Parses dataset → graph → training samples → train/val/test split |
| `phase1_text_embeddings.py` | Encodes 4,600 articles into semantic vectors using MiniLM |
| `phase1_model.py` | Defines GraphSAGE + FeatureBuilder + MLP scoring head |
| `phase1_train.py` | BPR loss + training loop + MRR evaluation + MLflow logging |
