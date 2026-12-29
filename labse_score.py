"""Meaning similarity (LaBSE cosine) between each en->xx output and the English source, with paired bootstrap."""
import json, sys
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from common import load_flores
from selective import is_loop, cut_loop
F = "data/flores200_dataset"
M = SentenceTransformer("sentence-transformers/LaBSE"); M.max_seq_length = 256
enc = lambda t: M.encode(t, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
E_ = enc(load_flores(F, "devtest", "en")); rows = []; rng = np.random.default_rng(0)
I = rng.integers(0, len(E_), (1000, len(E_)))
for l in ("hi", "bn", "ta", "te"):
    human = float((E_ * enc(load_flores(F, "devtest", l))).sum(1).mean())
    for m in ("Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct"):
        rd = lambda s: json.load(open(f"results/loop_paper/{m}/devtest/{s}/{l}_en2xx.json", encoding="utf-8"))["hyps"]
        G, P = rd("greedy"), rd("rp1.1"); fl = np.array([is_loop(h) for h in G])
        s = {"greedy": (E_ * enc(G)).sum(1), "penalty_all": (E_ * enc(P)).sum(1)}
        c = s["greedy"].copy(); c[fl] = (E_[fl] * enc([cut_loop(h) for h, f in zip(G, fl) if f])).sum(1)
        s["cut_loops"] = c; s["selective"] = np.where(fl, s["penalty_all"], s["greedy"])
        r = dict(model=m[8:12], lang=l, human=round(human, 3), **{k: round(float(v.mean()), 3) for k, v in s.items()})
        for k in ("greedy", "penalty_all", "cut_loops"): r["p_vs_" + k] = float(((s["selective"] - s[k])[I].mean(1) <= 0).mean())
        rows.append(r); print(r, flush=True); pd.DataFrame(rows).to_csv("results/labse.csv", index=False)
