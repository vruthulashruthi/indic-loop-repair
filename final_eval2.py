"""Devtest tables with the Kaggle run (CPU).
Qwen2.5-1.5B: greedy, penalty_all (results/loop_paper), measured restart + DRY + no-repeat n-gram (results_kaggle),
rollback, probe (results_final). Llama-3.2-3B: every system from results_kaggle. Token costs are the ones the decoder
counted, except Qwen greedy/penalty, which are re-tokenised as in final_eval.py."""
import json, os
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from common import load_flores
from selective import is_loop, chrf, spbleu, bootstrap_p
F, OLD, NEW, KAG = "data/flores200_dataset", "results/loop_paper", "results_final/loop_pilot", "results_kaggle"
OUTCSV = "results_final/final_devtest_kaggle.csv"
en = load_flores(F, "devtest", "en")
from sentence_transformers import SentenceTransformer
M = SentenceTransformer("sentence-transformers/LaBSE"); M.max_seq_length = 256
enc = lambda t: M.encode(t, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
E_en = enc(en); rows = []
B = np.random.default_rng(0).integers(0, len(en), (1000, len(en)))
rd = lambda p: json.load(open(p, encoding="utf-8"))
qtok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
ntok = lambda h: len(qtok(h).input_ids) + 1
Q, L = "Qwen2.5-1.5B-Instruct", "Llama-3.2-3B-Instruct"


def systems(m, l):
    if m == Q:
        G = rd(f"{OLD}/{m}/devtest/greedy/{l}_en2xx.json")["hyps"]
        P = rd(f"{OLD}/{m}/devtest/rp1.1/{l}_en2xx.json")["hyps"]
        S = {"greedy": (G, [ntok(h) for h in G]), "penalty_all": (P, [ntok(h) for h in P])}
        for s, d in (("restart", KAG), ("dry", KAG), ("ng", KAG), ("rollback", NEW), ("probe", NEW)):
            x = rd(f"{d}/{m}/devtest_{s}_{l}.json"); S[s] = (x["hyps"], x["cost"])
        return S
    S = {}
    for s in ("greedy", "penalty_all", "restart", "rollback", "probe"):
        x = rd(f"{KAG}/{m}/devtest_{s}_{l}.json"); S[s] = (x["hyps"], x["cost"])
    return S


for m in (Q, L):
    for l in ("hi", "bn", "ta", "te"):
        ref = load_flores(F, "devtest", l)
        S = systems(m, l)
        sim = {s: (E_en * enc(h)).sum(1) for s, (h, _) in S.items()}
        for s, (h, c) in S.items():
            r = {"model": m, "lang": l, "system": s, "chrF++": chrf(h, ref), "spBLEU": spbleu(h, ref),
                 "LaBSE": float(sim[s].mean()), "loop%": 100 * np.mean([is_loop(x) for x in h]), "tokens": float(np.mean(c))}
            for ours in ("probe", "rollback"):
                if s != ours:
                    r[f"p_{ours}_chrf"] = bootstrap_p(S[ours][0], h, ref)
                    r[f"p_{ours}_labse"] = float(((sim[ours] - sim[s])[B].mean(1) <= 0).mean())
            rows.append(r); pd.DataFrame(rows).to_csv(OUTCSV, index=False)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUTCSV, index=False)
pd.set_option("display.width", 250)
print(df.groupby(["model", "system"], sort=False)[["chrF++", "spBLEU", "LaBSE", "loop%", "tokens"]].mean().round(3).to_string())
