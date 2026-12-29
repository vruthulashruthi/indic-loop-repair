"""Final devtest tables (CPU). Combines results/loop_paper (greedy, rp1.1) with results_final (rollback, probe)."""
import json, os, sys
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from common import load_flores
from selective import is_loop, chrf, spbleu, bootstrap_p
from adaptive import trajectory
F, OLD, NEW = "data/flores200_dataset", "results/loop_paper", "results_final/loop_pilot"
en = load_flores(F, "devtest", "en")
from sentence_transformers import SentenceTransformer
M = SentenceTransformer("sentence-transformers/LaBSE"); M.max_seq_length = 256
enc = lambda t: M.encode(t, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
E_en = enc(en); rows = []
B = np.random.default_rng(0).integers(0, len(en), (1000, len(en)))
ONLY = sys.argv[1] if len(sys.argv) > 1 else ""
OUTCSV = f"results_final/final_devtest{'_' + ONLY if ONLY else ''}.csv"
for m in [d for d in sorted(os.listdir(NEW)) if ONLY in d]:
    if not any(f.startswith("devtest_") for f in os.listdir(f"{NEW}/{m}")):
        print("no devtest outputs yet:", m); continue
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")   # all Qwen2.5 sizes share this tokenizer
    ntok = lambda h: len(tok(h).input_ids) + 1          # + end token
    for l in ("hi", "bn", "ta", "te"):
        need = [f"{NEW}/{m}/devtest_{s}_{l}.json" for s in ("rollback", "probe")]
        if not all(map(os.path.exists, need)):
            print("missing", m, l); continue
        rd = lambda p: json.load(open(p, encoding="utf-8"))
        G, P = rd(f"{OLD}/{m}/devtest/greedy/{l}_en2xx.json")["hyps"], rd(f"{OLD}/{m}/devtest/rp1.1/{l}_en2xx.json")["hyps"]
        R, Q = rd(need[0]), rd(need[1])
        ref = load_flores(F, "devtest", l)
        flag = [is_loop(h) for h in G]
        cg = [ntok(h) for h in G]; cp = [ntok(h) for h in P]
        # restart: greedy runs until the loop rule fires, then the penalty translation is generated from scratch
        cr = []
        for h, c, q, f in zip(G, cg, cp, flag):
            tr = trajectory(tok, tok(h).input_ids) if f else None
            cr.append((tr[1] + q) if tr else c)
        S = {"greedy": (G, cg), "penalty_all": (P, cp), "restart": ([q if f else h for h, q, f in zip(G, P, flag)], cr),
             "rollback": (R["hyps"], R["cost"]), "probe": (Q["hyps"], Q["cost"])}
        sim = {s: (E_en * enc(h)).sum(1) for s, (h, _) in S.items()}
        for s, (h, c) in S.items():
            r = {"model": m.split("-")[1], "lang": l, "system": s, "chrF++": chrf(h, ref), "spBLEU": spbleu(h, ref),
                 "LaBSE": float(sim[s].mean()), "loop%": 100 * np.mean([is_loop(x) for x in h]), "tokens": float(np.mean(c))}
            for ours in ("probe", "rollback"):
                if s != ours:
                    r[f"p_{ours}_chrf"] = bootstrap_p(S[ours][0], h, ref)
                    r[f"p_{ours}_labse"] = float(((sim[ours] - sim[s])[B].mean(1) <= 0).mean())
            rows.append(r); pd.DataFrame(rows).to_csv(OUTCSV, index=False); print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUTCSV, index=False)
pd.set_option("display.width", 250)
print(df.groupby(["model", "system"], sort=False)[["chrF++", "spBLEU", "LaBSE", "loop%", "tokens"]].mean().round(3).to_string())
