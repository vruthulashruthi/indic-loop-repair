"""DRY (k=2, tuned on Qwen2.5-1.5B) on the 3B models, devtest. Compared with greedy and rollback."""
import json, numpy as np, pandas as pd
from common import load_flores
from selective import is_loop, chrf, spbleu, bootstrap_p
from sentence_transformers import SentenceTransformer
F = "data/flores200_dataset"
rd = lambda p: json.load(open(p, encoding="utf-8"))
en = load_flores(F, "devtest", "en")
M = SentenceTransformer("sentence-transformers/LaBSE"); M.max_seq_length = 256
enc = lambda t: M.encode(t, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
E = enc(en); rows = []
for m in ("Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"):
    for l in ("hi", "bn", "ta", "te"):
        ref = load_flores(F, "devtest", l)
        D = rd(f"results_dry3b/{m}/devtest_dry_{l}.json")
        if m.startswith("Qwen"):
            G = rd(f"results/loop_paper/{m}/devtest/greedy/{l}_en2xx.json")["hyps"]
            R = rd(f"results_final/loop_pilot/{m}/devtest_rollback_{l}.json")["hyps"]
        else:
            G = rd(f"results_kaggle/{m}/devtest_greedy_{l}.json")["hyps"]
            R = rd(f"results_kaggle/{m}/devtest_rollback_{l}.json")["hyps"]
        f = [is_loop(h) for h in G]; nl = [i for i, x in enumerate(f) if not x]
        sub = lambda H: chrf([H[i] for i in nl], [ref[i] for i in nl])
        r = {"model": m, "lang": l, "chrF_greedy": chrf(G, ref), "chrF_rollback": chrf(R, ref), "chrF_dry": chrf(D["hyps"], ref),
             "spBLEU_dry": spbleu(D["hyps"], ref), "LaBSE_dry": float((E * enc(D["hyps"])).sum(1).mean()),
             "loop_dry": 100 * np.mean([is_loop(h) for h in D["hyps"]]), "tok_dry": float(np.mean(D["cost"])),
             "nonloop_n": len(nl), "nonloop_greedy": sub(G), "nonloop_dry": sub(D["hyps"]),
             "p_rollback_gt_dry": bootstrap_p(R, D["hyps"], ref), "p_dry_gt_rollback": bootstrap_p(D["hyps"], R, ref),
             "p_dry_gt_greedy": bootstrap_p(D["hyps"], G, ref), "p_greedy_gt_dry": bootstrap_p(G, D["hyps"], ref)}
        rows.append(r); print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
df = pd.DataFrame(rows); df.to_csv("results_final/dry3b.csv", index=False)
print(df.groupby("model").mean(numeric_only=True).round(3).T.to_string())
