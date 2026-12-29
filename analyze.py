"""Extra paper analyses (CPU): tokens per word vs loop rate, share re-decoded, cost, examples."""
import json, os
import pandas as pd
from transformers import AutoTokenizer
from common import load_flores
from selective import is_loop, cut_loop, chrf
R, F = "results/loop_paper", "data/flores200_dataset"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
en = load_flores(F, "devtest", "en")
rows, ex = [], []
for m in ("Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct"):
    for d in ("en2xx", "xx2en"):
        for l in ("hi", "bn", "ta", "te"):
            rd = lambda s: json.load(open(f"{R}/{m}/devtest/{s}/{l}_{d}.json", encoding="utf-8"))
            g, p = rd("greedy"), rd("rp1.1")
            xx = load_flores(F, "devtest", l); ref = xx if d == "en2xx" else en; src = en if d == "en2xx" else xx
            fl = [is_loop(h) for h in g["hyps"]]; ix = [i for i, f in enumerate(fl) if f]; ok = [i for i, f in enumerate(fl) if not f]
            cap = [bool(c) for c in g["hit_cap"]] if isinstance(g["hit_cap"], list) else None
            sub = lambda h, I: round(chrf([h[i] for i in I], [ref[i] for i in I]), 2) if I else None
            G, P = g["hyps"], p["hyps"]
            rows.append(dict(model=m[8:12], dir=d, lang=l,
                tok_per_word=round(sum(len(tok(t).input_ids) for t in ref) / sum(len(t.split()) for t in ref), 2),
                loops=len(ix), cap=sum(cap) if cap else g["hit_cap"], cap_and_loop=sum(a and b for a, b in zip(cap, fl)) if cap else None,
                L_greedy=sub(G, ix), L_cut=sub([cut_loop(h) for h in G], ix), L_redec=sub(P, ix),
                NL_greedy=sub(G, ok), NL_pen=sub(P, ok),
                rp_loops=sum(map(is_loop, P)), sec_g=round(g["seconds"]), sec_p=round(p["seconds"]),
                extra_tok_pct=round(100 * sum(p["n_tokens"][i] for i in ix) / sum(g["n_tokens"]), 1)))
            if d == "en2xx":
                ex += [dict(model=m, lang=l, i=i, src=src[i], ref=ref[i], greedy=G[i][:500], cut=cut_loop(G[i]), selective=P[i]) for i in ix[:15]]
df = pd.DataFrame(rows); df.to_csv("results/analysis.csv", index=False); print(df.to_string())
for m, q in df[df.dir == "en2xx"].groupby("model"): print(m, "pearson fertility/loops", q.tok_per_word.corr(q.loops))
json.dump(ex, open("results/examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
