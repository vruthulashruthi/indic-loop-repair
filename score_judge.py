"""Unblind the LLM-judge scores: mean score per system, wins, and a paired sign/Wilcoxon test."""
import json, collections, sys
SUF = sys.argv[1] if len(sys.argv) > 1 else ""   # "" = Tamil, "hi" = Hindi
import numpy as np
from scipy.stats import wilcoxon
key = {(k["item"], k["option"]): k for k in json.load(open(f"human_eval/KEY{'_'+SUF if SUF else ''}_do_not_open.json"))}
sc = json.load(open(f"human_eval/judge_scores{'_'+SUF if SUF else ''}.json", encoding="utf-8"))
assert len(sc) == len(key), (len(sc), len(key))
by = collections.defaultdict(dict)
for s in sc:
    k = key[(s["item"], s["option"])]; by[(k["part"], k["item"])][k["system"]] = s["score"]
for part, pairs in (("loop", [("rollback", "greedy"), ("rollback", "restart"), ("restart", "greedy")]),
                    ("no_loop", [("greedy", "penalty_all")])):
    rows = [v for (p, _), v in by.items() if p == part]
    print(f"\n{part}: {len(rows)} sentences")
    for s in rows[0]:
        x = np.array([r[s] for r in rows]); print(f"  {s:12s} mean {x.mean():.2f}  dist {np.bincount(x, minlength=6)[1:].tolist()}")
    for a, b in pairs:
        d = np.array([r[a] - r[b] for r in rows])
        p = wilcoxon(d, alternative="greater").pvalue if (d != 0).any() else 1.0
        print(f"  {a} vs {b}: better {int((d>0).sum())}, equal {int((d==0).sum())}, worse {int((d<0).sum())}, one-sided Wilcoxon p={p:.4f}")
