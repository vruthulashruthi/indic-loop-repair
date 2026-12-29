"""Unblind the native-speaker Tamil ratings (Llama-3.2-3B) and test the differences (one-sided Wilcoxon)."""
import json, sys
import numpy as np, openpyxl
from scipy.stats import wilcoxon
sys.stdout.reconfigure(encoding="utf-8")
rated = list(openpyxl.load_workbook("human_eval/tamil_rating_sheet_short_rated.xlsx")["Ratings"].iter_rows(values_only=True))[1:]
orig = list(openpyxl.load_workbook("human_eval/tamil_rating_sheet_short.xlsx")["Ratings"].iter_rows(values_only=True))[1:]
key = json.load(open("human_eval/KEY_short_do_not_open.json", encoding="utf-8"))
assert len(rated) == len(orig) == len(key)
score = {}
for r, o, k in zip(rated, orig, key):
    assert str(r[0]) == str(o[0]) == str(k["item"]) and r[2] == o[2] == k["option"] and r[3] == o[3], (r[:3], k)
    s = int(float(r[4])); assert 1 <= s <= 5
    for sy in k["systems"]:
        score.setdefault(k["part"], {}).setdefault(k["item"], {})[sy] = s
out = {}
for part, base, others in (("loop", "greedy", ("restart", "rollback")), ("no_loop", "greedy", ("penalty_all", "dry"))):
    items = score[part]; n = len(items)
    sysn = (base,) + others
    means = {s: float(np.mean([items[i][s] for i in items])) for s in sysn}
    print(f"\n{part}: n={n}  means:", {s: round(v, 2) for s, v in means.items()})
    pairs = [(o, base) for o in others] + ([(others[0], others[1]), (others[1], others[0])])
    res = {}
    for a, b in pairs:
        d = np.array([items[i][a] - items[i][b] for i in items])
        better, worse = int((d > 0).sum()), int((d < 0).sum())
        p = float(wilcoxon(d, alternative="greater").pvalue) if (d != 0).any() else 1.0
        if part == "no_loop" and b == base:          # global controls: test whether they make things worse
            p = float(wilcoxon(d, alternative="less").pvalue) if (d != 0).any() else 1.0
        res[f"{a}_vs_{b}"] = {"better": better, "worse": worse, "ties": n - better - worse, "p": p}
        print(f"  {a} vs {b}: better {better}, worse {worse}, ties {n - better - worse}, p={p:.4f}")
    out[part] = {"n": n, "means": means, "tests": res}
json.dump(out, open("human_eval/human_scores_short.json", "w"), indent=1)
