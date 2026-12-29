"""Selective re-decoding analysis (CPU only). Reads the outputs of gen_decode.py.

    python selective.py --out out --split devtest --penalty rp1.1

For every model/language/direction compares: greedy | penalty everywhere | greedy with loops cut off |
selective (greedy, but looping sentences replaced by their penalty translation).
Reference-free: the loop detector only looks at the output text. Writes results_<split>.csv.
"""
import argparse, glob, json, os, random
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from common import load_flores


def loop_start(text, max_period=12, min_repeats=3, min_chars=20):
    """Word index where a loop starts (a block of 1..max_period words repeated >= min_repeats times in a row), or None.
    The repeated stretch must span >= min_chars characters, so 'very very very' is not flagged."""
    w = text.split()
    for i in range(len(w)):
        for p in range(1, max_period + 1):
            if i + p * min_repeats > len(w):
                break
            block = w[i:i + p]
            if all(w[i + r * p:i + (r + 1) * p] == block for r in range(1, min_repeats)):
                if len(" ".join(w[i:i + p * min_repeats])) >= min_chars:
                    return i + p      # keep one copy of the block
    return None


def is_loop(text):
    return loop_start(text) is not None


def cut_loop(text):
    i = loop_start(text)
    return text if i is None else " ".join(text.split()[:i])


def chrf(h, r):
    return CHRF(word_order=2).corpus_score(h, [r]).score


def spbleu(h, r):
    return BLEU(tokenize="flores200").corpus_score(h, [r]).score


def bootstrap_p(a, b, ref, B=1000, seed=0):
    """One-sided paired bootstrap: share of resamples in which system a does NOT beat system b on chrF++."""
    m, rng, n = CHRF(word_order=2), random.Random(seed), len(ref)
    sa = m._extract_corpus_statistics(a, [ref])
    sb = m._extract_corpus_statistics(b, [ref])
    bad = 0
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        fa = m._aggregate_and_compute([sa[i] for i in idx]).score
        fb = m._aggregate_and_compute([sb[i] for i in idx]).score
        bad += fa <= fb
    return bad / B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--penalty", default="rp1.1")
    ap.add_argument("--flores", default="data/flores200_dataset")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.out, "*", a.split, "greedy", "*.json"))):
        g = json.load(open(path, encoding="utf-8"))
        ppath = path.replace(os.sep + "greedy" + os.sep, os.sep + a.penalty + os.sep)
        if not os.path.exists(ppath):
            print("missing", ppath)
            continue
        p = json.load(open(ppath, encoding="utf-8"))
        lang, d = g["lang"], g["dir"]
        ref = load_flores(a.flores, a.split, lang if d == "en2xx" else "en")[: len(g["hyps"])]
        flag = [is_loop(h) for h in g["hyps"]]
        sel = [q if f else h for h, q, f in zip(g["hyps"], p["hyps"], flag)]
        systems = {"greedy": g["hyps"], "penalty_all": p["hyps"], "cut_loops": [cut_loop(h) for h in g["hyps"]],
                   "selective": sel}
        row = {"model": g["model"].split("/")[-1], "lang": lang, "dir": d, "n": len(ref),
               "loop%_greedy": round(100 * sum(flag) / len(flag), 1),
               "loop%_selective": round(100 * sum(map(is_loop, sel)) / len(sel), 1)}
        for s, h in systems.items():
            row[f"chrf_{s}"] = round(chrf(h, ref), 2)
            row[f"bleu_{s}"] = round(spbleu(h, ref), 2)
        for other in ("greedy", "penalty_all", "cut_loops"):
            row[f"p_vs_{other}"] = bootstrap_p(sel, systems[other], ref, a.bootstrap)
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"results_{a.split}.csv", index=False)
    if len(df):
        print(df.groupby(["model", "dir"])[[c for c in df if c.startswith(("chrf", "loop"))]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
