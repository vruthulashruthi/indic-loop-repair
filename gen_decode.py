"""Translate FLORES-200 with several decoding settings and save every output. No training.

    python gen_decode.py --model Qwen/Qwen2.5-1.5B-Instruct --split devtest --systems greedy rp1.1 --out out

Systems:  greedy | rp<x> (repetition penalty x) | ng<k> (no_repeat_ngram_size k)
Output:   <out>/<model>/<split>/<system>/<lang>_<dir>.json  {"hyps", "n_tokens", "hit_cap", "seconds", ...}
Finished files are skipped, so after a disconnect just run the same command again.
Selective re-decoding is computed afterwards on CPU by combining the greedy and penalty outputs.
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import build_prompt, load_flores


def settings(system):
    if system == "greedy":
        return {"repetition_penalty": 1.0}
    if system.startswith("rp"):
        return {"repetition_penalty": float(system[2:])}
    if system.startswith("ng"):
        return {"repetition_penalty": 1.0, "no_repeat_ngram_size": int(system[2:])}
    raise ValueError(system)


@torch.no_grad()
def translate(model, tok, sents, src, tgt, bs, max_new, kw):
    hyps, n_tokens = [None] * len(sents), [0] * len(sents)
    order = sorted(range(len(sents)), key=lambda i: -len(sents[i]))
    i = 0
    while i < len(order):
        idx = order[i:i + bs]
        enc = tok([build_prompt(tok, src, tgt, sents[j]) for j in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        try:
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id, **kw)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache()
            bs //= 2
            print(f"  out of memory, batch size -> {bs}", flush=True)
            continue
        gen = gen[:, enc["input_ids"].shape[1]:]
        for j, g in zip(idx, gen):
            n_tokens[j] = int((g != tok.pad_token_id).sum())
            hyps[j] = " ".join(tok.decode(g, skip_special_tokens=True).strip().split("\n")[0].split())
        i += len(idx)
    return hyps, n_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--langs", default="hi,bn,ta,te")
    ap.add_argument("--dirs", default="en2xx,xx2en")
    ap.add_argument("--flores", default="data/flores200_dataset")
    ap.add_argument("--split", default="devtest", choices=["dev", "devtest"])
    ap.add_argument("--n", type=int, default=0, help="first n sentences (0 = all)")
    ap.add_argument("--systems", nargs="+", default=["greedy", "rp1.1"])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max_new", type=int, default=400)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32).eval()
    if cuda:
        model = model.cuda()

    for system in a.systems:
        for lang in a.langs.split(","):
            for d in a.dirs.split(","):
                path = os.path.join(a.out, a.model.split("/")[-1], a.split, system, f"{lang}_{d}.json")
                src, tgt = ("en", lang) if d == "en2xx" else (lang, "en")
                sents = load_flores(a.flores, a.split, src)
                sents = sents[: a.n] if a.n else sents
                if os.path.exists(path) and len(json.load(open(path, encoding="utf-8"))["hyps"]) == len(sents):
                    print(f"skip {path}", flush=True)
                    continue
                t = time.time()
                hyps, n_tokens = translate(model, tok, sents, src, tgt, a.bs, a.max_new, settings(system))
                rec = {"model": a.model, "split": a.split, "system": system, "lang": lang, "dir": d,
                       "max_new": a.max_new, "seconds": round(time.time() - t, 1), "n_tokens": n_tokens,
                       "hit_cap": [k >= a.max_new for k in n_tokens], "hyps": hyps}
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False)
                os.replace(path + ".tmp", path)
                print(f"{rec['model'].split('/')[-1]} {a.split} {system} {lang} {d}: {len(hyps)} sentences, "
                      f"{sum(rec['hit_cap'])} hit the length cap, {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
