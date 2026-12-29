"""Pilot: predict repetition loops during decoding, go back, and continue with an escalating penalty.

    python adaptive.py --model Qwen/Qwen2.5-1.5B-Instruct --out out_pilot

FLORES *dev* only (devtest stays untouched): first 50% trains the probe, next 20% sets its threshold, last 30% is scored.
Steps (each is saved, so rerunning resumes):
  1 greedy translations, 2 train probes on hidden states, 3 decode the scored part with each system, 4 print tables.
Systems: greedy | penalty_all | restart (rule, start over) | rollback (rule, go back to loop start) | probe (probe + rule, go back)
"""
import argparse, json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
from common import build_prompt, load_flores
from selective import is_loop, cut_loop, chrf, spbleu, bootstrap_p

MAXP = 128                       # longest repeated block, in tokens
LEVELS = [1.0, 1.1, 1.2, 1.3]    # repetition penalty after 0, 1, 2, 3 triggers


class LoopRule:
    """run[b, p-1] = how many tokens in a row equal the token p positions earlier. Loop: a block seen 3 times (run >= 2p)."""
    def __init__(self, n, device, tok):
        self.run = torch.zeros(n, MAXP, dtype=torch.long, device=device)
        self.p = torch.arange(1, MAXP + 1, device=device)
        self.tok = tok

    def step(self, gen):
        """gen: [n, t] generated tokens so far. Returns {row: loop start}, the index where the first copy starts."""
        t = gen.shape[1]
        k = min(MAXP, t - 1)
        eq = torch.zeros_like(self.run, dtype=torch.bool)
        if k > 0:
            eq[:, :k] = gen[:, t - 1 - k:t - 1].flip(1) == gen[:, -1:]
        self.run = torch.where(eq, self.run + 1, 0)
        hit = self.run >= 2 * self.p
        out = {}
        for b in hit.any(1).nonzero().flatten().tolist():
            for p in (hit[b].nonzero().flatten() + 1).tolist():
                start = t - int(self.run[b, p - 1]) - p
                if len(self.tok.decode(gen[b, start:]).strip()) >= 20:
                    out[b] = (start, p)
                    break
        return out

    def started(self, b, t, minp=4):
        """If row b already ends in two copies of a block (>= minp tokens), (start of first copy, period)."""
        ok = (self.run[b] >= self.p) & (self.p >= minp)
        if not ok.any():
            return None
        p = int(ok.nonzero()[0]) + 1
        return t - int(self.run[b, p - 1]) - p, p


class RepeatProcessor(LogitsProcessor):
    """Baselines that act on every sentence, looking at the output tokens only.
    dry: subtract 0.8 * 1.75^(match - k) from a token that would extend a repeat of >= k tokens (DRY's default strength).
    ng:  forbid any token that would complete an n-gram of size k seen before (no-repeat n-gram)."""
    def __init__(self, plen, kind, k):
        self.plen, self.kind, self.k, self.match = plen, kind, k, None

    def __call__(self, ids, scores):
        gen = ids[:, self.plen:]
        t = gen.shape[1]
        if t == 0:
            return scores
        # match[b, j]: length of the common suffix of gen[:t] and gen[:j], for j = 0..t-1
        new = torch.zeros(gen.shape[0], t, dtype=torch.long, device=ids.device)
        if t > 1:
            new[:, 1:] = torch.where(gen[:, :t - 1] == gen[:, -1:], self.match + 1, 0)
        self.match = new
        need = self.k if self.kind == "dry" else self.k - 1
        hit = new >= need
        if self.kind == "dry":
            pen = torch.where(hit, 0.8 * 1.75 ** (new - need).clamp(max=20).float(), 0.0)
        else:
            pen = torch.where(hit, 1e9, 0.0)
        sub = torch.zeros(scores.shape, device=scores.device).scatter_reduce(1, gen, pen, "amax")
        return (scores.float() - sub)


class Hook:
    """Keeps the newest hidden states of chosen layers."""
    def __init__(self, model, layers, last_only=True):
        self.h, self.last = {}, last_only
        self.handles = [model.model.layers[l].register_forward_hook(self.make(l)) for l in layers]

    def make(self, l):
        def f(_, __, out):
            x = out[0] if isinstance(out, tuple) else out
            self.h[l] = (x[:, -1] if self.last else x).detach()
        return f

    def close(self):
        for h in self.handles:
            h.remove()


class Stop(StoppingCriteria):
    def __init__(self, n, plen, device, tok, newline, prefixes, use_rule, probe, hook):
        self.plen, self.newline, self.prefixes, self.use_rule = plen, newline, prefixes, use_rule
        self.probe, self.hook = probe, hook
        self.rule = LoopRule(n, device, tok)
        self.done = torch.zeros(n, dtype=torch.bool, device=device)
        self.content = torch.tensor([len(p) > 0 for p in prefixes], device=device)
        self.streak = torch.zeros(n, dtype=torch.long, device=device)
        self.event = [None] * n

    def __call__(self, ids, scores, **kw):
        gen = ids[:, self.plen:]
        nl = self.newline[gen[:, -1]]
        self.done |= nl & self.content            # only the first line is the translation
        self.content |= ~nl
        if self.use_rule:
            for b, (s, p) in self.rule.step(gen).items():
                if not self.done[b]:
                    self.event[b] = ("rule", gen.shape[1], s, p)
                    self.done[b] = True
        if self.probe is not None:
            s = self.probe["score"](self.hook.h[self.probe["layer"]])
            self.streak = torch.where(s > self.probe["tau"], self.streak + 1, 0)
            for b in ((self.streak >= self.probe["patience"]) & ~self.done).nonzero().flatten().tolist():
                self.event[b] = ("probe", gen.shape[1]) + (self.rule.started(b, gen.shape[1]) or (None, None))
                self.done[b] = True
        return self.done.clone()


@torch.no_grad()
def decode(model, tok, prompts, mode, bs, max_new, probe=None, back=8):
    """mode: greedy | penalty_all | restart | rollback | probe. Returns texts, kept token ids, tokens generated, triggers."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    newline = torch.zeros(max(len(tok), model.config.vocab_size), dtype=torch.bool, device=model.device)
    newline[[i for i, s in enumerate(tok.batch_decode([[j] for j in range(len(tok))])) if "\n" in s]] = True
    P = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    nlset, n = set(newline.nonzero().flatten().tolist()), len(P)
    pre, level, out, cost, trig = [[] for _ in P], [1 if mode == "penalty_all" else 0] * n, [None] * n, [0] * n, [[] for _ in P]
    todo = list(range(n))
    while todo:
        lv = min(level[i] for i in todo)
        pool = sorted([i for i in todo if level[i] == lv], key=lambda i: -(len(P[i]) + len(pre[i])))
        idx = pool[:bs]
        # rows with very different room left must not share one token budget
        room = max(max_new - len(pre[i]) for i in idx)
        seqs = [P[i] + pre[i] for i in idx]
        L = max(map(len, seqs))
        ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in seqs], device=model.device)
        mask = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=model.device)
        pr = probe if mode == "probe" and lv == 0 else None
        hook = Hook(model, [pr["layer"]]) if pr else None
        use_rule = mode in ("restart", "rollback", "probe")
        stop = Stop(len(idx), L, model.device, tok, newline, [pre[i] for i in idx], use_rule, pr, hook)
        try:
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=room, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, repetition_penalty=LEVELS[lv], pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList(
                                     [RepeatProcessor(L, mode.split(":")[0], int(mode.split(":")[1]))] if ":" in mode else []),
                                 stopping_criteria=StoppingCriteriaList([stop]))[:, L:].tolist()
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache(); bs //= 2
            print("  out of memory, batch size ->", bs, flush=True)
            continue
        finally:
            if hook:
                hook.close()
        for b, i in enumerate(idx):
            g, ev = gen[b], stop.event[b]
            end = next((k for k, x in enumerate(g) if x in eos), None)
            if ev and (end is None or ev[1] <= end):
                g = g[:ev[1]]
                cost[i] += len(g)
                trig[i].append([ev[0], len(pre[i]) + len(g)])
                keep = 0 if mode == "restart" else ev[2] + ev[3] if ev[2] is not None else max(0, len(g) - back)
                if level[i] + 1 < len(LEVELS) and max_new - len(pre[i]) - keep > 0:
                    pre[i] = [] if mode == "restart" else pre[i] + g[:keep]
                    level[i] += 1
                    continue
                g = g[:ev[2] + ev[3]]            # out of attempts: keep one copy of the block
            else:
                g = g[:end] if end is not None else g
                nl = next((k for k, x in enumerate(g) if x in nlset and (pre[i] or k)), None)
                if nl is not None:
                    g = g[:nl + 1]
                g = g[:max_new - len(pre[i])]
                cost[i] += len(g) + (end is not None and nl is None)
            out[i] = pre[i] + g
            todo.remove(i)
    text = [" ".join((tok.decode(o, skip_special_tokens=True).strip().split("\n") or [""])[0].split()) for o in out]
    return text, out, cost, trig


def trajectory(tok, g):
    """(first repeated token, token where the rule fires) for a greedy output, or None."""
    x, r = torch.tensor([g]), LoopRule(1, "cpu", tok)
    for t in range(1, len(g) + 1):
        hit = r.step(x[:, :t])
        if hit:
            s, p = hit[0]
            return s + p, t
    return None


@torch.no_grad()
def features(model, prompts, gens, events, layers, sample, rng, bs, ahead):
    """Hidden states and simple signals for every generated token up to the rule's trigger (optionally a sample)."""
    H, S, Y, T, N = {l: [] for l in layers}, [], [], [], []
    hook = Hook(model, layers, last_only=False)
    order = [i for i in sorted(range(len(gens)), key=lambda i: len(prompts[i]) + len(gens[i])) if gens[i]]
    for o in range(0, len(order), bs):
        idx = order[o:o + bs]
        seqs = [prompts[i] + (gens[i][:events[i][1]] if events[i] else gens[i]) for i in idx]
        L = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (L - len(s)) for s in seqs], device=model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=model.device)
        # run the body only; logits are computed per sentence to save memory
        body = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        for b, i in enumerate(idx):
            pl, m = len(prompts[i]), len(seqs[b]) - len(prompts[i])
            t = np.arange(m)
            if events[i]:
                y = np.where(t >= events[i][0] - ahead, 1, np.where(t < events[i][0] - 2 * ahead, 0, -1))
            else:
                y = np.zeros(m, int)
            keep = t
            if sample:
                keep = np.concatenate([rng.permutation(t[y == c])[:sample] for c in (0, 1)])
            if not len(keep):
                continue
            pos = torch.as_tensor(pl - 1 + keep, device=model.device)     # state that chose token t
            for l in layers:
                H[l].append(hook.h[l][b, pos].half().cpu())
            lp = model.lm_head(body[b, pl - 1:pl - 1 + m]).float().log_softmax(-1)
            ent, top = -(lp.exp() * lp.clamp(min=-100)).sum(-1).cpu().numpy(), lp.max(-1).values.exp().cpu().numpy()
            g, rows = seqs[b][pl:], []
            for q in keep:
                w = g[max(0, q - 32):q]          # only tokens already written when token q is chosen
                a = slice(max(0, q - 7), q + 1)
                rows.append([top[q], ent[q], top[a].mean(), ent[a].mean(), len(set(w)) / max(1, len(w)), q / 100])
            S.append(torch.tensor(np.array(rows), dtype=torch.float32))
            Y.append(torch.as_tensor(y[keep])); T.append(torch.as_tensor(keep)); N.append(torch.full((len(keep),), i))
    hook.close()
    return {l: torch.cat(v) for l, v in H.items()}, torch.cat(S), torch.cat(Y), torch.cat(T), torch.cat(N)


def fit(X, y, hidden=0, epochs=30, wd=1e-2):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ok = y >= 0
    X, y = X[ok].float().to(dev), y[ok].float().to(dev)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    net = torch.nn.Linear(X.shape[1], 1) if not hidden else torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3 if not hidden else 5e-3, weight_decay=wd)
    pw = (y == 0).sum() / (y == 1).sum().clamp(min=1)
    for _ in range(epochs):
        for j in torch.randperm(len(X), device=dev).split(1024):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net((X[j] - mu) / sd).squeeze(-1), y[j], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    net.requires_grad_(False)
    return lambda Z: net((Z.to(dev).float() - mu) / sd).squeeze(-1)


def auroc(s, y):
    import pandas as pd
    r = pd.Series(s).rank().to_numpy()
    p, n = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n)) if p and n else float("nan")


def first_fire(s, T, N, tau, patience):
    """First token (1-based count of tokens written) at which the score stays above tau, per sentence."""
    fire, run, prev = {}, 0, None
    for x, t, n in zip(s, T, N):
        run = (run + 1 if n == prev else 1) if x > tau else 0
        prev = n
        if run >= patience and n not in fire:
            fire[n] = t + 1
    return fire


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--langs", default="hi,bn,ta,te")
    ap.add_argument("--flores", default="data/flores200_dataset")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max_new", type=int, default=400)
    ap.add_argument("--ahead", type=int, default=16, help="label the last this-many tokens before a loop as positive")
    ap.add_argument("--back", type=int, default=8, help="tokens removed when the probe fires")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--far", type=float, default=0.05, help="allowed false alarms, share of non-looping sentences")
    ap.add_argument("--no_labse", action="store_true")
    ap.add_argument("--out", default="out_pilot")
    ap.add_argument("--baselines", action="store_true", help="tune DRY and no-repeat n-gram on dev, then run them and restart on devtest")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 8, 16], help="repeat lengths tried for the baselines")
    ap.add_argument("--final", action="store_true", help="train on dev as in the pilot, then decode all of devtest")
    ap.add_argument("--systems", nargs="+", default=["rollback", "probe"], help="systems decoded on devtest with --final")
    a = ap.parse_args()
    out = os.path.join(a.out, a.model.split("/")[-1]); os.makedirs(out, exist_ok=True)
    cuda, rng = torch.cuda.is_available(), np.random.default_rng(0)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32).eval()
    model = model.cuda() if cuda else model
    langs = a.langs.split(",")
    en = load_flores(a.flores, "dev", "en"); en = en[:a.n] if a.n else en
    n = len(en); c1, c2 = n // 2, int(n * .7)
    prompts = {l: [build_prompt(tok, "en", l, s) for s in en] for l in langs}

    def cached(name, f):
        path = os.path.join(out, name + ".json")
        if os.path.exists(path):
            print("saved already:", name, flush=True)
            return json.load(open(path, encoding="utf-8"))
        t = time.time(); r = f(); r["seconds"] = round(time.time() - t, 1)
        json.dump(r, open(path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(path + ".tmp", path)
        print(f"done: {name} ({r['seconds']:.0f}s)", flush=True)
        return r

    def run(mode, l, ids, probe=None):
        t, o, c, tr = decode(model, tok, [prompts[l][i] for i in ids], mode, a.bs, a.max_new, probe, a.back)
        return {"hyps": t, "ids": o, "cost": c, "trig": tr}

    if a.final and all(os.path.exists(os.path.join(out, f"devtest_{m}_{l}.json")) for m in a.systems for l in langs):
        print("all devtest outputs exist"); return
    def devtest(systems, probe=None):
        dt = load_flores(a.flores, "devtest", "en"); dt = dt[:a.n] if a.n else dt
        for l in langs:
            prompts[l] = [build_prompt(tok, "en", l, s) for s in dt]
            for mode in systems:
                cached(f"devtest_{mode.split(':')[0]}_{l}", lambda: run(mode, l, range(len(dt)), probe))

    if a.baselines:      # choose k on the dev tuning part, then decode devtest with the best setting of each baseline
        ids, table, pick = list(range(c1, c2)), [], []
        for kind in ("dry", "ng"):
            for k in a.ks:
                sc_ = []
                for l in langs:
                    ref = load_flores(a.flores, "dev", l)
                    sc_.append(chrf(cached(f"tune_{kind}{k}_{l}", lambda: run(f"{kind}:{k}", l, ids))["hyps"], [ref[i] for i in ids]))
                table.append({"baseline": kind, "k": k, "chrF++": float(np.mean(sc_))})
            pick.append(f"{kind}:" + str(max((r for r in table if r["baseline"] == kind), key=lambda r: r["chrF++"])["k"]))
        json.dump({"tuning": table, "chosen": pick}, open(os.path.join(out, "baselines.json"), "w"), indent=1)
        print("baseline tuning:", table, "chosen:", pick, flush=True)
        devtest(["restart"] + pick)
        return
    if a.final:          # systems that need no probe first, so a disconnect loses less
        devtest([m for m in a.systems if m != "probe"])
        prompts = {l: [build_prompt(tok, "en", l, s) for s in en] for l in langs}
        if "probe" not in a.systems:
            return
    greedy = {l: cached(f"greedy_{l}", lambda: run("greedy", l, range(n))) for l in langs}

    # ---- probes
    pr_path = os.path.join(out, "probe.json")
    P, G, E, LG, part = [], [], [], [], []
    for l in langs:
        for i in range(n):
            g = greedy[l]["ids"][i]
            P.append(tok(prompts[l][i], add_special_tokens=False).input_ids); G.append(g); E.append(trajectory(tok, g))
            LG.append(l); part.append(0 if i < c1 else 1 if i < c2 else 2)
    nl = len(model.model.layers); layers = sorted({nl // 2, 3 * nl // 4, nl - 1})
    def feats(k, sample):
        I = [i for i in range(len(G)) if part[i] == k]
        return I, features(model, [P[i] for i in I], [G[i] for i in I], [E[i] for i in I], layers, sample, rng, max(1, a.bs // 4), a.ahead)
    print("loops found by the rule (train/tune/test):", [sum(E[i] is not None for i in range(len(G)) if part[i] == k) for k in range(3)], flush=True)
    _, (Htr, Str, Ytr, _, _) = feats(0, 16)
    Itu, (Htu, Stu, Ytu, Ttu, Ntu) = feats(1, 0)
    Ite, (Hte, Ste, Yte, Tte, Nte) = feats(2, 0)
    sc = lambda f, X: torch.cat([f(x).cpu() for x in X.split(65536)]).numpy()
    cand = {f"hidden layer {l}": (fit(Htr[l], Ytr), Htu[l], Hte[l], l) for l in layers}
    cand["simple signals"] = (fit(Str, Ytr, hidden=16), Stu, Ste, None)
    rep, best = [], None
    for name, (f, Xtu, Xte, l) in cand.items():
        s, st = sc(f, Xtu), sc(f, Xte)
        loop = {j for j, i in enumerate(Itu) if E[i]}
        grid = np.quantile(s, np.linspace(.5, .9999, 200))
        tau = next((float(t) for t in grid if sum(j not in loop for j in first_fire(s, Ttu.tolist(), Ntu.tolist(), t, a.patience))
                    <= a.far * max(1, len(Itu) - len(loop))), float(grid[-1]))
        fire = first_fire(st, Tte.tolist(), Nte.tolist(), tau, a.patience)
        lt = [j for j, i in enumerate(Ite) if E[i]]; nt = [j for j, i in enumerate(Ite) if not E[i]]
        before = [j for j in lt if j in fire and fire[j] < E[Ite[j]][1]]
        start = [j for j in lt if j in fire and fire[j] <= E[Ite[j]][0]]
        r = {"probe": name, "auroc_tune": auroc(s, Ytu.numpy()), "auroc_test": auroc(st, Yte.numpy()),
             "caught_before_rule%": 100 * len(before) / max(1, len(lt)), "caught_before_first_repeat%": 100 * len(start) / max(1, len(lt)),
             "median_tokens_earlier": float(np.median([E[Ite[j]][1] - fire[j] for j in before])) if before else 0.0,
             "false_alarm%": 100 * sum(j in fire for j in nt) / max(1, len(nt))}
        for g in langs:
            m = np.array([LG[Ite[j]] == g for j in Nte.tolist()])
            r["auroc_" + g] = auroc(st[m], Yte.numpy()[m])
        rep.append(r)
        if l is not None and (best is None or r["auroc_tune"] > best[0]):
            best = (r["auroc_tune"], {"score": f, "layer": l, "tau": tau, "patience": a.patience})
    json.dump(rep, open(pr_path, "w"), indent=1)
    import pandas as pd
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print("\n=== PREDICTOR (scored part) ===\n" + pd.DataFrame(rep).round(3).T.to_string(), flush=True)
    del Htr, Htu, Hte, cand
    if a.final:      # scoring is done afterwards on CPU (final_eval.py)
        devtest(["probe"], best[1])
        return

    # ---- decoding systems on the scored part
    ids = list(range(c2, n)); res = {}
    for l in langs:
        gr = greedy[l]
        res[l] = {"greedy": {k: [gr[k][i] for i in ids] for k in ("hyps", "cost")}}
        res[l]["cut_loops"] = {"hyps": [cut_loop(h) for h in res[l]["greedy"]["hyps"]], "cost": res[l]["greedy"]["cost"]}
        for mode in ("penalty_all", "restart", "rollback", "probe"):
            res[l][mode] = cached(f"{mode}_{l}", lambda: run(mode, l, ids, best[1]))
    names = list(res[langs[0]])
    sim = {}
    if not a.no_labse:
        del model
        if cuda: torch.cuda.empty_cache()
        from sentence_transformers import SentenceTransformer
        M = SentenceTransformer("sentence-transformers/LaBSE"); M.max_seq_length = 256
        enc = lambda t: M.encode(t, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        es = enc([en[i] for i in ids])
        sim = {(l, s): (es * enc(res[l][s]["hyps"])).sum(1) for l in langs for s in names}
    rows = []
    for l in langs:
        ref = [load_flores(a.flores, "dev", l)[i] for i in ids]
        for s in names:
            h = res[l][s]["hyps"]
            r = {"lang": l, "system": s, "chrF++": chrf(h, ref), "spBLEU": spbleu(h, ref),
                 "loop%": 100 * np.mean([is_loop(x) for x in h]), "tokens/sent": np.mean(res[l][s]["cost"])}
            if sim:
                r["LaBSE"] = float(sim[l, s].mean())
            if s != "restart":
                r["p(restart not better)"] = bootstrap_p(res[l]["restart"]["hyps"], h, ref)
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "pilot.csv"), index=False)
    print("\n=== PER LANGUAGE ===\n" + df.round(3).to_string(index=False))
    print("\n=== AVERAGE ===\n" + df.drop(columns=["lang", "p(restart not better)"]).groupby("system", sort=False).mean().round(3).to_string())


if __name__ == "__main__":
    main()
