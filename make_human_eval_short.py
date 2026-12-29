"""Short blind Tamil rating sheet, Llama-3.2-3B (the strongest model, readable Tamil).
Part 1 (looping greedy output): greedy vs restart vs rollback.
Part 2 (non-looping greedy output): greedy vs penalty-all vs DRY (global controls).
Identical translations of one sentence are shown once; the key lists every system behind an option."""
import json, random
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from common import load_flores
from selective import is_loop
rng = random.Random(11)
K, D3 = "results_kaggle/Llama-3.2-3B-Instruct", "results_dry3b/Llama-3.2-3B-Instruct"
rd = lambda p: json.load(open(p, encoding="utf-8"))["hyps"]
S = {s: rd(f"{K}/devtest_{s}_ta.json") for s in ("greedy", "restart", "rollback", "penalty_all")}
S["dry"] = rd(f"{D3}/devtest_dry_ta.json")
en = load_flores("data/flores200_dataset", "devtest", "en")
G = S["greedy"]
loop = [i for i, g in enumerate(G) if is_loop(g) and len(en[i].split()) <= 40]
calm = [i for i, g in enumerate(G) if not is_loop(g) and len({g, S["penalty_all"][i], S["dry"][i]}) == 3 and len(en[i].split()) <= 30]
NL, NC = min(20, len(loop)), 10
items = [(i, "loop", ("greedy", "restart", "rollback")) for i in rng.sample(loop, NL)] + \
        [(i, "no_loop", ("greedy", "penalty_all", "dry")) for i in rng.sample(calm, NC)]
wb = Workbook(); ws = wb.active; ws.title = "Ratings"
ws.append(["Item", "English source", "Option", "Tamil translation", "Score 1-5", "Comment (optional)"])
key, rows = [], 0
for n, (i, part, systems) in enumerate(items, 1):
    texts = {}
    for s in systems:
        t = S[s][i][:400]
        texts.setdefault(t, []).append(s)
    opts = list(texts.items()); rng.shuffle(opts)
    for k, (t, ss) in enumerate(opts):
        ws.append([n, en[i] if k == 0 else "", "ABC"[k], t, None, None]); rows += 1
        key.append({"item": n, "sentence": i, "option": "ABC"[k], "systems": ss, "part": part})
for c, w in zip("ABCDEF", (6, 45, 7, 70, 10, 25)):
    ws.column_dimensions[c].width = w
for row in ws.iter_rows():
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
for cell in ws[1]:
    cell.font = Font(bold=True); cell.fill = PatternFill("solid", fgColor="DDDDDD")
ws.freeze_panes = "A2"
g = wb.create_sheet("Instructions", 0)
for line in [f"Tamil translation rating ({len(items)} sentences, about 30-45 minutes)", "",
             "For each English sentence you see 1 to 3 Tamil translations (A, B, C) in random order.",
             "Give each translation a score in column E of the Ratings sheet:",
             "5 = meaning fully correct, natural Tamil", "4 = meaning correct, small errors",
             "3 = main meaning there, clear errors", "2 = only some meaning, hard to read",
             "1 = wrong, nonsense, or stuck repeating", "",
             "Judge each translation on its own; two translations may get the same score.",
             "Do not try to guess which method produced which option.", "Save the file when done and send it back."]:
    g.append([line])
g.column_dimensions["A"].width = 100; g["A1"].font = Font(bold=True, size=13)
wb.save("human_eval/tamil_rating_sheet_short.xlsx")
json.dump(key, open("human_eval/KEY_short_do_not_open.json", "w"), indent=1)
print(len(loop), "looping candidates,", len(calm), "non-looping candidates;", len(items), "items,", rows, "translations to rate")
