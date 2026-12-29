"""Blind Tamil rating sheet. Looping part: greedy vs restart vs rollback. Non-looping part: greedy vs penalty-all."""
import json, random
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from common import load_flores
from selective import is_loop
rng = random.Random(7)
OLD, NEW = "results/loop_paper/Qwen2.5-1.5B-Instruct/devtest", "results_final/loop_pilot/Qwen2.5-1.5B-Instruct"
rd = lambda p: json.load(open(p, encoding="utf-8"))["hyps"]
G, P, R = rd(f"{OLD}/greedy/ta_en2xx.json"), rd(f"{OLD}/rp1.1/ta_en2xx.json"), rd(f"{NEW}/devtest_rollback_ta.json")
en = load_flores("data/flores200_dataset", "devtest", "en")
loop = [i for i, g in enumerate(G) if is_loop(g) and len({P[i], R[i]}) == 2 and len(en[i].split()) <= 35]
calm = [i for i, g in enumerate(G) if not is_loop(g) and g != P[i] and len(en[i].split()) <= 35]
items = [(i, {"greedy": G[i][:400], "restart": P[i], "rollback": R[i]}) for i in rng.sample(loop, 40)] + \
        [(i, {"greedy": G[i], "penalty_all": P[i]}) for i in rng.sample(calm, 20)]
wb = Workbook(); ws = wb.active; ws.title = "Ratings"
ws.append(["Item", "English source", "Option", "Tamil translation", "Score 1-5", "Comment (optional)"])
key = []
for n, (i, sysmap) in enumerate(items, 1):
    names = list(sysmap); rng.shuffle(names)
    for k, s in enumerate(names):
        ws.append([n, en[i] if k == 0 else "", "ABC"[k], sysmap[s], None, None])
        key.append({"item": n, "sentence": i, "option": "ABC"[k], "system": s, "part": "loop" if n <= 40 else "no_loop"})
for c, w in zip("ABCDEF", (6, 45, 7, 70, 10, 25)):
    ws.column_dimensions[c].width = w
for row in ws.iter_rows():
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
for cell in ws[1]:
    cell.font = Font(bold=True); cell.fill = PatternFill("solid", fgColor="DDDDDD")
ws.freeze_panes = "A2"
g = wb.create_sheet("Instructions", 0)
for line in ["Tamil translation rating (about 1-2 hours)", "",
             "For each English sentence you see 2 or 3 Tamil translations (A, B, C) in random order.",
             "Give each translation a score in column E of the Ratings sheet:",
             "5 = meaning fully correct, natural Tamil", "4 = meaning correct, small errors",
             "3 = main meaning there, clear errors", "2 = only some meaning, hard to read",
             "1 = wrong, nonsense, or stuck repeating", "",
             "Judge each translation on its own; two translations may get the same score.",
             "Do not try to guess which method produced which option.", "Save the file when done and send it back."]:
    g.append([line])
g.column_dimensions["A"].width = 100; g["A1"].font = Font(bold=True, size=13)
wb.save("human_eval/tamil_rating_sheet.xlsx")
json.dump(key, open("human_eval/KEY_do_not_open.json", "w"), indent=1)
print(len(loop), "looping candidates,", len(calm), "non-looping candidates; sheet rows:", ws.max_row - 1)
