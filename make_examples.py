"""Example translations as a vector PDF (Indic script shaped by the browser). Qwen2.5-3B, FLORES-200 devtest."""
import json, html
from common import load_flores
F, m = "data/flores200_dataset", "Qwen2.5-3B-Instruct"
en = load_flores(F, "devtest", "en")
rd = lambda p: json.load(open(p, encoding="utf-8"))["hyps"]
PICK = [("hi", "Hindi", 104), ("bn", "Bengali", 534), ("ta", "Tamil", 739)]
rows = []
for l, name, i in PICK:
    G = rd(f"results/loop_paper/{m}/devtest/greedy/{l}_en2xx.json")[i]
    R = rd(f"results_final/loop_pilot/{m}/devtest_rollback_{l}.json")[i]
    ref = load_flores(F, "devtest", l)[i]
    g = G[:115].rsplit(" ", 1)[0] + " &hellip;"
    e = html.escape
    rows.append(f"""<tr class="head"><td colspan="2"><b>({len(rows)+1}) {name}.</b> {e(en[i])}</td></tr>
<tr><td class="lab">Greedy</td><td class="loop">{e(G[:115].rsplit(' ', 1)[0])} &hellip; <span class="note">(repeats to the length limit)</span></td></tr>
<tr><td class="lab">Rollback</td><td>{e(R)}</td></tr>
<tr class="last"><td class="lab">Reference</td><td class="ref">{e(ref)}</td></tr>""")
doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: 160mm 125mm; margin: 0; }}
body {{ margin: 0; font-family: 'Nirmala UI', 'Times New Roman', serif; font-size: 9.5pt; color: #111; }}
table {{ width: 160mm; border-collapse: collapse; }}
td {{ padding: 1.6pt 4pt; vertical-align: top; line-height: 1.35; }}
tr.head td {{ padding-top: 6pt; border-top: 0.8pt solid #444; font-family: 'Times New Roman', serif; font-size: 10pt; }}
tr.last td {{ padding-bottom: 5pt; }}
td.lab {{ width: 17mm; color: #555; font-family: 'Times New Roman', serif; font-style: italic; }}
td.loop {{ color: #8a1c1c; }}
td.ref {{ color: #333; }}
span.note {{ font-family: 'Times New Roman', serif; font-style: italic; color: #555; }}
table {{ border-bottom: 0.8pt solid #444; }}
</style></head><body><table>{''.join(rows)}</table></body></html>"""
open("fig_examples/examples.html", "w", encoding="utf-8").write(doc)
print("ok")
