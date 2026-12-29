import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = pd.read_csv("results/loop_paper/results_devtest.csv"); a = pd.read_csv("results/analysis.csv")
fert = a[(a.model == "1.5B") & (a.dir == "en2xx")].set_index("lang").tok_per_word
r = r[r.dir == "en2xx"].copy(); r["fert"] = r.lang.map(fert)
names = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for (m, g), c, mk in zip(r.sort_values("fert").groupby("model"), ("#257de0", "#f47230"), ("o", "s")):
    ax.plot(g.fert, g["loop%_greedy"], color=c, lw=2, marker=mk, ms=5, mec="white", mew=1, label=m.replace("-Instruct", ""))
    last = g.iloc[-1]; ax.annotate(m.replace("-Instruct", ""), (last.fert, last["loop%_greedy"]), xytext=(5, 0), textcoords="offset points",
                                   va="center", annotation_clip=False, color="#191919", fontsize=7)
for l, x in fert.items():
    ax.axvline(x, color="#e6e6e6", lw=0.6, zorder=0); ax.annotate(names[l], (x, 75), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", annotation_clip=False, fontsize=6.5, color="#666666")
ax.set_xlabel("Tokenizer fertility (tokens per word, target side)"); ax.set_ylabel("Greedy outputs that loop (%)")
ax.set_ylim(0, 75); ax.set_yticks(range(0, 75, 20)); ax.set_xlim(4, 13.6)
fig.tight_layout(); fig.savefig("paper/fig_fertility.pdf"); fig.savefig("paper/fig_fertility.png", dpi=200)
