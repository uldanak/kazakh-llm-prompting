"""Build README figures from results/summary.csv."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results" / "summary.csv")
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", linewidth=1)
    ax.set_axisbelow(True)


# 1. Kazakh tasks: Native-Basic vs best and worst strategy
kz = df[df.strategy != "En-Basic"]
rows = []
for name, g in kz.groupby("dataset", sort=False):
    base = g[g.strategy == "Native-Basic"].score.iloc[0]
    best = g.loc[g.score.idxmax()]
    worst = g.loc[g.score.idxmin()]
    rows.append(dict(label=f"{name}\n{g.task_type.iloc[0].lower()}", base=base,
                     best=best.score, best_s=best.strategy,
                     worst=worst.score, worst_s=worst.strategy))
t = pd.DataFrame(rows)
t["spread"] = t.best - t.worst
t = t.sort_values("spread")

fig, ax = plt.subplots(figsize=(10, 7))
y = range(len(t))
for i, r in enumerate(t.itertuples()):
    ax.plot([r.worst * 100, r.best * 100], [i, i], color="#dddddd", lw=2, zorder=1)
ax.scatter(t.worst * 100, y, s=70, color=ORANGE, edgecolor="white", lw=2, zorder=3, label="Worst strategy")
ax.scatter(t.base * 100, y, s=70, color=GRAY, edgecolor="white", lw=2, zorder=3, label="Native Kazakh prompt (baseline)")
ax.scatter(t.best * 100, y, s=70, color=BLUE, edgecolor="white", lw=2, zorder=4, label="Best strategy")
for i, r in enumerate(t.itertuples()):
    ax.text(r.best * 100 + 1.2, i, f"{r.best*100:.0f}%  {r.best_s}", va="center", fontsize=9.5, color=INK)
    if r.best - r.worst > 0.15:
        ax.text(r.worst * 100, i - 0.28, f"{r.worst_s}  {r.worst*100:.0f}%", va="bottom", ha="left", fontsize=9.5, color=INK)
ax.set_yticks(list(y), t.label, fontsize=10)
ax.set_ylim(-0.6, len(t) - 0.4)
ax.set_xlim(0, 130)
ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
ax.set_xlabel("Score (accuracy; token F1 for SQuAD)")
style(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9.5)
ax.set_title("The right prompt strategy depends on the task\nOpenAI GPT-4o / 4o-mini on 9 Kazakh tasks: best vs. worst prompting strategy",
             loc="left", fontsize=13, color=INK, pad=34)
fig.tight_layout()
fig.savefig(FIG / "strategy_spread.png", dpi=160)

# 2. Same benchmark, English vs Kazakh
par = df[df.dataset.isin(["IMDB", "AG News", "CommonsenseQA", "SQuAD"])]
p = par.pivot_table(index="dataset", columns="strategy", values="score")
p["gap"] = p["En-Basic"] - p["Native-Basic"]
p = p.sort_values("gap")
fig, ax = plt.subplots(figsize=(9.5, 4))
for i, (name, r) in enumerate(p.iterrows()):
    ax.plot([r["Native-Basic"] * 100, r["En-Basic"] * 100], [i, i], color="#dddddd", lw=2)
    ax.text(r["En-Basic"] * 100 + 1, i, f"−{r.gap*100:.1f} pp", va="center", fontsize=9.5, color=INK)
ax.scatter(p["En-Basic"] * 100, range(len(p)), s=70, color=BLUE, edgecolor="white", lw=2, zorder=3, label="English")
ax.scatter(p["Native-Basic"] * 100, range(len(p)), s=70, color=ORANGE, edgecolor="white", lw=2, zorder=3, label="Kazakh")
ax.set_yticks(range(len(p)), p.index)
ax.set_xlim(65, 102)
ax.set_xlabel("Score (accuracy; token F1 for SQuAD)")
style(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9.5)
ax.set_title("Same questions, two languages: small gap on classification, large on reasoning and QA", loc="left", fontsize=12.5, color=INK, pad=28)
fig.tight_layout()
fig.savefig(FIG / "en_vs_kz_gap.png", dpi=160)
print("saved", list(FIG.iterdir()))
