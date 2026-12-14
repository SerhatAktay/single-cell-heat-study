"""HSPH1: the heat-induced HSP105-beta splice form, library by library and cell by cell.

Skipping junction (31141259-31145562) against the inclusion junction sharing its 5' coordinate
(31141259-31143791). The two are mutually exclusive in one molecule.
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Rectangle
from scipy import stats

from common import *

LIBS = ["HS00", "HS00b", "HS60"]
NAME = {"HS00": "0 min", "HS00b": "0 min, 2nd library", "HS60": "60 min"}
C = {"HS00": COL["HS00"], "HS00b": "#86b6ec", "HS60": COL["HS60"]}
S, E_SKIP, E_INC, S2 = 31141259, 31145562, 31143791, 31143923

cj = pd.read_parquet(RES / "iso_cell_junctions.parquet")
cj = cj[cj.cluster.astype(str).str.startswith("HSPH1:")]
j = cj.assign(lib=cj.lib.astype(str), cell=cj.cell.astype(str))
n = j.groupby(["lib", "s", "e"]).size()
pair = j[(j.s == S) & j.e.isin([E_SKIP, E_INC])].assign(beta=lambda t: (t.e == E_SKIP).astype(int))
cell = pair.groupby(["lib", "cell"]).beta.agg(["sum", "size"])
share = pair.groupby("lib").beta.mean()

fig = plt.figure(figsize=(14, 7.5))
grid = fig.add_gridspec(2, 3)
ax = fig.add_subplot(grid[0, :])
for i, lib in enumerate(LIBS):
    y = -i * 1.5
    for a, b in ((31140800, S), (E_INC, S2), (E_SKIP, 31146000)):
        ax.add_patch(Rectangle((a, y - 0.12), b - a, 0.24, color=INK))
    top = n[lib].max()
    for (s, e), up in (((S, E_INC), 1), ((S2, E_SKIP), 1), ((S, E_SKIP), -1)):
        k = n[lib].get((s, e), 0)
        ax.add_patch(Arc(((s + e) / 2, y), e - s, 1.1, theta1=0 if up > 0 else 180,
                         theta2=180 if up > 0 else 360, lw=0.5 + 5 * k / top, color=C[lib]))
        ax.text((s + e) / 2, y + up * 0.62, f"{k:,}", ha="center", va="center", fontsize=8)
    ax.text(31140700, y, NAME[lib], ha="right", va="center", fontsize=9)
ax.set(xlim=(31139900, 31146100), ylim=(-4, 1), yticks=[])
ax.spines["left"].set_visible(False)
ax.set_title("HSPH1 junction molecules (chr13). Arc below the gene: exon skipped (HSP105β)")

ax = fig.add_subplot(grid[1, 0])
ax.bar(range(3), share[LIBS] * 100, color=[C[l] for l in LIBS], width=0.65)
for i, l in enumerate(LIBS):
    ax.text(i, share[l] * 100 + 0.5, f"{share[l]:.1%}", ha="center", fontsize=9)
ax.set_xticks(range(3), [NAME[l].replace(", ", ",\n") for l in LIBS])
ax.set(title="Share of skipping", ylabel="% of molecules")

res = {f"share_{l}": share[l] for l in LIBS}
x = cell.loc["HS60"]
x = x[x["size"] >= 3]
p = x["sum"].sum() / x["size"].sum()
rng = np.random.default_rng(0)
bins = np.linspace(0, 1, 9)
sim = rng.binomial(np.tile(x["size"].values, 200), p) / np.tile(x["size"].values, 200)
ax = fig.add_subplot(grid[1, 1])
ax.hist(x["sum"] / x["size"], bins=bins, color=C["HS60"], alpha=0.8, label="cells")
ax.step(bins[:-1], np.histogram(sim, bins)[0] / 200, where="post", color="black", lw=1,
        label="if every cell used the same mix")
res["cells_3plus"] = len(x)
res["dispersion_ratio"] = float(((x["sum"] - x["size"] * p) ** 2 / (x["size"] * p * (1 - p))).mean())
ax.set(title=f"60 min, per cell ({len(x)} cells with ≥3 molecules)\nspread / chance = {res['dispersion_ratio']:.2f}",
       xlabel="share skipped in the cell", ylabel="cells")
ax.legend(fontsize=7)

scores = pd.read_csv(RES / "percell_scores.tsv", sep="\t", index_col=0)
thr = scores.short[scores.index.str.endswith("HS00")].quantile(0.95)
h = cell.loc["HS60"].copy()
h["score"] = scores.short.reindex(h.index + "_HS60").values
h = h.dropna()
h["dec"] = pd.qcut(h.score, 8, labels=False)
d = h.groupby("dec")[["sum", "size"]].sum()
weak = h[h.score <= thr][["sum", "size"]].sum()
strong = h[h.score > thr][["sum", "size"]].sum()
ax = fig.add_subplot(grid[1, 2])
ax.errorbar(range(1, 9), d["sum"] / d["size"] * 100,
            yerr=196 * np.sqrt((d["sum"] / d["size"]) * (1 - d["sum"] / d["size"]) / d["size"]),
            fmt="o-", color=C["HS60"], label="60 min cells by response")
for name, v, colour in (("weak responders", weak, "#eda100"),):
    q = v["sum"] / v["size"]
    ax.axhline(q * 100, color=colour, ls="--", label=f"{name}: {q:.0%} (n={int(v['size'])} molecules)")
ax.set(title="Against strength of the heat response", xlabel="response octile", ylabel="% skipped", ylim=(0, None))
ax.legend(fontsize=7)
res.update(weak_share=weak["sum"] / weak["size"], weak_molecules=int(weak["size"]),
           strong_share=strong["sum"] / strong["size"],
           fisher_p=stats.fisher_exact([[weak["sum"], weak["size"] - weak["sum"]],
                                        [strong["sum"], strong["size"] - strong["sum"]]]).pvalue,
           octile_low=d["sum"].iloc[0] / d["size"].iloc[0], octile_high=d["sum"].iloc[-1] / d["size"].iloc[-1])
fig.tight_layout()
save(fig, "fig25_hsph1")
pd.Series(res).to_csv(RES / "hsph1.tsv", sep="\t", header=False)
print(pd.Series(res))
