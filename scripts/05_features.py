"""Gene structure, on/off induction, and sensitivity to the cell filter."""
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

from common import *

tab = pd.read_csv(RES / "pseudobulk_changes.tsv", sep="\t", index_col=0)
ann = pd.read_csv(REF / "tx2gene.tsv", sep="\t")
exons = ann[ann.tx_type == "protein_coding"].groupby("gene").n_exons.max()

# ---------------- Figure 12: intron number and the response ----------------
d = tab.join(exons.rename("exons"), how="inner")
d = d[~d.index.str.match(r"^(MT-|RP[SL])")]
d["cls"] = pd.cut(d.exons, [0, 1, 3, 6, 12, 1000], labels=["0", "1-2", "3-5", "6-11", "12+"])
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for axis, col, name in ((ax[0], "short_lfc", "short read"), (ax[1], "long_lfc", "long read")):
    groups = [d.loc[d.cls == c, col] for c in d.cls.cat.categories]
    axis.boxplot(groups, showfliers=False, medianprops=dict(color=COL["HS60"]))
    axis.set_xticks(range(1, 6), [f"{c}\nn={len(g)}" for c, g in zip(d.cls.cat.categories, groups)])
    axis.axhline(0, color=GREY, lw=0.8)
    axis.set(title=name, xlabel="introns", ylabel="log2 FC (60 / 0 min)")
top = d.short_lfc >= 1
frac = d.assign(up=top).groupby("cls", observed=True).up.mean()
ax[2].bar(range(5), frac.values * 100, color=INK, width=0.7)
ax[2].set_xticks(range(5), frac.index)
ax[2].set(title="Genes at least doubled", xlabel="introns", ylabel="% of class")
fig.suptitle("Response by number of introns")
fig.tight_layout()
save(fig, "fig12_introns")
stat = d.groupby("cls", observed=True).agg(n=("short_lfc", "size"), short=("short_lfc", "median"),
                                            long=("long_lfc", "median"))
stat["frac_doubled"] = frac
stat.to_csv(RES / "intron_classes.tsv", sep="\t")
no_hsp = d[~d.index.str.match(r"^(HSP|DNAJ)")]
rho = {c: stats.spearmanr(no_hsp.exons, no_hsp[c]).statistic for c in ("short_lfc", "long_lfc")}
print(stat, "\nSpearman without HSP/DNAJ genes:", rho)
pd.Series(rho).to_csv(RES / "intron_spearman.tsv", sep="\t", header=False)

# ---------------- Figure 13: graded or on/off induction? ----------------
sr = sc.read_h5ad(RES / "short.h5ad")
tot = np.asarray(sr.X.sum(1)).ravel()
depth = int(np.quantile(tot, 0.10))
x = sr[tot >= depth].copy()
sc.pp.downsample_counts(x, counts_per_cell=depth, random_state=0)
x = x[x.obs.time == "HS60"]
M = x.X.tocsc()
mean = np.asarray(M.mean(0)).ravel()
frac_pos = np.asarray((M > 0).mean(0)).ravel()
use = mean > 0.05
genes = x.var_names[use]
n = pd.DataFrame({"mean": mean[use], "frac": frac_pos[use]}, index=genes)
n["poisson"] = 1 - np.exp(-n["mean"])
n["gap"] = n.poisson - n.frac  # positive: more silent cells than random sampling predicts
ind = n.index.isin(tab.index[tab.short_lfc >= 2])
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(n["mean"], n.frac, s=3, color=GREY, rasterized=True, label="all genes")
ax.scatter(n["mean"][ind], n.frac[ind], s=16, color=COL["HS60"], label="induced at least 4-fold")
g = np.logspace(np.log10(0.05), 2, 200)
ax.plot(g, 1 - np.exp(-g), color=INK, ls="--", lw=1, label="Poisson expectation")
for name in n[ind].gap.nlargest(8).index:
    ax.annotate(name, (n["mean"][name], n.frac[name]), fontsize=7)
ax.set(xscale="log", xlabel="mean UMIs per cell (depth-matched)", ylabel="share of cells with ≥1 UMI",
       title="60 min: genes below the curve are silent in more cells than expected")
ax.legend(loc="lower right")
save(fig, "fig13_onoff")
n[ind].sort_values("gap", ascending=False).to_csv(RES / "onoff_induced.tsv", sep="\t")
print(n[ind].sort_values("gap", ascending=False).head(12).round(2))

# ---------------- Sensitivity: does the cell filter change the answer? ----------------
from scipy import io

feat = pd.read_csv(DATA / "Short_read_HS00_features.tsv", sep="\t", header=None)[1]
raw = {}
for t in TIMES:
    s = np.asarray(io.mmread(DATA / f"Short_read_{t}_counts.mtx").tocsr().sum(axis=1)).ravel()
    s = pd.Series(s / s.sum() * 1e6, index=feat.values)
    raw[t] = s.groupby(level=0).sum()
all_lfc = np.log2((raw["HS60"] + 1) / (raw["HS00"] + 1))
common = tab.index.intersection(all_lfc.index)
r = float(np.corrcoef(tab.short_lfc[common], all_lfc[common])[0, 1])
print("fold changes, filtered vs all cells: r =", r)
for gene in ["HSPA1A", "DNAJB1", "HSPA6", "PNLDC1"]:
    print(gene, round(float(tab.short_lfc[gene]), 2), round(float(all_lfc[gene]), 2))
(RES / "filter_sensitivity.txt").write_text(f"pearson_r_filtered_vs_all_cells\t{r}\n")

# Control: is the silent-cell excess larger than for non-induced genes of similar mean?
bins = pd.qcut(n["mean"], 20, labels=False)
background = n[~ind].gap.groupby(bins[~ind]).quantile(0.90)
n["bg90"] = bins.map(background)
hit = n[ind & (n.gap > n.bg90)]
res = pd.Series({"induced": int(ind.sum()), "induced_above_bg90": len(hit)})
res.to_csv(RES / "onoff_vs_background.tsv", sep="\t", header=False)
print(res.to_string(), "\n", n.loc[["HSPA6", "OSBPL6", "SESN3"], ["gap", "bg90"]])
