"""Who are the heated cells that responded weakly?"""
import numpy as np
import pandas as pd
import scanpy as sc

from common import *

sr = sc.read_h5ad(RES / "short.h5ad")
lr = sc.read_h5ad(RES / "long_gene_requant.h5ad")
cells = pd.read_csv(RES / "short_cells.tsv", sep="\t", index_col=0)
sc_ = pd.read_csv(RES / "percell_scores.tsv", sep="\t", index_col=0)
tab = pd.read_csv(RES / "pseudobulk_changes.tsv", sep="\t", index_col=0)
ids = sc_.index
t = cells.loc[ids, "time"]
thr = sc_.short[t == "HS00"].quantile(0.95)
group = pd.Series("0 min", index=ids)
group[t == "HS60"] = "60 min responder"
group[(t == "HS60") & (sc_.short <= thr)] = "60 min weak responder"
order = ["0 min", "60 min weak responder", "60 min responder"]
colors = [COL["HS00"], "#eda100", COL["HS60"]]

# Threshold chosen on the short read; the long read is used to check it
meta = cells.loc[ids]
summ = pd.DataFrame({
    "cells": group.value_counts(),
    "median_umi": meta.total_counts.groupby(group).median(),
    "median_mito_pct": meta.pct_counts_mt.groupby(group).median(),
    "frac_G1": (meta.phase == "G1").groupby(group).mean(),
    "frac_S": (meta.phase == "S").groupby(group).mean(),
    "median_score_short": sc_.short.groupby(group).median(),
    "median_score_long": sc_.long.groupby(group).median(),
}).loc[order]
summ.to_csv(RES / "nonresponders.tsv", sep="\t")
print(summ.T.to_string())

genes = ["HSPA1A", "HSPA1B", "DNAJB1", "HSPA6", "PNLDC1", "BAG3", "HSPH1", "HSF1", "FOSL1", "MIR17HG"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for axis, a, name in ((ax[0], sr, "short read"), (ax[1], lr, "long read")):
    b = a[ids]
    n = np.asarray(b.X.sum(1)).ravel()
    for j, (g, c) in enumerate(zip(order, colors)):
        m = (group == g).values
        cpm = [b[m, x].X.sum() / n[m].sum() * 1e6 for x in genes]
        axis.bar(np.arange(len(genes)) + (j - 1) * 0.27, cpm, width=0.25, color=c, label=g)
    axis.set_xticks(range(len(genes)), genes, rotation=60, ha="right", fontsize=8)
    axis.set(yscale="log", title=name)
ax[0].set_ylabel("pooled CPM")
ax[0].legend(fontsize=8)
fig.suptitle("Heated cells that stay inside the 0 min score range (group defined on short read)")
fig.tight_layout()
save(fig, "fig14_nonresponders")

# Genes that separate weak responders from responders (descriptive)
n = np.asarray(sr[ids].X.sum(1)).ravel()
cpm = {g: np.asarray(sr[ids][(group == g).values].X.sum(0)).ravel() / n[(group == g).values].sum() * 1e6
       for g in order}
m = pd.DataFrame(cpm, index=sr.var_names)
m = m[m.max(axis=1) > 20]
m["non_vs_resp"] = np.log2((m[order[1]] + 1) / (m[order[2]] + 1))
m["non_vs_0"] = np.log2((m[order[1]] + 1) / (m[order[0]] + 1))
m.sort_values("non_vs_resp").to_csv(RES / "nonresponder_genes.tsv", sep="\t")
odd = m[(m.non_vs_resp.abs() > 0.8) & (m.non_vs_0.abs() > 0.8)]
print("genes differing from BOTH groups:", len(odd))
print(odd.sort_values("non_vs_0", key=np.abs, ascending=False).head(25).round(2).to_string())
r = tab.index[tab.short_lfc.abs() > 1]
print("n |lfc|>1:", len(r), "short-long pearson:", np.corrcoef(tab.short_lfc[r], tab.long_lfc[r])[0, 1])

