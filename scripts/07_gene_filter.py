"""Sensitivity to removing ribosomal/mitochondrial genes, and a 0 min check for the weak-responder state."""
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.metrics import adjusted_rand_score

from common import *

a = sc.read_h5ad(RES / "short.h5ad")
sc.pp.filter_genes(a, min_cells=10)
drop = a.var_names.str.match(r"^(MT-|RP[SL]\d|MRP[SL]|MALAT1$)")
tot = np.asarray(a.X.sum(1)).ravel()
share = {k: float((np.asarray(a.X[:, m].sum(1)).ravel() / tot).mean())
         for k, m in [("ribosomal", a.var_names.str.match(r"^RP[SL]\d")),
                      ("mitochondrial", a.var_names.str.startswith("MT-")),
                      ("MALAT1", a.var_names == "MALAT1")]}
print("mean share of UMIs:", share)


def run(x):
    x = x.copy()
    sc.pp.normalize_total(x, target_sum=float(np.median(np.asarray(x.X.sum(1)).ravel())))
    sc.pp.log1p(x)
    n = x.copy()
    sc.pp.highly_variable_genes(x, n_top_genes=2000, batch_key="time", subset=True)
    sc.pp.scale(x, max_value=10)
    sc.tl.pca(x, n_comps=30)
    sc.pp.neighbors(x)
    sc.tl.leiden(x, resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
    sc.tl.score_genes(n, [g for g in HSR_GENES if g in n.var_names], random_state=0)
    return x, n.obs.score


def lfc(x):
    p = {}
    for t in TIMES:
        s = np.asarray(x.X[(x.obs.time == t).values].sum(0)).ravel()
        p[t] = s / s.sum() * 1e6
    return pd.Series(np.log2((p["HS60"] + 1) / (p["HS00"] + 1)), index=x.var_names)


full, s_full = run(a)
filt, s_filt = run(a[:, ~drop])
common = a.var_names[~drop]
res = {
    "genes_removed": int(drop.sum()),
    "hvg_removed_genes": int(full.var_names.str.match(r"^(MT-|RP[SL]\d|MRP[SL]|MALAT1$)").sum()),
    "cluster_agreement_ARI": adjusted_rand_score(full.obs.leiden, filt.obs.leiden),
    "score_spearman": stats.spearmanr(s_full, s_filt)[0],
    "lfc_pearson": np.corrcoef(lfc(a)[common], lfc(a[:, ~drop])[common])[0, 1],
    "HSPA1A_lfc_full": lfc(a)["HSPA1A"], "HSPA1A_lfc_filtered": lfc(a[:, ~drop])["HSPA1A"],
}
res.update({f"share_{k}": v for k, v in share.items()})
pd.Series(res).to_csv(RES / "gene_filter_sensitivity.tsv", sep="\t", header=False)
print(pd.Series(res).round(3).to_string())

# Is the weak-responder marker state already present at 0 min?
sig = ["CD24", "FN1", "PRSS2", "DHRS2"]
n = a.copy()
sc.pp.normalize_total(n, target_sum=1e4)
sc.pp.log1p(n)
sc.tl.score_genes(n, sig, random_state=0)
scores = pd.read_csv(RES / "percell_scores.tsv", sep="\t", index_col=0)
time = n.obs.time.reindex(scores.index)
weak = (time == "HS60") & (scores.short <= scores.short[time == "HS00"].quantile(0.95))
v = n.obs.score.reindex(scores.index)
cut = v[time == "HS00"].quantile(0.95)
ph = pd.read_csv(RES / "short_cells.tsv", sep="\t", index_col=0).phase.reindex(scores.index)
out = {}
for t in TIMES:
    hi = (time == t) & (v > cut)
    out[f"{t}_frac_signature_high"] = hi.sum() / (time == t).sum()
    out[f"{t}_signature_high_frac_S"] = (ph[hi] == "S").mean()
    out[f"{t}_rest_frac_S"] = (ph[(time == t) & ~hi] == "S").mean()
out["weak_frac_signature_high"] = (v[weak] > cut).mean()
hi60, lo60 = (time == "HS60") & (v > cut), (time == "HS60") & (v <= cut)
out["HS60_frac_weak_if_signature_high"] = weak[hi60].mean()
out["HS60_frac_weak_if_signature_low"] = weak[lo60].mean()
pd.Series(out).to_csv(RES / "weak_state.tsv", sep="\t", header=False)
print(pd.Series(out).round(3).to_string())
