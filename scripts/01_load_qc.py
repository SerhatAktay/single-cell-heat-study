"""Load the four datasets, run QC and doublet removal, save h5ad files."""
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io, sparse

from common import *


def load_short(t):
    X = io.mmread(DATA / f"Short_read_{t}_counts.mtx").T.tocsr().astype(np.float32)
    feat = pd.read_csv(DATA / f"Short_read_{t}_features.tsv", sep="\t", header=None)
    bc = pd.read_csv(DATA / f"Short_read_{t}_barcodes.tsv", header=None)[0]
    bc = bc.str.replace("-1", "", regex=False)
    a = ad.AnnData(X, obs=pd.DataFrame(index=bc.values), var=pd.DataFrame(index=feat[1].values))
    a.var["gene_id"] = feat[0].values
    a.var_names_make_unique()
    return a


def load_long(t, level):
    """wf-single-cell style matrix: features in rows, barcodes in columns."""
    path = DATA / f"ONT_{t}_{level}_expression.tsv"
    names, blocks = [], []
    for chunk in pd.read_csv(path, sep="\t", index_col=0, chunksize=5000):
        names += list(chunk.index)
        blocks.append(sparse.csr_matrix(chunk.values.astype(np.float32)))
        cells = chunk.columns.str.replace("-1", "", regex=False)
    return ad.AnnData(sparse.vstack(blocks).T.tocsr(),
                      obs=pd.DataFrame(index=cells.values), var=pd.DataFrame(index=names))


def qc_metrics(a):
    a.var["mt"] = a.var_names.str.startswith("MT-")
    a.var["ribo"] = a.var_names.str.match(r"^RP[SL]")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt", "ribo"], percent_top=None, log1p=True, inplace=True)


def outlier(x, nmads, side="both"):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    lo, hi = x < med - nmads * mad, x > med + nmads * mad
    return {"both": lo | hi, "high": hi}[side]


short, lg, lt, rows = {}, {}, {}, []
for t in TIMES:
    a = load_short(t)
    qc_metrics(a)
    # MAD-based thresholds per library (Heumos et al. 2023 best practices)
    bad = (outlier(a.obs.log1p_total_counts, 5) | outlier(a.obs.log1p_n_genes_by_counts, 5)
           | outlier(a.obs.pct_counts_mt, 5, "high") | (a.obs.pct_counts_mt > 25))
    a.obs["pass_qc"] = ~bad
    kept = a[~bad].copy()
    sc.pp.scrublet(kept, expected_doublet_rate=kept.n_obs / 1000 * 0.008, random_state=0)
    a.obs["doublet"] = False
    a.obs.loc[kept.obs_names, "doublet"] = kept.obs.predicted_doublet.astype(bool).values
    a.obs["doublet_score"] = kept.obs.doublet_score.reindex(a.obs_names)
    a.obs["keep"] = a.obs.pass_qc & ~a.obs.doublet
    a.obs["time"] = t
    short[t] = a

    g, x = load_long(t, "gene"), load_long(t, "transcript")
    qc_metrics(g)
    for obj in (g, x):
        obj.obs["time"] = t
    lg[t], lt[t] = g, x
    keep = a.obs_names[a.obs.keep]
    shared = keep.intersection(g.obs_names).intersection(x.obs_names)
    rows.append(dict(time=t, short_cells=a.n_obs, fail_qc=int(bad.sum()),
                     doublets=int(a.obs.doublet.sum()), short_kept=len(keep),
                     long_cells=g.n_obs, long_in_short=int(g.obs_names.isin(a.obs_names).sum()),
                     matched_kept=len(shared),
                     median_umi_short=float(np.median(a.obs.total_counts[a.obs.keep])),
                     median_genes_short=float(np.median(a.obs.n_genes_by_counts[a.obs.keep])),
                     median_umi_long=float(np.median(g[shared].obs.total_counts)),
                     median_genes_long=float(np.median(g[shared].obs.n_genes_by_counts))))

summary = pd.DataFrame(rows)
summary.to_csv(RES / "qc_summary.tsv", sep="\t", index=False)
print(summary.T.to_string())

# Figure 1: QC distributions for all four datasets, before filtering
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (m, title, logy) in zip(axes, [("total_counts", "UMIs per cell", True),
                                       ("n_genes_by_counts", "Genes per cell", True),
                                       ("pct_counts_mt", "Mitochondrial UMIs (%)", False)]):
    vals = [d[t].obs[m].values for d in (short, lg) for t in TIMES]
    if logy:
        vals = [np.log10(v + 1) for v in vals]
    parts = ax.violinplot(vals, showmedians=True, showextrema=False)
    for body, t in zip(parts["bodies"], TIMES * 2):
        body.set_facecolor(COL[t]); body.set_alpha(0.75)
    parts["cmedians"].set_color("black")
    ax.set_xticks(range(1, 5), ["short\n0", "short\n60", "long\n0", "long\n60"])
    ax.set_title(title + (" (log10)" if logy else ""))
fig.suptitle("Quality metrics of the four datasets before filtering (blue 0 min, red 60 min)")
fig.tight_layout()
save(fig, "fig01_qc")

sr = ad.concat([short[t][short[t].obs.keep] for t in TIMES], join="inner",
               keys=TIMES, index_unique="_")
sr.var["gene_id"] = short["HS00"].var.gene_id
sr.write_h5ad(RES / "short.h5ad")
for name, d, join in (("long_gene", lg, "outer"), ("long_tx", lt, "outer")):
    parts = [d[t][d[t].obs_names.intersection(short[t].obs_names[short[t].obs.keep])] for t in TIMES]
    m = ad.concat(parts, join=join, keys=TIMES, index_unique="_", fill_value=0)
    m.write_h5ad(RES / f"{name}.h5ad")
    print(name, m.shape)
