"""Compare no correction, Harmony, Seurat CCA and Seurat RPCA with identical neighbour and UMAP settings.

usage, in this order:
  python scripts/19_compare_integration.py export
  Rscript scripts/18_seurat_integration.R        (needs Seurat in .Rlib)
  python scripts/19_compare_integration.py
"""
import sys

import harmonypy
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

from common import *

D = RES / "seurat"

if sys.argv[1:] == ["export"]:
    from scipy import io, sparse
    D.mkdir(exist_ok=True)
    a = sc.read_h5ad(RES / "short.h5ad")
    sc.pp.filter_genes(a, min_cells=10)
    io.mmwrite(str(D / "counts.mtx"), sparse.csc_matrix(a.X.T).astype(np.int32), field="integer")
    pd.Series(a.var_names).to_csv(D / "genes.txt", index=False, header=False)
    c = pd.read_csv(RES / "short_cells.tsv", sep="\t", index_col=0).reindex(a.obs_names)
    score = pd.read_csv(RES / "percell_scores.tsv", sep="\t", index_col=0).short.reindex(a.obs_names)
    pd.DataFrame({"cell": a.obs_names, "time": c.time.values, "phase": c.phase.values,
                  "hs_score": score.values}).to_csv(D / "cells.tsv", sep="\t", index=False)
    sys.exit()
cells = pd.read_csv(D / "cells.tsv", sep="\t", index_col=0)
read = lambda n: pd.read_csv(D / f"{n}.tsv", sep="\t", index_col=0).loc[cells.index].values
pca = read("pca")
ho = harmonypy.run_harmony(pca, cells, "time", random_state=0)
Z = np.asarray(ho.Z_corr)
methods = {"No correction": pca, "Harmony": Z if Z.shape[0] == len(cells) else Z.T,
           "Seurat CCA": read("cca"), "Seurat RPCA": read("rpca")}

heated = (cells.time == "HS60").values
thr = cells.hs_score[~heated].quantile(0.95)
strong = heated & (cells.hs_score > thr).values
g2m = (cells.phase == "G2M").values
rows, umaps = [], {}
for name, X in methods.items():
    nn = NearestNeighbors(n_neighbors=31).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    other = (heated[nn] != heated[:, None]).mean(1)
    expected = 1 - heated.mean() ** 2 - (1 - heated.mean()) ** 2
    rows.append({"method": name, "mixing": other.mean() / expected,
                 "responders_among_controls_pct": 100 * ((~heated[nn]).mean(1)[strong] > 0.5).mean(),
                 "g2m_neighbour_agreement": (g2m[nn] == g2m[:, None]).mean()})
    b = sc.AnnData(np.zeros((len(cells), 1), np.float32), obsm={"X_emb": X.astype(np.float32)})
    sc.pp.neighbors(b, use_rep="X_emb")
    sc.tl.umap(b, random_state=0)
    umaps[name] = b.obsm["X_umap"]
out = pd.DataFrame(rows).set_index("method")
out.to_csv(RES / "integration_comparison.tsv", sep="\t")
print(out.round(3).to_string())

COL_T = {"HS00": "#2a78d6", "HS60": "#e34948"}
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#cfe0f5", "#2a78d6", "#0b2a52"])
fig, ax = plt.subplots(2, 4, figsize=(7.09, 4.0), layout="constrained")
order = np.random.default_rng(0).permutation(len(cells))
for j, (name, xy) in enumerate(umaps.items()):
    ax[0, j].scatter(*xy[order].T, s=0.3, c=cells.time.map(COL_T).values[order], linewidths=0, rasterized=True)
    im = ax[1, j].scatter(*xy[order].T, s=0.3, c=cells.hs_score.values[order], cmap=cmap, linewidths=0, rasterized=True,
                          vmin=0, vmax=cells.hs_score.quantile(0.99))
    ax[0, j].set_title(f"{name}\nmixing {out.mixing[name]:.2f}", fontsize=7)
    for a in ax[:, j]:
        a.set_xticks([]); a.set_yticks([])
        a.spines[["left", "bottom"]].set_visible(False)
ax[0, 0].set_ylabel("time point", fontsize=7)
ax[1, 0].set_ylabel("heat-shock score", fontsize=7)
for t, n in (("HS00", "0 min"), ("HS60", "60 min")):
    ax[0, 0].scatter([], [], s=8, color=COL_T[t], label=n)
ax[0, 0].legend(fontsize=6, loc="lower left", handletextpad=0.1)
cb = fig.colorbar(im, ax=ax[1], shrink=0.8, pad=0.01)
cb.ax.tick_params(labelsize=5); cb.outline.set_visible(False)
fig.savefig(ROOT / "data" / "exploratory" / "integration_methods.pdf", dpi=300, facecolor="white")
print("saved integration_methods.pdf")
