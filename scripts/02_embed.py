"""Normalise, score cell cycle, cluster, and test what batch integration does."""
import anndata as ad
import harmonypy
import numpy as np
import pandas as pd
import scanpy as sc

from common import *

S = ("MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 HELLS RFC2 RPA2 "
     "NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN "
     "DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8").split()
G2M = ("HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 SMC4 "
       "CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 CDC20 TTK CDC25C "
       "KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE "
       "CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA").split()

a = sc.read_h5ad(RES / "short.h5ad")
sc.pp.filter_genes(a, min_cells=10)
a.layers["counts"] = a.X.copy()
target = float(np.median(np.asarray(a.X.sum(1)).ravel()))
sc.pp.normalize_total(a, target_sum=target)
sc.pp.log1p(a)
a.raw = a
sc.tl.score_genes_cell_cycle(a, s_genes=[g for g in S if g in a.var_names],
                             g2m_genes=[g for g in G2M if g in a.var_names])
sc.tl.score_genes(a, [g for g in HSR_GENES if g in a.var_names], score_name="hsr", random_state=0)
sc.pp.highly_variable_genes(a, n_top_genes=2000, batch_key="time")


def embed(b, use_rep=None):
    if use_rep is None:
        sc.pp.scale(b, max_value=10)
        sc.tl.pca(b, n_comps=30)
        use_rep = "X_pca"
    sc.pp.neighbors(b, use_rep=use_rep)
    sc.tl.umap(b, random_state=0)
    sc.tl.leiden(b, resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
    return b


h = embed(a[:, a.var.highly_variable].copy())
ho = harmonypy.run_harmony(h.obsm["X_pca"], h.obs, "time", random_state=0)
Z = np.asarray(ho.Z_corr)
h.obsm["X_harmony"] = Z if Z.shape[0] == h.n_obs else Z.T
i = embed(h.copy(), "X_harmony")


def mixing(b, rep):
    """Mean fraction of a cell's 30 nearest neighbours that come from the other library."""
    from sklearn.neighbors import NearestNeighbors

    X = b.obsm[rep]
    idx = NearestNeighbors(n_neighbors=31).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    t = b.obs.time.values
    expected = 1 - (b.obs.time.value_counts(normalize=True) ** 2).sum()
    return float((t[idx] != t[:, None]).mean() / expected)


mix = {"uncorrected": mixing(h, "X_pca"), "harmony": mixing(i, "X_harmony")}
print("library mixing (1 = fully mixed):", mix)
pd.Series(mix).to_csv(RES / "mixing.tsv", sep="\t", header=False)


def scatter(ax, xy, c, title, **kw):
    o = np.random.default_rng(0).permutation(len(xy))
    s = ax.scatter(xy[o, 0], xy[o, 1], c=np.asarray(c)[o], s=2, linewidths=0, rasterized=True, **kw)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    return s


tc = a.obs.time.map(COL).values
pc = a.obs.phase.map({"G1": "#2a78d6", "S": "#1baf7a", "G2M": "#eda100"}).values
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
scatter(ax[0], h.obsm["X_umap"], tc, "Time (blue 0, red 60 min)")
scatter(ax[1], h.obsm["X_umap"], pc, "Cell-cycle phase (G1 blue, S green, G2M amber)")
fig.colorbar(scatter(ax[2], h.obsm["X_umap"], a.obs.hsr, "Heat-shock score", cmap="viridis"),
             ax=ax[2], shrink=0.7)
fig.suptitle("Short read, no batch correction")
fig.tight_layout()
save(fig, "fig02_umap")

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
scatter(ax[0], h.obsm["X_umap"], tc, f"Uncorrected (mixing {mix['uncorrected']:.2f})")
scatter(ax[1], i.obsm["X_umap"], tc, f"Harmony on library (mixing {mix['harmony']:.2f})")
fig.colorbar(scatter(ax[2], i.obsm["X_umap"], a.obs.hsr, "Harmony: heat-shock score", cmap="viridis"),
             ax=ax[2], shrink=0.7)
fig.suptitle("Library and heat are the same variable, so integration also removes biology")
fig.tight_layout()
save(fig, "fig03_integration")

a.obs["leiden"] = h.obs.leiden
a.obs["leiden_harmony"] = i.obs.leiden
a.obsm["X_umap"] = h.obsm["X_umap"]
a.obs.to_csv(RES / "short_cells.tsv", sep="\t")
comp = pd.crosstab(a.obs.leiden_harmony, a.obs.time)
comp.to_csv(RES / "cluster_composition_harmony.tsv", sep="\t")
phase = pd.crosstab(a.obs.time, a.obs.phase, normalize="index")
phase.to_csv(RES / "phase_fractions.tsv", sep="\t")
print(comp, phase, sep="\n")

# Cluster markers, used to see what the clusters are
sc.tl.rank_genes_groups(a, "leiden_harmony", method="wilcoxon")
pd.DataFrame(a.uns["rank_genes_groups"]["names"][:20]).to_csv(
    RES / "cluster_markers_harmony.tsv", sep="\t", index=False)
print(pd.DataFrame(a.uns["rank_genes_groups"]["names"][:8]).T.to_string())
