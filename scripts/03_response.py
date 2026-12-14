"""The heat-shock response: size, agreement between platforms, and cell-to-cell variation."""
import numpy as np
import pandas as pd
import scanpy as sc
from adjustText import adjust_text
from scipy import stats

from common import *

sr = sc.read_h5ad(RES / "short.h5ad")
lr = sc.read_h5ad(RES / "long_gene_requant.h5ad")
cells = pd.read_csv(RES / "short_cells.tsv", sep="\t", index_col=0)
shared = sr.obs_names.intersection(lr.obs_names)
genes = sr.var_names.intersection(lr.var_names)
print("matched cells", len(shared), "shared genes", len(genes))


def pseudobulk(a):
    return pd.DataFrame({t: pooled_cpm(a[a.obs.time == t]) for t in TIMES}, index=a.var_names)


def lfc(pb):
    return np.log2((pb.HS60 + 1) / (pb.HS00 + 1))


# ---------------- Figure 4: do the two platforms agree on the same cells? ----------------
S, L = sr[shared, genes], lr[shared, genes]
us, ul = np.asarray(S.X.sum(1)).ravel(), np.asarray(L.X.sum(1)).ravel()
ps, pl = pooled_cpm(S), pooled_cpm(L)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for t in TIMES:
    m = (S.obs.time == t).values
    ax[0].scatter(us[m], ul[m], s=2, color=COL[t], alpha=0.4, rasterized=True, label=LABEL[t])
ax[0].set(xscale="log", yscale="log", xlabel="short-read UMIs per cell",
          ylabel="long-read UMIs per cell",
          title=f"Same cells (Spearman {stats.spearmanr(us, ul)[0]:.2f})")
ax[0].legend(markerscale=4)
use = (ps > 1) | (pl > 1)
ax[1].scatter(ps[use] + 1, pl[use] + 1, s=2, color=INK, alpha=0.35, rasterized=True)
ax[1].set(xscale="log", yscale="log", xlabel="short-read CPM + 1", ylabel="long-read CPM + 1",
          title=f"Gene averages (Spearman {stats.spearmanr(ps[use], pl[use])[0]:.2f})")
fig.tight_layout()
save(fig, "fig04_platforms")

# ---------------- Figure 5: pseudobulk change ----------------
pbs, pbl = pseudobulk(S), pseudobulk(L)
tab = pd.DataFrame({"short_cpm0": pbs.HS00, "short_cpm60": pbs.HS60, "short_lfc": lfc(pbs),
                    "long_cpm0": pbl.HS00, "long_cpm60": pbl.HS60, "long_lfc": lfc(pbl)})
tab = tab[(tab[["short_cpm0", "short_cpm60"]].max(axis=1) > 10)]
tab.sort_values("short_lfc", ascending=False).to_csv(RES / "pseudobulk_changes.tsv", sep="\t")
tech = tab.index.str.match(r"^(MT-|RP[SL])")
x = np.log10((tab.short_cpm0 + tab.short_cpm60) / 2)
hsr = tab.index.isin(HSR_GENES)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(x, tab.short_lfc, s=3, color=GREY, rasterized=True)
ax.scatter(x[hsr], tab.short_lfc[hsr], s=18, color=COL["HS60"], label="heat-shock protein genes")
ax.axhline(0, color=INK, lw=0.8)
nt = tab[~tech]
named = list(nt.short_lfc.nlargest(12).index) + list(nt.short_lfc.nsmallest(10).index)
adjust_text([ax.text(x[g], tab.short_lfc[g], g, fontsize=7) for g in named], ax=ax,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
ax.set(xlabel="log10 mean CPM", ylabel="log2 fold change (60 / 0 min)",
       title="Short-read pseudobulk change after 60 min heat (one library per time)")
ax.legend()
save(fig, "fig05_ma")

# ---------------- Figure 6: fold-change concordance ----------------
both = tab[(tab[["long_cpm0", "long_cpm60"]].max(axis=1) > 10)]
r = stats.pearsonr(both.short_lfc, both.long_lfc)[0]
h = both.index.isin(HSR_GENES)
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(both.short_lfc, both.long_lfc, s=3, color=GREY, rasterized=True)
ax.scatter(both.short_lfc[h], both.long_lfc[h], s=18, color=COL["HS60"], label="heat-shock genes")
lim = [both[["short_lfc", "long_lfc"]].min().min(), both[["short_lfc", "long_lfc"]].max().max()]
ax.plot(lim, lim, color=INK, lw=0.8, ls="--")
ax.set(xlabel="short-read log2 FC", ylabel="long-read log2 FC",
       title=f"Heat response in both platforms (Pearson r = {r:.2f}, n = {len(both)})")
ax.legend()
save(fig, "fig06_concordance")

# ---------------- Figure 7: per-cell response on both platforms ----------------
hsr_genes = [g for g in HSR_GENES if g in genes and g in tab.index]


def score(a):
    n = log_norm(a, float(np.median(np.asarray(a.X.sum(1)).ravel())))
    sc.tl.score_genes(n, hsr_genes, score_name="s", random_state=0)
    return n.obs.s


sS, sL = score(S), score(L)
res = {}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for axis, s, name in ((ax[0], sS, "short read"), (ax[1], sL, "long read")):
    thr = np.quantile(s[S.obs.time == "HS00"], 0.95)
    for t in TIMES:
        axis.hist(s[S.obs.time == t], bins=60, density=True, alpha=0.65, color=COL[t], label=LABEL[t])
    axis.axvline(thr, color=INK, ls="--", lw=0.9)
    below = float((s[S.obs.time == "HS60"] <= thr).mean())
    u = stats.mannwhitneyu(s[S.obs.time == "HS60"], s[S.obs.time == "HS00"]).statistic
    auc = u / (S.obs.time == "HS60").sum() / (S.obs.time == "HS00").sum()
    res[name] = dict(auc=auc, frac_heated_below_ctrl95=below)
    axis.set(title=f"{name}: AUC {auc:.3f}, {below:.1%} of heated cells\ninside control range",
             xlabel="heat-shock score", ylabel="density")
ax[0].legend()
ax[2].scatter(sS, sL, s=2, c=S.obs.time.map(COL).values, alpha=0.4, rasterized=True)
within = {t: stats.spearmanr(sS[S.obs.time == t], sL[S.obs.time == t])[0] for t in TIMES}
ax[2].set(xlabel="short-read score", ylabel="long-read score",
          title=f"Per cell, within time\nSpearman {within['HS00']:.2f} / {within['HS60']:.2f}")
fig.tight_layout()
save(fig, "fig07_percell")
pd.DataFrame(res).T.to_csv(RES / "percell_response.tsv", sep="\t")
print(res, within)

# ---------------- Figure 8: does cell state explain who responds more? ----------------
meta = cells.loc[shared]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
order = ["G1", "S", "G2M"]
for j, t in enumerate(TIMES):
    vals = [sS[(meta.time == t) & (meta.phase == p)] for p in order]
    p = ax[0].boxplot(vals, positions=np.arange(3) + j * 0.36, widths=0.32, showfliers=False,
                      patch_artist=True, medianprops=dict(color="black"))
    for b in p["boxes"]:
        b.set_facecolor(COL[t])
ax[0].set_xticks(np.arange(3) + 0.18, order)
ax[0].set(title="Score by cell-cycle phase", ylabel="heat-shock score")
rows = []
for j, (m, title) in enumerate([("total_counts", "UMIs per cell"), ("pct_counts_mt", "mitochondrial %")]):
    for t in TIMES:
        k = meta.time == t
        q = pd.qcut(meta.loc[k, m], 10, labels=False)
        ax[j + 1].plot(range(1, 11), sS[k].groupby(q).mean(), "o-", color=COL[t], label=LABEL[t])
        rows.append(dict(time=t, variable=m, spearman=stats.spearmanr(meta.loc[k, m], sS[k])[0]))
    ax[j + 1].set(title=f"Score by decile of {title}", xlabel="decile", ylabel="heat-shock score")
ax[1].legend()
fig.tight_layout()
save(fig, "fig08_covariates")
cov = pd.DataFrame(rows)
for t in TIMES:
    k = meta.time == t
    H = stats.kruskal(*[sS[k & (meta.phase == p)] for p in order])
    cov = pd.concat([cov, pd.DataFrame([dict(time=t, variable="phase_eta2",
                                             spearman=(H.statistic - 2) / (k.sum() - 3))])])
cov.to_csv(RES / "covariates.tsv", sep="\t", index=False)
print(cov)

# ---------------- Figure 9: variability, at matched sequencing depth ----------------
depth = int(np.quantile(np.asarray(sr.X.sum(1)).ravel(), 0.10))
d = sr[np.asarray(sr.X.sum(1)).ravel() >= depth].copy()
sc.pp.downsample_counts(d, counts_per_cell=depth, random_state=0)
noise = {}
for t in TIMES:
    X = d[d.obs.time == t].X
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean**2
    noise[t] = pd.DataFrame({"mean": mean, "cv2": var / np.maximum(mean, 1e-9) ** 2,
                             "frac": np.asarray((X > 0).mean(0)).ravel()}, index=d.var_names)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
nz = []
for axis, t in zip(ax, TIMES):
    n = noise[t][noise[t]["mean"] > 0.05].copy()
    # excess noise = distance above the running median CV2 at the same mean
    o = n.sort_values("mean")
    base = np.log10(o.cv2).rolling(301, center=True, min_periods=50).median()
    n["excess"] = np.log10(n.cv2) - base.reindex(n.index)
    nz.append(n["excess"].rename(t))
    k = n.index.isin(HSR_GENES)
    axis.scatter(n["mean"], n.cv2, s=3, color=GREY, rasterized=True)
    axis.scatter(n["mean"][k], n.cv2[k], s=18, color=COL[t])
    for g in n[k].excess.nlargest(5).index:
        axis.annotate(g, (n["mean"][g], n.cv2[g]), fontsize=7)
    axis.set(xscale="log", yscale="log", xlabel="mean UMIs per cell", ylabel="CV²",
             title=f"{LABEL[t]} (heat-shock genes coloured)")
fig.suptitle(f"Cell-to-cell variability, every cell downsampled to {depth} UMIs")
fig.tight_layout()
save(fig, "fig09_noise")
ex = pd.concat(nz, axis=1)
v = ex.loc[ex.index.isin(HSR_GENES)].join(noise["HS00"].frac.rename("frac0")).join(
    noise["HS60"].frac.rename("frac60"))
v.to_csv(RES / "noise_hsr.tsv", sep="\t")
print(v.round(2).to_string())

# ---------------- Figure 10: are heat-shock genes co-regulated within single cells? ----------------
top = [g for g in tab.loc[tab.index.isin(HSR_GENES)].short_lfc.nlargest(14).index]
M0 = d[d.obs.time == "HS00", top].X.toarray()
M1 = d[d.obs.time == "HS60", top].X.toarray()
# Control: thin each gene at 60 min down to its 0 min mean, because higher counts alone raise r
keep_p = np.minimum(1, M0.mean(0) / np.maximum(M1.mean(0), 1e-9))
thinned = np.random.default_rng(0).binomial(M1.astype(int), keep_p)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
mean_r = {}
off = ~np.eye(len(top), dtype=bool)
for axis, M, name in ((ax[0], M0, "0 min"), (ax[1], M1, "60 min"), (ax[2], thinned, "60 min, thinned to 0 min counts")):
    C = pd.DataFrame(np.log1p(M), columns=top).corr(method="spearman")
    mean_r[name] = float(C.values[off].mean())
    im = axis.imshow(C.where(off), vmin=-0.3, vmax=0.3, cmap="RdBu_r")
    axis.set_xticks(range(len(top)), top, rotation=90, fontsize=7)
    axis.set_yticks(range(len(top)), top, fontsize=7)
    axis.set_title(f"{name}: mean r = {mean_r[name]:.3f}")
fig.suptitle("The rise in heat-shock gene co-expression disappears when count levels are matched")
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman r across cells")
save(fig, "fig10_coexpression")
pd.Series(mean_r).to_csv(RES / "coexpression.tsv", sep="\t", header=False)
sS.to_frame("short").join(sL.rename("long")).to_csv(RES / "percell_scores.tsv", sep="\t")
