"""Does heat change isoform use, and do all cells use the same isoform?"""
import numpy as np
import pandas as pd
from scipy import stats

from common import *

LIBS = ["HS00", "HS00b", "HS60"]
NAME = {"HS00": "0 min", "HS00b": "0 min, 2nd library", "HS60": "60 min"}
C = {"HS00": COL["HS00"], "HS00b": "#86b6ec", "HS60": COL["HS60"]}
HEAT_SPLICING = ["HSPH1", "HSF1", "HSF2", "HSPA8", "DNAJB1", "HSP90AA1", "BAG3"]


def outlier(df, cols, delta=0.1, agree=0.05):
    """For each library: is it >delta from both others (same side) while those two agree?"""
    out = {}
    for lib in LIBS:
        a, b = (cols[l] for l in LIBS if l != lib)
        d1, d2 = df[cols[lib]] - df[a], df[cols[lib]] - df[b]
        out[lib] = (d1.abs() > delta) & (d2.abs() > delta) & (np.sign(d1) == np.sign(d2)) & (
            (df[a] - df[b]).abs() < agree)
    return pd.DataFrame(out)


# ---------------- splice junctions ----------------
ev = pd.read_csv(RES / "iso_junctions.tsv", sep="\t")
ev = ev.dropna(subset=[f"psi_{l}" for l in LIBS]).copy()
ev["total"] = ev[[f"j_{l}" for l in LIBS]].sum(axis=1)
one = ev.sort_values("total", ascending=False).drop_duplicates("cluster")  # one junction per event
cols = {l: f"psi_{l}" for l in LIBS}
o = outlier(one, cols)
counts = pd.DataFrame({"splicing": o.sum()})
counts.attrs = {}

fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
for axis, (x, y) in zip(ax[:2], (("HS00", "HS00b"), ("HS00", "HS60"))):
    axis.scatter(one[cols[x]], one[cols[y]], s=3, color=GREY, rasterized=True)
    d = (one[cols[x]] - one[cols[y]]).abs()
    axis.set(xlabel=f"share of event, {NAME[x]}", ylabel=f"share, {NAME[y]}",
             title=f"{NAME[x]} vs {NAME[y]}\n{(d > 0.1).sum()} of {len(one)} differ by >0.1")
sel = one[o.HS60.values]
ax[1].scatter(sel.psi_HS00, sel.psi_HS60, s=10, color=COL["HS60"])
ax[2].bar(range(3), o.sum()[LIBS], color=[C[l] for l in LIBS], width=0.65)
ax[2].set_xticks(range(3), [NAME[l].replace(", ", ",\n") for l in LIBS])
ax[2].set(title="Events where one library\nis the odd one out", ylabel="events")
fig.suptitle("Splice-site and exon choice, long reads (red: changed only at 60 min)")
fig.tight_layout()
save(fig, "fig19_splicing_global")

# ---------------- examples ----------------
sel = one[o.HS60.values].assign(d=lambda t: t.psi_HS60 - (t.psi_HS00 + t.psi_HS00b) / 2)
sel.sort_values("d", key=np.abs, ascending=False).to_csv(RES / "splicing_heat_events.tsv", sep="\t", index=False)
top = sel.sort_values("d", key=np.abs, ascending=False).drop_duplicates("gene").head(8)
prior = ev[ev.gene.isin(HEAT_SPLICING)].assign(d=lambda t: t.psi_HS60 - (t.psi_HS00 + t.psi_HS00b) / 2)
prior.to_csv(RES / "splicing_known_genes.tsv", sep="\t", index=False)
prior_top = prior[prior.total >= 300].sort_values("d", key=np.abs, ascending=False).drop_duplicates("gene")
prior_top = prior_top.set_index("gene").reindex([g for g in HEAT_SPLICING if g in set(prior_top.gene)]).reset_index()
rows = [("changed only at 60 min", top), ("known heat-shock splicing genes (largest change)", prior_top.head(8))]
fig, axes = plt.subplots(2, 8, figsize=(16, 6), sharey=True)
for r, (title, t) in enumerate(rows):
    for j in range(8):
        axis = axes[r, j]
        if j >= len(t):
            axis.axis("off")
            continue
        e = t.iloc[j]
        axis.bar(range(3), [e[cols[l]] for l in LIBS], color=[C[l] for l in LIBS], width=0.7)
        axis.set_xticks(range(3), ["0", "0b", "60"])
        axis.set_title(f"{e.gene}\n{int(e.s)}-{int(e.e)}", fontsize=8)
        axis.set_ylim(0, 1)
    axes[r, 0].set_ylabel(f"share of event\n{title}", fontsize=8)
fig.suptitle("Share of molecules using the junction (0b = second 0 min library)")
fig.tight_layout()
save(fig, "fig20_splicing_examples")

# ---------------- do all cells use the same isoform? ----------------
cj = pd.read_parquet(RES / "iso_cell_junctions.parquet")
two = ev.sort_values("total", ascending=False).groupby("cluster").head(2)
two = two[(two.groupby("cluster").s.transform("size") == 2)
          & ((two.groupby("cluster").s.transform("nunique") == 1)
             | (two.groupby("cluster").e.transform("nunique") == 1))]
key = {}
for cl, x in two.groupby("cluster"):
    key[(cl, x.s.iloc[0], x.e.iloc[0])] = True
    key[(cl, x.s.iloc[1], x.e.iloc[1])] = False
cj["cluster"] = cj.cluster.astype(str)
cj = cj.merge(pd.DataFrame([(*k, v) for k, v in key.items()], columns=["cluster", "s", "e", "first"]),
              on=["cluster", "s", "e"])
pc = cj.groupby(["lib", "cluster", "cell"], observed=True)["first"].agg(["sum", "size"]).reset_index()
pc = pc.rename(columns={"sum": "k", "size": "n"})
pc = pc[pc.n >= 5]
disp = []
for (lib, cl), x in pc.groupby(["lib", "cluster"], observed=True):
    p = x.k.sum() / x.n.sum()
    if len(x) < 200 or not 0.1 < p < 0.9:
        continue
    ratio = float(((x.k - x.n * p) ** 2 / (x.n * p * (1 - p))).mean())
    disp.append(dict(lib=str(lib), cluster=cl, cells=len(x), p=p, mean_n=x.n.mean(), ratio=ratio,
                     rho=(ratio - 1) / (x.n.mean() - 1)))
disp = pd.DataFrame(disp)
disp.to_csv(RES / "isoform_cell_dispersion.tsv", sep="\t", index=False)

fig, ax = plt.subplots(2, 4, figsize=(15, 6.8))
d0 = disp[disp.lib == "HS00"].set_index("cluster")
shared = d0.index.intersection(disp[disp.lib == "HS60"].cluster)
d6 = disp[disp.lib == "HS60"].set_index("cluster")
ax[0, 0].hist([disp[disp.lib == l].rho.clip(-0.05, 0.4) for l in LIBS], bins=np.linspace(-0.05, 0.4, 19),
              color=[C[l] for l in LIBS], label=[NAME[l] for l in LIBS])
ax[0, 0].set(title="Extra cell-to-cell spread (0 = one shared mix)", xlabel="overdispersion ρ", ylabel="events")
ax[0, 0].legend(fontsize=7)
ax[0, 1].scatter(d0.rho[shared], d6.rho[shared], s=10, color=INK)
lim = [-0.05, max(d0.rho[shared].max(), d6.rho[shared].max()) * 1.05]
ax[0, 1].plot(lim, lim, color=GREY, ls="--")
ax[0, 1].set(xlabel="ρ, 0 min", ylabel="ρ, 60 min", title=f"Per event (n = {len(shared)})")
ax[0, 2].axis("off")
ax[0, 3].axis("off")
examples = list(d0.rho.sort_values(ascending=False).head(2).index) + list(
    d0[d0.mean_n > 8].rho.abs().sort_values().head(2).index)
rng = np.random.default_rng(0)
for j, cl in enumerate(examples):
    axis = ax[1, j]
    x = pc[(pc.lib == "HS00") & (pc.cluster == cl)]
    p = x.k.sum() / x.n.sum()
    bins = np.linspace(0, 1, 12)
    axis.hist(x.k / x.n, bins=bins, color=COL["HS00"], alpha=0.8, label="cells")
    sim = rng.binomial(np.tile(x.n.astype(int).values, 50), p) / np.tile(x.n.values, 50)
    axis.step(bins[:-1], np.histogram(sim, bins)[0] / 50, where="post", color="black", lw=1,
              label="if every cell used the same mix")
    axis.set(title=f"{cl.split(':')[0]}: ρ = {d0.rho[cl]:.2f}, {len(x)} cells", xlabel="share of form A per cell")
ax[1, 0].set_ylabel("cells")
ax[1, 0].legend(fontsize=7)
fig.suptitle("Do all cells use the same isoform? (cells with ≥5 molecules of the event)")
fig.tight_layout()
save(fig, "fig21_per_cell_isoforms")

# ---------------- 3' ends ----------------
apa = pd.read_csv(RES / "iso_apa.tsv", sep="\t")
cols = {l: f"distal_{l}" for l in LIBS}
oa = outlier(apa, cols)
counts["polyA site"] = oa.sum()
shift = {f"{a} vs {b}": float((apa[cols[b]] - apa[cols[a]]).median()) for a, b in
         (("HS00", "HS00b"), ("HS00", "HS60"), ("HS00b", "HS60"))}
fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
for axis, other in ((ax[0], "HS00b"), (ax[1], "HS60")):
    axis.scatter(apa.distal_HS00, apa[cols[other]], s=4, color=GREY, rasterized=True)
    axis.set(xlabel="share using the most distal site, 0 min", ylabel=f"same, {NAME[other]}",
             title=f"median shift {shift[f'HS00 vs {other}']:+.3f}")
sel = apa[oa.HS60]
ax[1].scatter(sel.distal_HS00, sel.distal_HS60, s=12, color=COL["HS60"])
ax[2].bar(range(3), oa.sum()[LIBS], color=[C[l] for l in LIBS], width=0.65)
ax[2].set_xticks(range(3), [NAME[l].replace(", ", ",\n") for l in LIBS])
ax[2].set(title="Genes where one library\nis the odd one out", ylabel="genes")
fig.suptitle(f"PolyA-site choice (3' ends of long reads), {len(apa)} genes with two or more sites")
fig.tight_layout()
save(fig, "fig22_polya")
sel.assign(d=sel.distal_HS60 - sel.distal_HS00).sort_values("d").to_csv(RES / "polya_heat_genes.tsv",
                                                                        sep="\t", index=False)

# ---------------- intron retention ----------------
ir = pd.read_csv(RES / "iso_retention.tsv", sep="\t").dropna(subset=[f"ir_{l}" for l in LIBS])
cols = {l: f"ir_{l}" for l in LIBS}
oi = outlier(ir, cols)
counts["intron retention"] = oi.sum()
cls = pd.read_csv(RES / "nascent_vs_mrna.tsv", sep="\t", index_col=0).cls
g = ir.groupby("gene")[list(cols.values())].mean()
g["cls"] = cls.reindex(g.index)
order = ["transcription up,\nmRNA up", "transcription down,\nmRNA kept", "unchanged"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
ax[0].boxplot([ir[c] for c in cols.values()], showfliers=False, medianprops=dict(color="black"))
ax[0].set_xticks([1, 2, 3], [NAME[l].replace(", ", ",\n") for l in LIBS])
ax[0].set(ylabel="share of molecules retaining the intron", title=f"{len(ir)} introns")
ax[1].bar(range(3), oi.sum()[LIBS], color=[C[l] for l in LIBS], width=0.65)
ax[1].set_xticks(range(3), [NAME[l].replace(", ", ",\n") for l in LIBS])
ax[1].set(title="Introns where one library\nis the odd one out", ylabel="introns")
rows = []
for j, c in enumerate(order):
    x = g[g.cls == c]
    for i, l in enumerate(LIBS):
        ax[2].bar(j + (i - 1) * 0.27, x[cols[l]].mean(), width=0.25, color=C[l], label=NAME[l] if j == 0 else None)
    rows.append(dict(cls=c, genes=len(x), **{l: x[cols[l]].mean() for l in LIBS}))
ax[2].set_xticks(range(3), [f"{c}\nn={r['genes']}" for c, r in zip(order, rows)], fontsize=7)
ax[2].set(title="By transcription response", ylabel="mean retained share per gene")
ax[2].legend(fontsize=8)
fig.suptitle("Intron retention (reads running from an exon into the intron)")
fig.tight_layout()
save(fig, "fig23_intron_retention")
pd.DataFrame(rows).to_csv(RES / "retention_by_class.tsv", sep="\t", index=False)

counts["tested_note"] = ""
counts.drop(columns="tested_note").to_csv(RES / "isoform_outlier_counts.tsv", sep="\t")
pd.Series({"splicing_events": len(one), "apa_genes": len(apa), "introns": len(ir), **shift,
           **{f"median_ir_{l}": ir[cols[l]].median() for l in LIBS},
           **{f"median_rho_{l}": disp[disp.lib == l].rho.median() for l in LIBS},
           **{f"events_rho_over_0.1_{l}": int((disp[disp.lib == l].rho > 0.1).sum()) for l in LIBS},
           **{f"events_dispersion_{l}": int((disp.lib == l).sum()) for l in LIBS},
           }).to_csv(RES / "isoform_summary.tsv", sep="\t", header=False)
print(counts.drop(columns="tested_note"))
print((RES / "isoform_summary.tsv").read_text())
print(prior_top[["gene", "s", "e", "psi_HS00", "psi_HS00b", "psi_HS60"]].to_string())
print(top[["gene", "s", "e", "psi_HS00", "psi_HS00b", "psi_HS60", "total"]].to_string())

# ---------------- did reassigning reads to genes fix the long-read gene counts? ----------------
import scanpy as sc

short = sc.read_h5ad(RES / "short.h5ad")


def lfc(a):
    p = {}
    for t in TIMES:
        s = np.asarray(a.X[(a.obs.time == t).values].sum(0)).ravel()
        p[t] = s / s.sum() * 1e6
    return pd.DataFrame({"lfc": np.log2((p["HS60"] + 1) / (p["HS00"] + 1)),
                         "cpm": np.maximum(p["HS00"], p["HS60"])}, index=a.var_names)


s = lfc(short)
s = s[s.cpm > 10]
fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
fix = {}
for axis, f, title in ((ax[0], "long_gene", "pipeline gene tags"), (ax[1], "long_gene_requant", "reassigned from alignments")):
    long = lfc(sc.read_h5ad(RES / f"{f}.h5ad"))
    g = s.index.intersection(long.index[long.cpm > 10])
    r = np.corrcoef(s.lfc[g], long.lfc[g])[0, 1]
    off = int(((s.lfc[g] - long.lfc[g]).abs() > 1).sum())
    fix[f] = dict(genes=len(g), pearson=r, off_by_2fold=off)
    axis.scatter(s.lfc[g], long.lfc[g], s=3, color=GREY, rasterized=True)
    axis.plot([-6, 7], [-6, 7], color=INK, lw=0.8, ls="--")
    axis.set(xlabel="short read log2 FC", title=f"{title}\nr = {r:.2f}; {off} of {len(g)} genes off by >2-fold")
ax[0].set_ylabel("long read log2 FC")
fig.suptitle("Long-read gene counts before and after the fix")
fig.tight_layout()
save(fig, "fig24_gene_fix")
pd.DataFrame(fix).T.to_csv(RES / "gene_fix.tsv", sep="\t")
print(pd.DataFrame(fix).T)
