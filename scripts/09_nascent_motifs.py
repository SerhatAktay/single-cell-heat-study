"""Link single-cell mRNA changes to K562 PRO-seq, HSF1 binding and promoter motifs, all on CHM13v2.

PRO-seq: GSE89230 reprocessed with TrackTx (two replicates, 0 and 30 min heat). mRNA: 0 and 60 min.
HSF1: ChIP-seq summits and signal, 0 and 30 min. A gene is called transcriptionally up or down only if
all four replicate-against-replicate ratios agree on a twofold change.
"""
import gzip
import re

import MOODS.scan
import MOODS.tools
import numpy as np
import pandas as pd
import pyBigWig
import pysam
from pyjaspar import jaspardb
from scipy import stats

from common import *

LAB = REF / "lab"
PRO, CHIP = LAB / "proseq_tracktx_GSE89230", LAB / "chip_HSF1"
CHROMS = [f"chr{i}" for i in list(range(1, 23)) + ["X"]]
tab = pd.read_csv(RES / "pseudobulk_changes.tsv", sep="\t", index_col=0)

# ---------------- genes, transcript start sites ----------------
genes = pd.read_csv(PRO / "hs1.genes.tsv", sep="\t").drop_duplicates("gene_name").set_index("gene_name")
genes = genes[genes.index.isin(tab.index) & genes.chr.isin(CHROMS)]
tss = {}
for line in open(PRO / "hs1.gtf"):
    f = line.split("\t")
    if f[2] == "transcript":
        name = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
        tss.setdefault(name, set()).add(int(f[3]) - 1 if f[6] == "+" else int(f[4]) - 1)

# ---------------- PRO-seq: replicate gene-body signal ----------------
CONDS = {"HS0": "no_heat_shock_0", "HS30": "heat_shock_30"}
bw, scale = {}, {}
for t, c in CONDS.items():
    for s in ("pos", "neg"):
        bw[t, s] = pyBigWig.open(str(PRO / f"{c}_merged.3p.{s}.geneend.bw"))
    cpm = pyBigWig.open(str(PRO / f"{c}_merged.3p.pos.cpm.bw"))
    a, b = (h.stats("chr1", 0, h.chroms("chr1"), type="sum", exact=True)[0] for h in (cpm, bw[t, "pos"]))
    scale[t] = b / a  # gene-end normalisation relative to CPM
print("gene-end / CPM scale", scale)

m = pd.read_csv(PRO / "pol_gene_metrics_per_replicate.tsv", sep="\t")
m["tp"] = np.where(m.timepoint == 0, "HS0", "HS30")
m["body"] = m.body_cpm * m.tp.map(scale)
body = m.pivot_table(index="gene_name", columns=["tp", "replicate"], values="body")
body.columns = [f"{t}_rep{r}" for t, r in body.columns]
# Short heat shock genes that TrackTx reports as zero (15_short_genes.py)
short = pd.read_csv(PRO / "short_genes_per_replicate.tsv", sep="\t")
short["body"] = short.body_cpm * short.tp.map(scale)
for r in short.itertuples():
    body.loc[r.gene_name, f"{r.tp}_rep{r.replicate}"] = r.body
pause = m[m.tp == "HS0"].groupby("gene_name").pi_len_norm.mean()

PC = 0.1
active = body[body.index.isin(genes.index)].copy()
active = active[(active.filter(like="HS0_").mean(axis=1) >= 1) | (active.filter(like="HS30_").mean(axis=1) >= 1)]
pairs = pd.DataFrame({f"{a}{b}": np.log2((active[f"HS30_rep{b}"] + PC) / (active[f"HS0_rep{a}"] + PC))
                      for a in (1, 2) for b in (1, 2)})
active["nascent_lfc"] = np.log2((active.filter(like="HS30_").mean(axis=1) + PC)
                                / (active.filter(like="HS0_").mean(axis=1) + PC))
active["rep1_lfc"], active["rep2_lfc"] = pairs["11"], pairs["22"]
active["all_up"], active["all_down"] = (pairs >= 1).all(axis=1), (pairs <= -1).all(axis=1)
active["pause_index0"] = np.log2(pause.reindex(active.index) + 0.02)


def signal(t, chrom, strand, a, b):
    h = bw[t, "pos" if strand == "+" else "neg"]
    return abs(h.stats(chrom, max(a, 0), b, type="sum", exact=True)[0] or 0.0)


# strand check on a strongly induced minus-strand gene
h1 = genes.loc["HSPH1"]
assert signal("HS30", h1.chr, h1.strand, h1.start, h1.end) > signal("HS30", h1.chr, "+", h1.start, h1.end)

best = {}
for g in active.index:
    r = genes.loc[g]
    win = (lambda x: (x, x + 250)) if r.strand == "+" else (lambda x: (x - 249, x + 1))
    best[g] = max(sorted(tss.get(g, {r.tss})), key=lambda x: signal("HS0", r.chr, r.strand, *win(x)))
active["tss"] = pd.Series(best)
active["chrom"], active["strand"] = genes.chr.reindex(active.index), genes.strand.reindex(active.index)


# ---------------- HSF1 binding ----------------
def bound(cond):
    s = pd.read_csv(CHIP / f"K562_chm13v2_{cond}_HSF1_summits.bed", sep="\t", header=None, usecols=[0, 1],
                    names=["chrom", "pos"])
    out = []
    for g, r in active.iterrows():
        p = s.pos[s.chrom == r.chrom].values
        up, down = (1000, 500) if r.strand == "+" else (500, 1000)
        out.append(bool(((p >= r.tss - up) & (p < r.tss + down)).any()))
    return out


active["hsf1"], active["hsf1_nhs"] = bound("HS30"), bound("NHS")

d = active.join(tab[["short_lfc", "long_lfc", "short_cpm0"]], how="inner")
d = d[~d.index.str.match(r"^(MT-|RP[SL])")]
up = (d.short_lfc >= 1) & (d.long_lfc >= 0.58)
d["cls"] = "other"
d.loc[(d.short_lfc.abs() < 0.25) & (d.nascent_lfc.abs() < 0.5), "cls"] = "unchanged"
d.loc[d.all_down & (d.short_lfc.abs() < 0.5), "cls"] = "transcription down,\nmRNA kept"
d.loc[d.all_down & (d.short_lfc <= -0.5), "cls"] = "transcription down,\nmRNA down"
d.loc[up & (d.nascent_lfc < 0.5), "cls"] = "mRNA up,\ntranscription not up"
d.loc[up & d.all_up, "cls"] = "transcription up,\nmRNA up"
d.to_csv(RES / "nascent_vs_mrna.tsv", sep="\t")
order = ["transcription up,\nmRNA up", "mRNA up,\ntranscription not up", "transcription down,\nmRNA down",
         "transcription down,\nmRNA kept", "unchanged"]
print(len(d), "genes;", int(d.all_down.sum()), "down and", int(d.all_up.sum()), "up in all replicate pairs")
print(d.cls.value_counts())

# ---------------- HSF1 signal around the TSS ----------------
chip = {k: pyBigWig.open(str(CHIP / f"K562_chm13v2_{k}.bigWig")) for k in ("NHS_HSF1", "HS30_HSF1", "HS30_IgG")}


def around(h, r, half=2000, bins=80):
    v = h.stats(r.chrom, max(r.tss - half, 0), r.tss + half, nBins=bins, type="mean")
    v = np.nan_to_num(np.array(v, dtype=float))
    return v if r.strand == "+" else v[::-1]


meta = {k: np.array([around(h, r) for r in d.itertuples()]) for k, h in chip.items()}
np.savez_compressed(RES / "hsf1_around_tss.npz", genes=np.array(d.index, dtype="U"), **meta)

# ---------------- example loci for the track panels ----------------
loci = {}
for g, flank, allmap in (("HSPH1", 3000, False), ("HSPA1A", 17000, True), ("NPM1", 3000, False)):
    r = genes.loc[g]
    lo, hi = int(r.start) - flank, int(r.end) + flank
    nb = 400
    for t, c in CONDS.items():
        for s, name in (("pos", "pos"), ("neg", "neg")):
            h = pyBigWig.open(str(PRO / f"{c}_merged{'.allMap' if allmap else ''}.3p.{s}.geneend.bw"))
            v = h.stats(r.chr, lo, hi, nBins=nb, type="sum")
            loci[f"{g}|PRO|{t}|{name}"] = np.abs(np.nan_to_num(np.array(v, dtype=float)))
    for k, h in chip.items():
        loci[f"{g}|{k}"] = np.nan_to_num(np.array(h.stats(r.chr, lo, hi, nBins=nb, type="max"), dtype=float))
    inside = genes_all = pd.read_csv(PRO / "hs1.genes.tsv", sep="\t")
    near = inside[(inside.chr == r.chr) & (inside.end > lo) & (inside.start < hi)
                  & inside.gene_name.isin([g, "HSPA1B", "HSPA1L"])]
    loci[f"{g}|window"] = np.array([lo, hi])
    loci[f"{g}|genes"] = np.array([f"{x.gene_name},{x.start},{x.end},{x.strand}" for x in near.itertuples()], dtype="U")
np.savez_compressed(RES / "example_loci.npz", **loci)

# ---------------- promoter sequences, background matching ----------------
fasta = pysam.FastaFile(str(REF / "hs1" / "hs1.fa"))
comp = str.maketrans("ACGT", "TGCA")


def promoter(r):
    a, b = (r.tss - 500, r.tss + 100) if r.strand == "+" else (r.tss - 99, r.tss + 501)
    s = fasta.fetch(r.chrom, a, b).upper()
    return s if r.strand == "+" else s.translate(comp)[::-1]


d["seq"] = [promoter(r) for r in d.itertuples()]
d["gc"] = d.seq.map(lambda s: (s.count("G") + s.count("C")) / len(s))
d["strata"] = (pd.qcut(d.gc, 8, labels=False).astype(str) + "_"
               + pd.qcut(d.short_cpm0.rank(method="first"), 5, labels=False).astype(str))
rng = np.random.default_rng(0)
pool = d[d.cls == "unchanged"]


def matched(fg, k=5):
    out = []
    for s, n in d.loc[fg, "strata"].value_counts().items():
        c = pool.index[pool.strata == s]
        if len(c):
            out += list(rng.choice(c, min(len(c), n * k), replace=False))
    return out


# ---------------- motif scan ----------------
motifs = jaspardb(release="JASPAR2024").fetch_motifs(collection="CORE", tax_group=["vertebrates"])
bg = MOODS.tools.flat_bg(4)
matrices, names = [], []
for m in motifs:
    pwm = [[np.log2((m.counts[x][i] + 0.2) / (sum(m.counts[y][i] for y in "ACGT") + 0.8) / 0.25)
            for i in range(m.length)] for x in "ACGT"]
    matrices.append(pwm)
    matrices.append(MOODS.tools.reverse_complement(pwm))
    names.append(m.name)
thr = [MOODS.tools.threshold_from_p(m, bg, 1e-4) for m in matrices]
scanner = MOODS.scan.Scanner(7)
scanner.set_motifs(matrices, bg, thr)
hits = np.zeros((len(d), len(names)), bool)
for i, s in enumerate(d.seq):
    res = scanner.scan(s)
    hits[i] = [len(res[2 * j]) + len(res[2 * j + 1]) > 0 for j in range(len(names))]
hits = pd.DataFrame(hits, index=d.index, columns=names)
hits = hits.T.groupby(level=0).max().T

enr = []
for c in order[:4]:
    fg = d.index[d.cls == c]
    back = matched(fg)
    a, b = hits.loc[fg].sum(), hits.loc[back].sum()
    for tf in hits.columns:
        o, p = stats.fisher_exact([[a[tf], len(fg) - a[tf]], [b[tf], len(back) - b[tf]]])
        enr.append((c, tf, len(fg), a[tf] / len(fg), b[tf] / len(back), o, p))
enr = pd.DataFrame(enr, columns=["cls", "tf", "n", "fg", "bg", "odds", "p"])
enr["q"] = stats.false_discovery_control(enr.p)
enr.sort_values(["cls", "p"]).to_csv(RES / "motif_enrichment.tsv", sep="\t", index=False)

# ---------------- HSE, HSF1 fraction, predictors of patchy induction ----------------
strong = re.compile(r"(?=(GAA..TTC..GAA|TTC..GAA..TTC))")
d["hse"] = d.seq.map(lambda s: bool(strong.search(s)))
frac = d.groupby("cls")[["hsf1", "hse"]].mean().loc[order] * 100
n = d.cls.value_counts().loc[order]
frac.assign(n=n).to_csv(RES / "hsf1_by_class.tsv", sep="\t")
print(frac.round(1), n)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing a quadratic trend in rank(z) from both."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    resid = lambda v: v - np.polyval(np.polyfit(rz, v, 2), rz)
    return stats.pearsonr(resid(rx), resid(ry))


o = pd.read_csv(RES / "onoff_induced.tsv", sep="\t", index_col=0).join(
    d[["hsf1", "pause_index0", "nascent_lfc"]], how="inner").dropna()
res = {"n_induced4x": len(o), "n_hsf1": int(o.hsf1.sum()),
       "p_gap_hsf1_vs_not": stats.mannwhitneyu(o.gap[o.hsf1], o.gap[~o.hsf1]).pvalue}
for col in ("pause_index0", "nascent_lfc"):
    r, pr = stats.spearmanr(o[col], o.gap), partial_spearman(o[col], o.gap, o["mean"])
    res.update({f"rho_{col}": r.statistic, f"p_{col}": r.pvalue,
                f"partial_rho_{col}": pr.statistic, f"partial_p_{col}": pr.pvalue})
pd.Series(res).to_csv(RES / "onoff_predictors.tsv", sep="\t", header=False)
print(pd.Series(res))
