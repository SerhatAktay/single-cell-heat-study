"""Junction-level isoform use from the long reads, with identical rules for every library.

Libraries: HS00, HS00b (second 0 min library, same cells), HS60.
HS00 against HS00b is the noise floor.
"""
import gzip
import multiprocessing
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import anndata as ad
import numpy as np
import pandas as pd
import pysam
from pandas.api.types import union_categoricals
from scipy import sparse

from common import *

LIBS = ["HS00", "HS00b", "HS60"]
CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X"]]
SNAP, MIN_N = 8, 100

# ---------------- annotation ----------------
introns, exons_of, gene_info = defaultdict(set), defaultdict(list), {}
for line in gzip.open(REF / "gencode.v32.annotation.gtf.gz", "rt"):
    if line[0] == "#":
        continue
    f = line.split("\t")
    if f[2] == "gene":
        g = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
        gene_info.setdefault(g, (f[0], int(f[3]) - 1, int(f[4]), f[6]))
    elif f[2] == "exon":
        g = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
        t = re.search(r'transcript_id "([^"]+)"', f[8]).group(1)
        exons_of[(g, t)].append((int(f[3]) - 1, int(f[4])))
exon_union = defaultdict(set)
for (g, t), ex in exons_of.items():
    ex.sort()
    exon_union[g].update(ex)
    for a, b in zip(ex, ex[1:]):
        introns[g].add((a[1], b[0]))


def retention_candidates(g):
    """Annotated introns of at least 80 bp."""
    return [(s, e) for s, e in introns[g] if e - s >= 80]


def snap(intron, known_s):
    s, e = intron
    i = np.searchsorted(known_s[:, 0], s - SNAP)
    while i < len(known_s) and known_s[i, 0] <= s + SNAP:
        if abs(known_s[i, 1] - e) <= SNAP:
            return (int(known_s[i, 0]), int(known_s[i, 1]))
        i += 1
    return None


# ---------------- per chromosome: molecules -> events ----------------
def parse(text):
    return [tuple(map(int, b.split("-"))) for b in text.split(",")]


def gene_assigner(chrom):
    """Assign a read to a gene from its own alignment. The pipeline's GN tags are not used: the
    60 min run tags e.g. NPM1 reads as FAM172A."""
    genes = [g for g, v in gene_info.items() if v[0] == chrom]
    known = sorted((a, b, g) for g in genes for a, b in introns[g])
    starts = [i[0] for i in known]
    points = sorted({x for g in genes for ex in exon_union[g] for x in ex})
    cover = [set() for _ in points]
    for g in genes:
        for a, b in exon_union[g]:
            for i in range(bisect_left(points, a), bisect_left(points, b)):
                cover[i].add(g)

    def assign(bl, strand):
        ok = lambda g: strand not in "+-" or gene_info[g][3] == strand
        votes = {}
        for x, y in zip(bl, bl[1:]):
            a, b = x[1], y[0]
            hit = {g for s0, e0, g in known[bisect_left(starts, a - SNAP):bisect_right(starts, a + SNAP)]
                   if abs(e0 - b) <= SNAP and ok(g)}
            for g in hit:
                votes[g] = votes.get(g, 0) + 1
        if not votes:  # no annotated junction: largest exon overlap
            for a, b in bl:
                i = max(bisect_right(points, a) - 1, 0)
                while i + 1 < len(points) and points[i] < b:
                    n = min(b, points[i + 1]) - max(a, points[i])
                    if n > 0:
                        for g in cover[i]:
                            if ok(g):
                                votes[g] = votes.get(g, 0) + n
                    i += 1
        if not votes:
            return None
        best = sorted(votes.items(), key=lambda kv: -kv[1])
        if len(best) > 1 and best[0][1] < 1.1 * best[1][1]:
            return None  # ambiguous between overlapping genes
        return best[0][0]

    return assign


def one_chrom(chrom):
    assign = gene_assigner(chrom)
    junc, ret, ends, counts = [], [], [], []
    for lib in LIBS:
        d = pd.read_parquet(RES / "reads" / f"{lib}_{chrom}.parquet",
                            columns=["cell", "umi", "strand", "blocks"])
        # one molecule = one (cell, UMI, gene): keep the read covering the most sequence
        gene, length = [], np.empty(len(d), np.int64)
        for i, (t, strand) in enumerate(zip(d.blocks.values, d.strand.values)):
            bl = parse(t)
            gene.append(assign(bl, strand))
            length[i] = sum(b - a for a, b in bl)
        d = d.assign(gene=gene, length=length).dropna(subset=["gene"])
        d = d.sort_values("length", ascending=False).drop_duplicates(["cell", "umi", "gene"])
        c = d.groupby(["cell", "gene"]).size().rename("n").reset_index()
        counts.append(c.assign(lib=lib))
        for g, x in d.groupby("gene", sort=False):
            known = np.array(sorted(introns[g])) if introns[g] else np.empty((0, 2), int)
            cand = retention_candidates(g)
            by_s, by_e = sorted(cand), sorted(cand, key=lambda i: i[1])
            ss, ee = [i[0] for i in by_s], [i[1] for i in by_e]
            strand = gene_info[g][3]
            for cell, t in zip(x.cell.values, x.blocks.values):
                bl = parse(t)
                ends.append((lib, cell, g, bl[-1][1] if strand == "+" else bl[0][0]))
                hits = []
                for a, b in zip(bl, bl[1:]):
                    k = snap((a[1], b[0]), known) if len(known) else None
                    if k:
                        hits.append(k)
                for k in hits:
                    junc.append((lib, cell, g, k[0], k[1], 1.0, len(hits)))
                    ret.append((lib, g, k[0], k[1], 0))
                kept = set()
                for a, b in bl:  # a block running at least 30 bp from an exon into an intron
                    kept.update(by_s[bisect_left(ss, a + 10):bisect_right(ss, b - 30)])
                    kept.update(by_e[bisect_left(ee, a + 30):bisect_right(ee, b - 10)])
                for s, e in kept:
                    ret.append((lib, g, s, e, 1))
    junc = pd.DataFrame(junc, columns=["lib", "cell", "gene", "s", "e", "w", "k"])
    ret = pd.DataFrame(ret, columns=["lib", "gene", "s", "e", "retained"])
    ret = ret.groupby(["gene", "s", "e", "lib"]).retained.agg(["sum", "size"]).reset_index()
    ends = pd.DataFrame(ends, columns=["lib", "cell", "gene", "pos"])
    for frame in (junc, ends):
        for c in ("lib", "cell", "gene"):
            frame[c] = frame[c].astype("category")
    return chrom, junc, ret, ends, pd.concat(counts, ignore_index=True)


parts = []
with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("fork")) as ex:
    for chrom, *frames in ex.map(one_chrom, CHROMS):
        parts.append(frames)
        print(chrom, len(frames[0]), flush=True)


def stack(i):
    frames = [p[i] for p in parts]
    cats = [c for c in frames[0].columns if isinstance(frames[0][c].dtype, pd.CategoricalDtype)]
    out = {c: (union_categoricals([f[c] for f in frames]) if c in cats
               else np.concatenate([f[c].values for f in frames])) for c in frames[0].columns}
    return pd.DataFrame(out)


junc, ret, ends = stack(0), stack(1), stack(2)

# corrected long-read gene matrix, same cells as the original one
counts = pd.concat([p[3] for p in parts], ignore_index=True)
old = ad.read_h5ad(RES / "long_gene.h5ad")
counts = counts[counts.lib.isin(TIMES)]
counts["obs"] = counts.cell + "_" + counts.lib
genes = pd.Index(sorted(counts.gene.unique()))
m = sparse.csr_matrix((counts.n.values.astype(np.float32),
                       (old.obs_names.get_indexer(counts.obs), genes.get_indexer(counts.gene))),
                      shape=(old.n_obs, len(genes)))
ad.AnnData(m, obs=old.obs[["time"]], var=pd.DataFrame(index=genes)).write_h5ad(RES / "long_gene_requant.h5ad")
print("junctions", len(junc), "molecules", len(ends))
pd.Series(ends.lib.value_counts()).to_csv(RES / "iso_molecules.tsv", sep="\t")


# ---------------- clusters of introns that share a splice site ----------------
def clusters_for(g, used):
    parent = {i: i for i in used}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for pos in (0, 1):
        seen = {}
        for i in used:
            if i[pos] in seen:
                parent[find(i)] = find(seen[i[pos]])
            else:
                seen[i[pos]] = i
    return {i: find(i) for i in used}


n = junc.groupby(["gene", "s", "e", "lib"], observed=True).size().unstack(fill_value=0).reindex(columns=LIBS, fill_value=0)
n = n[n.sum(axis=1) >= 30].reset_index()
cl = []
for g, x in n.groupby("gene", observed=True):
    m = clusters_for(g, list(zip(x.s, x.e)))
    cl += [(g, s, e, f"{g}:{m[(s, e)][0]}-{m[(s, e)][1]}") for s, e in m]
cl = pd.DataFrame(cl, columns=["gene", "s", "e", "cluster"])
n = n.astype({"gene": str}).merge(cl, on=["gene", "s", "e"])
n = n[n.groupby("cluster").s.transform("size") > 1].copy()
junc = junc.astype({"gene": str}).merge(n[["gene", "s", "e", "cluster"]], on=["gene", "s", "e"])
# a molecule counts once per cluster, even when one form uses two introns (exon included)
junc["w"] = 1 / junc.groupby(["lib", "cell", "gene", "cluster", "k"], observed=True).w.transform("size")
c = junc.groupby(["cluster", "s", "e", "lib"], observed=True).w.sum().unstack(fill_value=0).reindex(columns=LIBS, fill_value=0)
tot = c.groupby(level="cluster").transform("sum")
psi = (c / tot).where(tot >= MIN_N)
ev = psi.add_prefix("psi_").join(tot.add_prefix("n_")).join(c.add_prefix("j_")).reset_index()
ev["gene"] = ev.cluster.str.rsplit(":", n=1).str[0]
ev.to_csv(RES / "iso_junctions.tsv", sep="\t", index=False)

# ---------------- intron retention ----------------
r = ret.groupby(["gene", "s", "e", "lib"])[["sum", "size"]].sum().unstack(fill_value=0)
rn = r["size"].reindex(columns=LIBS, fill_value=0)
rk = r["sum"].reindex(columns=LIBS, fill_value=0)
ir = (rk / rn).where(rn >= MIN_N).add_prefix("ir_").join(rn.add_prefix("n_")).reset_index()
ir.to_csv(RES / "iso_retention.tsv", sep="\t", index=False)

# ---------------- 3' ends: proximal against distal polyA sites ----------------
fasta = {}


def internal_priming(chrom, pos, strand):
    if chrom not in fasta:
        fasta[chrom] = pysam.FastaFile(str(REF / "hg38" / f"{chrom}.fa"))
    a, b = (pos, pos + 20) if strand == "+" else (max(pos - 20, 0), pos)
    s = fasta[chrom].fetch(chrom, a, b).upper()
    return s.count("A" if strand == "+" else "T") >= 12


apa, site_rows = [], []
for g, x in ends.groupby("gene", observed=True):
    if len(x) < 3 * MIN_N:
        continue
    chrom, start, end, strand = gene_info[g]
    p = np.sort(x.pos.values)
    cuts = np.r_[0, np.where(np.diff(p) > 40)[0] + 1, len(p)]
    peaks = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= 0.05 * len(p):
            mid = int(np.median(p[a:b]))
            if not internal_priming(chrom, mid, strand) and start - 5000 <= mid <= end + 5000:
                peaks.append((int(p[a]), int(p[b - 1]), mid))
    if len(peaks) < 2:
        continue
    peaks.sort(key=lambda t: t[2], reverse=strand == "-")  # proximal first
    counts = {}
    for j, (lo, hi, mid) in enumerate(peaks):
        m = (x.pos >= lo) & (x.pos <= hi)
        counts[j] = x.lib[m].value_counts().reindex(LIBS, fill_value=0)
    t = pd.DataFrame(counts).T
    tt = t.sum()
    if (tt >= MIN_N).all():
        frac = t / tt
        main = frac.mean(axis=1).idxmax()
        apa.append(dict(gene=g, n_sites=len(peaks), main_site=peaks[main][2],
                        **{f"psi_{l}": frac.loc[main, l] for l in LIBS},
                        **{f"distal_{l}": frac.loc[len(peaks) - 1, l] for l in LIBS},
                        **{f"n_{l}": tt[l] for l in LIBS}))
        site_rows.append((g, peaks[main][0], peaks[main][1]))
apa = pd.DataFrame(apa)
apa.to_csv(RES / "iso_apa.tsv", sep="\t", index=False)

# per-cell table for the cell-to-cell question
junc[["lib", "cell", "cluster", "s", "e", "w"]].to_parquet(RES / "iso_cell_junctions.parquet", index=False)
sites = pd.DataFrame(site_rows, columns=["gene", "lo", "hi"])
e = ends.astype({"gene": str}).merge(sites, on="gene")
e["main"] = (e.pos >= e.lo) & (e.pos <= e.hi)
e[["lib", "cell", "gene", "main"]].to_parquet(RES / "iso_cell_apa.parquet", index=False)
print("clusters tested", ev.dropna(subset=["psi_HS00", "psi_HS60"]).cluster.nunique(), "APA genes", len(apa))
