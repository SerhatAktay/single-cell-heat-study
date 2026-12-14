"""Does induction of PNLDC1 (and the other induced genes) need HSF1?

PRO-seq from GSE127844 (K562, scrambled control or HSF1 knockdown; 0, 30, 60 min heat; hg19,
spike-in normalised, strand-specific bigWigs). Gene body = start+500 to end.
"""
import gzip
import re

import numpy as np
import pandas as pd
import pyBigWig
from pyliftover import LiftOver

from common import *

PUB = REF / "public"
lo = LiftOver(str(PUB / "hg38ToHg19.over.chain.gz"))
bw = {(k, t, s): pyBigWig.open(str(PUB / "GSE127844" /
      f"GSE127844_Normalized_PROseq_unCond_K562_{k}_{t}_{s}Strand.bigWig"))
      for k in ("scr", "shHSF1") for t in ("HS0", "HS30", "HS60") for s in ("plus", "minus")}


def signal(k, t, chrom, strand, a, b):
    h = bw[k, t, "plus" if strand == "+" else "minus"]
    return abs(h.stats(chrom, int(a), int(b), type="sum", exact=True)[0] or 0.0)


d = pd.read_csv(RES / "nascent_vs_mrna.tsv", sep="\t", index_col=0)
up = d[d.cls == "transcription up,\nmRNA up"]
genes = {}
for line in gzip.open(REF / "gencode.v32.annotation.gtf.gz", "rt"):
    f = line.split("\t")
    if len(f) > 8 and f[2] == "gene":
        n = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
        if n in up.index and n not in genes:
            a, b = lo.convert_coordinate(f[0], int(f[3])), lo.convert_coordinate(f[0], int(f[4]))
            if a and b and a[0][0] == b[0][0] and 1000 < abs(b[0][1] - a[0][1]) < 3e6:
                genes[n] = (a[0][0], f[6], *sorted((a[0][1], b[0][1])))

rows = []
for n, (chrom, strand, a, b) in genes.items():
    body = (a + 500, b) if strand == "+" else (a, b - 500)
    for k in ("scr", "shHSF1"):
        for t in ("HS0", "HS30", "HS60"):
            rows.append((n, k, t, signal(k, t, chrom, strand, *body) / (body[1] - body[0]) * 1000))
x = pd.DataFrame(rows, columns=["gene", "cells", "time", "per_kb"]).pivot_table(index="gene", columns=["cells", "time"],
                                                                              values="per_kb")
pc = 0.1 * np.median(x[x > 0].stack([0, 1], future_stack=True).dropna())
out = pd.DataFrame({f"{k}_{t}": np.log2((x[k, t] + pc) / (x[k, "HS0"] + pc))
                    for k in ("scr", "shHSF1") for t in ("HS30", "HS60")})
out["hsf1_at_promoter"] = up.hsf1.reindex(out.index)
for c in ("HS30", "HS60"):
    out[f"kept_{c}"] = out[f"shHSF1_{c}"] - out[f"scr_{c}"]  # log2; 0 = no effect of the knockdown
out.to_csv(RES / "hsf1_knockdown.tsv", sep="\t")
cols = [c for c in out.columns if c != "hsf1_at_promoter"]
print(len(out), "induced genes\n", out.groupby("hsf1_at_promoter")[cols].median().round(2).T)
show = ["PNLDC1", "HSPH1", "DNAJB1", "HSPA6", "BAG3", "HSPA1A"]
print(out.reindex([g for g in show if g in out.index])[cols].round(2).to_string())
print("\nsignal per kb, PNLDC1 and HSPH1\n", x.reindex(["PNLDC1", "HSPH1"]).T.round(2))
chrom, strand, a, b = genes["PNLDC1"]
for off in (-10400,):
    for s in "+-":
        print(f"site {off / 1000} kb, {s} strand:",
              {f"{k}_{t}": round(signal(k, t, chrom, s, a + off - 1000, a + off + 1000), 1)
               for k in ("scr", "shHSF1") for t in ("HS0", "HS30", "HS60")})
