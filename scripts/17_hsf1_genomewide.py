"""Every active gene: what does HSF1 knockdown change? (GSE127844; one knockdown replicate per time.)

A call needs the same direction at 30 and 60 min and a size that fewer than 1% of genes with
unchanged transcription and no HSF1 reach.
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
KEYS = [(k, t) for k in ("scr", "shHSF1") for t in ("HS0", "HS30", "HS60")]
bw = {(k, t, s): pyBigWig.open(str(PUB / "GSE127844" /
      f"GSE127844_Normalized_PROseq_unCond_K562_{k}_{t}_{s}Strand.bigWig"))
      for k, t in KEYS for s in ("plus", "minus")}
d = pd.read_csv(RES / "nascent_vs_mrna.tsv", sep="\t", index_col=0)

rows, seen = [], set()
for line in gzip.open(REF / "gencode.v32.annotation.gtf.gz", "rt"):
    f = line.split("\t")
    if len(f) < 9 or f[2] != "gene":
        continue
    n = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
    if n not in d.index or n in seen or f[0] == "chrM":
        continue
    a, b = lo.convert_coordinate(f[0], int(f[3])), lo.convert_coordinate(f[0], int(f[4]))
    if not (a and b and a[0][0] == b[0][0]):
        continue
    x, y = sorted((a[0][1], b[0][1]))
    size = min(h.chroms().get(a[0][0], 0) for h in bw.values())
    if not (1000 < y - x < 3e6 and y <= size):
        continue
    seen.add(n)
    lohi = (x + 500, y) if f[6] == "+" else (x, y - 500)
    side = "plus" if f[6] == "+" else "minus"
    rows.append([n] + [abs(bw[k, t, side].stats(a[0][0], *lohi, type="sum", exact=True)[0] or 0) /
                       (lohi[1] - lohi[0]) * 1000 for k, t in KEYS])
x = pd.DataFrame(rows, columns=["gene"] + [f"{k}_{t}" for k, t in KEYS]).set_index("gene")
pc = 0.1 * np.median(x.values[x.values > 0])
x = x[x[["scr_HS0", "scr_HS30", "scr_HS60"]].max(axis=1) > np.median(x.values[x.values > 0]) * 0.2]


def lfc(a, b):
    return np.log2((x[a] + pc) / (x[b] + pc))


o = pd.DataFrame(index=x.index)
for t in ("HS0", "HS30", "HS60"):
    o[f"kd_{t}"] = lfc(f"shHSF1_{t}", f"scr_{t}")  # knockdown against control at the same time
for t in ("HS30", "HS60"):
    o[f"scr_{t}"], o[f"sh_{t}"] = lfc(f"scr_{t}", "scr_HS0"), lfc(f"shHSF1_{t}", "shHSF1_HS0")
    o[f"effect_{t}"] = o[f"sh_{t}"] - o[f"scr_{t}"]  # change in the heat response
o = o.join(d[["hsf1", "cls", "nascent_lfc", "short_lfc", "chrom", "tss"]])

null = o[(o.cls == "unchanged") & ~o.hsf1]
cut = {t: null[f"effect_{t}"].abs().quantile(0.99) for t in ("HS30", "HS60")}
o["lost"] = (o.effect_HS30 < -cut["HS30"]) & (o.effect_HS60 < -cut["HS60"])
o["gained"] = (o.effect_HS30 > cut["HS30"]) & (o.effect_HS60 > cut["HS60"])
cut0 = null.kd_HS0.abs().quantile(0.99)
o["basal_down"], o["basal_up"] = o.kd_HS0 < -cut0, o.kd_HS0 > cut0

s = pd.read_csv(REF / "lab" / "chip_HSF1" / "K562_chm13v2_HS30_HSF1_summits.bed", sep="\t", header=None,
                usecols=[0, 1], names=["c", "p"])
o["summit_kb"] = [np.abs(s.p[s.c == c].values - t).min() / 1000 for c, t in zip(o.chrom, o.tss)]
up, down = o.scr_HS30 >= 1, o.scr_HS30 <= -1
o["response"] = np.select([up, down], ["induced", "repressed"], "flat")
o.to_csv(RES / "hsf1_genomewide.tsv", sep="\t")

print(len(o), "genes; cut-offs (log2)", {k: round(v, 2) for k, v in cut.items()}, "basal", round(cut0, 2))
print("median shift in unchanged genes", null[["kd_HS0", "effect_HS30", "effect_HS60"]].median().round(2).to_dict())
g = o.groupby(["response", "hsf1"])
print(g.size().rename("n").to_frame().join(g[["lost", "gained", "effect_HS30", "effect_HS60"]].agg(
    {"lost": "sum", "gained": "sum", "effect_HS30": "median", "effect_HS60": "median"})).round(2))
for name, m in (("LOST", o.lost), ("GAINED", o.gained)):
    k = o[m].assign(e=(o.effect_HS30 + o.effect_HS60) / 2).sort_values("e", ascending=name == "LOST")
    print(f"\n{name} {len(k)}; with HSF1 at promoter {int(k.hsf1.sum())}; by response {k.response.value_counts().to_dict()}")
    print(k.head(30)[["hsf1", "summit_kb", "scr_HS30", "sh_HS30", "effect_HS60", "short_lfc"]].round(1).to_string())
    print(", ".join(k.index[30:90]))
k = o[o.hsf1 & (o.response == "induced") & ~o.lost]
print("\nbound, induced, not lost:", len(k))
for name, m in (("BASAL DOWN", o.basal_down), ("BASAL UP", o.basal_up)):
    k = o[m].sort_values("kd_HS0", ascending=name == "BASAL DOWN")
    print(f"\n{name} {len(k)} (HSF1 at promoter {int(k.hsf1.sum())}):",
          ", ".join(f"{g_}({v:.1f})" for g_, v in k.kd_HS0.head(40).items()))
print("\nHSF1 itself", o.reindex(["HSF1", "HSF2"])[["kd_HS0", "kd_HS30", "kd_HS60"]].round(2).to_string())
