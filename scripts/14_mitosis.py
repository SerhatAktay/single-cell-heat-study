"""Are the weakly responding heated cells mitotic?

Tests that do not reuse the G2M score that first suggested it:
1. Whitfield cell-cycle sets, which separate G2, G2/M and M/G1.
2. The reverse direction: pick M-like cells by their genes, then ask how they respond.
3. Unspliced share of long reads. Transcription stops in mitosis, so pre-mRNA should drop.
4. The same read-outs at 0 min, where there is no heat.
"""
from bisect import bisect_right
from multiprocessing import get_context

import gzip
import re

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

from common import *

# Whitfield et al. 2002 phase sets, as distributed with Seurat / Macosko et al. 2015 (core members)
SETS = {
    "G1/S": "ACD ACYP1 ADAMTS1 ANKRD10 APEX2 ARGLU1 ATAD2 BARD1 BRD7 CASP2 CASP8AP2 CCNE2 CDC6 CDCA7 CDKN1A "
            "CHAF1A CHAF1B CLSPN CTSD DNAJC3 DONSON DSCC1 DTL E2F1 EIF2A ESD FAM105B FAM122A FEN1 GINS2 GINS3 "
            "GMNN HELLS HRAS HSF2 INSR INTS8 IVNS1ABP KDM5A LNPEP MCM2 MCM4 MCM5 MCM6 MDM1 MED31 MRI1 MSH2 NASP "
            "NEAT1 NKTR NPAT NUP43 ORC1 OSBPL6 PANK2 PCDH7 PCNA PLCXD1 PMS1 PNN POLD3 RAB23 RECQL4 RMI2 RNF113A "
            "RNPC3 SEC62 SKP2 SLBP SLC25A36 SNHG10 SRSF7 SSR3 TAF15 TIPIN TOPBP1 TTLL7 TTC14 UBR7 UNG USP53 "
            "VPS72 WDR76 ZMYND19 ZNF367 ZRANB2",
    "G2": "ALKBH1 ARHGAP19 ARL4A ASF1B ATL2 AURKB BCLAF1 BORA BRD8 BUB3 C2CD3 CASP3 CCDC107 CCNA2 CCNF CDC16 "
          "CDC25C CDCA2 CDCA3 CDCA8 CDK1 CDKN1B CDKN2C CDR2 CENPL CEP350 CFD CFLAR CHEK2 CKAP2 CKAP2L CYTH2 "
          "DCAF7 DHX8 DNAJB1 ENTPD5 ESPL1 FADD FAM83D FAN1 FANCD2 G2E3 GABPB1 GAS1 GAS2L3 H2AFX HAUS8 HINT3 "
          "HIPK2 HJURP HMGB2 HN1 HP1BP3 HRSP12 IFNAR1 IQGAP3 KATNA1 KCTD9 KDM4A KIAA1524 KIF11 KIF20B KIF22 "
          "KIF23 KIFC1 KLF6 KPNA2 LBR LIX1L LMNB1 MAD2L1 MALAT1 MELK MGAT2 MID1 MKI67 NCAPD3 NCAPH NCOA5 NDC80 "
          "NEIL3 NFIC NIPBL NMB NR3C1 NUCKS1 NUMA1 NUSAP1 PIF1 PKNOX1 POLQ PPP1R2 PSMD11 PSRC1 RANGAP1 RCCD1 "
          "RDH11 RNF141 SAP30 SKA3 SMC4 STAT1 STIL STK17B SUCLG2 TFAP2A TIMP1 TMEM99 TMPO TNPO2 TOP2A TRAIP "
          "TRIM59 TRMT2A TTF2 TUBA1A TUBB TUBB2A TUBB4B TUBD1 UACA UBE2C VPS25 VTA1 WSB1 ZNF587 ZNHIT2",
    "G2/M": "ADH4 AHI1 AKIRIN2 ANLN ANP32B ANP32E ARHGAP11A ASPM ATF7IP AURKA BIRC2 BIRC5 BUB1 BUB1B C14orf80 "
            "CADM1 CCDC88A CCNB2 CDC20 CDC25B CDC27 CDC42EP1 CDCA7L CDKN2D CDKN3 CENPA CENPE CENPF CEP55 CFAP20 "
            "CIT CKAP5 CKS1B CKS2 CNOT10 CNTROB CTCF CTNNA1 CTNND1 DEPDC1 DEPDC1B DIAPH3 DLGAP5 DNAJA1 DR1 "
            "DZIP3 E2F5 ECT2 FAM64A FOXM1 FYN FZD7 FZR1 GPSM2 GTSE1 H2AFX HCFC1 HMG20B HMGB3 HMMR HN1 HP1BP3 "
            "HPS4 HS2ST1 HSPA8 INADL KIF14 KIF2C KIF5B KIFC1 KLF6 LARP7 LBR LMNA MGEA5 MKI67 MZT1 NCAPD2 NCOA5 "
            "NEK2 NUF2 NUP35 NUP37 NUP98 PIF1 PLK1 POC1A POM121 PTP4A1 PTPN9 PWP1 QRICH1 RAD51C RANGAP1 RBM8A "
            "RCAN1 RERE RNF126 RNF141 RNPS1 RRP1 SEPHS1 SETD8 SFPQ SGCD SHCBP1 SMARCB1 SMARCD1 SPAG5 SPTBN1 "
            "SRF SRSF3 SS18 SUV420H1 TACC3 THRAP3 TLE3 TMEM138 TNPO1 TOMM34 TPX2 TRIP13 TTK TUBB4B TXNDC9 "
            "TXNRD1 UBE2D3 USP13 USP16 VANGL1 WIBG WWC1 XPO1 YWHAH ZC3HC1 ZFX ZMYM1 ZNF207",
    "M/G1": "AGFG1 AGPAT3 AKAP13 AMD1 ANP32E ANTXR1 BAG3 BTBD3 CBX3 CDC42 CDK7 CDKN3 CEP70 CNIH4 CTR9 CWC15 "
            "DCP1A DCTN6 DEXI DKC1 DNAJB6 DSP DYNLL1 EIF4E ELP3 FAM60A FAM189B FOPNL FOXK2 FXR1 G3BP1 GATA2 "
            "GNB1 GRPEL1 GSPT1 GTF3C4 HIF1A HMG20B HMGCR HSD17B11 HSPA8 ILF2 JMJD1C KIAA0586 KIF5B KPNB1 KRAS "
            "LARP1 LARP7 LRIF1 LYAR MORF4L2 MRPL19 MRPS2 MRPS18B MSL1 MTPN NCOA3 NFIA NFIC NUCKS1 NUFIP2 NUP37 "
            "ODF2 OPN3 PAK1IP1 PBK PCF11 PLIN3 PPP2CA PPP2R2A PPP6R3 PRC1 PSEN1 PTMS PTTG1 RAD21 RAN RHEB RPL13A "
            "SLC39A10 SNUPN SRSF3 STAG1 SYNCRIP TAF9 TCERG1 TLE3 TMEM138 TOB2 TOP1 TROAP TSC22D1 TULP4 UBE2D3 "
            "VANGL1 VCL WIPF2 WWC1 YY1 ZBTB7A ZCCHC10 ZNF24 ZNF281 ZNF593",
}
# Heat-responsive genes must not enter a signature used to explain the heat response
HEAT = set(HSR_GENES) | {"HSPA8", "DNAJB6", "DNAJA1", "BAG3", "DNAJB1", "HSF2"}
SETS = {k: [g for g in v.split() if g not in HEAT] for k, v in SETS.items()}
SETS["mitotic core"] = "CCNB1 CDC20 PLK1 AURKA CENPF CENPE ASPM DLGAP5 KIF14 KIF20A PTTG1 CCNB2 NEK2".split()

tab = pd.read_csv(RES / "pseudobulk_changes.tsv", sep="\t", index_col=0)
scores = pd.read_csv(RES / "percell_scores.tsv", sep="\t", index_col=0)
cells = pd.read_csv(RES / "short_cells.tsv", sep="\t", index_col=0).loc[scores.index]
thr = scores.short[cells.time == "HS00"].quantile(0.95)
weak = (cells.time == "HS60") & (scores.short <= thr)

a = sc.read_h5ad(RES / "short.h5ad")[scores.index].copy()
total = np.asarray(a.X.sum(1)).ravel()
b = a.copy()
sc.pp.normalize_total(b, target_sum=1e4)
sc.pp.log1p(b)
sig = pd.DataFrame(index=scores.index)
for k, genes in SETS.items():
    sc.tl.score_genes(b, [g for g in genes if g in b.var_names], score_name=k, random_state=0)
    sig[k] = b.obs[k]


# ---------------- unspliced share per cell, long reads ----------------
def exon_index():
    exons, genes = {}, {}
    for line in gzip.open(REF / "gencode.v32.annotation.gtf.gz", "rt"):
        if line[0] == "#":
            continue
        f = line.split("\t")
        if f[2] in ("exon", "gene"):
            (exons if f[2] == "exon" else genes).setdefault(f[0], []).append((int(f[3]) - 1, int(f[4])))
    out = {}
    for c in exons:
        merged = {}
        for name, iv in (("exon", exons[c]), ("gene", genes[c])):
            m = []
            for s, e in sorted(iv):
                if m and s <= m[-1][1]:
                    m[-1][1] = max(m[-1][1], e)
                else:
                    m.append([s, e])
            merged[name] = ([x[0] for x in m], m)
        out[c] = merged
    return out


def covered(index, s, e):
    starts, m = index
    i, n = max(bisect_right(starts, s) - 1, 0), 0
    while i < len(m) and m[i][0] < e:
        n += max(0, min(e, m[i][1]) - max(s, m[i][0]))
        i += 1
    return n


INDEX = exon_index()
CHROMS = [f"chr{i}" for i in (1, 2, 3, 5, 12, 17, 19)]


def unspliced(job):
    lib, chrom = job
    d = pd.read_parquet(RES / "reads" / f"{lib}_{chrom}.parquet", columns=["cell", "umi", "blocks"])
    ex, ge = INDEX[chrom]["exon"], INDEX[chrom]["gene"]
    flag = np.zeros(len(d), bool)
    for i, text in enumerate(d.blocks.values):
        intronic = 0
        for block in text.split(","):
            s, e = (int(v) for v in block.split("-"))
            intronic += covered(ge, s, e) - covered(ex, s, e)
        flag[i] = intronic >= 100  # inside a gene but outside every annotated exon
    d["u"] = flag
    m = d.groupby(["cell", "umi"], sort=False).u.max()
    x = m.groupby("cell").agg(["sum", "size"])
    x.index = x.index + "_" + lib
    return x


with get_context("fork").Pool(6) as pool:
    parts = pool.map(unspliced, [(l, c) for l in TIMES for c in CHROMS])
u = pd.concat(parts).groupby(level=0).sum()
sig["unspliced"] = (u["sum"] / u["size"]).reindex(sig.index)
sig["molecules"] = u["size"].reindex(sig.index)
sig["time"], sig["weak"], sig["score"] = cells.time, weak, scores.short
sig["total_umi"], sig["mito"] = total, cells.pct_counts_mt
sig.to_csv(RES / "mitosis_percell.tsv", sep="\t")

# ---------------- tests ----------------
group = {"0 min": sig.time == "HS00", "60 min, weak": sig.weak, "60 min, rest": (sig.time == "HS60") & ~sig.weak}
cols = list(SETS) + ["unspliced", "total_umi", "mito"]
summ = pd.DataFrame({g: sig[m][cols].median() for g, m in group.items()}).T
summ.insert(0, "cells", [int(m.sum()) for m in group.values()])
summ.to_csv(RES / "mitosis_groups.tsv", sep="\t")
print(summ.T.round(3).to_string())
w, r = sig[group["60 min, weak"]], sig[group["60 min, rest"]]
test = {}
for c in list(SETS) + ["unspliced"]:
    m = stats.mannwhitneyu(w[c].dropna(), r[c].dropna())
    test[c] = {"auc": m.statistic / (w[c].notna().sum() * r[c].notna().sum()), "p": m.pvalue}
test = pd.DataFrame(test).T
test.to_csv(RES / "mitosis_tests.tsv", sep="\t")
print("\nweak against other heated cells (AUC 0.5 = no difference)\n", test)

# Reverse direction: take the most M-like cells by genes alone
print("\nby fifths of the mitotic-core score; last row is the top 2%")
rows = []
for t in TIMES:
    k = sig[sig.time == t]
    rank = k["mitotic core"].rank(pct=True)
    for label, m in [(f"fifth {i + 1}", (rank > i / 5) & (rank <= (i + 1) / 5)) for i in range(5)] + [("top 2%", rank > 0.98)]:
        x = k[m]
        rows.append(dict(time=t, group=label, cells=len(x), weak_pct=100 * x.weak.mean(),
                         unspliced=x.unspliced.median(), score=x.score.median()))
rev = pd.DataFrame(rows)
rev.to_csv(RES / "mitosis_reverse.tsv", sep="\t", index=False)
print(rev.round(3).to_string(index=False))
