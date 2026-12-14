"""PRO-seq gene-body signal for heat shock genes that are too short for TrackTx.

TrackTx starts the gene body 2 kb past the start site, so genes under about 3 kb get zero. Here the
body is start+500 to end-200, multi-mapping reads are included (HSPA1A and HSPA1B are near-identical),
and reads are counted per replicate by their 3' end, with TrackTx's strand and normalisation rules.
"""
import numpy as np
import pandas as pd
import pysam

from common import *

PRO = REF / "lab" / "proseq_tracktx_GSE89230"
RESULTS = REF / "lab" / "proseq_results"  # TrackTx result folder of GSE89230 (link or copy)
BAM = RESULTS / "02_alignments"
SAMPLES = {("HS0", 1): "NHS_rep1_r1", ("HS0", 2): "NHS_rep2_r2",
           ("HS30", 1): "HS30min_rep1_r1", ("HS30", 2): "HS30min_rep2_r2"}
METRICS = RESULTS / "08_pol_metrics"
SHORT = ["HSPA1A", "HSPA1B", "HSPA6"]
N_CHECK = 60  # genes used to verify that this counting reproduces TrackTx


def count(bam, chrom, strand, lo, hi, only_unique=False):
    n = 0
    for r in bam.fetch(chrom, lo, hi):
        if r.is_unmapped or r.is_duplicate or r.is_secondary or r.is_supplementary or (strand == "-") != r.is_reverse:
            continue
        if only_unique and r.get_tag("NH") != 1:
            continue
        end3 = r.reference_start if r.is_reverse else r.reference_end - 1
        n += lo <= end3 < hi
    return n


genes = pd.read_csv(PRO / "hs1.genes.tsv", sep="\t").drop_duplicates("gene_name").set_index("gene_name")
index_dir = PRO / "bam_index"
index_dir.mkdir(exist_ok=True)
rows = []
for (t, rep), name in SAMPLES.items():
    stem = f"K562_2017_PRO_{name}"
    unique = pysam.AlignmentFile(str(BAM / stem / f"{stem}.bam"))
    # TrackTx's own table holds the exact window and count used for every gene
    t_ = pd.read_csv(METRICS / stem / "pol_gene_metrics.tsv", sep="\t")
    lib = float((t_.body_count / t_.body_cpm)[t_.body_cpm > 0].median())  # reads per CPM
    check = t_[(t_.body_count > 200) & t_.chrom.str.startswith("chr")].sample(N_CHECK, random_state=0)
    exact = float(np.mean([count(unique, x.chrom, x.strand, x.body_lo, x.body_hi, True) == x.body_count
                           for x in check.itertuples()]))
    assert exact > 0.95, ("counting does not reproduce TrackTx", t, rep, exact)
    allmap_path = str(BAM / stem / f"{stem}_allMap.bam")
    bai = index_dir / f"{stem}_allMap.bam.bai"
    if not bai.exists():
        pysam.index("-o", str(bai), allmap_path)
    allmap = pysam.AlignmentFile(allmap_path, index_filename=str(bai))
    for g in SHORT:
        x = genes.loc[g]
        lo, hi = (x.start + 500, x.end - 200) if x.strand == "+" else (x.start + 200, x.end - 500)
        n = count(allmap, x.chr, x.strand, int(lo), int(hi))
        u = count(unique, x.chr, x.strand, int(lo), int(hi), True)
        rows.append(dict(gene_name=g, tp=t, replicate=rep, reads_all=n, reads_unique=u,
                         body_cpm=n / lib))
    print(t, rep, f"reads per CPM {lib:.3f}; {exact:.0%} of {N_CHECK} control genes match TrackTx exactly")
out = pd.DataFrame(rows)
out.to_csv(PRO / "short_genes_per_replicate.tsv", sep="\t", index=False)
print(out.to_string(index=False))
