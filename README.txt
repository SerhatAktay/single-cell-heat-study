K562 heat shock: single-cell RNA-seq analysis (short and long reads)
=====================================================================

Analysis code for unheated and heat-shocked (60 min) K562 cells, compared with PRO-seq and HSF1 ChIP-seq.

Run
---
  python -m venv .env && .env/bin/pip install -r requirements.txt
  sh scripts/run_all.sh

Inputs (not included), under data/
----------------------------------
  raw/                    short-read count matrices and long-read expression tables
  ref/                    GENCODE v32 GTF, transcript-to-gene table
  ref/hs1/hs1.fa          CHM13v2 genome (indexed)
  ref/lab/proseq_tracktx_GSE89230/   PRO-seq (GSE89230) processed with TrackTx on CHM13v2
  ref/lab/proseq_results/ the TrackTx result folder for the same data (alignments, gene metrics)
  ref/lab/chip_HSF1/      HSF1 and IgG signal and summits (from GSE43579), CHM13v2
  ref/public/             GSE127844 bigWigs and the hg38ToHg19 chain
  results/reads/          made by scripts/08_run_all_libs.sh from the long-read BAMs

Scripts
-------
  00 copy data            08 long-read extraction      16 HSF1 knockdown
  01 load and QC          09 PRO-seq, HSF1, motifs     17 genome-wide knockdown screen
  02 embedding            10 isoforms                  18 Seurat integration (R)
  03 heat shock response  11 isoform changes           19 integration comparison
  04 transcript check     12 HSPH1 splicing
  05 gene features        14 mitosis
  06 weak responders      15 short heat shock genes
  07 gene filter check

18 and 19 are optional and not in run_all.sh; see the top of 19_compare_integration.py.
