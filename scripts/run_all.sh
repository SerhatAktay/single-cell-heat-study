#!/bin/sh
# Reproduce every result table (and the working plots in data/exploratory/).
# Needs, once: data/raw/ (scripts/00_copy_data.py), data/ref/ (see README.txt), and data/results/reads/
# (scripts/08_run_all_libs.sh).
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
for s in 01_load_qc 10_isoforms 02_embed 03_response 04_transcript_check 05_features \
         06_nonresponders 07_gene_filter 14_mitosis 15_short_genes 09_nascent_motifs 16_hsf1_knockdown 17_hsf1_genomewide 11_isoform_figures 12_hsph1; do
  echo "== $s"
  ./.env/bin/python "scripts/$s.py" > "data/results/$s.log" 2>&1
done
echo done
