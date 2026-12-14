#!/bin/sh
# usage: 08_run_all_libs.sh TMP_DIR HS00_BAMS HS60_BAMS HS00B_BAMS
# Extract reads from the three long-read libraries (each BAM directory is wf-single-cell's results/fastq_pass/bams).
[ $# -eq 4 ] || { sed -n 2,3p "$0"; exit 1; }
cd "$(dirname "$0")/.."
tmp=$1
export PYTHONWARNINGS=ignore
for lib in HS00 HS60 HS00b; do
  ./.env/bin/python scripts/08_extract_reads.py "$lib" "$2" "$tmp" || exit 1
  set -- "$1" "$3" "$4"
done
