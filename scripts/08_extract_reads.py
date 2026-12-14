"""Stream the tagged long-read BAMs once and keep one compact record per primary read.

usage: 08_extract_reads.py LIB BAM_DIR TMP_DIR   (every library is processed with identical rules)

The SMB share is slow for the small reads BAM parsing makes, so each chromosome file is first
copied in large parallel chunks to TMP_DIR, parsed, and deleted.
"""
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
import pysam
import scanpy as sc

from common import RES

CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y", "M"]]
OUT = RES / "reads"


def fetch(src, dst):
    size = src.stat().st_size
    with open(dst, "wb") as h:
        h.truncate(size)

    def chunk(off):
        with open(src, "rb", buffering=0) as r, open(dst, "r+b") as w:
            r.seek(off)
            w.seek(off)
            left = min(8 << 20, size - off)
            while left:
                data = r.read(left)
                assert data, f"short read in {src.name}"
                w.write(data)
                left -= len(data)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(chunk, range(0, size, 8 << 20)))


def one_chrom(t, path, chrom, cells):
    out = OUT / f"{t}_{chrom}.parquet"
    rows = []
    with pysam.AlignmentFile(str(path)) as bam:
        for r in bam.fetch(until_eof=True):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapq < 30:
                continue
            if not (r.has_tag("CB") and r.has_tag("UB")):
                continue
            cb = r.get_tag("CB").split("-")[0]
            if cb not in cells:
                continue
            blocks, pos = [], r.reference_start
            start = pos
            for op, n in r.cigartuples:
                if op in (0, 2, 7, 8):  # M, D, =, X
                    pos += n
                elif op == 3:  # N = spliced intron
                    blocks.append(f"{start}-{pos}")
                    pos += n
                    start = pos
            blocks.append(f"{start}-{pos}")
            strand = r.get_tag("ts") if r.has_tag("ts") else "."
            if r.is_reverse and strand in "+-":
                strand = "-" if strand == "+" else "+"
            rows.append((cb, r.get_tag("UB"), r.get_tag("GN") if r.has_tag("GN") else "",
                         strand, ",".join(blocks)))
    pd.DataFrame(rows, columns=["cell", "umi", "gene", "strand", "blocks"]).to_parquet(
        out.with_suffix(".part"), index=False)
    out.with_suffix(".part").rename(out)
    path.unlink()
    return chrom, len(rows)


if __name__ == "__main__":
    t, bam_dir, tmp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    OUT.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    obs = sc.read_h5ad(RES / "long_gene.h5ad", backed="r").obs
    cells = {i.split("_")[0] for i in obs.index[obs.time == t.rstrip("b")]}
    with ProcessPoolExecutor(4) as ex:
        jobs = []
        for chrom in CHROMS:
            if (OUT / f"{t}_{chrom}.parquet").exists():
                continue
            name = f"fastq_pass.{chrom}.tagged.bam"
            local = tmp / f"{t}_{name}"
            while sum(not j.done() for j in jobs) >= 5:  # keep local disk use bounded
                wait(jobs, return_when=FIRST_COMPLETED)
                jobs = [j for j in jobs if not (j.done() and j.exception() is None)]
                for j in jobs:
                    if j.done():
                        j.result()  # raise a worker error
            fetch(bam_dir / name, local)
            job = ex.submit(one_chrom, t, local, chrom, cells)
            job.add_done_callback(lambda j: print(t, *j.result(), flush=True))
            jobs.append(job)
        for j in jobs:
            j.result()
