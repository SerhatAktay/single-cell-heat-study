"""Copy the raw data folder with parallel range reads (for slow network drives).

usage: 00_copy_data.py SOURCE_DIR DEST_DIR
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 8 << 20
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)

jobs, files = [], []
for f in sorted(src.iterdir()):
    if f.name.startswith(".") or not f.is_file():
        continue
    out, size = dst / f.name, f.stat().st_size
    if out.exists() and out.stat().st_size == size:
        continue
    part = dst / (f.name + ".part")
    with open(part, "wb") as h:
        h.truncate(size)
    files.append((part, out, size))
    jobs += [(f, part, off) for off in range(0, size, CHUNK)]


def copy_chunk(job):
    f, part, off = job
    with open(f, "rb") as r, open(part, "r+b") as w:
        r.seek(off)
        w.seek(off)
        data = r.read(CHUNK)
        assert len(data) == min(CHUNK, f.stat().st_size - off), f"short read in {f.name}"
        w.write(data)


with ThreadPoolExecutor(8) as ex:
    for i, _ in enumerate(ex.map(copy_chunk, jobs), 1):
        if i % 50 == 0:
            print(f"{i}/{len(jobs)} chunks", flush=True)
for part, out, size in files:
    assert part.stat().st_size == size
    part.rename(out)
print("copied", len(files), "files")
