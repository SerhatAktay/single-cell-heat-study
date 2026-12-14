"""Shared paths, colours and helpers for the SC_heat pipeline."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, REF, RES, FIG = (ROOT / "data" / n for n in ("raw", "ref", "results", "exploratory"))
for d in (RES, FIG):
    d.mkdir(parents=True, exist_ok=True)

TIMES = ["HS00", "HS60"]
LABEL = {"HS00": "0 min", "HS60": "60 min heat"}
COL = {"HS00": "#2a78d6", "HS60": "#e34948"}
GREY, INK = "#b8b7b2", "#52514e"

# Canonical HSF1 / heat-shock-protein genes, fixed before looking at the data.
HSR_GENES = [
    "HSPA1A", "HSPA1B", "HSPA1L", "HSPA4L", "HSPA6", "HSPH1", "HSPD1", "HSPE1", "HSPB1",
    "HSPB8", "HSP90AA1", "HSP90AB1", "DNAJA1", "DNAJA4", "DNAJB1", "DNAJB4", "BAG3",
    "CRYAB", "SERPINH1", "FKBP4", "CHORDC1", "AHSA1", "CACYBP", "STIP1",
]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("saved", name)


def log_norm(counts, target):
    """Shifted logarithm on depth-scaled counts (cells x genes, dense or sparse)."""
    import scanpy as sc

    a = counts.copy()
    sc.pp.normalize_total(a, target_sum=target)
    sc.pp.log1p(a)
    return a


def pooled_cpm(a):
    """Pseudobulk counts-per-million over all cells of an AnnData."""
    s = np.asarray(a.X.sum(axis=0)).ravel().astype(float)
    return s / s.sum() * 1e6
